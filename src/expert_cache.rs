//! Per-expert VRAM cache for routed experts. Experts of equal byte size share a pool of slots; each slot holds one
//! expert's gate, up and down matrices back to back. A per-layer table maps expert id to slot (-1 = on the CPU).
//!
//! How hot an expert is comes from three exponentially decaying memories of the tokens that routed to it: half-lives
//! of 20, 450 and 5000 tokens, weighted 0.40, 0.45 and 0.15. Each tier's sum is divided by the ceiling that tier
//! reaches when an expert is routed every token, so the score is a selections-per-token estimate in 0..1: an expert
//! routed every token scores 1.0, one routed every other token 0.5. The tiers together catch both the expert that
//! just appeared and the expert the reply keeps coming back to, which is what a single decay constant cannot do.
//!
//! Nothing is stepped for every expert every token: an expert's tier keeps `ln` of the sum of `e^-decay * token`
//! over the tokens that routed to it, and its score at the current token is one subtraction and one `exp` per tier.
//! So a token touches only the `k` experts it routed to, and `adapt` needs only those newcomers plus the residents,
//! never a scan of all 10240 experts.
//!
//! How well the placement is doing is measured against a control: the experts that fit in VRAM picked at random
//! would hit `resident / total` of the routings, and the most a cache of that size could ever hit is
//! `min(resident, k) / k` of them. When the measured hit rate falls below chance, the medium memory is holding the
//! wrong experts, so the cache leans on the short one (0.40 to 0.60, the 450-token tier giving 0.45 to 0.25) and
//! adapts more often, halving both the interval and the swap cap together so the uploads per token stay the same.
//! Beating chance again walks the ladder back down.
//!
//! The same measurement sets the eviction gate: the coldest resident's score is multiplied by `harden_factor`
//! before a newcomer is compared with it. Below 1 while the placement is losing to chance, so the wrong experts
//! are evicted easily; up to 1.5 while it is beating chance, so a working set is left alone.

use crate::backend::{Backend, Buf};
use crate::model::Model;
use crate::quant::GgmlType;
use std::path::PathBuf;

pub const MATS: [&str; 3] = [
    "ffn_gate_exps.weight",
    "ffn_up_exps.weight",
    "ffn_down_exps.weight",
];

/// The three recency tiers of the score: half-life in tokens and the share of the score each carries.
const HALF_LIVES: [f64; 3] = [20.0, 450.0, 5000.0];
/// The weights when the placement is beating a random pick, and the weights it leans on when it is not: the
/// 450-token memory hands 0.20 of its share to the 20-token one. The 5000-token tier is left alone.
const WEIGHTS: [f64; 3] = [0.40, 0.45, 0.15];
const STALE_WEIGHTS: [f64; 3] = [0.60, 0.30, 0.10];

// From 0 to 1, where 0 is the random hit and 1 is a maximum hit
const DESIRED_HIT_FACTOR: f64 = 0.25;
const SOFTEN_POWER: f64 = 2.0;

/// The bounds of the eviction gate, see [`harden_factor`].
const HARDEN_MAX: f64 = 1.5;
const HARDEN_MIN: f64 = 0.0;

/// The eviction gate. At a hit rate of exactly chance the gate is 1.0, the plain comparison. Losing to chance
/// softens it linearly to [`HARDEN_MIN`] as the rate goes to 0; beating chance hardens it linearly to
/// [`HARDEN_MAX`] as the rate approaches the most a cache of this size could hit, which makes a resident scoring
/// 2/3 or more unmovable.
fn harden_factor(hits: f64, random: f64, max: f64) -> f64 {
    if random <= 0.0 {
        return 1.0; // nothing resident: there is nothing to defend
    }
    if hits < random {
        (hits / random).powf(SOFTEN_POWER).clamp(HARDEN_MIN, 1.0)
    } else if max > random {
        1.0 + (HARDEN_MAX - 1.0) * ((hits - random) / (max - random)).clamp(0.0, 1.0)
    } else {
        HARDEN_MAX // every expert resident: there is nothing to evict anyway
    }
}

/// One tier: its per-token decay, its weight, and the ceiling `1 / (1 - e^-decay)` its memory reaches when an expert
/// is routed every token. Dividing by the ceiling makes every tier read as a rate, so the weights are the shares the
/// user asked for and a long half-life does not win just by integrating more history.
#[derive(Clone, Copy)]
struct Tier {
    weight: f64,
    decay: f64,
    ceiling: f64,
}

fn tiers() -> [Tier; 3] {
    let mut t = [Tier {
        weight: 0.0,
        decay: 0.0,
        ceiling: 1.0,
    }; 3];
    for i in 0..3 {
        let d = std::f64::consts::LN_2 / HALF_LIVES[i];
        t[i] = Tier {
            weight: WEIGHTS[i],
            decay: d,
            ceiling: 1.0 / (1.0 - (-d).exp()),
        };
    }
    t
}

#[derive(Clone, Copy)]
pub struct Mat {
    pub ty: GgmlType,
    pub rows: usize,
    pub cols: usize,
    pub off: usize,
    pub bytes: usize,
}

pub struct LayerExperts {
    pub pool: usize,
    pub mats: [Mat; 3],
    table: Vec<i32>,
    pub table_dev: Buf,
}

struct Pool {
    buf: Buf,
    slot_bytes: usize,
    owner: Vec<(usize, usize)>,
}

pub struct ExpertCache {
    pools: Vec<Pool>,
    layers: Vec<Option<LayerExperts>>,
    n_expert: usize,
    tier: [Tier; 3],
    /// Per expert (`layer * n_expert + expert`): for each tier, `ln` of the sum of `e^-decay * token` over the
    /// tokens that routed to this expert. `NEG_INFINITY` = never routed, which reads as a score of 0.
    heat: Vec<[f64; 3]>,
    /// The token the scores are read at: the last token whose routing was recorded.
    now: usize,
    /// Experts routed per token (`cfg.n_expert_used`): the chunk size of the ids of a verify batch.
    k: usize,
    /// Experts routed since the last `adapt`, each once: the only scores that can have risen, so the only
    /// candidates for a slot.
    recent: Vec<usize>,
    /// Generation of the last `adapt` that saw each expert (0 = never), which dedupes `recent`.
    adapt_gen: u32,
    seen: Vec<u32>,
    /// None under `STRATA_FIXED_EXPERTS`: placement ignores and keeps the saved profile and never adapts.
    profile: Option<PathBuf>,
    /// Whether `record` ran since the load: a fully resident run records nothing and must not rewrite the profile.
    recorded: bool,
    pub swaps: usize,
    /// What the user asked for: tokens between adapts (`STRATA_ADAPT_EVERY`) and the swap cap per pool per adapt
    /// (`STRATA_ADAPT_SWAPS`, `usize::MAX` for `all`).
    base_every: usize,
    base_swaps: usize,
    /// How many times `base_every` can be halved: `floor(log2(base_every))`.
    levels: usize,
    /// How far the placement has fallen below a random pick, 0..1, one ladder step per adapt.
    staleness: f64,
    /// Routings and hits since the last adapt.
    win_hits: usize,
    win_sel: usize,
    /// The hit rate a random set of the resident experts would get: the control the measured rate is compared to.
    min_desired_hit: f64,
    /// The most a cache of this size could ever hit: `min(resident, k) / k` per layer, since a token routes `k`
    /// experts and at most that many of them can be resident.
    max_hit: f64,
    /// The eviction gate of the last measurement, see [`harden_factor`].
    harden: f64,
    /// Experts this run has routed at least once: the set the cache has to hold to miss nothing.
    used: Vec<bool>,
    used_count: usize,
    /// Times an adapt wanted more swaps than the cap allowed.
    pub cap_hits: usize,
}

/// Where routing profiles and calibration files live: `$XDG_CACHE_HOME`, `%LOCALAPPDATA%` on Windows, else
/// `~/.cache`.
pub fn cache_dir() -> PathBuf {
    std::env::var_os("XDG_CACHE_HOME")
        .or_else(|| std::env::var_os("LOCALAPPDATA"))
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").unwrap_or_default()).join(".cache")
        })
        .join("rusting_strata")
}

fn profile_path(m: &Model) -> PathBuf {
    let (c, n) = (&m.cfg, m.w.g.tensors.len());
    cache_dir().join(format!(
        "profile-{}-{}x{}-{n}.f32",
        c.arch, c.n_layer, c.n_expert
    ))
}

/// Turn a saved profile into tier scores. The file is one number per expert, whatever run wrote it, so each layer's
/// values are rescaled to sum to `k`, the routings one token makes: a profile then starts every expert at the rate
/// it would have in steady state, and decays from there like any other memory. Every tier starts at that rate at
/// token 0, which is also the score it reads at token 0, so the initial placement is ordered by the profile.
fn seed_heat(saved: &[f32], layers: usize, n: usize, k: usize, tier: &[Tier; 3]) -> Vec<[f64; 3]> {
    let mut heat = vec![[f64::NEG_INFINITY; 3]; layers * n];
    if n == 0 {
        return heat;
    }
    for il in 0..layers {
        let r = &saved[il * n..(il + 1) * n];
        let sum: f64 = r.iter().map(|&v| v as f64).sum();
        if sum <= 0.0 {
            continue;
        }
        let scale = k.max(1) as f64 / sum;
        for (e, &v) in r.iter().enumerate() {
            let rate = v as f64 * scale;
            if rate <= 0.0 {
                continue;
            }
            for (i, t) in tier.iter().enumerate() {
                heat[il * n + e][i] = (rate * t.ceiling).ln();
            }
        }
    }
    heat
}

impl ExpertCache {
    /// Allocate slots worth at most `budget` bytes for the layers in `range` (up to n_layer, or n_layer + 1 with the
    /// MTP layer) and fill them from the saved routing profile, or in layer order.
    pub fn new(
        m: &Model,
        gpu: &dyn Backend,
        budget: usize,
        range: std::ops::Range<usize>,
    ) -> anyhow::Result<ExpertCache> {
        let n_layers = range.end;
        let c = &m.cfg;
        let n = c.n_expert;
        const MAX_POOL_FULL_BYTES: usize = 2048 << 20;
        let mut layers: Vec<Option<(usize, [Mat; 3])>> = Vec::new();
        let mut pool_specs: Vec<(usize, usize)> = Vec::new(); // (slot_bytes, experts in pool)
        for il in 0..n_layers {
            if !c.is_moe_layer(il) || !range.contains(&il) {
                layers.push(None);
                continue;
            }
            let mut off = 0;
            let mut mats = [Mat {
                ty: GgmlType::F32,
                rows: 0,
                cols: 0,
                off: 0,
                bytes: 0,
            }; 3];
            for (i, name) in MATS.iter().enumerate() {
                let t = m.w.layer(il, name)?.expert(0, n);
                mats[i] = Mat {
                    ty: t.ty,
                    rows: t.rows,
                    cols: t.cols,
                    off,
                    bytes: t.data.len(),
                };
                off = (off + t.data.len()).next_multiple_of(16); // GEMV kernels read 8-byte words
            }
            let pid = pool_specs
                .iter()
                .position(|&(sb, cnt)| sb == off && (cnt + n) * off <= MAX_POOL_FULL_BYTES)
                .unwrap_or_else(|| {
                    pool_specs.push((off, 0));
                    pool_specs.len() - 1
                });
            pool_specs[pid].1 += n;
            layers.push(Some((pid, mats)));
        }
        let total: usize = pool_specs.iter().map(|(b, k)| b * k).sum();
        let mut frac = (budget as f64 / total.max(1) as f64).min(1.0);
        let profile = std::env::var_os("STRATA_FIXED_EXPERTS")
            .is_none()
            .then(|| profile_path(m));
        let mut saved: Vec<f32> = profile
            .as_ref()
            .and_then(|p| std::fs::read(p).ok())
            .filter(|b| b.len() >= 4 * c.n_layer * n)
            .map(|b| {
                b.chunks_exact(4)
                    .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        saved.resize(n_layers * n, 0.0); // the MTP layer's slots, when the file predates them
        if let Some(p) = profile.as_ref().filter(|_| frac < 1.0) {
            crate::say!(
                "expert profile: {}{}",
                p.display(),
                if saved.is_empty() {
                    " (none yet: written when the run ends)"
                } else {
                    ""
                }
            );
        }
        let tier = tiers();
        let heat = seed_heat(&saved, n_layers, n, c.n_expert_used, &tier);

        // The budget comes from the driver's free-memory estimate, which can be more than it will allocate (AMD's
        // Windows driver): on a failed allocation, free the pools and try a tenth less.
        let pools = loop {
            let r = pool_specs
                .iter()
                .map(|&(slot_bytes, k)| {
                    let slots = (frac * k as f64) as usize;
                    Ok(Pool {
                        buf: gpu.zeros::<u8>(slots * slot_bytes)?,
                        slot_bytes,
                        owner: Vec::with_capacity(slots),
                    })
                })
                .collect::<anyhow::Result<Vec<_>>>();
            match r {
                Ok(p) => break p,
                Err(e) if frac > 0.01 => {
                    crate::say!(
                        "expert slots: {e:#}; trying {:.0} MB",
                        0.9 * frac * total as f64 / 1048576.0
                    );
                    frac *= 0.9;
                }
                Err(e) => return Err(e),
            }
        };
        let mut out: Vec<Option<LayerExperts>> = Vec::new();
        for l in &layers {
            out.push(match l {
                None => None,
                Some((pid, mats)) => Some(LayerExperts {
                    pool: *pid,
                    mats: *mats,
                    table: vec![-1; n],
                    table_dev: {
                        let b = gpu.zeros::<i32>(n)?;
                        gpu.put(&vec![-1i32; n], &b, 0)?;
                        b
                    },
                }),
            });
        }
        let mut cache = ExpertCache {
            pools,
            layers: out,
            n_expert: n,
            tier,
            heat,
            now: 0,
            k: c.n_expert_used,
            recent: Vec::new(),
            adapt_gen: 1,
            seen: vec![0; n_layers * n],
            profile,
            recorded: false,
            swaps: 0,
            base_every: 4,
            base_swaps: 128,
            levels: 2,
            staleness: 0.0,
            win_hits: 0,
            win_sel: 0,
            min_desired_hit: 0.0,
            max_hit: 0.0,
            harden: 1.0,
            used: vec![false; n_layers * n],
            used_count: 0,
            cap_hits: 0,
        };
        // Initial fill: hottest first by the profile; ties (and no profile) keep layer order.
        let mut order: Vec<usize> = (0..n_layers * n)
            .filter(|&i| cache.layers[i / n].is_some())
            .collect();
        order.sort_by(|&a, &b| {
            cache
                .score_at(b)
                .total_cmp(&cache.score_at(a))
                .then(a.cmp(&b))
        });
        // The experts that fit, read ahead in upload order.
        let mut room: Vec<usize> = cache
            .pools
            .iter()
            .map(|p| p.buf.len() / p.slot_bytes)
            .collect();
        let order: Vec<usize> = order
            .into_iter()
            .filter(|&i| {
                let r = &mut room[cache.layers[i / n].as_ref().unwrap().pool];
                *r > 0 && {
                    *r -= 1;
                    true
                }
            })
            .collect();
        let pre = crate::weights::Prefetch::start();
        let mut rs = Vec::new();
        for &i in &order {
            for name in MATS {
                let t = m.w.layer(i / n, name)?.expert(i % n, n);
                rs.push((t.data.as_ptr() as usize, t.data.len()));
            }
        }
        pre.send(rs);
        for i in order {
            let p = cache.layers[i / n].as_ref().unwrap().pool;
            let slot = cache.pools[p].owner.len();
            cache.pools[p].owner.push((i / n, i % n));
            cache.place(m, gpu, i / n, i % n, slot, false)?;
        }
        for il in 0..cache.layers.len() {
            cache.sync_table(gpu, il)?;
        }
        cache.min_desired_hit =
            cache.random_hit() + DESIRED_HIT_FACTOR * (cache.ceiling() - cache.random_hit());
        cache.max_hit = cache.ceiling();
        Ok(cache)
    }

    /// Copy expert `e` of layer `il` into `slot` of its pool and point the table at it.
    fn place(
        &mut self,
        m: &Model,
        gpu: &dyn Backend,
        il: usize,
        e: usize,
        slot: usize,
        sync: bool,
    ) -> anyhow::Result<()> {
        let lx = self.layers[il].as_mut().unwrap();
        let pool = &mut self.pools[lx.pool];
        for (name, mat) in MATS.iter().zip(&lx.mats) {
            let t = m.w.layer(il, name)?.expert(e, self.n_expert);
            let o = slot * pool.slot_bytes + mat.off;
            debug_assert_eq!(t.data.len(), mat.bytes);
            gpu.htod(t.data, &pool.buf, o)?;
            crate::weights::cold(t.data);
        }
        lx.table[e] = slot as i32;
        if sync {
            self.sync_table(gpu, il)?;
        }
        Ok(())
    }

    fn sync_table(&mut self, gpu: &dyn Backend, il: usize) -> anyhow::Result<()> {
        if let Some(lx) = self.layers[il].as_ref() {
            gpu.put(&lx.table, &lx.table_dev, 0)?;
        }
        Ok(())
    }

    // A part of a --device split holds layers up to the end of its range only; later layers have no experts here.
    pub fn layer(&self, il: usize) -> Option<&LayerExperts> {
        self.layers.get(il)?.as_ref()
    }

    pub fn base(&self, lx: &LayerExperts) -> (u64, usize) {
        let p = &self.pools[lx.pool];
        (p.buf.addr(), p.slot_bytes)
    }

    /// Cache slot of expert `e` in layer `il`, or -1.
    pub fn slot(&self, il: usize, e: usize) -> i32 {
        self.layers[il].as_ref().map_or(-1, |l| l.table[e])
    }

    pub fn resident(&self, il: usize, e: usize) -> bool {
        self.layers[il].as_ref().is_some_and(|l| l.table[e] >= 0)
    }

    pub fn resident_count(&self) -> usize {
        self.pools.iter().map(|p| p.owner.len()).sum()
    }

    pub fn slot_bytes_total(&self) -> usize {
        self.pools.iter().map(|p| p.buf.len()).sum()
    }

    pub fn total_experts(&self) -> usize {
        self.layers.iter().flatten().count() * self.n_expert
    }

    /// Every expert of every layer of this cache is in VRAM: no routing can miss, so the CPU worker, the mailbox and
    /// `adapt` can all be skipped (the fast path of issue #34 R2).
    pub fn fully_resident(&self) -> bool {
        self.total_experts() > 0 && self.resident_count() == self.total_experts()
    }

    /// The most a cache of this size could ever hit: a token routes `k` experts in each cached layer and at most
    /// `min(resident, k)` of them are in VRAM, averaged over the cached layers.
    fn ceiling(&self) -> f64 {
        let k = self.k.max(1);
        let mut per = vec![0usize; self.layers.len()];
        for p in &self.pools {
            for &(il, _) in &p.owner {
                per[il] += 1;
            }
        }
        let (mut sum, mut cached) = (0.0, 0usize);
        for (il, &c) in per.iter().enumerate() {
            if self.layers[il].is_some() {
                cached += 1;
                sum += c.min(k) as f64 / k as f64;
            }
        }
        if cached == 0 {
            1.0
        } else {
            sum / cached as f64
        }
    }

    fn random_hit(&self) -> f64 {
        self.resident_count() as f64 / self.total_experts().max(1) as f64
    }

    /// Layers this cache holds (the model's, up to the MTP layer with a draft head).
    pub fn layers_len(&self) -> usize {
        self.layers.len()
    }

    /// Bytes the active experts of layer `il` read per token (`k` slots of the layer's pool): the layer's working
    /// set, logged at load and against `L2` in the prefetch decision.
    pub fn active_set_bytes(&self, il: usize, k: usize) -> usize {
        self.layers
            .get(il)
            .and_then(|l| l.as_ref())
            .map_or(0, |l| k * self.pools[l.pool].slot_bytes)
    }

    /// Bytes one token reads from its routed experts: `active_set_bytes` over the layers of this cache.
    pub fn token_bytes(&self, k: usize) -> usize {
        (0..self.layers.len())
            .map(|il| self.active_set_bytes(il, k))
            .sum()
    }

    /// (expert table, slot base, slot stride, slot bytes) of layer `il`, for the prefetch kernel.
    pub fn prefetch_geom(&self, il: usize) -> Option<(u64, u64, usize, usize)> {
        let lx = self.layer(il)?;
        let (base, stride) = self.base(lx);
        Some((
            lx.table_dev.addr(),
            base,
            stride,
            self.pools[lx.pool].slot_bytes,
        ))
    }

    /// The placement policy the user asked for: `STRATA_ADAPT_EVERY` tokens between adapts, and
    /// `STRATA_ADAPT_SWAPS` experts moved per pool per adapt (`usize::MAX` for `all`). Both halve as the
    /// cache gets stale, so an adapt every token moves a quarter of what an adapt every four does.
    pub fn set_policy(&mut self, every: usize, swaps: usize) {
        self.base_every = every;
        self.base_swaps = swaps;
        self.levels = (usize::BITS - 1 - every.max(1).leading_zeros()) as usize;
    }

    /// How many tokens between placement updates right now.
    pub fn every(&self) -> usize {
        if self.base_every == 0 {
            0
        } else {
            (self.base_every >> self.level()).max(1)
        }
    }

    /// How many experts one adapt may move per pool right now. `all` is uncapped, ladder included.
    pub fn swaps(&self) -> usize {
        if self.base_swaps == usize::MAX {
            usize::MAX
        } else {
            (self.base_swaps >> self.level()).max(1)
        }
    }

    /// The eviction gate of the last measurement.
    pub fn harden(&self) -> f64 {
        self.harden
    }

    /// Distinct experts this run has routed: the working set the cache would need to hold to miss nothing.
    pub fn experts_used(&self) -> usize {
        self.used_count
    }

    fn level(&self) -> usize {
        (self.staleness * self.levels as f64 + 0.5) as usize
    }

    /// Routings and hits this cache has seen since the last adapt: the window `step_staleness` measures.
    pub fn note_window(&mut self, hits: usize, sel: usize) {
        self.win_hits += hits;
        self.win_sel += sel;
    }

    /// One ladder step toward or away from a stale placement, measured over the routings since the last
    /// adapt. A placement that hits less than the same experts picked at random is holding the wrong
    /// experts: lean on the 20-token memory and adapt more often. A placement beating chance relaxes.
    fn step_staleness(&mut self) {
        if self.win_sel > 0 {
            let hits = self.win_hits as f64 / self.win_sel as f64;
            // The gate follows the measurement at once; the ladder is smoothed, one step per adapt.
            self.harden = harden_factor(hits, self.min_desired_hit, self.max_hit);
            if self.min_desired_hit > 0.0 {
                self.staleness = 1.0 - hits / self.min_desired_hit;
                for (i, t) in self.tier.iter_mut().enumerate() {
                    t.weight = WEIGHTS[i] + (STALE_WEIGHTS[i] - WEIGHTS[i]) * self.staleness;
                }
            }
            if self.harden < 1.0 {
                crate::say!("adjust; harden: {:.3}, hits: {:.3}/{:.3}, staleness: {:.3}", self.harden*100.0,hits*100.0,self.min_desired_hit*100.0, self.staleness*100.0);
            }
        }
        self.win_hits = 0;
        self.win_sel = 0;
    }

    /// The tokens in `ids` (the `k` routings of each token of the forward, starting at position `first`) just ran:
    /// fold them into the three tiers of those experts' scores. This is the only per-token work the cache does.
    pub fn record(&mut self, il: usize, ids: &[i32], first: usize) {
        self.recorded = true;
        let k = self.k.max(1);
        for (t, chunk) in ids.chunks(k).enumerate() {
            let tok = first + t;
            for &e in chunk {
                let i = il * self.n_expert + e as usize;
                if i >= self.heat.len() {
                    continue;
                }
                if !self.used[i] {
                    self.used[i] = true;
                    self.used_count += 1;
                }
                for (j, tier) in self.tier.iter().enumerate() {
                    // logsumexp of the expert's tier memory and this routing's event, max-shifted so the sum of
                    // exponentials never overflows: the score is bounded by the tier's ceiling, not by the token
                    // number.
                    let s = &mut self.heat[i][j];
                    let event = tier.decay * tok as f64;
                    let m = s.max(event);
                    *s = m + ((*s - m).exp() + (event - m).exp()).ln();
                }
                if self.seen[i] != self.adapt_gen {
                    self.seen[i] = self.adapt_gen;
                    self.recent.push(i);
                }
            }
        }
        // `now` is the token number of the last token whose routing was recorded: the same token the proposal's
        // `token_n` is, so a routing that just happened scores its full weight.
        let nt = (ids.len() / k).max(1);
        self.now = self.now.max(first + nt - 1);
    }

    /// Score of expert `e` of layer `il` at the current token: an estimate of how often this token's routing picks
    /// it, in 0..1.
    pub fn score(&self, il: usize, e: usize) -> f64 {
        self.score_at(il * self.n_expert + e)
    }

    /// One tier's contribution to `score`, for the tests and for anyone wanting to see which tier is carrying an
    /// expert.
    pub fn tier_score(&self, tier: usize, il: usize, e: usize) -> f64 {
        self.tier_at(tier, il * self.n_expert + e)
    }

    fn score_at(&self, i: usize) -> f64 {
        let mut s = 0.0;
        for j in 0..self.tier.len() {
            s += self.tier_at(j, i);
        }
        s
    }

    fn tier_at(&self, j: usize, i: usize) -> f64 {
        let t = self.tier[j];
        // `heat` is ln of the sum of events; subtracting the current token's event divides by e^(-decay * now) in
        // one step, and the ceiling turns that sum into the rate an expert routed every token would have.
        (self.heat[i][j] - t.decay * self.now as f64).exp() * t.weight / t.ceiling
    }

    /// Which slots an `adapt` would move, per pool: the hottest expert routed since the last adapt for the coldest
    /// resident, as long as the newcomer beats the resident's score times the eviction gate. `max_swaps` is the cap
    /// (`usize::MAX` for `all`, i.e. every newcomer that clears the gate). Pure (no device, no model), so the rule
    /// is testable without a card. Returns the (expert, slot) pairs and how many newcomers qualified.
    fn swap_plan(&self, max_swaps: usize) -> (Vec<(usize, usize)>, usize) {
        let n = self.n_expert;
        let mut plan = Vec::new();
        let mut wanted = 0;
        for p in 0..self.pools.len() {
            let mut hot: Vec<usize> = self
                .recent
                .iter()
                .copied()
                .filter(|&i| {
                    self.layers[i / n]
                        .as_ref()
                        .is_some_and(|l| l.pool == p && l.table[i % n] < 0)
                })
                .collect();
            hot.sort_by(|&a, &b| self.score_at(b).total_cmp(&self.score_at(a)));
            let mut cold: Vec<usize> = (0..self.pools[p].owner.len()).collect();
            cold.sort_by(|&a, &b| self.score_at_idx(p, a).total_cmp(&self.score_at_idx(p, b)));
            // Every newcomer that beats a resident, hottest first; the cap keeps the hottest of them, and
            // the difference is the guardrail biting.
            let harden = self.harden;
            let qual = hot
                .iter()
                .zip(&cold)
                .take_while(|(h, slot)| self.score_at(**h) >= self.score_at_idx(p, **slot) * harden)
                .count();
            wanted += qual;
            plan.extend(
                hot.iter()
                    .take(qual.min(max_swaps))
                    .zip(&cold)
                    .map(|(h, slot)| (*h, *slot)),
            );
        }
        (plan, wanted)
    }

    fn score_at_idx(&self, pool: usize, slot: usize) -> f64 {
        let (il, e) = self.pools[pool].owner[slot];
        self.score_at(il * self.n_expert + e)
    }

    /// Move the hottest experts seen since the last `adapt` into the slots of the coldest residents. The scores are
    /// read at the current token, so nothing decays in place: an expert's score is always evaluated against the
    /// token being decoded, which is why the cadence of `adapt` does not change what is hot, only how often slots
    /// move.
    pub fn adapt(&mut self, m: &Model, gpu: &dyn Backend, max_swaps: usize) -> anyhow::Result<()> {
        if self.profile.is_none() {
            return Ok(());
        }
        self.step_staleness();
        let (plan, wanted) = self.swap_plan(max_swaps);
        if wanted > plan.len() {
            self.cap_hits += 1;
        }
        let mut touched = Vec::new();
        for &(i, slot) in &plan {
            let il = i / self.n_expert;
            let e = i % self.n_expert;
            let p = self.layers[il].as_ref().unwrap().pool;
            let (oil, oe) = self.pools[p].owner[slot];
            self.layers[oil].as_mut().unwrap().table[oe] = -1;
            self.pools[p].owner[slot] = (il, e);
            self.place(m, gpu, il, e, slot, false)?;
            touched.extend([oil, il]);
            self.swaps += 1;
        }
        touched.sort();
        touched.dedup();
        for il in touched {
            self.sync_table(gpu, il)?;
        }
        self.adapt_gen += 1;
        self.recent.clear();
        Ok(())
    }

    /// Top `top_k` hottest non-resident experts of `next_il` (by the tiered score at the current token), returned as
    /// `(ptr, len)` mmap byte ranges for asynchronous NVMe read-ahead (`Prefetch::send`) while layer `il` computes
    /// on the GPU.
    pub fn cold_ranges_for_next(
        &self,
        m: &Model,
        next_il: usize,
        top_k: usize,
    ) -> Vec<(usize, usize)> {
        let Some(lx) = self.layers.get(next_il).and_then(|l| l.as_ref()) else {
            return Vec::new();
        };
        let n = self.n_expert;
        let base = next_il * n;
        let mut cands: Vec<usize> = (0..n).filter(|&e| lx.table[e] < 0).collect();
        if cands.is_empty() {
            return Vec::new();
        }
        let score = |e: usize| self.score_at(base + e);
        smallest(&mut cands, top_k, |&a, &b| score(b).total_cmp(&score(a)));
        let mut rs = Vec::with_capacity(cands.len() * 3);
        for (name, mat) in MATS.iter().zip(&lx.mats) {
            let Ok(w) = m.w.layer(next_il, name) else {
                continue;
            };
            for &e in &cands {
                rs.push((w.data.as_ptr() as usize + e * mat.bytes, mat.bytes));
            }
        }
        rs
    }

    /// Bytes of the saved profile, one f32 per expert: the score each expert has at the end of the run, so the next
    /// run starts where this one left off.
    pub fn save_profile(&self) -> anyhow::Result<()> {
        let Some(profile) = &self.profile else {
            return Ok(());
        };
        // A run that recorded nothing (a fully resident cache skips `record`) leaves the saved profile alone: writing
        // it back would at best repeat what was loaded and, on a first run without one, replace it with zeros (R2b).
        if !self.recorded {
            return Ok(());
        };
        std::fs::create_dir_all(profile.parent().unwrap())?;
        // Layers of other caches (a model split over devices) keep the counts their caches saved.
        let existing: Vec<f32> = std::fs::read(profile)
            .unwrap_or_default()
            .chunks_exact(4)
            .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
            .collect();
        let moe: Vec<bool> = self.layers.iter().map(|l| l.is_some()).collect();
        let held: Vec<f32> = (0..self.layers.len())
            .flat_map(|il| (0..self.n_expert).map(move |e| self.score(il, e) as f32))
            .collect();
        let all = profile_update(&existing, self.n_expert, &held, &moe);
        std::fs::write(
            profile,
            all.iter()
                .flat_map(|c| c.to_le_bytes())
                .collect::<Vec<u8>>(),
        )?;
        Ok(())
    }
}

/// The counts to save: `existing` (the file's, other caches' layers included) with every layer this cache holds
/// replaced by its scores. Pure, so the "do not clobber the profile" rule is tested without a device.
fn profile_update(existing: &[f32], n_expert: usize, held: &[f32], moe: &[bool]) -> Vec<f32> {
    let mut all = existing.to_vec();
    all.resize(all.len().max(held.len()), 0.0);
    for (il, &held_layer) in moe.iter().enumerate() {
        if held_layer {
            all[il * n_expert..(il + 1) * n_expert]
                .copy_from_slice(&held[il * n_expert..(il + 1) * n_expert]);
        }
    }
    all
}

/// Keeps the `k` first elements of `v` in the order a stable sort by `cmp` gives, without sorting all of `v`.
fn smallest(v: &mut Vec<usize>, k: usize, cmp: impl Fn(&usize, &usize) -> std::cmp::Ordering) {
    let cmp = |a: &usize, b: &usize| cmp(a, b).then(a.cmp(b));
    if k < v.len() {
        v.select_nth_unstable_by(k, cmp);
        v.truncate(k);
    }
    v.sort_by(cmp);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cache over `layers` MoE layers of `n` experts with one pool of `layers * n` slots of 128 bytes; the first
    /// `resident` experts of every layer are placed. No model and no device: the placement flags and the scores are
    /// the whole state the fast path, `swap_plan` and `save_profile` read.
    fn fake(layers: usize, n: usize, resident: usize, profile: Option<PathBuf>) -> ExpertCache {
        let pool = Pool {
            buf: Buf::new(0, layers * n * 128, ()),
            slot_bytes: 128,
            owner: Vec::new(),
        };
        let ls = (0..layers)
            .map(|_| {
                Some(LayerExperts {
                    pool: 0,
                    mats: [Mat {
                        ty: GgmlType::F32,
                        rows: 0,
                        cols: 0,
                        off: 0,
                        bytes: 128,
                    }; 3],
                    table: vec![-1; n],
                    table_dev: Buf::new(0, 4 * n, ()),
                })
            })
            .collect();
        let mut c = ExpertCache {
            pools: vec![pool],
            layers: ls,
            n_expert: n,
            tier: tiers(),
            heat: vec![[f64::NEG_INFINITY; 3]; layers * n],
            now: 0,
            k: 1,
            recent: Vec::new(),
            adapt_gen: 1,
            seen: vec![0; layers * n],
            profile,
            recorded: false,
            swaps: 0,
            cap_hits: 0,
            base_every: 4,
            base_swaps: 128,
            levels: 2,
            staleness: 0.0,
            win_hits: 0,
            win_sel: 0,
            min_desired_hit: 0.0,
            max_hit: 0.0,
            harden: 1.0,
            used: vec![false; layers * n],
            used_count: 0,
        };
        for il in 0..layers {
            for e in 0..resident {
                c.pools[0].owner.push((il, e));
                c.layers[il].as_mut().unwrap().table[e] = e as i32;
            }
        }
        c.min_desired_hit = c.random_hit() + DESIRED_HIT_FACTOR * (c.ceiling() - c.random_hit());
        c.max_hit = c.ceiling();
        c
    }

    /// R2: the fast path needs *every* slot used; one expert left on the CPU keeps the mailbox path on.
    #[test]
    fn fully_resident_only_when_every_expert_is_placed() {
        assert!(fake(2, 4, 4, None).fully_resident());
        assert!(!fake(2, 4, 3, None).fully_resident());
        let empty = fake(0, 4, 0, None);
        assert_eq!(empty.total_experts(), 0);
        assert!(
            !empty.fully_resident(),
            "a cache without layers has nothing to be resident"
        );
    }

    /// R1/R3: the working set logged at load is `k` slots per layer, summed per token.
    #[test]
    fn active_set_is_k_slots_per_layer() {
        let c = fake(3, 4, 2, None);
        assert_eq!(c.active_set_bytes(0, 8), 8 * 128);
        assert_eq!(
            c.active_set_bytes(9, 8),
            0,
            "a layer outside the cache reads nothing"
        );
        assert_eq!(c.token_bytes(8), 3 * 8 * 128);
    }

    /// The incremental log-sum-exp is exactly the direct sum over the routings, at the token it is read.
    #[test]
    fn the_incremental_score_is_the_sum_of_the_decayed_routings() {
        let events: [(usize, usize); 6] = [(0, 1), (3, 1), (7, 2), (9, 1), (200, 1), (4000, 2)];
        let mut c = fake(1, 4, 0, None); // k = 1: each `record` is one token's routing of one expert
        for &(tok, e) in &events {
            c.record(0, &[e as i32], tok);
        }
        let direct = |e: usize| {
            let mut s = 0.0;
            for tier in tiers() {
                let sum: f64 = events
                    .iter()
                    .filter(|&&(_, x)| x == e)
                    .map(|&(tok, _)| (-tier.decay * (c.now - tok) as f64).exp())
                    .sum();
                s += tier.weight * sum / tier.ceiling;
            }
            s
        };
        for e in 0..4 {
            assert!(
                (c.score(0, e) - direct(e)).abs() < 1e-12,
                "expert {e}: {} vs {}",
                c.score(0, e),
                direct(e)
            );
        }
    }

    /// The tiers as the proposal has them, and the ceiling that keeps each one a rate.
    #[test]
    fn tiers_are_the_three_half_lives_and_weights() {
        let t = tiers();
        for (i, &hl) in HALF_LIVES.iter().enumerate() {
            assert!((t[i].decay - std::f64::consts::LN_2 / hl).abs() < 1e-12);
            assert!((t[i].weight - WEIGHTS[i]).abs() < 1e-12);
            assert!((t[i].ceiling - 1.0 / (1.0 - (-t[i].decay).exp())).abs() < 1e-12);
        }
        assert!(
            (WEIGHTS.iter().sum::<f64>() - 1.0).abs() < 1e-12,
            "the weights are shares"
        );
        assert!(
            (STALE_WEIGHTS.iter().sum::<f64>() - 1.0).abs() < 1e-12,
            "the stale weights are shares too"
        );
    }

    /// An expert routed every token for many half-lives scores 1.0, and each tier carries its weight: without the
    /// ceiling the 5000-token tier would be worth far more than its 0.15.
    #[test]
    fn a_steady_expert_scores_one_in_the_proportion_of_its_tiers() {
        let mut c = fake(1, 4, 0, None);
        for t in 0..50_000 {
            c.record(0, &[1], t);
        }
        let s = c.score(0, 1);
        assert!(
            (s - 1.0).abs() < 1e-3,
            "routing every token scores 1, got {s}"
        );
        for (i, &w) in WEIGHTS.iter().enumerate() {
            let share = c.tier_score(i, 0, 1) / s;
            assert!(
                (share - w).abs() < 1e-3,
                "tier {i} carries {:.3}, asked {w}",
                share
            );
        }
        assert_eq!(c.score(0, 2), 0.0, "an expert never routed scores 0");
    }

    /// Each tier halves over its own half-life, and the whole score stays bounded: no score ever explodes, and no
    /// timestamp is stored.
    #[test]
    fn each_tier_halves_over_its_half_life_and_the_score_stays_bounded() {
        let mut c = fake(1, 4, 0, None);
        c.record(0, &[3], 100);
        for (i, &hl) in HALF_LIVES.iter().enumerate() {
            c.now = 100;
            let one = c.tier_score(i, 0, 3);
            c.now = 100 + hl as usize;
            let later = c.tier_score(i, 0, 3);
            assert!(
                (later - one / 2.0).abs() < 1e-12,
                "tier {i}: {} after one half-life, expected half of {one}",
                later
            );
        }
        // A long run at huge token numbers still gives a sane score: the logsumexp is max-shifted, so nothing
        // explodes and the score is still a rate.
        let mut d = fake(1, 4, 0, None);
        for t in 0..1000 {
            d.record(0, &[1], 5_000_000 + t);
        }
        let s = d.score(0, 1);
        assert!(
            s > 0.5 && s <= 1.0 + 1e-12,
            "5M tokens in, the score is still a rate, got {s}"
        );
        assert!(
            d.heat
                .iter()
                .all(|h| h.iter().all(|v| v.is_finite() || *v == f64::NEG_INFINITY)),
            "the tier sums stay finite (a never-routed expert is still -inf)"
        );
    }

    /// A resident that stops being used loses its slot to an expert the reply actually keeps routing, and the
    /// hysteresis keeps a newcomer that is only a little hotter out of the pool.
    #[test]
    fn swap_plan_moves_slots_from_cold_residents_to_recent_hot_experts() {
        let mut c = fake(1, 8, 4, Some(PathBuf::from("none")));
        // Experts 0..3 are resident and never used. 4 is routed every token, 5 twice.
        for t in 0..1000 {
            c.record(0, &[4], t);
        }
        c.record(0, &[5], 1001);
        c.record(0, &[5], 1002);
        let plan = c.swap_plan(8).0;
        assert_eq!(plan.len(), 2, "both newcomers beat never-used residents");
        assert_eq!(plan[0].0, 4, "the hottest newcomer goes first");
        // The short tier is saturated at its weight, three tokens after the last routing of expert 4 (the two
        // routings of expert 5 moved `now` to 1002).
        let short = 0.4 * (-tiers()[0].decay * 3.0).exp();
        assert!(
            (c.tier_score(0, 0, 4) - short).abs() < 1e-9,
            "the 20-token tier sits at its weight, decayed by the tokens since: {}",
            c.tier_score(0, 0, 4)
        );
        assert!(
            c.score(0, 4) < 1.0,
            "1000 tokens is only two 450-token half-lives, so the score is still climbing: {}",
            c.score(0, 4)
        );
        assert!(
            c.score(0, 5) > c.tier.iter().map(|t| t.weight / t.ceiling).sum::<f64>(),
            "two routings are worth more than one"
        );
        assert_eq!(plan[0].1, 0, "the coldest resident gives up its slot first");

        // One routing is enough to take a slot from an expert that was never routed at all.
        let mut c = fake(1, 8, 1, Some(PathBuf::from("none")));
        c.record(0, &[5], 7);
        let plan = c.swap_plan(8).0;
        assert_eq!(
            plan,
            vec![(5, 0)],
            "a single routing beats a resident with no heat at all"
        );
        // Applying it: expert 5 now holds the only slot, so its own routings have nobody to displace.
        c.layers[0].as_mut().unwrap().table[5] = 0;
        c.pools[0].owner[0] = (0, 5);
        c.adapt_gen += 1;
        c.recent.clear();
        c.record(0, &[5], 8);
        assert!(
            c.swap_plan(8).0.is_empty(),
            "a resident routed again is not a candidate for its own slot"
        );

        // The cap only caps: with `all` (usize::MAX) every newcomer that clears the margin moves.
        let mut c = fake(1, 8, 2, Some(PathBuf::from("none"))); // experts 0 and 1 hold the slots
        for t in 0..100 {
            c.record(0, &[2], t);
            c.record(0, &[3], t);
        }
        assert_eq!(
            c.swap_plan(1).0.len(),
            1,
            "a cap of one moves only the hottest newcomer"
        );
        assert_eq!(
            c.swap_plan(usize::MAX).0.len(),
            2,
            "all moves both newcomers that beat a cold resident"
        );

        // A resident that is used constantly is not displaced by a sparsely routed newcomer.
        let mut c = fake(1, 8, 1, Some(PathBuf::from("none")));
        for t in 0..10000 {
            c.record(0, &[0], t);
        }
        for t in 0..10000 {
            if t % 3 == 0 {
                c.record(0, &[4], t);
            }
        }
        assert!(
            c.score(0, 0) > c.score(0, 4),
            "the resident is hotter than the newcomer"
        );
        assert!(
            c.swap_plan(8).0.is_empty(),
            "a newcomer has to beat the resident, not just be present"
        );
    }

    /// The comparison `swap_plan` makes is between scores read at the same token. No resident is stepped per token:
    /// an expert used 459 tokens ago is colder than one used 9 tokens ago because both are evaluated against `now`.
    #[test]
    fn a_resident_is_compared_at_the_current_token_not_at_the_one_it_was_used() {
        let mut c = fake(1, 8, 2, Some(PathBuf::from("none"))); // experts 0 and 1 hold slots 0 and 1
        c.record(0, &[1], 0); // resident 1: routed once, 459 tokens ago
        for t in 450..459 {
            c.record(0, &[0], t);
        } // resident 0: routed just now
        for t in 440..460 {
            c.record(0, &[4], t);
        } // the newcomer
        assert_eq!(c.now, 459);
        assert!(
            c.score(0, 1) < c.score(0, 0),
            "the older routing decays before the comparison: {} vs {}",
            c.score(0, 1),
            c.score(0, 0)
        );
        let plan = c.swap_plan(usize::MAX).0;
        assert_eq!(
            plan[0].1, 1,
            "the coldest resident is the one used longest ago, not the lowest slot number"
        );
        assert_eq!(
            plan[0].0, 4,
            "and the newcomer took it because it is hotter at this token"
        );
    }

    /// The ladder: a stale cache adapts twice as often and moves half as many experts per adapt, so the
    /// uploads per token stay the same however often it adapts.
    #[test]
    fn staleness_halves_the_interval_and_the_swap_cap_together() {
        let mut c = fake(1, 8, 4, Some(PathBuf::from("none")));
        c.set_policy(4, 128);
        assert_eq!(
            (c.every(), c.swaps()),
            (4, 128),
            "at rest the cache adapts as asked"
        );
        c.staleness = 0.5;
        assert_eq!(c.every(), 2, "half stale: twice as often");
        assert_eq!(c.swaps(), 64, "half as many experts per adapt");
        c.staleness = 1.0;
        assert_eq!(
            (c.every(), c.swaps()),
            (1, 32),
            "fully stale: every token, a quarter of the swaps"
        );
        c.set_policy(6, 128);
        c.staleness = 0.5;
        assert_eq!(c.every(), 3, "6 halves to 3, not to 2");
        c.staleness = 1.0;
        assert_eq!((c.every(), c.swaps()), (1, 32), "and 6 halves again to 1");
        c.set_policy(4, usize::MAX);
        assert_eq!(c.every(), 1, "the interval still tightens");
        assert_eq!(c.swaps(), usize::MAX, "but `all` is uncapped however stale");
        c.set_policy(0, 128);
        assert_eq!(c.every(), 0, "STRATA_ADAPT_EVERY=0 means never adapt");
    }

    /// The control is the same experts picked at random: half the experts resident means a 50% hit rate is
    /// no better than chance, and 10% is a placement that is holding the wrong experts.
    #[test]
    fn a_stale_placement_shifts_weight_to_the_short_memory_and_back() {
        let mut c = fake(1, 8, 4, Some(PathBuf::from("none"))); // half the experts resident
        c.set_policy(4, 128);
        assert!(
            (c.min_desired_hit - 0.5).abs() < 1e-12,
            "a random half hits half the routings"
        );
        c.win_hits = 10;
        c.win_sel = 100;
        c.step_staleness();
        assert!(
            (c.staleness - 0.5).abs() < 1e-9,
            "one bad window is one ladder step"
        );
        assert!(
            (c.tier[0].weight - 0.50).abs() < 1e-9,
            "the short tier takes 0.10: {}",
            c.tier[0].weight
        );
        assert!(
            (c.tier[1].weight - 0.35).abs() < 1e-9,
            "the medium tier gives it up: {}",
            c.tier[1].weight
        );
        assert!(
            (c.tier[2].weight - 0.15).abs() < 1e-9,
            "the long tier is left alone"
        );
        assert_eq!(
            (c.every(), c.swaps()),
            (2, 64),
            "and it adapts sooner, in smaller rounds"
        );
        assert_eq!(
            (c.win_hits, c.win_sel),
            (0, 0),
            "the window is measured from the last adapt"
        );
        c.win_hits = 60;
        c.win_sel = 100;
        c.step_staleness();
        assert!(
            c.staleness < 1e-9,
            "a placement beating chance goes back to rest"
        );
        assert!(
            (c.tier[0].weight - 0.40).abs() < 1e-9,
            "the weights come back too"
        );
        assert_eq!((c.every(), c.swaps()), (4, 128));
        // Never stale below chance, never above one.
        for _ in 0..10 {
            c.win_hits = 0;
            c.win_sel = 100;
            c.step_staleness();
        }
        assert!((c.staleness - 1.0).abs() < 1e-9, "staleness stops at 1");
        assert_eq!((c.tier[0].weight, c.tier[1].weight), (0.60, 0.25));
    }

    /// A fully resident cache has no random baseline to compare against, so nothing goes stale.
    #[test]
    fn a_fully_resident_cache_never_goes_stale() {
        let mut c = fake(1, 4, 4, Some(PathBuf::from("none"))); // every expert resident
        c.set_policy(4, 128);
        assert!((c.min_desired_hit - 1.0).abs() < 1e-12);
        c.win_hits = 0;
        c.win_sel = 0;
        c.step_staleness();
        assert_eq!(c.staleness, 0.0, "no window, no step");
        assert_eq!(c.every(), 4);
    }

    /// Together the weights set how fast an expert the reply stopped routing fades: about a 160-token
    /// half-life at rest, about 47 once the cache is stale and leans on the 20-token memory.
    #[test]
    fn the_weights_together_set_how_fast_a_forgotten_expert_fades() {
        let half_life = |w: &[f64; 3]| {
            for t in 1..10000usize {
                let s: f64 = w
                    .iter()
                    .zip(HALF_LIVES)
                    .map(|(wj, hl)| wj * (-std::f64::consts::LN_2 * t as f64 / hl).exp())
                    .sum();
                if s <= 0.5 {
                    return t;
                }
            }
            10000
        };
        let rest = half_life(&WEIGHTS);
        let stale = half_life(&STALE_WEIGHTS);
        assert!(
            (rest as i64 - 160).abs() <= 5,
            "at rest a forgotten expert halves in {rest} tokens"
        );
        assert!(
            (stale as i64 - 47).abs() <= 5,
            "when stale it halves in {stale} tokens"
        );
        assert!(stale < rest, "a stale cache forgets the old hot set faster");
    }

    /// The guardrail reports when it bites: two newcomers qualify, a cap of one moves only the hottest.
    #[test]
    fn the_swap_cap_reports_the_swaps_it_refused() {
        let mut c = fake(1, 8, 2, Some(PathBuf::from("none"))); // experts 0 and 1 hold the slots
        for t in 0..100 {
            c.record(0, &[2], t);
            c.record(0, &[3], t);
        }
        let (plan, wanted) = c.swap_plan(1);
        assert_eq!(
            (plan.len(), wanted),
            (1, 2),
            "the cap takes one of the two that qualify"
        );
        assert_eq!(c.swap_plan(usize::MAX).0.len(), 2, "with no cap both move");
    }

    /// A burst that ended long ago is cold even in the 5000-token tier; what is being routed now is hot.
    #[test]
    fn an_old_burst_cools_and_a_recent_one_warms() {
        let mut c = fake(1, 8, 0, None);
        for t in 0..100 {
            c.record(0, &[1], t);
        }
        for t in 10000..10100 {
            c.record(0, &[2], t);
        }
        assert!(
            c.score(0, 2) > 10.0 * c.score(0, 1),
            "the expert the reply is routing now is hotter: {} vs {}",
            c.score(0, 2),
            c.score(0, 1)
        );
        assert!(
            c.score(0, 1) < 0.01,
            "the burst from 10000 tokens ago has decayed to {}",
            c.score(0, 1)
        );
    }

    /// The cadence of `adapt` does not change what is hot: the scores are read at the current token, so nothing is
    /// multiplied by a keep factor every `adapt_every` tokens.
    #[test]
    fn scores_do_not_depend_on_the_adapt_cadence() {
        let mut a = fake(1, 4, 0, None);
        let mut b = fake(1, 4, 0, None);
        for t in 0..500 {
            a.record(0, &[1], t);
            b.record(0, &[1], t);
        }
        assert!((a.score(0, 1) - b.score(0, 1)).abs() < 1e-12);
        a.adapt_gen += 1;
        a.recent.clear();
        assert!(
            (a.score(0, 1) - b.score(0, 1)).abs() < 1e-12,
            "an adapt clears the candidate list, not the heat"
        );
    }

    /// A saved profile from a previous run seeds the tiers so every expert starts at its rate, whatever units the
    /// file was written in.
    #[test]
    fn a_saved_profile_seeds_scores_as_rates() {
        let t = tiers();
        // Old files stored raw counts (a layer's counts summed to `k` / (1 - keep)); new ones store the scores.
        // Either way a layer's values are rescaled to sum to `k`, the routings one token makes.
        let legacy: Vec<f32> = vec![30.0, 60.0, 30.0, 0.0];
        let h = seed_heat(&legacy, 1, 4, 2, &t);
        let mut c = fake(1, 4, 0, None);
        c.tier = t;
        c.heat = h;
        c.k = 2;
        assert!(
            (c.score(0, 1) - 1.0).abs() < 1e-9,
            "the profile's hottest expert starts at its rate"
        );
        assert!((c.score(0, 0) - 0.5).abs() < 1e-9);
        assert_eq!(
            c.score(0, 3),
            0.0,
            "a profile that never used an expert leaves it cold"
        );
        assert!(
            c.score_at(1) > c.score_at(0),
            "the initial fill takes the profile's hottest expert first"
        );
    }

    /// R2b: a fully resident run records nothing, so `save_profile` must leave the file as it was (no zeroing of a
    /// saved profile, no creation of one).
    #[test]
    fn full_residency_does_not_clobber_the_saved_profile() {
        let d = std::env::temp_dir().join(format!("strata_profile_{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        let f = d.join("profile.f32");
        let before: Vec<u8> = [1.0f32; 8].iter().flat_map(|c| c.to_le_bytes()).collect();
        std::fs::write(&f, &before).unwrap();

        // Two layers in the file, one held by this cache: the other one is another device's.
        let mut c = fake(1, 4, 4, Some(f.clone()));
        assert!(c.fully_resident());
        c.save_profile().unwrap();
        assert_eq!(
            std::fs::read(&f).unwrap(),
            before,
            "a run without a record must not rewrite the profile"
        );

        // A run that did record does write, and only for the layers this cache holds.
        c.record(0, &[1, 3], 0);
        c.save_profile().unwrap();
        let after: Vec<f32> = std::fs::read(&f)
            .unwrap()
            .chunks_exact(4)
            .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
            .collect();
        assert!(
            after[1] > 0.0 && after[3] > 0.0,
            "the routed experts are saved with a score"
        );
        assert_eq!(after[0], 0.0);
        assert_eq!(
            &after[4..],
            &[1.0; 4],
            "the other layer still holds its saved scores"
        );
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// R2b: the merge keeps the scores of layers owned by another cache (a model split over devices).
    #[test]
    fn profile_update_keeps_other_caches_layers() {
        let existing = [9.0f32; 8];
        let held = [1.0f32; 8];
        let all = profile_update(&existing, 4, &held, &[true, false]);
        assert_eq!(&all[..4], &[1.0; 4]);
        assert_eq!(&all[4..], &[9.0; 4]);
        let longer = profile_update(&existing, 4, &[1.0; 12], &[true, false, true]);
        assert_eq!(
            longer.len(),
            12,
            "a longer profile grows without losing the file's scores"
        );
    }

    /// The prompt's routing is part of the heat like any other token: a long prompt places its hot experts, and the
    /// short tiers let the reply take over within a couple of hundred tokens.
    #[test]
    fn prompt_heat_fades_as_the_reply_runs() {
        let mut c = fake(1, 4, 2, None);
        c.k = 2;
        // A 4000-token prompt routes experts 2 and 3.
        for t in 0..4000 {
            c.record(0, &[2, 3], t);
        }
        let hot = c.score(0, 2);
        // The reply routes experts 0 and 1 instead, for 300 tokens.
        for t in 4000..4300 {
            c.record(0, &[0, 1], t);
        }
        assert!(hot > 0.0, "the prompt's experts are still warm: {hot}");
        assert!(
            c.score(0, 2) < hot,
            "the prompt's heat decays as the reply runs: {} after 300 reply tokens, {hot} at the prompt's end",
            c.score(0, 2)
        );
        assert!(
            c.score(0, 0) > c.score(0, 2),
            "the reply's own routing outvotes the prompt within 300 tokens: {} vs {}",
            c.score(0, 0),
            c.score(0, 2)
        );
        assert!(
            c.tier_score(0, 0, 2) < 1e-4,
            "the prompt's heat left the 20-token tier: {}",
            c.tier_score(0, 0, 2)
        );
        assert!(
            c.tier_score(2, 0, 2) > c.tier_score(0, 0, 2),
            "what is left of it is the long tier"
        );
    }

    /// The gate is 1.0 at chance, softens to `HARDEN_MIN` as the rate falls to 0 and hardens to `HARDEN_MAX` as it
    /// approaches the ceiling the cache could never pass.
    #[test]
    fn the_gate_is_one_at_chance_and_swings_both_ways() {
        assert_eq!(harden_factor(0.25, 0.25, 1.0), 1.0, "at chance, no gate");
        assert!(
            (harden_factor(0.125, 0.25, 1.0) - 0.5).abs() < 1e-9,
            "half of chance, half the gate"
        );
        assert_eq!(
            harden_factor(0.0, 0.25, 1.0),
            HARDEN_MIN,
            "no hits at all, every newcomer wins"
        );
        assert!(
            (harden_factor(0.625, 0.25, 1.0) - 1.25).abs() < 1e-9,
            "halfway from chance to the ceiling"
        );
        assert_eq!(
            harden_factor(1.0, 0.25, 1.0),
            HARDEN_MAX,
            "at the ceiling, the hardest gate"
        );
        assert_eq!(
            harden_factor(0.5, 0.25, 0.5),
            HARDEN_MAX,
            "chance and the ceiling coincide"
        );
        assert_eq!(
            harden_factor(0.0, 0.0, 0.0),
            1.0,
            "nothing resident, nothing to defend"
        );
    }

    /// A token routes `k` experts and at most `min(resident, k)` of them can be in VRAM: that, not 100%, is the top
    /// of the gate's range when the pool holds fewer experts than one token needs.
    #[test]
    fn the_ceiling_is_only_the_residents_a_token_can_reach() {
        let mut c = fake(2, 10, 2, None);
        c.k = 4;
        c.max_hit = c.ceiling();
        assert!(
            (c.max_hit - 0.5).abs() < 1e-9,
            "2 resident, 4 routed: at most half the routings hit"
        );
        assert!((c.min_desired_hit - 0.2).abs() < 1e-9);
        let full = fake(2, 4, 4, None);
        assert_eq!(
            (full.max_hit, full.min_desired_hit),
            (1.0, 1.0),
            "every expert resident"
        );
    }

    /// The gate works both ways: softened, it admits a newcomer the plain comparison refuses; hardened, it
    /// defends a working set that is beating chance.
    #[test]
    fn the_gate_admits_a_newcomer_the_plain_comparison_would_refuse() {
        let mut c = fake(1, 8, 4, None); // experts 0..3 resident in one pool
        c.k = 4;
        c.record(0, &[0, 1, 2, 3], 9); // every resident equally hot at the last token
        c.record(0, &[7], 8); // a newcomer routed one token earlier: hotter than nothing, cooler than they are
        assert!(
            c.score_at(7) < c.score_at_idx(0, 0),
            "the newcomer is the cooler one"
        );
        assert!(
            c.swap_plan(128).0.is_empty(),
            "at gate 1.0 the plain comparison refuses it"
        );
        c.harden = 0.9;
        let (plan, wanted) = c.swap_plan(128);
        assert_eq!((plan.len(), wanted), (1, 1), "a softened gate lets it in");
        assert_eq!(plan[0], (7, 0), "for the coldest resident");
        c.harden = 1.5;
        assert!(
            c.swap_plan(128).0.is_empty(),
            "a hardened gate defends the working set"
        );
    }
}
