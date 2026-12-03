//! Per-expert VRAM cache for routed experts.
//!
//! Experts of equal byte size share a pool of slots; each slot holds one expert's gate, up and down matrices back
//! to back. A per-layer table maps expert id to slot (-1 = on the CPU). **Every layer owns a disjoint range of the
//! pool's slots**: a pool of `S` slots shared by `L` layers gives each layer `S / L` slots, so no layer can be
//! starved by another layer's routing. A swap always moves an expert into a slot of the layer that routed it.
//!
//! Why the split matters. A token routes `k` experts in every MoE layer, and a slot holding a layer-3 expert is
//! useless to layer 27. In one shared pool the initial fill is ordered by score, and with no saved profile every
//! score is 0: the fill walks experts in layer order, so the first few layers get every one of their experts and the
//! rest get none. Those layers then miss `k` times a token on the CPU until their own heat builds up. `min(slots, k)`
//! is the most hits a layer can make per token, which is concave in the slots it holds, so spreading the pool as
//! evenly as the budget allows is the best split a fixed budget permits.
//!
//! How hot an expert is comes from three exponentially decaying memories of the tokens that routed to it: half-lives
//! of 20, 450 and 5000 tokens, weighted 0.40, 0.45 and 0.15. Each tier's sum is divided by the ceiling that tier
//! reaches when an expert is routed every token, so the score is a selections-per-token estimate in 0..1. Nothing is
//! stepped for every expert every token: a tier keeps `ln` of the sum of `e^-decay * token` over the tokens that
//! routed to it, and the score at the current token is one subtraction and one `exp` per tier. A token therefore
//! touches only the `k` experts it routed to.
//!
//! Each layer is measured against its own control: its resident experts picked at random would hit `held / total` of
//! its routings, and the most a layer of that size could hit is `min(held, k) / k`. Below the target in between, the
//! layer leans on the 20-token memory (0.40 to 0.60, the 450-token tier giving up 0.45 to 0.30) and its eviction gate
//! softens to 0, so a newcomer needs only a fraction of the coldest resident's score to take its slot. Above the
//! target the gate hardens to 1.5 and the working set is left alone. The cadence of `adapt` (the interval and the
//! swap cap) still comes from the cache as a whole.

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

/// The weights a layer leans on when it is hitting its target, and the ones it leans on when it is not.
const WEIGHTS: [f64; 3] = [0.30, 0.55, 0.15];
const STALE_WEIGHTS: [f64; 3] = [0.50, 0.40, 0.10];

/// Where the target sits between the control and the ceiling: 0 is the random hit, 1 the maximum hit.
const DESIRED_HIT_FACTOR: f64 = 0.20;

/// How fast the gate softens below the target.
const SOFTEN_POWER: f64 = 1.0;

/// The bounds of the eviction gate, see [harden_factor].
const HARDEN_MAX: f64 = 1.5;
const HARDEN_MIN: f64 = 0.0;

/// The largest a pool may be before layers stop sharing it. Bounds a single device allocation.
const MAX_POOL_FULL_BYTES: usize = 2048 << 20;

/// One tier: its per-token decay and the ceiling 1 / (1 - e^-decay) its memory reaches when an expert is routed
/// every token. Dividing by the ceiling makes every tier read as a rate, so a long half-life does not win just by
/// integrating more history.
#[derive(Clone, Copy)]
struct Decay {
    decay: f64,
    ceiling: f64,
}

fn decays() -> [Decay; 3] {
    let mut d = [Decay {
        decay: 0.0,
        ceiling: 1.0,
    }; 3];
    for i in 0..3 {
        let k = std::f64::consts::LN_2 / HALF_LIVES[i];
        d[i] = Decay {
            decay: k,
            ceiling: 1.0 / (1.0 - (-k).exp()),
        };
    }
    d
}

/// The weights a layer leans on at a given staleness: a straight line between [WEIGHTS] and [STALE_WEIGHTS].
fn lean_weights(s: f64) -> [f64; 3] {
    let mut w = [0.0; 3];
    for i in 0..3 {
        w[i] = WEIGHTS[i] + (STALE_WEIGHTS[i] - WEIGHTS[i]) * s;
    }
    w
}

/// The eviction gate. At the target hit rate the gate is 1.0, the plain comparison. Below it the gate softens to
/// [HARDEN_MIN] as the rate goes to 0, so the wrong residents are evicted easily; above it the gate hardens to
/// [HARDEN_MAX] as the rate approaches the most a layer of this size could ever hit.
fn harden_factor(hits: f64, target: f64, max: f64) -> f64 {
    if target <= 0.0 {
        return 1.0; // nothing resident: there is nothing to defend
    }
    if hits < target {
        (hits / target).powf(SOFTEN_POWER).clamp(HARDEN_MIN, 1.0)
    } else if max > target {
        1.0 + (HARDEN_MAX - 1.0) * ((hits - target) / (max - target)).clamp(0.0, 1.0)
    } else {
        HARDEN_MAX // every expert of the layer resident: there is nothing to evict anyway
    }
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
    /// The slots of the pool this layer owns, in ascending order. Swaps move experts into these and never out.
    slots: Vec<usize>,
}

struct Pool {
    buf: Buf,
    slot_bytes: usize,
    /// Slot -> (layer, expert). Each layer's slots are a contiguous run of the pool.
    owner: Vec<(usize, usize)>,
}

/// Split `slots` slots of a pool between `layers` layers: as equal as the pool allows, capped at the number of
/// experts a layer has, with the surplus a layer cannot use handed to the layers that can. The split is even
/// because the most hits a layer makes per token, `min(slots, k) / k`, is concave in the slots it holds: the first
/// slots of a layer are worth more than the last, so an equal spread beats concentrating the pool on a few layers.
/// When the pool is smaller than the number of layers some layers get nothing; the load line says so.
fn split_slots(slots: usize, layers: usize, n_expert: usize) -> Vec<usize> {
    let mut q = vec![0usize; layers];
    if layers == 0 {
        return q;
    }
    let base = slots / layers;
    let rem = slots % layers;
    for (i, q) in q.iter_mut().enumerate() {
        *q = base + (i < rem) as usize;
    }
    // A layer cannot hold more experts than it has; the slots it cannot use go to the layers that can.
    let mut spare = 0;
    for q in &mut q {
        if *q > n_expert {
            spare += *q - n_expert;
            *q = n_expert;
        }
    }
    while spare > 0 {
        let mut moved = false;
        for q in &mut q {
            if *q < n_expert {
                *q += 1;
                spare -= 1;
                moved = true;
                if spare == 0 {
                    break;
                }
            }
        }
        if !moved {
            break; // every layer is full: the pool has more slots than experts
        }
    }
    q
}

/// Turn a saved profile into tier scores. The file is one number per expert, whatever run wrote it, so each layer's
/// values are rescaled to sum to k, the routings one token makes: a profile then starts every expert at the rate it
/// would have in steady state, and decays from there like any other memory. Every tier starts at that rate at token
/// 0, which is also the score it reads at token 0, so the initial placement is ordered by the profile.
fn seed_heat(saved: &[f32], layers: usize, n: usize, k: usize, dec: &[Decay; 3]) -> Vec<[f64; 3]> {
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
            for (i, d) in dec.iter().enumerate() {
                heat[il * n + e][i] = (rate * d.ceiling).ln();
            }
        }
    }
    heat
}

/// Where routing profiles and calibration files live: $XDG_CACHE_HOME, %LOCALAPPDATA% on Windows, else
/// ~/.cache.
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

pub struct ExpertCache {
    pools: Vec<Pool>,
    layers: Vec<Option<LayerExperts>>,
    /// The layers that share each pool, in the order their slots run through it.
    pool_layers: Vec<Vec<usize>>,
    n_expert: usize,
    dec: [Decay; 3],
    /// Per expert (layer * n_expert + expert): for each tier, ln of the sum of e^-decay * token over the
    /// tokens that routed to this expert. NEG_INFINITY = never routed, which reads as a score of 0.
    heat: Vec<[f64; 3]>,
    /// The token the scores are read at: the last token whose routing was recorded.
    now: usize,
    /// Experts routed per token (cfg.n_expert_used): the chunk size of the ids of a verify batch.
    k: usize,
    /// Experts routed since the last adapt, each once: the only scores that can have risen, so the only
    /// candidates for a slot.
    recent: Vec<usize>,
    /// Generation of the last adapt that saw each expert (0 = never), which dedupes recent.
    adapt_gen: u32,
    seen: Vec<u32>,
    /// None under STRATA_FIXED_EXPERTS: placement ignores and keeps the saved profile and never adapts.
    profile: Option<PathBuf>,
    /// Whether record ran since the load: a fully resident run records nothing and must not rewrite the profile.
    recorded: bool,
    pub swaps: usize,
    /// What the user asked for: tokens between adapts (STRATA_ADAPT_EVERY) and the swap cap per layer per adapt
    /// (STRATA_ADAPT_SWAPS, usize::MAX for all). Both halve as the cache gets stale.
    base_every: usize,
    base_swaps: usize,
    /// How many times base_every can be halved: floor(log2(base_every)).
    levels: usize,
    /// How far the cache as a whole is below its target, 0..1 clamped: one ladder step per adapt.
    staleness: f64,
    /// Per layer: the weights its score leans on, its eviction gate, its hit rate over the window the last adapt
    /// measured, and the routings and hits since then.
    lean: Vec<[f64; 3]>,
    gate: Vec<f64>,
    rate: Vec<f64>,
    win_hits: Vec<usize>,
    win_sel: Vec<usize>,
    /// The cache's hit rate and target over the window the last adapt measured.
    last_rate: f64,
    last_target: f64,
}

impl ExpertCache {
    /// Allocate slots worth at most budget bytes for the layers in range (up to n_layer, or n_layer + 1 with the
    /// MTP layer) and fill them, each layer from its own share of the pool: hottest first by the saved profile, or
    /// in index order when there is none.
    pub fn new(
        m: &Model,
        gpu: &dyn Backend,
        budget: usize,
        range: std::ops::Range<usize>,
    ) -> anyhow::Result<ExpertCache> {
        let n_layers = range.end;
        let c = &m.cfg;
        let n = c.n_expert;
        // Layers whose experts have the same byte size share a pool, while the pool stays under MAX_POOL_FULL_BYTES.
        let mut specs: Vec<(usize, Vec<usize>)> = Vec::new(); // (slot bytes, layers)
        let mut lspec: Vec<Option<(usize, [Mat; 3])>> = Vec::new();
        for il in 0..n_layers {
            if !c.is_moe_layer(il) || !range.contains(&il) {
                lspec.push(None);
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
            let pid = specs
                .iter()
                .position(|&(sb, ref ls)| {
                    sb == off && (ls.len() + 1) * n * sb <= MAX_POOL_FULL_BYTES
                })
                .unwrap_or_else(|| {
                    specs.push((off, Vec::new()));
                    specs.len() - 1
                });
            specs[pid].1.push(il);
            lspec.push(Some((pid, mats)));
        }
        let total: usize = specs.iter().map(|(b, ls)| b * ls.len() * n).sum();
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
                    .collect::<Vec<f32>>()
            })
            .unwrap_or_default();
        saved.resize(n_layers * n, 0.0); // the MTP layer's slots, when the file predates them
        if let Some(p) = profile.as_ref().filter(|_| frac < 1.0) {
            crate::say!(
                "expert profile: {}{}",
                p.display(),
                if saved.iter().all(|&v| v == 0.0) {
                    " (none yet: written when the run ends)"
                } else {
                    ""
                }
            );
        }
        let dec = decays();
        let heat = seed_heat(&saved, n_layers, n, c.n_expert_used, &dec);

        // The budget comes from the driver's free-memory estimate, which can be more than it will allocate (AMD's
        // Windows driver): on a failed allocation, free the pools and try a tenth less.
        let pairs = loop {
            let r = specs
                .iter()
                .map(|&(slot_bytes, ref ls)| {
                    let slots = (frac * (ls.len() * n) as f64) as usize;
                    Ok((
                        Pool {
                            buf: gpu.zeros::<u8>(slots * slot_bytes)?,
                            slot_bytes,
                            owner: Vec::with_capacity(slots),
                        },
                        split_slots(slots, ls.len(), n),
                    ))
                })
                .collect::<anyhow::Result<Vec<(Pool, Vec<usize>)>>>();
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

        let mut pools = Vec::new();
        let mut quota = Vec::new();
        for (p, q) in pairs {
            pools.push(p);
            quota.push(q);
        }
        let pool_layers: Vec<Vec<usize>> = specs.iter().map(|(_, ls)| ls.clone()).collect();
        let mut layers: Vec<Option<LayerExperts>> = Vec::new();
        for l in &lspec {
            layers.push(match l {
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
                    slots: Vec::new(),
                }),
            });
        }
        // Each layer's slots are a contiguous run of its pool, in the order the layers appear in it.
        let mut per = Vec::new();
        for (p, ls) in pool_layers.iter().enumerate() {
            let mut next = 0;
            for (i, &il) in ls.iter().enumerate() {
                let lx = layers[il].as_mut().unwrap();
                lx.slots = (next..next + quota[p][i]).collect();
                next += quota[p][i];
                per.push(quota[p][i]);
            }
        }

        let mut cache = ExpertCache {
            pools,
            layers,
            pool_layers,
            n_expert: n,
            dec,
            heat,
            now: 0,
            k: c.n_expert_used.max(1),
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
            lean: vec![WEIGHTS; n_layers],
            gate: vec![1.0; n_layers],
            rate: vec![0.0; n_layers],
            win_hits: vec![0; n_layers],
            win_sel: vec![0; n_layers],
            last_rate: 0.0,
            last_target: 0.0,
        };

        // The experts that fit, read ahead in upload order: each layer takes the hottest of its own experts that
        // fit in the run of slots its pool gave it.
        let mut fill: Vec<(usize, usize, usize)> = Vec::new(); // (layer, expert, slot)
        for ls in cache.pool_layers.iter() {
            for &il in ls {
                let lx = cache.layers[il].as_ref().unwrap();
                let mut experts: Vec<usize> = (0..n).collect();
                experts.sort_by(|&a, &b| {
                    cache
                        .score_at(il * n + b)
                        .total_cmp(&cache.score_at(il * n + a))
                        .then(a.cmp(&b))
                });
                for (j, &e) in experts.iter().take(lx.slots.len()).enumerate() {
                    fill.push((il, e, lx.slots[j]));
                }
            }
        }
        let pre = crate::weights::Prefetch::start();
        pre.send(
            fill.iter()
                .flat_map(|&(il, e, _)| {
                    MATS.iter().map(move |name| {
                        let t = m.w.layer(il, name).unwrap().expert(e, n);
                        (t.data.as_ptr() as usize, t.data.len())
                    })
                })
                .collect::<Vec<(usize, usize)>>(),
        );
        for &(il, e, slot) in &fill {
            let p = cache.layers[il].as_ref().unwrap().pool;
            cache.pools[p].owner.push((il, e));
            cache.place(m, gpu, il, e, slot, false)?;
        }
        for il in 0..cache.layers.len() {
            cache.sync_table(gpu, il)?;
        }
        let (lo, hi) = (
            per.iter().copied().min().unwrap_or(0),
            per.iter().copied().max().unwrap_or(0),
        );
        crate::say!(
            "expert slots: {} pools, {} layers, {} slots a layer ({} to {}){}",
            cache.pools.len(),
            cache.layers.iter().flatten().count(),
            cache.resident_count() / cache.layers.iter().flatten().count().max(1),
            lo,
            hi,
            if hi < cache.k {
                format!(
                    ", note: a token routes {} experts but no layer holds that many slots: at most {:.0}% of routings can hit",
                    cache.k,
                    100.0 * hi.min(cache.k) as f64 / cache.k as f64
                )
            } else {
                String::new()
            }
        );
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

    /// Slots this layer owns in its pool.
    pub fn slots_of(&self, il: usize) -> usize {
        self.layers
            .get(il)
            .and_then(|l| l.as_ref())
            .map_or(0, |l| l.slots.len())
    }

    /// Every expert of every layer of this cache is in VRAM: no routing can miss, so the CPU worker, the mailbox and
    /// `adapt` can all be skipped (the fast path of issue #34 R2).
    pub fn fully_resident(&self) -> bool {
        self.total_experts() > 0 && self.resident_count() == self.total_experts()
    }

    /// The hit rate layer `il` would get if its resident experts had been picked at random.
    fn chance(&self, il: usize) -> f64 {
        let held = self.slots_of(il);
        if held == 0 {
            0.0
        } else {
            held as f64 / self.n_expert.max(1) as f64
        }
    }

    /// The most layer `il` could ever hit: a token routes `k` experts there and at most `min(held, k)` of them can
    /// be resident.
    fn ceiling(&self, il: usize) -> f64 {
        let held = self.slots_of(il);
        held.min(self.k) as f64 / self.k as f64
    }

    /// The rate layer `il` is aiming for: between its control and its ceiling.
    fn target(&self, il: usize) -> f64 {
        let (c, m) = (self.chance(il), self.ceiling(il));
        c + DESIRED_HIT_FACTOR * (m - c)
    }

    /// The same two numbers summed over the layers of the cache, weighted by the routings seen in the window.
    fn cache_target(&self) -> (f64, f64) {
        let (mut sel, mut target) = (0.0f64, 0.0f64);
        for il in 0..self.layers.len() {
            if self.layers[il].is_none() {
                continue;
            }
            let w = self.win_sel[il] as f64;
            sel += w;
            target += self.target(il) * w;
        }
        if sel == 0.0 {
            (0.0, 0.0)
        } else {
            (sel, target / sel)
        }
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
    /// `STRATA_ADAPT_SWAPS` experts moved per layer per adapt (`usize::MAX` for `all`). Both halve as the cache gets
    /// stale, so an adapt every token moves a quarter of what an adapt every four does.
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

    /// How many experts one adapt may move per layer right now. `all` is uncapped, ladder included.
    pub fn swaps(&self) -> usize {
        if self.base_swaps == usize::MAX {
            usize::MAX
        } else {
            (self.base_swaps >> self.level()).max(1)
        }
    }

    /// The eviction gate of layer `il`, for anyone wanting to see how hard a layer is defending its set.
    pub fn gate(&self, il: usize) -> f64 {
        self.gate[il]
    }

    fn level(&self) -> usize {
        ((self.staleness.clamp(0.0, 1.0) * self.levels as f64) + 0.5) as usize
    }

    /// Routings and hits layer `il` has seen since the last adapt: the window [`step_staleness`] measures.
    pub fn note_window(&mut self, il: usize, hits: usize, sel: usize) {
        if il < self.layers.len() {
            self.win_hits[il] += hits;
            self.win_sel[il] += sel;
        }
    }

    /// One ladder step toward or away from a stale placement. Each layer's gate and the weights it leans on follow
    /// its own measurement; the interval and the swap cap follow the cache's, so a layer that is doing well does not
    /// make the whole cache adapt less often than a starved one needs.
    fn step_staleness(&mut self) {
        let mut hits = 0usize;
        for il in 0..self.layers.len() {
            if self.layers[il].is_none() || self.win_sel[il] == 0 {
                continue;
            }
            let rate = self.win_hits[il] as f64 / self.win_sel[il] as f64;
            let (t, c) = (self.target(il), self.ceiling(il));
            let stale = if t > 0.0 {
                (1.0 - rate / t).clamp(0.0, 1.0)
            } else {
                0.0
            };
            self.gate[il] = harden_factor(rate, t, c);
            self.lean[il] = lean_weights(stale);
            self.rate[il] = rate;
            hits += self.win_hits[il];
        }
        let (sel, target) = self.cache_target();
        if sel > 0.0 && target > 0.0 {
            self.last_rate = hits as f64 / sel;
            self.last_target = target;
            self.staleness = (1.0 - self.last_rate / target).clamp(0.0, 1.0);
        }
        for (h, s) in self.win_hits.iter_mut().zip(&mut self.win_sel) {
            *h = 0;
            *s = 0;
        }
    }

    /// Hit rate of layer `il` over the window the last adapt measured, as a percentage.
    fn layer_rate(&self, il: usize) -> f64 {
        100.0 * self.rate[il]
    }

    /// The tokens in `ids` (the `k` routings of each token of the forward, starting at position `first`) just ran:
    /// fold them into the three tiers of those experts' scores. This is the only per-token work the cache does.
    pub fn record(&mut self, il: usize, ids: &[i32], first: usize) {
        self.recorded = true;
        let k = self.k;
        for (t, chunk) in ids.chunks(k).enumerate() {
            let tok = first + t;
            for &e in chunk {
                let i = il * self.n_expert + e as usize;
                if i >= self.heat.len() {
                    continue;
                }
                for (j, d) in self.dec.iter().enumerate() {
                    // logsumexp of the expert's tier memory and this routing's event, max-shifted so the sum of
                    // exponentials never overflows: the score is bounded by the tier's ceiling, not by the token
                    // number.
                    let s = &mut self.heat[i][j];
                    let event = d.decay * tok as f64;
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
        for j in 0..self.dec.len() {
            s += self.tier_at(j, i);
        }
        s
    }

    fn tier_at(&self, j: usize, i: usize) -> f64 {
        let d = self.dec[j];
        let w = self.lean[i / self.n_expert.max(1)][j];
        // `heat` is ln of the sum of events; subtracting the current token's event divides by e^(-decay * now) in
        // one step, and the ceiling turns that sum into the rate an expert routed every token would have.
        (self.heat[i][j] - d.decay * self.now as f64).exp() * w / d.ceiling
    }

    /// Score of the expert sitting in `slot` of `pool`.
    fn slot_score(&self, pool: usize, slot: usize) -> f64 {
        let (il, e) = self.pools[pool].owner[slot];
        self.score_at(il * self.n_expert + e)
    }

    /// Which slots an `adapt` would move, per layer: the hottest expert routed since the last adapt for the coldest
    /// resident of that layer's own slots, as long as the newcomer beats the resident's score times the layer's
    /// eviction gate. `max_swaps` is the cap per layer (`usize::MAX` for `all`). Pure (no device, no model), so the
    /// rule is testable without a card. Returns the (expert, slot) pairs and how many newcomers qualified.
    fn swap_plan(&self, max_swaps: usize) -> (Vec<(usize, usize)>, usize) {
        let n = self.n_expert;
        let mut plan = Vec::new();
        let mut wanted = 0;
        for il in 0..self.layers.len() {
            let Some(lx) = self.layers[il].as_ref() else {
                continue;
            };
            if lx.slots.is_empty() {
                continue;
            }
            let mut hot: Vec<usize> = self
                .recent
                .iter()
                .copied()
                .filter(|&i| i / n == il && lx.table[i % n] < 0)
                .collect();
            if hot.is_empty() {
                continue;
            }
            hot.sort_by(|&a, &b| self.score_at(b).total_cmp(&self.score_at(a)));
            let mut cold = lx.slots.clone();
            cold.sort_by(|&a, &b| {
                self.slot_score(lx.pool, a)
                    .total_cmp(&self.slot_score(lx.pool, b))
            });
            let gate = self.gate[il];
            // Every newcomer that beats a resident, hottest first; the cap keeps the hottest of them.
            let qual = hot
                .iter()
                .zip(&cold)
                .take_while(|(h, slot)| {
                    self.score_at(**h) >= self.slot_score(lx.pool, **slot) * gate
                })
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

    /// Move the hottest experts seen since the last `adapt` into the coldest resident slots of the same layer. The
    /// scores are read at the current token, so nothing decays in place: an expert's score is always evaluated
    /// against the token being decoded, which is why the cadence of `adapt` does not change what is hot, only how
    /// often slots move.
    pub fn adapt(&mut self, m: &Model, gpu: &dyn Backend, max_swaps: usize) -> anyhow::Result<()> {
        if self.profile.is_none() {
            return Ok(());
        }
        self.step_staleness();
        let (plan, _) = self.swap_plan(max_swaps);
        let mut touched = Vec::new();
        for &(i, slot) in &plan {
            let il = i / self.n_expert;
            let e = i % self.n_expert;
            let p = self.layers[il].as_ref().unwrap().pool;
            let (oil, oe) = self.pools[p].owner[slot];
            debug_assert!(oil == il, "a layer's slot held a layer {oil} expert");
            self.layers[oil].as_mut().unwrap().table[oe] = -1;
            self.pools[p].owner[slot] = (il, e);
            self.place(m, gpu, il, e, slot, false)?;
            touched.push(il);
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

    /// Bytes of the saved profile, one f32 per expert: the score each expert has at the end of the run, so the
    /// next run starts where this one left off.
    pub fn save_profile(&self) -> anyhow::Result<()> {
        let Some(profile) = &self.profile else {
            return Ok(());
        };
        // A run that recorded nothing (a fully resident cache skips `record`) leaves the saved profile alone: writing
        // it back would at best repeat what was loaded and, on a first run without one, replace it with zeros.
        if !self.recorded {
            return Ok(());
        }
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

    /// A cache over `layers` MoE layers of `n` experts each in one pool, where layer `il` owns `slots[il]` slots
    /// holding its first `slots[il]` experts. No model and no device: the tables, the slot ranges and the scores are
    /// the whole state `swap_plan`, the fast path and the profile read.
    fn fake(layers: usize, n: usize, slots: &[usize], k: usize) -> ExpertCache {
        let total: usize = slots.iter().sum();
        let ls = (0..layers)
            .scan(0usize, |next, il| {
                let r = *next..*next + slots[il];
                *next += slots[il];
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
                    slots: r.collect(),
                })
            })
            .map(Some)
            .collect::<Vec<_>>();
        let mut c = ExpertCache {
            pools: vec![Pool {
                buf: Buf::new(0, total * 128, ()),
                slot_bytes: 128,
                owner: Vec::with_capacity(total),
            }],
            layers: ls,
            pool_layers: vec![(0..layers).collect()],
            n_expert: n,
            dec: decays(),
            heat: vec![[f64::NEG_INFINITY; 3]; layers * n],
            now: 0,
            k,
            recent: Vec::new(),
            adapt_gen: 1,
            seen: vec![0; layers * n],
            profile: None,
            recorded: false,
            swaps: 0,
            base_every: 4,
            base_swaps: 128,
            levels: 2,
            staleness: 0.0,
            lean: vec![WEIGHTS; layers],
            gate: vec![1.0; layers],
            rate: vec![0.0; layers],
            win_hits: vec![0; layers],
            win_sel: vec![0; layers],
            last_rate: 0.0,
            last_target: 0.0,
        };
        for il in 0..layers {
            let owned: Vec<usize> = c.layers[il].as_ref().unwrap().slots.clone();
            for (j, &slot) in owned.iter().enumerate() {
                c.pools[0].owner.push((il, j));
                c.layers[il].as_mut().unwrap().table[j] = slot as i32;
            }
        }
        c
    }

    #[test]
    fn the_pool_is_split_as_even_as_the_budget_allows() {
        assert_eq!(split_slots(200, 40, 80), vec![5; 40]);
        let mut expect = vec![5; 40];
        expect[0] = 6;
        assert_eq!(split_slots(201, 40, 80), expect);
        assert_eq!(split_slots(6, 3, 10), vec![2, 2, 2]);
        assert_eq!(split_slots(10, 3, 2), vec![2, 2, 2]); // a layer cannot hold more experts than it has
        assert_eq!(split_slots(3, 5, 10), vec![1, 1, 1, 0, 0]);
        assert_eq!(split_slots(0, 3, 10), vec![0, 0, 0]);
    }

    #[test]
    fn a_swap_only_uses_the_slots_of_the_layer_that_routed() {
        // One slot per layer. Both layers route an expert they do not hold; each must take a slot of its own.
        let mut c = fake(2, 4, &[1, 1], 1);
        c.record(0, &[1], 0);
        c.record(1, &[2], 0);
        let (plan, wanted) = c.swap_plan(usize::MAX);
        assert_eq!(wanted, 2);
        assert_eq!(plan, vec![(1, 0), (6, 1)]); // (layer * n + expert, slot), layer 0 then layer 1
    }

    #[test]
    fn the_swap_cap_counts_per_layer() {
        let mut c = fake(2, 8, &[2, 2], 2);
        for t in 0..10 {
            c.record(0, &[4, 5], t);
            c.record(1, &[6, 7], t);
        }
        let (plan, wanted) = c.swap_plan(1);
        assert_eq!(wanted, 4); // two newcomers beat the two cold residents of each layer
        assert_eq!(plan.len(), 2); // one per layer, the hottest of each
        assert_eq!(plan[0], (4, 0));
        assert_eq!(plan[1], (14, 2)); // layer 1's own range starts at slot 2
    }

    #[test]
    fn a_starved_layer_evicts_easily_and_a_saturated_one_hardens() {
        let mut c = fake(2, 8, &[4, 4], 2);
        c.note_window(0, 0, 8); // hits nothing
        c.note_window(1, 8, 8); // hits everything
        c.step_staleness();
        assert!(
            (c.gate[0] - 0.0).abs() < 1e-9,
            "a layer missing everything defends nothing"
        );
        assert!(c.gate[1] > 1.0, "a layer at its ceiling defends its set");
        assert_eq!(c.lean[0], STALE_WEIGHTS);
        assert_eq!(c.lean[1], WEIGHTS);
        assert_eq!(c.gate(1), c.gate[1]);
    }

    #[test]
    fn each_layer_is_measured_against_its_own_slots() {
        let c = fake(2, 20, &[10, 2], 4);
        assert!((c.chance(0) - 0.5).abs() < 1e-9); // 10 of 20 experts resident
        assert!((c.ceiling(0) - 1.0).abs() < 1e-9); // 10 slots cover all 4 routings
        assert!((c.ceiling(1) - 0.5).abs() < 1e-9); // 2 slots of 4 routings
        assert!(c.target(1) > c.chance(1) && c.target(1) < c.ceiling(1));
        assert_eq!(c.slots_of(1), 2);
    }

    #[test]
    fn the_ladder_halves_but_never_shifts_out_of_range() {
        let mut c = fake(2, 8, &[4, 4], 2);
        // Better than the target: staleness is 0, not negative, so the shift cannot wrap.
        c.note_window(0, 8, 8);
        c.note_window(1, 8, 8);
        c.step_staleness();
        assert_eq!(c.staleness, 0.0);
        assert_eq!(c.every(), 4);
        assert_eq!(c.swaps(), 128);
        // Nothing hits at all: the ladder goes all the way down and stops at one token, one swap.
        c.note_window(0, 0, 8);
        c.step_staleness();
        assert!((c.staleness - 1.0).abs() < 1e-9);
        assert_eq!(c.every(), 1);
        assert_eq!(c.swaps(), 32);
    }

    #[test]
    fn a_score_is_the_sum_of_the_decayed_routings_of_that_expert() {
        let mut c = fake(1, 4, &[0], 1);
        c.record(0, &[1], 10);
        c.record(0, &[1], 20);
        let want: f64 = c
            .dec
            .iter()
            .zip(WEIGHTS)
            .map(|(d, w)| ((-d.decay * 10.0).exp() + 1.0) * w / d.ceiling) // routings 10 tokens ago and this one
            .sum();
        assert!((c.score(0, 1) - want).abs() < 1e-9);
        assert_eq!(c.score(0, 0), 0.0); // never routed
    }

    #[test]
    fn a_steady_stream_of_routings_approaches_one() {
        let mut c = fake(1, 4, &[0], 1);
        for t in 0..20000 {
            c.record(0, &[1], t);
        }
        // Each tier saturates at its own ceiling, so the score is the weighted sum of 1 - e^-decay*tokens: after
        // 20000 tokens the 20- and 450-token memories are full and the 5000-token one is 15/16 of the way there.
        let want: f64 = c
            .dec
            .iter()
            .zip(WEIGHTS)
            .map(|(d, w)| (1.0 - (-d.decay * 20000.0).exp()) * w)
            .sum();
        assert!(
            (c.score(0, 1) - want).abs() < 1e-9,
            "got {} want {}",
            c.score(0, 1),
            want
        );
        assert!(c.score(0, 1) < 1.0, "got {}", c.score(0, 1));
        assert!(
            (c.tier_score(0, 0, 1) - WEIGHTS[0]).abs() < 1e-9,
            "the short memory is at its full share, got {}",
            c.tier_score(0, 0, 1)
        );
        assert!(
            (c.tier_score(2, 0, 1) - WEIGHTS[2] * 15.0 / 16.0).abs() < 1e-9,
            "got {}",
            c.tier_score(2, 0, 1)
        );
    }

    #[test]
    fn a_saved_profile_seeds_the_scores_and_the_fill_order() {
        let dec = decays();
        let heat = seed_heat(&[1.0, 1.0, 2.0], 1, 3, 2, &dec);
        let mut c = fake(1, 3, &[0], 2);
        c.heat = heat;
        assert!(
            (c.score(0, 2) - 1.0).abs() < 1e-9,
            "the hottest profile entry reads as its rate"
        );
        assert!((c.score(0, 0) - 0.5).abs() < 1e-9);
        assert!(c.score(0, 2) > c.score(0, 0));
    }

    #[test]
    fn the_profile_keeps_other_caches_layers() {
        let existing = vec![1.0; 8];
        let held = vec![3.0; 4];
        let moe = vec![true, false];
        assert_eq!(
            profile_update(&existing, 4, &held, &moe),
            vec![3.0, 3.0, 3.0, 3.0, 1.0, 1.0, 1.0, 1.0]
        );
    }

    #[test]
    fn fully_resident_layers_skip_the_cache_entirely() {
        assert!(fake(2, 4, &[4, 4], 1).fully_resident());
        assert!(!fake(2, 4, &[3, 4], 1).fully_resident());
        assert_eq!(fake(2, 4, &[2, 2], 3).token_bytes(3), 2 * 3 * 128);
    }
}
