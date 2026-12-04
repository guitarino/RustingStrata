//! Custom layer looping: `CUSTOM_LOOP_LAYERS` / `CUSTOM_LOOP_TIMES`.
//!
//! `CUSTOM_LOOP_LAYERS=10-20` (a comma separated list of `N` or `A-B` ranges, both ends inclusive) picks the
//! layers; `CUSTOM_LOOP_TIMES=3` runs each of them three times per token. Looping a layer means its output feeds
//! back into its input: run r+1 starts from run r's output, and only the last run's output goes on to the next
//! layer. The token's position (and so the KV cache) advances once per token as usual: on the GPU every run's
//! `kv_store` overwrites the same position, and on the CPU the runs' appended K/V is truncated back so one entry
//! per position remains -- the last run's. A DeltaNet layer's conv/state recurrence simply advances with each run.

use anyhow::{Context, bail, ensure};

/// The seq the CPU expert worker's mailbox handshake uses for run r (1-based) of a looped MoE layer: the run
/// requests with `seq + VSEQ_RUN * r`, so every run's combine waits for its own answer (see `gpu_model::forward`
/// and `cpu_worker`). Far above the per-token seq step (1) that real seqs never reach a run's value in practice.
pub const VSEQ_RUN: u32 = 1 << 24;

/// The layers to loop and how many times.
#[derive(Clone, Debug)]
pub struct CustomLoop {
    /// Runs per looped layer (at least 1; 1 is the plain once-per-token run).
    pub times: usize,
    layers: Vec<bool>,
}

impl CustomLoop {
    /// Parse `CUSTOM_LOOP_LAYERS` / `CUSTOM_LOOP_TIMES` for a `n_layer`-layer model. `Ok(None)` when
    /// `CUSTOM_LOOP_LAYERS` is unset; a malformed value or an index outside `0..n_layer` is an error.
    pub fn from_env(n_layer: usize) -> anyhow::Result<Option<CustomLoop>> {
        Self::from_lookup(n_layer, &|k| std::env::var(k).ok())
    }

    /// [`from_env`](Self::from_env) over an explicit environment lookup (tests pass their own, so they never
    /// touch the process environment other tests share).
    fn from_lookup(n_layer: usize, get: &dyn Fn(&str) -> Option<String>) -> anyhow::Result<Option<CustomLoop>> {
        let Some(spec) = get("CUSTOM_LOOP_LAYERS").filter(|s| !s.trim().is_empty()) else {
            if get("CUSTOM_LOOP_TIMES").is_some() {
                bail!("CUSTOM_LOOP_TIMES is set but CUSTOM_LOOP_LAYERS is not");
            }
            return Ok(None);
        };
        let Some(times_s) = get("CUSTOM_LOOP_TIMES") else {
            bail!("CUSTOM_LOOP_TIMES is required with CUSTOM_LOOP_LAYERS");
        };
        let times: usize = times_s.trim().parse().with_context(|| "CUSTOM_LOOP_TIMES is not a number")?;
        Ok(Some(Self::new(times, &spec, n_layer)?))
    }

    /// The loop from an explicit spec and run count (`from_env` reads the environment; tests build one directly).
    pub fn new(times: usize, spec: &str, n_layer: usize) -> anyhow::Result<CustomLoop> {
        ensure!(times >= 1, "CUSTOM_LOOP_TIMES must be at least 1 (got {times})");
        let layers = parse_layers(spec, n_layer)?;
        Ok(CustomLoop { times, layers })
    }

    /// Whether layer `il` loops.
    pub fn loops(&self, il: usize) -> bool { self.layers.get(il).copied().unwrap_or(false) }

    /// How many extra runs layer `il` takes beyond its first (0 when it does not loop).
    pub fn extra_runs(&self, il: usize) -> usize { if self.loops(il) { self.times - 1 } else { 0 } }

    /// The looped layers, for a log line.
    pub fn describe(&self) -> String {
        let ids: Vec<String> = self.layers.iter().enumerate().filter(|&(_, &l)| l).map(|(i, _)| i.to_string()).collect();
        format!("layers [{}] x{} runs", ids.join(","), self.times)
    }
}

/// `"10-20"`, `"5"`, `"1,3,10-20"`: a comma separated list of `N` or inclusive `A-B` ranges over `0..n_layer`.
fn parse_layers(spec: &str, n_layer: usize) -> anyhow::Result<Vec<bool>> {
    let mut layers = vec![false; n_layer];
    let mut any = false;
    for part in spec.split(',') {
        let part = part.trim();
        ensure!(!part.is_empty(), "empty item in {spec:?}");
        let (a, b) = match part.split_once('-') {
            Some((a, b)) => (
                a.trim().parse::<usize>().with_context(|| format!("item {part:?} is not a layer or range"))?,
                b.trim().parse::<usize>().with_context(|| format!("item {part:?} is not a layer or range"))?,
            ),
            None => { let n = part.parse::<usize>().with_context(|| format!("item {part:?} is not a layer or range"))?; (n, n) }
        };
        ensure!(a <= b, "reversed range {part:?}");
        ensure!(b < n_layer, "layer {b} is outside 0..{n_layer}");
        for l in &mut layers[a..=b] { *l = true; }
        any = true;
    }
    ensure!(any, "no layers in {spec:?}");
    Ok(layers)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_single_layers_ranges_and_lists() {
        let l = parse_layers("1,3,10-20", 32).unwrap();
        assert_eq!(l.iter().filter(|&&x| x).count(), 1 + 1 + 11);
        assert!(l[10] && l[20] && !l[21] && !l[9]);
        assert_eq!(parse_layers("7", 8).unwrap(), [false; 7].into_iter().chain([true]).collect::<Vec<_>>());
        assert_eq!(parse_layers(" 2 - 4 , 0 ", 5).unwrap(), [true, false, true, true, true]);
    }

    #[test]
    fn rejects_bad_specs() {
        for bad in ["", "0-1-", "a", "3-1", "32", "-2", "1,,3", "1-2-3"] {
            assert!(parse_layers(bad, 32).is_err(), "{bad:?} accepted");
        }
    }

    #[test]
    fn extra_runs_follow_times() {
        let cl = CustomLoop { times: 3, layers: parse_layers("2-3", 8).unwrap() };
        assert_eq!(cl.extra_runs(2), 2);
        assert_eq!(cl.extra_runs(3), 2);
        assert_eq!(cl.extra_runs(4), 0);
        assert_eq!(cl.extra_runs(99), 0);
    }

    #[test]
    fn from_env_round_trip() {
        let env = |kvs: &[(&str, &str)]| {
            let m: std::collections::HashMap<String, String> = kvs.iter().map(|&(k, v)| (k.to_string(), v.to_string())).collect();
            CustomLoop::from_lookup(32, &|k| m.get(k).cloned()).map(|o| o.map(|cl| (cl.times, cl.loops(10), cl.loops(20), cl.loops(9))))
        };
        assert!(env(&[]).unwrap().is_none());
        assert!(env(&[("CUSTOM_LOOP_TIMES", "2")]).is_err(), "TIMES without LAYERS must be an error");
        assert!(env(&[("CUSTOM_LOOP_LAYERS", "10-20")]).is_err(), "LAYERS without TIMES must be an error");
        assert_eq!(env(&[("CUSTOM_LOOP_LAYERS", "10-20"), ("CUSTOM_LOOP_TIMES", "3")]).unwrap(), Some((3, true, true, false)));
        assert!(env(&[("CUSTOM_LOOP_LAYERS", "1-2"), ("CUSTOM_LOOP_TIMES", "0")]).is_err(), "times 0 must be an error");
        assert!(env(&[("CUSTOM_LOOP_LAYERS", "1-2"), ("CUSTOM_LOOP_TIMES", "x")]).is_err(), "a non-number times must be an error");
        assert!(env(&[("CUSTOM_LOOP_LAYERS", "1-40"), ("CUSTOM_LOOP_TIMES", "2")]).is_err(), "a layer outside the model must be an error");
    }
}