//! Python bindings: `balatro_meta._engine`.
//!
//! The RNG (for checks), and `VecEnv`: many runs stepped in parallel on all
//! threads, with the bot's input written straight into numpy arrays.
//! `python/balatro_meta/env.py` wraps it.

use bm_core::blinds::{BlindSlot, SlotState};
use bm_core::card::{Edition, Enhancement, Seal};
use bm_core::content::BOOSTERS;
use bm_core::env::{
    apply, learner_kinds_full, legal_kinds, next_auto_move_full, observe_run, policy_layout,
    position, random_move, safe_move, Env, MoveKind, XorShift, N_MOVE_KINDS, POLICY_OBS_LEN,
};
use bm_core::observe::{encode_priv, encode_value, screen, OBS_LEN, PRIV_LEN, VALUE_INPUT_VERSION, VALUE_LEN};
use bm_core::packs::PackCard;
use bm_core::shop::RowItem;
use bm_core::state::{Phase, Run, RunConfig};
use bm_core::tally::RunEnd;
use pyo3::buffer::PyBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

/// The game's string hash.
#[pyfunction]
fn pseudohash(s: &str) -> f64 {
    bm_rng::pseudohash(s)
}

/// Turn the hand-written strategy rules on or off for this process (`bm_core::learner::set_rules`).
#[pyfunction]
fn set_rules(on: bool) {
    bm_core::learner::set_rules(on);
}

/// Whether the hand-written strategy rules are on (`bm_core::learner::rules_on`).
#[pyfunction]
fn rules_on() -> bool {
    bm_core::learner::rules_on()
}

/// A value network's outputs (a BMVN file's bytes, `bm_core::learned`) for one input of `VALUE_LEN`
/// floats: the engine's own forward pass, to check the trainer's export against.
#[pyfunction]
fn value_net_forward(data: &[u8], x: Vec<f32>) -> PyResult<Vec<f32>> {
    let net = bm_core::learned::Net::from_bytes(data).map_err(PyValueError::new_err)?;
    if x.len() != VALUE_LEN {
        return Err(PyValueError::new_err(format!(
            "the input has {} floats, not {VALUE_LEN}",
            x.len()
        )));
    }
    Ok(net.forward(&x))
}

/// The seed of run `i` of a job with seed base `base` (the baseline job's runs).
#[pyfunction]
fn run_seed(base: u64, i: u64) -> String {
    bm_core::env::run_seed(base, i)
}

/// LuaJIT's `math.randomseed(d)` followed by `n` calls to `math.random()`.
#[pyfunction]
fn lua_random(d: f64, n: usize) -> Vec<f64> {
    let mut r = bm_rng::LuaRandom::new(d);
    (0..n).map(|_| r.random()).collect()
}

/// A run's named random streams.
#[pyclass(module = "balatro_meta._engine")]
struct Streams {
    inner: bm_rng::Streams,
}

#[pymethods]
impl Streams {
    #[new]
    fn new(seed: &str) -> Self {
        Streams {
            inner: bm_rng::Streams::new(seed),
        }
    }

    #[getter]
    fn seed(&self) -> String {
        self.inner.seed().to_string()
    }

    fn pseudoseed(&mut self, key: &str) -> f64 {
        self.inner.pseudoseed(key)
    }

    fn random(&mut self, key: &str) -> f64 {
        self.inner.random(key)
    }

    fn random_range(&mut self, key: &str, lo: i64, hi: i64) -> i64 {
        self.inner.random_range(key, lo, hi)
    }
}

fn buffer<T: pyo3::buffer::Element>(
    obj: &Bound<'_, PyAny>,
    n: usize,
    what: &str,
) -> PyResult<PyBuffer<T>> {
    let b = PyBuffer::<T>::get(obj)?;
    if b.item_count() != n || !b.is_c_contiguous() {
        return Err(PyValueError::new_err(format!(
            "{what}: expected a contiguous array of {n} items"
        )));
    }
    Ok(b)
}

/// Many runs at once. Every run gets fresh seeds from `seed` and restarts by
/// itself when it ends.
#[pyclass(module = "balatro_meta._engine")]
struct VecEnv {
    envs: Vec<Env>,
    rngs: Vec<XorShift>,
    obs: Vec<f32>,
    pool: std::sync::Arc<rayon::ThreadPool>,
    snap_prob: f32,
    snap_min_ante: i32,
    snap_max_ante: i32,
    snap_cap: usize,
    snap_pool: [Vec<bm_core::Run>; 8],
    snap_cursor: [usize; 8],
    snap_rng: XorShift,
    /// Snapshots collected so far in this step (`step_range` calls from `lo = 0` on count as one step).
    snap_added: usize,
}

#[pymethods]
impl VecEnv {
    #[new]
    /// `auto`, `skips`, and `full_actions`: the learner's engine (`Env::auto`: zero-decision moves applied by the
    /// engine), whether blind skips are offered, and whether `BuyAndUse` + `RerollBoss` are unlocked.
    #[pyo3(signature = (n, seed = 0, stake = 1, threads = 0, auto = false, skips = true, full_actions = false))]
    fn new(
        n: usize,
        seed: u64,
        stake: u8,
        threads: usize,
        auto: bool,
        skips: bool,
        full_actions: bool,
    ) -> PyResult<Self> {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let envs = (0..n)
            .map(|i| {
                let mut e = Env::new(seed.wrapping_mul(1_000_003).wrapping_add(i as u64), stake);
                e.auto = auto;
                e.skips = skips;
                e.full_actions = full_actions;
                e.auto_steps();
                e
            })
            .collect();
        let rngs = (0..n)
            .map(|i| XorShift(0x9E37_79B9_7F4A_7C15 ^ (seed << 20) ^ (i as u64 + 1)))
            .collect();
        Ok(VecEnv {
            envs,
            rngs,
            obs: vec![0.0; n * POLICY_OBS_LEN],
            pool: std::sync::Arc::new(pool),
            snap_prob: 0.0,
            snap_min_ante: 3,
            snap_max_ante: 7,
            snap_cap: 2048,
            snap_pool: std::array::from_fn(|_| Vec::new()),
            snap_cursor: [0; 8],
            snap_rng: XorShift(0x5A17_5A17_1234_5678 ^ seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            snap_added: 0,
        })
    }

    #[getter]
    fn n(&self) -> usize {
        self.envs.len()
    }

    /// Write every run's input into `out` (float32, n x POLICY_OBS_LEN, C-contiguous,
    /// writable). The runs are encoded in parallel straight into the array;
    /// don't touch the array from another thread during the call.
    fn obs_into(&mut self, py: Python<'_>, out: &Bound<'_, PyAny>) -> PyResult<()> {
        let n = self.envs.len();
        let buf = buffer::<f32>(out, n * POLICY_OBS_LEN, "out")?;
        if buf.readonly() {
            return Err(PyValueError::new_err("out: the array must be writable"));
        }
        let ptr = buf.buf_ptr() as usize;
        let (envs, pool) = (&self.envs, &self.pool);
        py.detach(|| {
            pool.install(|| {
                // SAFETY: `buf` keeps the array alive and checked its size, layout and
                // writability; each run writes only its own chunk.
                let dst =
                    unsafe { std::slice::from_raw_parts_mut(ptr as *mut f32, n * POLICY_OBS_LEN) };
                dst.par_chunks_mut(POLICY_OBS_LEN)
                    .zip(envs.par_iter())
                    .for_each_init(
                        || Vec::with_capacity(POLICY_OBS_LEN),
                        |v, (o, e)| {
                            v.clear();
                            e.observe(v);
                            o.copy_from_slice(v);
                        },
                    )
            })
        });
        drop(buf);
        Ok(())
    }

    /// Encode training-only privileged critic features (`bm_core::observe::encode_priv`) in parallel
    /// into a contiguous float32 array `(n, PRIV_OBS_LEN)`. Never pass to any actor or evaluation policy.
    fn priv_obs_into(&mut self, py: Python<'_>, out: &Bound<'_, PyAny>) -> PyResult<()> {
        let n = self.envs.len();
        let buf = buffer::<f32>(out, n * PRIV_LEN, "out")?;
        if buf.readonly() {
            return Err(PyValueError::new_err("out: the array must be writable"));
        }
        let ptr = buf.buf_ptr() as usize;
        let (envs, pool) = (&self.envs, &self.pool);
        py.detach(|| {
            pool.install(|| {
                let dst =
                    unsafe { std::slice::from_raw_parts_mut(ptr as *mut f32, n * PRIV_LEN) };
                dst.par_chunks_mut(PRIV_LEN)
                    .zip(envs.par_iter())
                    .for_each(|(o, e)| {
                        encode_priv(&e.run, o);
                    })
            })
        });
        drop(buf);
        Ok(())
    }

    /// The same through an intermediate copy (a slower reference for tests).
    fn obs_into_copy(&mut self, py: Python<'_>, out: &Bound<'_, PyAny>) -> PyResult<()> {
        let buf = buffer::<f32>(out, self.envs.len() * POLICY_OBS_LEN, "out")?;
        let (envs, obs, pool) = (&self.envs, &mut self.obs, &self.pool);
        py.detach(|| {
            pool.install(|| {
                obs.par_chunks_mut(POLICY_OBS_LEN)
                    .zip(envs.par_iter())
                    .for_each(|(o, e)| {
                        let mut v = Vec::with_capacity(POLICY_OBS_LEN);
                        e.observe(&mut v);
                        o.copy_from_slice(&v);
                    })
            })
        });
        buf.copy_from_slice(py, &self.obs)
    }

    /// Apply one move per run: `kinds` (int64) and `args` (uint64). Writes
    /// reward (float32), done, won and refused (uint8) and the ante (int32),
    /// and, if given, whether the move beat a blind (`cleared`, uint8).
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (kinds, args, reward, done, won, refused, ante, cleared = None, position = None, progress = None))]
    fn step(
        &mut self,
        py: Python<'_>,
        kinds: &Bound<'_, PyAny>,
        args: &Bound<'_, PyAny>,
        reward: &Bound<'_, PyAny>,
        done: &Bound<'_, PyAny>,
        won: &Bound<'_, PyAny>,
        refused: &Bound<'_, PyAny>,
        ante: &Bound<'_, PyAny>,
        cleared: Option<&Bound<'_, PyAny>>,
        position: Option<&Bound<'_, PyAny>>,
        progress: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let n = self.envs.len();
        self.step_range(py, 0, n, kinds, args, reward, done, won, refused, ante, cleared, position, progress)
    }

    /// Step envs `lo..hi` only, exactly as `step` steps them (snapshot restarts included): the outputs hold
    /// `hi - lo` entries. Stepping `0..h` and then `h..n` is the same as one `step` over all `n` (the snapshot
    /// collection's cap of 4 a step counts across both calls), so the trainer can step one half of its games while
    /// the GPU chooses the other half's moves.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (lo, hi, kinds, args, reward, done, won, refused, ante, cleared = None, position = None, progress = None))]
    fn step_range(
        &mut self,
        py: Python<'_>,
        lo: usize,
        hi: usize,
        kinds: &Bound<'_, PyAny>,
        args: &Bound<'_, PyAny>,
        reward: &Bound<'_, PyAny>,
        done: &Bound<'_, PyAny>,
        won: &Bound<'_, PyAny>,
        refused: &Bound<'_, PyAny>,
        ante: &Bound<'_, PyAny>,
        cleared: Option<&Bound<'_, PyAny>>,
        position: Option<&Bound<'_, PyAny>>,
        progress: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let n_all = self.envs.len();
        if lo > hi || hi > n_all {
            return Err(PyValueError::new_err("step_range: need lo <= hi <= n"));
        }
        let n = hi - lo;
        let k: Vec<i64> = buffer::<i64>(kinds, n, "kinds")?.to_vec(py)?;
        let a: Vec<u64> = buffer::<u64>(args, n, "args")?.to_vec(py)?;
        let pool = &self.pool;
        let envs = &mut self.envs[lo..hi];
        let infos: Vec<_> = py.detach(|| {
            pool.install(|| {
                envs.par_iter_mut()
                    .enumerate()
                    .map(|(i, e)| e.step(k[i], a[i]))
                    .collect()
            })
        });
        // Ante-start snapshot restarts: collect fresh ante-start states per stake and restart a share of finished
        // envs from fair-copied snapshots matching that env's own stake (hidden state resampled via `fair_copy`).
        if self.snap_prob > 0.0 {
            if lo == 0 {
                self.snap_added = 0;
            }
            for (j, e) in self.envs[lo..hi].iter().enumerate() {
                if self.snap_added >= 4 {
                    break;
                }
                if !infos[j].done && e.snapshot_ready(self.snap_min_ante, self.snap_max_ante) {
                    let sidx = (e.run.cfg.stake.clamp(1, 8) - 1) as usize;
                    let pool = &mut self.snap_pool[sidx];
                    if pool.len() < self.snap_cap {
                        pool.push(e.run.clone());
                    } else {
                        let slot = self.snap_cursor[sidx] % self.snap_cap;
                        pool[slot] = e.run.clone();
                        self.snap_cursor[sidx] = self.snap_cursor[sidx].wrapping_add(1);
                    }
                    self.snap_added += 1;
                }
            }
            let thresh = (self.snap_prob.clamp(0.0, 1.0) as f64 * 1_000_000.0) as usize;
            for (j, info) in infos.iter().enumerate() {
                let i = lo + j;
                if info.done && self.snap_rng.below(1_000_000) < thresh {
                    let sidx = (self.envs[i].stake.clamp(1, 8) - 1) as usize;
                    let plen = self.snap_pool[sidx].len();
                    if plen > 0 {
                        let pick = self.snap_rng.below(plen);
                        let _ = self.snap_rng.below(1);
                        let salt = self.snap_rng.0;
                        let snap = self.snap_pool[sidx][pick].clone();
                        self.envs[i].start_snapshot(&snap, salt);
                    }
                }
            }
        }
        buffer::<f32>(reward, n, "reward")?
            .copy_from_slice(py, &infos.iter().map(|x| x.reward).collect::<Vec<_>>())?;
        buffer::<u8>(done, n, "done")?
            .copy_from_slice(py, &infos.iter().map(|x| x.done as u8).collect::<Vec<_>>())?;
        buffer::<u8>(won, n, "won")?
            .copy_from_slice(py, &infos.iter().map(|x| x.won as u8).collect::<Vec<_>>())?;
        buffer::<u8>(refused, n, "refused")?.copy_from_slice(
            py,
            &infos.iter().map(|x| x.refused as u8).collect::<Vec<_>>(),
        )?;
        buffer::<i32>(ante, n, "ante")?
            .copy_from_slice(py, &infos.iter().map(|x| x.ante).collect::<Vec<_>>())?;
        if let Some(c) = cleared {
            buffer::<u8>(c, n, "cleared")?.copy_from_slice(
                py,
                &infos.iter().map(|x| x.cleared as u8).collect::<Vec<_>>(),
            )?;
        }
        if let Some(p) = position {
            buffer::<i32>(p, n, "position")?
                .copy_from_slice(py, &infos.iter().map(|x| x.position).collect::<Vec<_>>())?;
        }
        if let Some(p) = progress {
            buffer::<f32>(p, n, "progress")?
                .copy_from_slice(py, &infos.iter().map(|x| x.progress).collect::<Vec<_>>())?;
        }
        Ok(())
    }

    /// The runs that ended in the last steps, each as (index, how it ended): `won`, `ante` (9 for a win),
    /// `lost_to` (the blind, "" for a win), `money`, `held` and `bought` (joker names), the counts `moves`,
    /// `refused`, `rerolls`, `skips`, `packs`, `vouchers` and `blinds_beaten`, `hands` (hands played, in
    /// `HAND_NAMES` order) and `best_hand`. Each ending is given once.
    fn take_endings<'py>(&mut self, py: Python<'py>) -> PyResult<Vec<(usize, Bound<'py, PyDict>)>> {
        let mut out = Vec::new();
        for (i, e) in self.envs.iter_mut().enumerate() {
            if let Some(end) = e.ended.take() {
                out.push((i, end_dict(py, &end)?));
            }
        }
        Ok(out)
    }

    /// Run `i` cut short by its player's move limit, as `take_endings` gives a run (lost to "Too many
    /// moves"); the caller starts it again (`set_seed`).
    fn cut_run<'py>(&mut self, py: Python<'py>, i: usize) -> PyResult<Bound<'py, PyDict>> {
        let e = self
            .envs
            .get_mut(i)
            .ok_or_else(|| PyValueError::new_err("no such run"))?;
        let end = RunEnd::cut(&e.run, std::mem::take(&mut e.tally));
        end_dict(py, &end)
    }

    /// Run `i`'s moves so far, the engine's own among them, as (kind, argument): it replays from its seed.
    fn run_moves(&self, i: usize) -> PyResult<Vec<(i64, u64)>> {
        Ok(self
            .envs
            .get(i)
            .ok_or_else(|| PyValueError::new_err("no such run"))?
            .log
            .clone())
    }

    /// The moves of run `i`'s last finished run (as `run_moves`).
    fn ended_moves(&self, i: usize) -> PyResult<Vec<(i64, u64)>> {
        Ok(self
            .envs
            .get(i)
            .ok_or_else(|| PyValueError::new_err("no such run"))?
            .ended_log
            .clone())
    }

    /// Never start a training run on these seeds (the evaluator's and the exam's: lab #38); a run now on one starts
    /// again.
    fn reject_seeds(&mut self, seeds: Vec<String>) {
        let set: std::collections::HashSet<String> = seeds
            .iter()
            .filter_map(|s| bm_rng::normalize_seed(s))
            .collect();
        let set = std::sync::Arc::new(set);
        for e in self.envs.iter_mut() {
            e.reject_seeds(set.clone());
        }
    }

    /// B's hand-order gap (lab #38): measure, before each hand played, whether another joker order would have
    /// scored more (the evaluator's; costly).
    fn measure_order(&mut self, on: bool) {
        for e in self.envs.iter_mut() {
            e.measure_order = on;
        }
    }

    /// Work out the discard candidates or not (lab #38): off for a network that hides them, saving the engine's
    /// time; their part of the input is then zeros.
    fn discard_candidates(&mut self, on: bool) {
        for e in self.envs.iter_mut() {
            e.discards = on;
        }
    }

    /// Enable ante-start snapshot restarts: `prob` share of finished runs restart from a fair-copied
    /// ante-start snapshot (hidden deck order, future shops, RNG resampled) collected from fresh episodes
    /// in `min_ante..=max_ante`.
    #[pyo3(signature = (prob, min_ante = 3, max_ante = 7, cap = 2048))]
    fn set_snapshots(&mut self, prob: f32, min_ante: i32, max_ante: i32, cap: usize) {
        self.snap_prob = prob.clamp(0.0, 1.0);
        self.snap_min_ante = min_ante;
        self.snap_max_ante = max_ante;
        self.snap_cap = cap.max(1);
    }

    /// Which envs are currently running a snapshot episode (uint8, n).
    fn is_snapshot_into(&self, py: Python<'_>, out: &Bound<'_, PyAny>) -> PyResult<()> {
        let v: Vec<u8> = self.envs.iter().map(|e| u8::from(e.is_snapshot)).collect();
        buffer::<u8>(out, self.envs.len(), "out")?.copy_from_slice(py, &v)
    }

    /// Current `env::position` of each running episode (int32, n), used to initialize potential on snapshot starts.
    fn positions_now_into(&self, py: Python<'_>, out: &Bound<'_, PyAny>) -> PyResult<()> {
        let v: Vec<i32> = self
            .envs
            .iter()
            .map(|e| bm_core::env::position(&e.run))
            .collect();
        buffer::<i32>(out, self.envs.len(), "out")?.copy_from_slice(py, &v)
    }

    /// Assign stakes round-robin across the envs (e.g. `[1, 3, 5, 8]` for multi-stake curriculum) and restart.
    fn set_stakes(&mut self, stakes: Vec<u8>) -> PyResult<()> {
        if stakes.is_empty() || stakes.iter().any(|&s| !(1..=8).contains(&s)) {
            return Err(PyValueError::new_err(
                "stakes must be a non-empty list of integers in 1..=8",
            ));
        }
        for (i, e) in self.envs.iter_mut().enumerate() {
            e.set_stake(stakes[i % stakes.len()]);
        }
        for p in &mut self.snap_pool {
            p.clear();
        }
        self.snap_cursor = [0; 8];
        Ok(())
    }

    /// Start run `i` again on this seed (to play chosen seeds, such as another bot's).
    fn set_seed(&mut self, i: usize, seed: &str) -> PyResult<()> {
        let s = bm_rng::normalize_seed(seed)
            .ok_or_else(|| PyValueError::new_err("not a valid seed"))?;
        self.envs
            .get_mut(i)
            .ok_or_else(|| PyValueError::new_err("no such run"))?
            .start(&s);
        Ok(())
    }

    /// Each run's seed (to replay a run with `Game`).
    fn seeds(&self) -> Vec<String> {
        self.envs.iter().map(|e| e.run.cfg.seed.clone()).collect()
    }

    /// Which move kinds each run allows now (uint8, n x N_MOVE_KINDS).
    fn legal_kinds_into(&self, py: Python<'_>, out: &Bound<'_, PyAny>) -> PyResult<()> {
        let n = self.envs.len();
        let buf = buffer::<u8>(out, n * N_MOVE_KINDS, "out")?;
        let v: Vec<u8> = self
            .envs
            .iter()
            .flat_map(|e| e.learner_kinds().map(u8::from))
            .collect();
        buf.copy_from_slice(py, &v)
    }

    /// A random legal move for every run (for baselines and benchmarks).
    /// The teacher's move for every run now in a round (S, lab #38: the exchange evaluation, the network in the shops
    /// and the engine's play in the rounds): writes kinds and args, and `in_round` (uint8) 1 where a move was made.
    fn round_moves_into(
        &mut self,
        py: Python<'_>,
        kinds: &Bound<'_, PyAny>,
        args: &Bound<'_, PyAny>,
        in_round: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let n = self.envs.len();
        let (envs, pool) = (&self.envs, &self.pool);
        let moves: Vec<Option<(MoveKind, u64)>> = py.detach(|| {
            pool.install(|| {
                envs.par_iter()
                    .enumerate()
                    .map(|(i, e)| {
                        (e.run.phase == Phase::Round).then(|| {
                            // The teacher's memory is a thread's, made for one run at a time; here runs share
                            // threads, so it starts fresh for each move (it plans again from the position).
                            bm_core::teacher::new_run();
                            bm_core::teacher::teacher_move(
                                &e.run,
                                (i as u64) << 20 ^ e.log.len() as u64,
                            )
                        })
                    })
                    .collect()
            })
        });
        buffer::<i64>(kinds, n, "kinds")?.copy_from_slice(
            py,
            &moves
                .iter()
                .map(|m| m.map_or(0, |m| m.0 as i64))
                .collect::<Vec<_>>(),
        )?;
        buffer::<u64>(args, n, "args")?.copy_from_slice(
            py,
            &moves
                .iter()
                .map(|m| m.map_or(0, |m| m.1))
                .collect::<Vec<_>>(),
        )?;
        buffer::<u8>(in_round, n, "in_round")?.copy_from_slice(
            py,
            &moves
                .iter()
                .map(|m| u8::from(m.is_some()))
                .collect::<Vec<_>>(),
        )
    }

    /// The teacher's move for every run NOT in a round (shop, pack, blind select): mirror of `round_moves_into`
    /// for full 4-way Round-vs-Shop bottleneck decomposition.
    fn shop_moves_into(
        &mut self,
        py: Python<'_>,
        kinds: &Bound<'_, PyAny>,
        args: &Bound<'_, PyAny>,
        in_shop: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let n = self.envs.len();
        let (envs, pool) = (&self.envs, &self.pool);
        let moves: Vec<Option<(MoveKind, u64)>> = py.detach(|| {
            pool.install(|| {
                envs.par_iter()
                    .enumerate()
                    .map(|(i, e)| {
                        (e.run.phase != Phase::Round
                            && e.run.phase != Phase::GameOver
                            && !e.run.won)
                            .then(|| {
                                bm_core::teacher::new_run();
                                bm_core::teacher::teacher_move(
                                    &e.run,
                                    (i as u64) << 20 ^ e.log.len() as u64,
                                )
                            })
                    })
                    .collect()
            })
        });
        buffer::<i64>(kinds, n, "kinds")?.copy_from_slice(
            py,
            &moves
                .iter()
                .map(|m| m.map_or(0, |m| m.0 as i64))
                .collect::<Vec<_>>(),
        )?;
        buffer::<u64>(args, n, "args")?.copy_from_slice(
            py,
            &moves
                .iter()
                .map(|m| m.map_or(0, |m| m.1))
                .collect::<Vec<_>>(),
        )?;
        buffer::<u8>(in_shop, n, "in_shop")?.copy_from_slice(
            py,
            &moves
                .iter()
                .map(|m| u8::from(m.is_some()))
                .collect::<Vec<_>>(),
        )
    }

    fn random_moves_into(
        &mut self,
        py: Python<'_>,
        kinds: &Bound<'_, PyAny>,
        args: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let n = self.envs.len();
        let (envs, rngs, pool) = (&self.envs, &mut self.rngs, &self.pool);
        let moves: Vec<(MoveKind, u64)> = py.detach(|| {
            pool.install(|| {
                envs.par_iter()
                    .zip(rngs.par_iter_mut())
                    .map(|(e, r)| random_move(&e.run, r))
                    .collect()
            })
        });
        buffer::<i64>(kinds, n, "kinds")?
            .copy_from_slice(py, &moves.iter().map(|m| m.0 as i64).collect::<Vec<_>>())?;
        buffer::<u64>(args, n, "args")?
            .copy_from_slice(py, &moves.iter().map(|m| m.1).collect::<Vec<_>>())
    }

    /// Each run's shop now (float64, n x 4): in a shop (1/0), money, the reroll's price, the first voucher's price
    /// (-1 when none). For S's spend test (lab #38: the learner hoards money); reads only, changes nothing.
    fn shop_into(&self, py: Python<'_>, out: &Bound<'_, PyAny>) -> PyResult<()> {
        let n = self.envs.len();
        let mut v = Vec::with_capacity(n * 4);
        for e in &self.envs {
            let r = &e.run;
            let open = r.phase == bm_core::state::Phase::Shop && r.shop.is_some();
            let voucher = r
                .shop
                .as_ref()
                .and_then(|s| s.vouchers.first())
                .map_or(-1.0, |x| x.cost as f64);
            v.extend_from_slice(&[
                f64::from(u8::from(open)),
                r.money as f64,
                r.reroll_cost as f64,
                voucher,
            ]);
        }
        buffer::<f64>(out, n * 4, "out")?.copy_from_slice(py, &v)
    }

    /// Hand sizes now (int32, n).
    fn hand_len_into(&self, py: Python<'_>, out: &Bound<'_, PyAny>) -> PyResult<()> {
        let n = self.envs.len();
        let v: Vec<i32> = self.envs.iter().map(|e| e.run.hand.len() as i32).collect();
        buffer::<i32>(out, n, "out")?.copy_from_slice(py, &v)
    }

    /// What run `i` shows on screen, as a dict (for viewers and debugging).
    fn screen<'py>(&self, py: Python<'py>, i: usize) -> PyResult<Bound<'py, PyDict>> {
        let e = self
            .envs
            .get(i)
            .ok_or_else(|| PyValueError::new_err("no such run"))?;
        let s = screen(&e.run);
        let d = PyDict::new(py);
        d.set_item("phase", format!("{:?}", s.phase))?;
        d.set_item("ante", s.ante)?;
        d.set_item("round", s.round)?;
        d.set_item("money", s.money)?;
        d.set_item("hands_left", s.hands_left)?;
        d.set_item("discards_left", s.discards_left)?;
        d.set_item("round_chips", s.round_chips)?;
        d.set_item("blind", s.blind.map(|b| (format!("{:?}", b.0), b.1)))?;
        d.set_item("boss", s.boss.name())?;
        d.set_item("tags_offered", s.tags_offered.map(|t| t.name()).to_vec())?;
        let hand: Vec<String> = e
            .run
            .hand
            .iter()
            .map(|&id| {
                let c = e.run.card(id);
                if c.face_down {
                    "??".to_string()
                } else {
                    c.to_string()
                }
            })
            .collect();
        d.set_item("hand", hand)?;
        let jokers: Vec<String> = s
            .jokers
            .iter()
            .map(|j| j.kind.map_or("??", |k| k.name()).to_string())
            .collect();
        d.set_item("jokers", jokers)?;
        d.set_item("deck_left", s.deck_left)?;
        Ok(d)
    }

    /// Current phase code of each env (uint8, n): 0 BlindSelect, 1 Round, 2 RoundEval, 3 Shop, 4 Pack, 5 GameOver.
    fn phases_into(&self, py: Python<'_>, out: &Bound<'_, PyAny>) -> PyResult<()> {
        let v: Vec<u8> = self.envs.iter().map(|e| phase_code(e.run.phase)).collect();
        buffer::<u8>(out, self.envs.len(), "out")?.copy_from_slice(py, &v)
    }

    /// Current ante of each env (int32, n).
    fn antes_into(&self, py: Python<'_>, out: &Bound<'_, PyAny>) -> PyResult<()> {
        let v: Vec<i32> = self.envs.iter().map(|e| e.run.ante).collect();
        buffer::<i32>(out, self.envs.len(), "out")?.copy_from_slice(py, &v)
    }

    /// Encode observations for `indices` in parallel straight into `out` (float32, len(indices) x POLICY_OBS_LEN).
    fn obs_into_subset(
        &self,
        py: Python<'_>,
        indices: Vec<usize>,
        out: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let m = indices.len();
        for &idx in &indices {
            if idx >= self.envs.len() {
                return Err(PyValueError::new_err("index out of range"));
            }
        }
        let buf = buffer::<f32>(out, m * POLICY_OBS_LEN, "out")?;
        if buf.readonly() {
            return Err(PyValueError::new_err("out: the array must be writable"));
        }
        let ptr = buf.buf_ptr() as usize;
        let (envs, pool) = (&self.envs, &self.pool);
        py.detach(|| {
            pool.install(|| {
                let dst =
                    unsafe { std::slice::from_raw_parts_mut(ptr as *mut f32, m * POLICY_OBS_LEN) };
                dst.par_chunks_mut(POLICY_OBS_LEN)
                    .zip(indices.par_iter())
                    .for_each_init(
                        || Vec::with_capacity(POLICY_OBS_LEN),
                        |v, (o, &idx)| {
                            v.clear();
                            envs[idx].observe(v);
                            o.copy_from_slice(v);
                        },
                    )
            })
        });
        drop(buf);
        Ok(())
    }

    /// Legal learner kinds for `indices` into `out` (uint8, len(indices) x N_MOVE_KINDS).
    fn legal_kinds_into_subset(
        &self,
        py: Python<'_>,
        indices: Vec<usize>,
        out: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let m = indices.len();
        for &idx in &indices {
            if idx >= self.envs.len() {
                return Err(PyValueError::new_err("index out of range"));
            }
        }
        let buf = buffer::<u8>(out, m * N_MOVE_KINDS, "out")?;
        let v: Vec<u8> = indices
            .iter()
            .flat_map(|&idx| self.envs[idx].learner_kinds().map(u8::from))
            .collect();
        buf.copy_from_slice(py, &v)
    }

    /// Step only `indices` in parallel, leaving all other envs untouched (synchronizes search batches!).
    #[allow(clippy::too_many_arguments)]
    fn step_subset(
        &mut self,
        py: Python<'_>,
        indices: Vec<usize>,
        kinds: &Bound<'_, PyAny>,
        args: &Bound<'_, PyAny>,
        done: &Bound<'_, PyAny>,
        won: &Bound<'_, PyAny>,
        refused: &Bound<'_, PyAny>,
        ante: &Bound<'_, PyAny>,
        cleared: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let m = indices.len();
        let k: Vec<i64> = buffer::<i64>(kinds, m, "kinds")?.to_vec(py)?;
        let a: Vec<u64> = buffer::<u64>(args, m, "args")?.to_vec(py)?;
        let n = self.envs.len();
        let mut moves: Vec<Option<(i64, u64)>> = vec![None; n];
        for (j, &idx) in indices.iter().enumerate() {
            if idx >= n {
                return Err(PyValueError::new_err("index out of range"));
            }
            moves[idx] = Some((k[j], a[j]));
        }
        let (envs, pool) = (&mut self.envs, &self.pool);
        let infos: Vec<Option<bm_core::env::StepInfo>> = py.detach(|| {
            pool.install(|| {
                envs.par_iter_mut()
                    .zip(moves.par_iter())
                    .map(|(e, mv)| mv.map(|(ki, ai)| e.step(ki, ai)))
                    .collect()
            })
        });
        let mut d_out = Vec::with_capacity(m);
        let mut w_out = Vec::with_capacity(m);
        let mut r_out = Vec::with_capacity(m);
        let mut a_out = Vec::with_capacity(m);
        let mut c_out = Vec::with_capacity(m);
        for &idx in &indices {
            let info = infos[idx].unwrap_or_default();
            d_out.push(info.done as u8);
            w_out.push(info.won as u8);
            r_out.push(info.refused as u8);
            a_out.push(info.ante);
            c_out.push(info.cleared as u8);
        }
        buffer::<u8>(done, m, "done")?.copy_from_slice(py, &d_out)?;
        buffer::<u8>(won, m, "won")?.copy_from_slice(py, &w_out)?;
        buffer::<u8>(refused, m, "refused")?.copy_from_slice(py, &r_out)?;
        buffer::<i32>(ante, m, "ante")?.copy_from_slice(py, &a_out)?;
        buffer::<u8>(cleared, m, "cleared")?.copy_from_slice(py, &c_out)?;
        Ok(())
    }

    /// Enumerate all legal macro actions `(kind, arg, needs_hand_cards)` for each env index in `indices`
    /// (BlindSelect, Shop, Pack). Returns an empty vec for Round/RoundEval/GameOver.
    fn macro_candidates(&self, indices: Vec<usize>) -> PyResult<Vec<Vec<(i64, u64, bool)>>> {
        let mut out = Vec::with_capacity(indices.len());
        for idx in indices {
            let e = self
                .envs
                .get(idx)
                .ok_or_else(|| PyValueError::new_err("no such run"))?;
            let run = &e.run;
            let mut cands = Vec::new();
            match run.phase {
                Phase::BlindSelect => {
                    cands.push((MoveKind::SelectBlind as i64, 0, false));
                    if e.skips && run.on_deck() != BlindSlot::Boss {
                        cands.push((MoveKind::SkipBlind as i64, 0, false));
                    }
                    if e.full_actions && run.can_reroll_boss() {
                        cands.push((MoveKind::RerollBoss as i64, 0, false));
                    }
                }
                Phase::Shop => {
                    cands.push((MoveKind::LeaveShop as i64, 0, false));
                    if run.reroll_cost == 0 || run.spendable() - run.reroll_cost >= 0 {
                        cands.push((MoveKind::Reroll as i64, 0, false));
                    }
                    if let Some(shop) = run.shop.as_ref() {
                        for (i, r) in shop.row.iter().enumerate() {
                            if run.can_buy_slot(r)
                                || (e.auto && bm_core::learner::can_swap_buy_joker(run, r))
                            {
                                cands.push((MoveKind::Buy as i64, i as u64, false));
                            }
                            if e.full_actions {
                                if let RowItem::Consumable(c) = &r.item {
                                    if run.can_afford(r.cost)
                                        && run.can_use_consumable(
                                            c,
                                            &[],
                                            bm_core::consumables::UseFrom::Shop,
                                        )
                                    {
                                        cands.push((MoveKind::BuyAndUse as i64, i as u64, false));
                                    }
                                }
                            }
                        }
                        for (i, b) in shop.boosters.iter().enumerate() {
                            if b.as_ref().is_some_and(|b| run.can_afford(b.cost)) {
                                cands.push((MoveKind::OpenBooster as i64, i as u64, false));
                            }
                        }
                        for (i, v) in shop.vouchers.iter().enumerate() {
                            if v.cost <= run.spendable() {
                                cands.push((MoveKind::RedeemVoucher as i64, i as u64, false));
                            }
                        }
                    }
                    for (i, c) in run.consumables.iter().enumerate() {
                        if run.can_use_consumable(c, &[], bm_core::consumables::UseFrom::Slots) {
                            cands.push((MoveKind::UseConsumable as i64, i as u64, false));
                        }
                        cands.push((MoveKind::SellConsumable as i64, i as u64, false));
                    }
                    for (i, j) in run.jokers.iter().enumerate() {
                        if !j.eternal {
                            cands.push((MoveKind::SellJoker as i64, i as u64, false));
                        }
                    }
                }
                Phase::Pack => {
                    cands.push((MoveKind::PackSkip as i64, 0, false));
                    if let Some(pack) = run.pack.as_ref() {
                        let mut has_pack_joker = false;
                        for (i, c) in pack.cards.iter().enumerate() {
                            if matches!(c, PackCard::Joker(_)) {
                                has_pack_joker = true;
                            }
                            if run.can_choose_pack_card(c)
                                || (e.auto && bm_core::learner::can_swap_pack_joker(run, c))
                            {
                                let needs_cards = matches!(
                                    c,
                                    PackCard::Consumable(cons) if cons.kind.selection_limits().is_some()
                                );
                                cands.push((MoveKind::PackChoose as i64, i as u64, needs_cards));
                            }
                        }
                        if has_pack_joker && (run.jokers.len() as i32) >= run.joker_slots {
                            for (i, j) in run.jokers.iter().enumerate() {
                                if !j.eternal {
                                    cands.push((MoveKind::SellJoker as i64, i as u64, false));
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
            out.push(cands);
        }
        Ok(out)
    }

    /// The end of a round, searched wide (`bm_core::round_solver`): for each env index and the move `(kind, arg)` its
    /// policy would make, `(verdict, kind, arg, before, after)`, where verdict 0 is outside (not a play or discard
    /// with at most `max_hands` hands left), 1 sure already, 2 kept, 3 changed, and before/after are the chances of
    /// beating the blind on the same fair copies.
    fn solve_rounds(
        &self,
        py: Python<'_>,
        env_indices: Vec<usize>,
        kinds: Vec<i64>,
        args: Vec<u64>,
        max_hands: i64,
    ) -> PyResult<Vec<(u8, i64, u64, f64, f64)>> {
        use bm_core::round_solver::{solve, Verdict};
        let n = env_indices.len();
        if kinds.len() != n || args.len() != n {
            return Err(PyValueError::new_err(
                "env_indices, kinds, args must have equal length",
            ));
        }
        if env_indices.iter().any(|&i| i >= self.envs.len()) {
            return Err(PyValueError::new_err("env_index out of range"));
        }
        let envs = &self.envs;
        let pool = self.pool.clone();
        Ok(py.detach(|| {
            pool.install(|| {
                (0..n)
                    .into_par_iter()
                    .with_max_len(1)
                    .map(|b| {
                        let Some(k) = MoveKind::from_index(kinds[b]) else {
                            return (0, kinds[b], args[b], 0.0, 0.0);
                        };
                        let s = solve(&envs[env_indices[b]].run, (k, args[b]), max_hands);
                        let verdict = match s.verdict {
                            Verdict::Outside => 0,
                            Verdict::Sure => 1,
                            Verdict::Kept => 2,
                            Verdict::Changed => 3,
                        };
                        (verdict, s.mv.0 as i64, s.mv.1, s.before, s.after)
                    })
                    .collect()
            })
        }))
    }

    fn solve_rounds_fast(
        &self,
        py: Python<'_>,
        env_indices: Vec<usize>,
        kinds: Vec<i64>,
        args: Vec<u64>,
        max_hands: i64,
    ) -> PyResult<Vec<(u8, i64, u64, f64, f64)>> {
        use bm_core::round_solver::{solve_fast, Verdict};
        let n = env_indices.len();
        if kinds.len() != n || args.len() != n {
            return Err(PyValueError::new_err(
                "env_indices, kinds, args must have equal length",
            ));
        }
        if env_indices.iter().any(|&i| i >= self.envs.len()) {
            return Err(PyValueError::new_err("env_index out of range"));
        }
        let envs = &self.envs;
        let pool = self.pool.clone();
        Ok(py.detach(|| {
            pool.install(|| {
                (0..n)
                    .into_par_iter()
                    .with_max_len(1)
                    .map(|b| {
                        let Some(k) = MoveKind::from_index(kinds[b]) else {
                            return (0, kinds[b], args[b], 0.0, 0.0);
                        };
                        let s = solve_fast(&envs[env_indices[b]].run, (k, args[b]), max_hands);
                        let verdict = match s.verdict {
                            Verdict::Outside => 0,
                            Verdict::Sure => 1,
                            Verdict::Kept => 2,
                            Verdict::Changed => 3,
                        };
                        (verdict, s.mv.0 as i64, s.mv.1, s.before, s.after)
                    })
                    .collect()
            })
        }))
    }

    /// Fork `M` 100% fair-play copies (`bm_core::observe::fair_copy`) in parallel, apply each branch's
    /// first move `(kind, arg)` + `auto_steps`, and return a non-resetting `RolloutPool` for batched search.
    fn fork_fair(
        &self,
        py: Python<'_>,
        env_indices: Vec<usize>,
        kinds: Vec<i64>,
        args: Vec<u64>,
        salts: Vec<u64>,
    ) -> PyResult<RolloutPool> {
        let m = env_indices.len();
        if kinds.len() != m || args.len() != m || salts.len() != m {
            return Err(PyValueError::new_err(
                "env_indices, kinds, args, salts must have equal length",
            ));
        }
        for &idx in &env_indices {
            if idx >= self.envs.len() {
                return Err(PyValueError::new_err("env_index out of range"));
            }
        }
        let envs = &self.envs;
        let pool = self.pool.clone();
        let slots: Vec<RolloutSlot> = py.detach(|| {
            pool.install(|| {
                (0..m)
                    .into_par_iter()
                    .map(|b| {
                        let src = &envs[env_indices[b]];
                        // Fair-copy BEFORE applying the candidate action so stochastic moves (OpenBooster,
                        // Reroll, SkipBlind tags, RerollBoss, Wheel/Judgement) never peek at the real seed.
                        let mut slot = RolloutSlot {
                            run: bm_core::observe::fair_copy(&src.run, salts[b]),
                            high: src.high,
                            skips: src.skips,
                            full_actions: src.full_actions,
                            discards: src.discards,
                            blinds_cleared: 0,
                            done: false,
                            won: false,
                            refused: false,
                        };
                        slot.apply_step(kinds[b], args[b], false);
                        slot
                    })
                    .collect()
            })
        });
        Ok(RolloutPool { slots, pool })
    }
}

fn phase_code(p: Phase) -> u8 {
    match p {
        Phase::BlindSelect => 0,
        Phase::Round => 1,
        Phase::RoundEval => 2,
        Phase::Shop => 3,
        Phase::Pack => 4,
        Phase::GameOver => 5,
    }
}

#[derive(Clone)]
struct RolloutSlot {
    run: Run,
    high: i32,
    skips: bool,
    full_actions: bool,
    discards: bool,
    blinds_cleared: i32,
    done: bool,
    won: bool,
    refused: bool,
}

impl RolloutSlot {
    fn auto_steps(&mut self) {
        let mut made = 0;
        while made < 32 && self.run.phase != Phase::GameOver && !self.run.won {
            let Some((kind, arg)) =
                next_auto_move_full(&self.run, self.skips, self.full_actions)
            else {
                break;
            };
            if apply(&mut self.run, kind, arg).is_err() {
                break;
            }
            made += 1;
        }
        self.high = self.high.max(position(&self.run));
        self.won = self.run.won;
        self.done = self.won || self.run.phase == Phase::GameOver;
    }

    fn apply_step(&mut self, kind: i64, arg: u64, fallback_on_refuse: bool) {
        if self.done {
            return;
        }
        let in_round = self.run.phase == Phase::Round;
        let ok = if let Some(action) = bm_core::env::Action::from_raw(kind, arg) {
            let action = bm_core::env::run_auto_premoves(&mut self.run, action, |r, mk, ma| {
                apply(r, mk, ma).is_ok()
            });
            let restore = bm_core::env::needs_restore(&self.run, action);
            let (k, a) = action.to_raw();
            let applied = apply(&mut self.run, k, a).is_ok();
            if applied && restore {
                bm_core::env::restore_order(&mut self.run, |r, k, a| apply(r, k, a).is_ok());
            }
            applied
        } else {
            false
        };
        if !ok {
            self.refused = true;
            if fallback_on_refuse {
                let (sk, sa) = safe_move(&self.run);
                let _ = apply(&mut self.run, sk, sa);
            }
        }
        let won = self.run.won;
        if in_round && (won || self.run.phase == Phase::RoundEval) {
            self.blinds_cleared += 1;
        }
        self.high = self.high.max(position(&self.run));
        self.won = won;
        self.done = won || self.run.phase == Phase::GameOver;
        if !self.done {
            self.auto_steps();
        }
    }
}

/// A batch of fair-copy non-resetting runs for fast GPU-batched lookahead search.
#[pyclass(module = "balatro_meta._engine")]
struct RolloutPool {
    slots: Vec<RolloutSlot>,
    pool: std::sync::Arc<rayon::ThreadPool>,
}

#[pymethods]
impl RolloutPool {
    #[getter]
    fn n(&self) -> usize {
        self.slots.len()
    }

    /// Clone a list of slot indices in parallel and immediately apply `(kinds[i], args[i])` to each clone.
    /// Enables true stochastic Expectimax / MCTS branching after ANY move (OpenBooster, Reroll, Play, Discard, Shop).
    fn clone_and_step(
        &self,
        py: Python<'_>,
        indices: Vec<usize>,
        kinds: &Bound<'_, PyAny>,
        args: &Bound<'_, PyAny>,
    ) -> PyResult<RolloutPool> {
        let m = indices.len();
        let n = self.slots.len();
        for &idx in &indices {
            if idx >= n {
                return Err(PyValueError::new_err(format!("slot index {idx} out of range (n={n})")));
            }
        }
        let k_vec = buffer::<i64>(kinds, m, "kinds")?.to_vec(py)?;
        let a_vec = buffer::<u64>(args, m, "args")?.to_vec(py)?;
        let src = &self.slots;
        let pool = std::sync::Arc::clone(&self.pool);
        let slots = py.detach(|| {
            pool.install(|| {
                indices
                    .par_iter()
                    .enumerate()
                    .map(|(i, &idx)| {
                        let mut s = src[idx].clone();
                        s.refused = false;
                        s.apply_step(k_vec[i], a_vec[i], false);
                        s
                    })
                    .collect::<Vec<_>>()
            })
        });
        Ok(RolloutPool { slots, pool })
    }

    /// Write status arrays for all `n` slots: done/won/phase/refused (uint8), ante/pos/blinds_cleared (int32).
    #[allow(clippy::too_many_arguments)]
    fn status_into(
        &self,
        py: Python<'_>,
        done: &Bound<'_, PyAny>,
        won: &Bound<'_, PyAny>,
        phase: &Bound<'_, PyAny>,
        ante: &Bound<'_, PyAny>,
        pos: &Bound<'_, PyAny>,
        blinds_cleared: &Bound<'_, PyAny>,
        refused: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let n = self.slots.len();
        buffer::<u8>(done, n, "done")?
            .copy_from_slice(py, &self.slots.iter().map(|s| s.done as u8).collect::<Vec<_>>())?;
        buffer::<u8>(won, n, "won")?
            .copy_from_slice(py, &self.slots.iter().map(|s| s.won as u8).collect::<Vec<_>>())?;
        buffer::<u8>(phase, n, "phase")?.copy_from_slice(
            py,
            &self
                .slots
                .iter()
                .map(|s| phase_code(s.run.phase))
                .collect::<Vec<_>>(),
        )?;
        buffer::<i32>(ante, n, "ante")?
            .copy_from_slice(py, &self.slots.iter().map(|s| s.run.ante).collect::<Vec<_>>())?;
        buffer::<i32>(pos, n, "pos")?.copy_from_slice(
            py,
            &self
                .slots
                .iter()
                .map(|s| position(&s.run))
                .collect::<Vec<_>>(),
        )?;
        buffer::<i32>(blinds_cleared, n, "blinds_cleared")?.copy_from_slice(
            py,
            &self
                .slots
                .iter()
                .map(|s| s.blinds_cleared)
                .collect::<Vec<_>>(),
        )?;
        buffer::<u8>(refused, n, "refused")?.copy_from_slice(
            py,
            &self
                .slots
                .iter()
                .map(|s| s.refused as u8)
                .collect::<Vec<_>>(),
        )?;
        Ok(())
    }

    /// Encode observations for `active_idx` in parallel straight into `out` (float32, len(active_idx) x POLICY_OBS_LEN).
    fn obs_into_active(
        &self,
        py: Python<'_>,
        active_idx: Vec<usize>,
        out: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let m = active_idx.len();
        for &idx in &active_idx {
            if idx >= self.slots.len() {
                return Err(PyValueError::new_err("active_idx out of range"));
            }
        }
        let buf = buffer::<f32>(out, m * POLICY_OBS_LEN, "out")?;
        if buf.readonly() {
            return Err(PyValueError::new_err("out: the array must be writable"));
        }
        let ptr = buf.buf_ptr() as usize;
        let (slots, pool) = (&self.slots, &self.pool);
        py.detach(|| {
            pool.install(|| {
                let dst =
                    unsafe { std::slice::from_raw_parts_mut(ptr as *mut f32, m * POLICY_OBS_LEN) };
                dst.par_chunks_mut(POLICY_OBS_LEN)
                    .zip(active_idx.par_iter())
                    .for_each_init(
                        || Vec::with_capacity(POLICY_OBS_LEN),
                        |v, (o, &idx)| {
                            let s = &slots[idx];
                            v.clear();
                            observe_run(&s.run, s.high, s.discards, v);
                            o.copy_from_slice(v);
                        },
                    )
            })
        });
        drop(buf);
        Ok(())
    }

    /// Legal learner kinds for `active_idx` into `out` (uint8, len(active_idx) x N_MOVE_KINDS).
    fn legal_kinds_into_active(
        &self,
        py: Python<'_>,
        active_idx: Vec<usize>,
        out: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let m = active_idx.len();
        for &idx in &active_idx {
            if idx >= self.slots.len() {
                return Err(PyValueError::new_err("active_idx out of range"));
            }
        }
        let buf = buffer::<u8>(out, m * N_MOVE_KINDS, "out")?;
        let v: Vec<u8> = active_idx
            .iter()
            .flat_map(|&idx| {
                let s = &self.slots[idx];
                learner_kinds_full(&s.run, true, s.skips, s.full_actions).map(u8::from)
            })
            .collect();
        buf.copy_from_slice(py, &v)
    }

    /// Step only `active_idx` slots in parallel with `(kinds, args)` (falling back to `safe_move` on refusal).
    fn step_active(
        &mut self,
        py: Python<'_>,
        active_idx: Vec<usize>,
        kinds: &Bound<'_, PyAny>,
        args: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let m = active_idx.len();
        let k: Vec<i64> = buffer::<i64>(kinds, m, "kinds")?.to_vec(py)?;
        let a: Vec<u64> = buffer::<u64>(args, m, "args")?.to_vec(py)?;
        let n = self.slots.len();
        let mut moves: Vec<Option<(i64, u64)>> = vec![None; n];
        for (j, &idx) in active_idx.iter().enumerate() {
            if idx >= n {
                return Err(PyValueError::new_err("active_idx out of range"));
            }
            moves[idx] = Some((k[j], a[j]));
        }
        let (slots, pool) = (&mut self.slots, &self.pool);
        py.detach(|| {
            pool.install(|| {
                slots
                    .par_iter_mut()
                    .zip(moves.par_iter())
                    .for_each(|(slot, mv)| {
                        if let Some(&(kind, arg)) = mv.as_ref() {
                            slot.apply_step(kind, arg, true);
                        }
                    });
            })
        });
        Ok(())
    }
}

fn end_dict<'py>(py: Python<'py>, end: &RunEnd) -> PyResult<Bound<'py, PyDict>> {
    let t = &end.tally;
    let d = PyDict::new(py);
    d.set_item("won", end.won)?;
    d.set_item("ante", end.ante)?;
    d.set_item("lost_to", end.lost_to)?;
    d.set_item("money", end.money)?;
    d.set_item(
        "held",
        end.held.iter().map(|k| k.name()).collect::<Vec<_>>(),
    )?;
    d.set_item(
        "bought",
        t.bought.iter().map(|k| k.name()).collect::<Vec<_>>(),
    )?;
    d.set_item("moves", t.moves)?;
    d.set_item("refused", t.refused)?;
    d.set_item("rerolls", t.rerolls)?;
    d.set_item("skips", t.skips)?;
    d.set_item("packs", t.packs)?;
    d.set_item("vouchers", t.vouchers)?;
    d.set_item("blinds_beaten", t.blinds_beaten)?;
    d.set_item("hands", t.hands.to_vec())?;
    d.set_item("best_hand", t.best_hand)?;
    d.set_item("bosses", t.bosses.clone())?;
    d.set_item(
        "shops",
        t.shops.iter().map(|x| x.to_vec()).collect::<Vec<_>>(),
    )?;
    d.set_item("order", t.order.to_vec())?;
    d.set_item("money_earned", t.money_earned)?;
    d.set_item("money_spent", t.money_spent)?;
    d.set_item("planets_used", t.planets_used)?;
    d.set_item("tarots_used", t.tarots_used)?;
    d.set_item("spectrals_used", t.spectrals_used)?;
    d.set_item("jokers_sold", t.jokers_sold)?;
    d.set_item("eternals_bought", t.eternals_bought)?;
    d.set_item("perishables_bought", t.perishables_bought)?;
    d.set_item("rentals_bought", t.rentals_bought)?;
    d.set_item("deck_size", end.deck_size)?;
    d.set_item("enhanced_cards", end.enhanced_cards)?;
    d.set_item("edition_cards", end.edition_cards)?;
    d.set_item("seal_cards", end.seal_cards)?;
    d.set_item("hand_levels_gained", end.hand_levels_gained)?;
    d.set_item("max_hand_level", end.max_hand_level)?;
    d.set_item(
        "held_stacks",
        end.held_stacks
            .iter()
            .map(|&(k, ch, mu, xm, r)| (k.name(), ch, mu, xm, r))
            .collect::<Vec<_>>(),
    )?;
    d.set_item(
        "jokers_offered",
        t.jokers_offered.iter().map(|k| k.name()).collect::<Vec<_>>(),
    )?;
    d.set_item(
        "vouchers_offered",
        t.vouchers_offered.iter().map(|v| v.name()).collect::<Vec<_>>(),
    )?;
    d.set_item(
        "vouchers_bought",
        t.vouchers_bought.iter().map(|v| v.name()).collect::<Vec<_>>(),
    )?;
    d.set_item("consumables_sold", t.consumables_sold)?;
    d.set_item("consumables_used_in_pack", t.consumables_used_in_pack)?;
    d.set_item(
        "consumables_used",
        t.consumables_used.iter().map(|c| c.name()).collect::<Vec<_>>(),
    )?;
    d.set_item(
        "consumables_sold_kinds",
        t.consumables_sold_kinds.iter().map(|c| c.name()).collect::<Vec<_>>(),
    )?;
    d.set_item(
        "unused_consumables",
        end.unused_consumables.iter().map(|c| c.name()).collect::<Vec<_>>(),
    )?;
    d.set_item("packs_opened_by_kind", t.packs_opened_by_kind.to_vec())?;
    d.set_item("packs_skipped_no_red_card", t.packs_skipped_no_red_card.to_vec())?;
    d.set_item("packs_skipped_red_card", t.packs_skipped_red_card.to_vec())?;
    d.set_item(
        "tags_offered",
        bm_core::tags::TagKind::ALL
            .iter()
            .filter_map(|&tk| {
                let n = t.tags_offered[tk.index()];
                (n > 0).then_some((tk.name(), n))
            })
            .collect::<Vec<_>>(),
    )?;
    d.set_item(
        "tags_skipped",
        bm_core::tags::TagKind::ALL
            .iter()
            .filter_map(|&tk| {
                let n = t.tags_skipped[tk.index()];
                (n > 0).then_some((tk.name(), n))
            })
            .collect::<Vec<_>>(),
    )?;
    d.set_item("seals", t.seals.to_vec())?;
    d.set_item("joker_diag", t.joker_diag.to_vec())?;
    Ok(d)
}

fn enh_name(e: Enhancement) -> Option<&'static str> {
    Some(match e {
        Enhancement::None => return None,
        Enhancement::Bonus => "BONUS",
        Enhancement::Mult => "MULT",
        Enhancement::Wild => "WILD",
        Enhancement::Glass => "GLASS",
        Enhancement::Steel => "STEEL",
        Enhancement::Stone => "STONE",
        Enhancement::Gold => "GOLD",
        Enhancement::Lucky => "LUCKY",
    })
}

fn edition_name(e: Edition) -> Option<&'static str> {
    Some(match e {
        Edition::None => return None,
        Edition::Foil => "FOIL",
        Edition::Holographic => "HOLO",
        Edition::Polychrome => "POLYCHROME",
        Edition::Negative => "NEGATIVE",
    })
}

fn seal_name(s: Seal) -> Option<&'static str> {
    Some(match s {
        Seal::None => return None,
        Seal::Gold => "GOLD",
        Seal::Red => "RED",
        Seal::Blue => "BLUE",
        Seal::Purple => "PURPLE",
    })
}

fn state_name(p: Phase) -> &'static str {
    match p {
        Phase::BlindSelect => "BLIND_SELECT",
        Phase::Round => "SELECTING_HAND",
        Phase::RoundEval => "ROUND_EVAL",
        Phase::Shop => "SHOP",
        Phase::Pack => "SMODS_BOOSTER_OPENED",
        Phase::GameOver => "GAME_OVER",
    }
}

fn slot_name(s: SlotState) -> &'static str {
    match s {
        SlotState::Upcoming => "UPCOMING",
        SlotState::Select => "SELECT",
        SlotState::Current => "CURRENT",
        SlotState::Defeated => "DEFEATED",
        SlotState::Skipped => "SKIPPED",
    }
}

/// One run, for replays and viewers: every move is recorded, and `view()`
/// gives the full state in the same terms the real game reports.
#[pyclass(module = "balatro_meta._engine")]
struct Game {
    run: Run,
    moves: Vec<(i64, u64)>,
}

#[pymethods]
impl Game {
    #[new]
    #[pyo3(signature = (seed, stake = 1))]
    fn new(seed: &str, stake: u8) -> PyResult<Self> {
        let s = bm_rng::normalize_seed(seed)
            .ok_or_else(|| PyValueError::new_err("not a valid seed"))?;
        let mut cfg = RunConfig::new(&s);
        cfg.stake = stake;
        Ok(Game {
            run: Run::new(cfg),
            moves: Vec::new(),
        })
    }

    #[getter]
    fn seed(&self) -> String {
        self.run.cfg.seed.clone()
    }

    #[getter]
    fn moves(&self) -> Vec<(i64, u64)> {
        self.moves.clone()
    }

    /// The stake the run is played at (1 White ... 8 Gold).
    #[getter]
    fn stake(&self) -> u8 {
        self.run.cfg.stake
    }

    #[getter]
    fn over(&self) -> bool {
        self.run.phase == Phase::GameOver || self.run.won
    }

    /// An independent copy (the run and its moves so far), for trying moves out.
    fn copy(&self) -> Game {
        Game {
            run: self.run.clone(),
            moves: self.moves.clone(),
        }
    }

    /// A 100% fair-play copy with all hidden state (undrawn deck order, face-down cards/jokers, future RNG streams,
    /// unseen shop vouchers) resampled from `salt`. Use this for any lookahead or search.
    #[pyo3(signature = (salt = 0))]
    fn fair_copy(&self, salt: u64) -> Game {
        Game {
            run: bm_core::observe::fair_copy(&self.run, salt),
            moves: self.moves.clone(),
        }
    }

    /// Current blind-progress index (`bm_core::env::position`, 0..=24).
    #[getter]
    fn position(&self) -> i32 {
        position(&self.run)
    }

    /// Full policy-network observation (`POLICY_OBS_LEN` floats) directly from this game state.
    #[pyo3(signature = (high = 0, discards = true))]
    fn policy_obs(&self, high: i32, discards: bool) -> Vec<f32> {
        let mut out = Vec::with_capacity(POLICY_OBS_LEN);
        observe_run(&self.run, high.max(position(&self.run)), discards, &mut out);
        out
    }

    /// The policy network's legal move kinds mask (`N_MOVE_KINDS` bools).
    #[pyo3(signature = (auto = true, skips = true, full_actions = false))]
    fn learner_kinds(&self, auto: bool, skips: bool, full_actions: bool) -> Vec<bool> {
        learner_kinds_full(&self.run, auto, skips, full_actions).to_vec()
    }

    /// Advance zero-decision moves (cash-out, between-round joker ordering, forced single-choice phases),
    /// matching `VecEnv(..., auto=True)`. Returns the number of moves applied.
    #[pyo3(signature = (skips = true, full_actions = false))]
    fn auto_step(&mut self, skips: bool, full_actions: bool) -> usize {
        let mut made = 0;
        while made < 32 {
            let Some((kind, arg)) = next_auto_move_full(&self.run, skips, full_actions) else {
                break;
            };
            if apply(&mut self.run, kind, arg).is_err() {
                break;
            }
            self.moves.push((kind as i64, arg));
            made += 1;
        }
        made
    }

    /// Which move kinds the game allows now (`MOVE_KINDS` order; arguments still have to be valid).
    fn legal_kinds(&self) -> Vec<bool> {
        legal_kinds(&self.run).to_vec()
    }

    /// Apply a move; False if the game refuses it (nothing changes).
    fn step(&mut self, kind: i64, arg: u64) -> bool {
        let Some(k) = MoveKind::from_index(kind) else {
            return false;
        };
        let ok = apply(&mut self.run, k, arg).is_ok();
        if ok {
            self.moves.push((kind, arg));
        }
        ok
    }

    /// The greedy bot's move (decided on a fair copy).
    fn greedy_move(&self) -> (i64, u64) {
        let (k, a) = bm_core::bots::greedy_move(&self.run, self.moves.len() as u64);
        (k as i64, a)
    }

    /// The teacher bot's move (rule-based, stronger; decided from the screen and fair copies).
    fn teacher_move(&self) -> (i64, u64) {
        let (k, a) = bm_core::teacher::teacher_move(&self.run, self.moves.len() as u64);
        (k as i64, a)
    }

    /// How the run is going: up to `n` quick greedy playouts from fair copies
    /// of this position (no more than `budget_ms` once 8 are done). Runs
    /// without holding the GIL.
    #[pyo3(signature = (n = 48, budget_ms = 400, salt = 0))]
    fn projection<'py>(
        &self,
        py: Python<'py>,
        n: usize,
        budget_ms: u64,
        salt: u64,
    ) -> PyResult<Bound<'py, PyDict>> {
        let run = self.run.clone();
        let p = py.detach(move || {
            bm_core::bots::projection(&run, n, std::time::Duration::from_millis(budget_ms), salt)
        });
        let d = PyDict::new(py);
        d.set_item("playouts", p.playouts)?;
        d.set_item("mean_ante", p.mean_ante())?;
        d.set_item("p_win", p.p_win())?;
        d.set_item("p_clear", p.p_clear())?;
        d.set_item("final_ante", p.final_ante.to_vec())?;
        Ok(d)
    }

    /// The teacher's view of this position (its value model, `bm_core::value`): the chance of beating each
    /// blind ahead, the hand that scores most, a typical round's total, and the value. None once the run
    /// is over. For the viewer; the bot itself never sees anything beyond the screen.
    fn value_view<'py>(&self, py: Python<'py>, salt: u64) -> PyResult<Option<Bound<'py, PyDict>>> {
        let run = self.run.clone();
        let b = py.detach(move || {
            if run.phase == bm_core::Phase::GameOver || run.won {
                None
            } else {
                bm_core::value::breakdown(&run, salt)
                    .map(|b| (bm_core::explain::plan_from(&run, salt, &b), b))
            }
        });
        let Some((plan, b)) = b else {
            return Ok(None);
        };
        let d = PyDict::new(py);
        let chances: Vec<(f64, f64)> = b.blinds.iter().map(|&(t, p, _)| (t, p)).collect();
        d.set_item("chances", chances)?;
        d.set_item("main", b.main.name())?;
        d.set_item("total", b.next_total)?;
        d.set_item("value", b.total)?;
        // The plan in words (from the same model), for the viewer.
        d.set_item("plan", plan)?;
        Ok(Some(d))
    }

    /// What the value network reads here (`observe::encode_value`: the screen alone), `VALUE_LEN` floats.
    fn value_input(&self) -> Vec<f32> {
        let mut x = Vec::with_capacity(VALUE_LEN);
        encode_value(&screen(&self.run), &mut x);
        x
    }

    /// The full state, in the real game's terms (for replay checks).
    fn view<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let r = &self.run;
        let d = PyDict::new(py);
        d.set_item("state", state_name(r.phase))?;
        d.set_item("ante", r.ante)?;
        d.set_item("round", r.round)?;
        d.set_item("money", r.money)?;
        d.set_item("hands_left", r.hands_left)?;
        d.set_item("discards_left", r.discards_left)?;
        d.set_item("chips", r.round_chips)?;
        d.set_item("won", r.won)?;
        let hand = pyo3::types::PyList::empty(py);
        for &id in &r.hand {
            let c = r.card(id);
            let h = PyDict::new(py);
            // The engine's own id for this card in this run (the real game's ids are its own).
            h.set_item("id", id)?;
            h.set_item("key", c.key())?;
            h.set_item("enhancement", enh_name(c.enhancement))?;
            h.set_item("edition", edition_name(c.edition))?;
            h.set_item("seal", seal_name(c.seal))?;
            h.set_item("debuff", c.debuffed)?;
            h.set_item("face_down", c.face_down)?;
            h.set_item("perma_bonus", c.perma_bonus)?;
            hand.append(h)?;
        }
        d.set_item("hand", hand)?;
        let jokers = pyo3::types::PyList::empty(py);
        // What each joker's card shows (the same values the bot sees).
        let shown = bm_core::observe::screen(r);
        for (j, v) in r.jokers.iter().zip(shown.jokers.iter()) {
            let h = PyDict::new(py);
            h.set_item("id", j.sort_id)?;
            h.set_item("key", j.kind.key())?;
            h.set_item("name", j.kind.name())?;
            h.set_item("rarity", j.kind.rarity())?;
            h.set_item("edition", edition_name(j.edition))?;
            h.set_item("debuff", j.debuffed)?;
            h.set_item("face_down", j.face_down)?;
            h.set_item("eternal", j.eternal)?;
            h.set_item("perishable", v.perishable)?;
            h.set_item("rental", j.rental)?;
            // The true sell value, also for a face-down joker (the bot's screen hides it).
            h.set_item("sell", bm_core::run::joker_sell_value(j))?;
            h.set_item("mult", v.mult)?;
            h.set_item("x_mult", v.x_mult)?;
            h.set_item("chips", v.chips)?;
            h.set_item("counter", v.counter)?;
            h.set_item("hand", v.hand.map(|t| t.name()))?;
            jokers.append(h)?;
        }
        d.set_item("jokers", jokers)?;
        d.set_item(
            "vouchers",
            bm_core::content::VoucherKind::all()
                .filter(|v| r.vouchers[v.index()])
                .map(|v| v.name())
                .collect::<Vec<_>>(),
        )?;
        d.set_item(
            "voucher_keys",
            bm_core::content::VoucherKind::all()
                .filter(|v| r.vouchers[v.index()])
                .map(|v| v.key())
                .collect::<Vec<_>>(),
        )?;
        // The deck as the game's deck view shows it: every playing card the run owns, and whether it is still
        // to be drawn this round.
        let to_draw: std::collections::HashSet<u32> = r.deck.iter().copied().collect();
        let deck_cards = pyo3::types::PyList::empty(py);
        for &id in &r.playing_cards {
            let c = r.card(id);
            let h = PyDict::new(py);
            h.set_item("key", c.key())?;
            h.set_item("enhancement", enh_name(c.enhancement))?;
            h.set_item("edition", edition_name(c.edition))?;
            h.set_item("seal", seal_name(c.seal))?;
            h.set_item("left", to_draw.contains(&id))?;
            deck_cards.append(h)?;
        }
        d.set_item("deck_cards", deck_cards)?;
        let levels = pyo3::types::PyList::empty(py);
        for t in bm_core::poker::HandType::ALL {
            let i = r.hand_levels.get(t);
            if i.visible && (i.played > 0 || i.level > 1) {
                let h = PyDict::new(py);
                h.set_item("name", t.name())?;
                h.set_item(
                    "planet",
                    bm_core::content::ConsumableKind::planet_for(t).key(),
                )?;
                h.set_item("level", i.level)?;
                h.set_item("chips", i.chips)?;
                h.set_item("mult", i.mult)?;
                h.set_item("played", i.played)?;
                levels.append(h)?;
            }
        }
        d.set_item("hand_levels", levels)?;
        d.set_item("last_hand", r.last_hand.map(|t| t.name()))?;
        d.set_item("hands_played_run", r.hands_played_run)?;
        d.set_item("deck_left", r.deck.len())?;
        d.set_item("deck_total", r.playing_cards.len())?;
        d.set_item("joker_slots", r.joker_slots)?;
        d.set_item("consumable_slots", r.consumable_slots)?;
        d.set_item("hand_size", r.hand_size())?;
        if let Some(c) = r.cash_out.as_ref() {
            d.set_item("cash_out", c.total)?;
        }
        if let Some(b) = r.blind.as_ref() {
            d.set_item(
                "blind_name",
                match b.kind {
                    bm_core::blinds::BlindKind::Small => "Small Blind",
                    bm_core::blinds::BlindKind::Big => "Big Blind",
                    bm_core::blinds::BlindKind::Boss(x) => x.name(),
                },
            )?;
            d.set_item("blind_reward", b.dollars)?;
            d.set_item("blind_disabled", b.disabled)?;
        }
        let blinds = PyDict::new(py);
        for s in BlindSlot::ALL {
            let b = PyDict::new(py);
            let kind = r.blind_in_slot(s);
            b.set_item(
                "name",
                match kind {
                    bm_core::blinds::BlindKind::Small => "Small Blind",
                    bm_core::blinds::BlindKind::Big => "Big Blind",
                    bm_core::blinds::BlindKind::Boss(x) => x.name(),
                },
            )?;
            b.set_item("status", slot_name(r.slots[s.index()]))?;
            b.set_item(
                "score",
                bm_core::blinds::blind_target(
                    r.ante,
                    bm_core::blinds::scaling_for_stake(r.cfg.stake),
                    kind,
                    1.0,
                ),
            )?;
            b.set_item("reward", kind.reward(r.cfg.stake))?;
            if s != BlindSlot::Boss {
                b.set_item("tag_name", r.tags_offered[s.index()].name())?;
            } else {
                // The Reroll Boss button: shown with Director's Cut or Retcon, working when `reroll` is true.
                use bm_core::content::VoucherKind as V;
                let shown = r.vouchers[V::DirectorsCut.index()] || r.vouchers[V::Retcon.index()];
                b.set_item("reroll_shown", shown)?;
                b.set_item("reroll", r.can_reroll_boss())?;
                b.set_item("rerolled", r.boss_rerolled)?;
            }
            blinds.set_item(["small", "big", "boss"][s.index()], b)?;
        }
        d.set_item("blinds", blinds)?;
        if let Some(b) = r.blind.as_ref() {
            d.set_item("blind_score", b.chips)?;
        }
        d.set_item(
            "tags",
            r.tags.iter().map(|t| t.kind.name()).collect::<Vec<_>>(),
        )?;
        d.set_item("reroll_cost", r.reroll_cost)?;
        let consumables = pyo3::types::PyList::empty(py);
        for c in &r.consumables {
            let h = consumable_item(py, c)?;
            h.set_item("id", c.sort_id)?;
            h.set_item("cost", c.cost)?;
            h.set_item("sell", c.sell_cost)?;
            consumables.append(h)?;
        }
        d.set_item("consumables", consumables)?;
        // The shop: the joker row, the vouchers, and the two booster slots
        // (None once opened).
        let row = pyo3::types::PyList::empty(py);
        let vouchers = pyo3::types::PyList::empty(py);
        let packs = pyo3::types::PyList::empty(py);
        if let Some(shop) = r.shop.as_ref() {
            for slot in &shop.row {
                let h = match &slot.item {
                    RowItem::Joker(j) => joker_item(py, j)?,
                    RowItem::Consumable(c) => consumable_item(py, c)?,
                    RowItem::Card(c) => playing_card(py, c)?,
                };
                h.set_item("cost", slot.cost)?;
                row.append(h)?;
            }
            for v in &shop.vouchers {
                let h = item(py, v.voucher.key().to_string(), Edition::None)?;
                h.set_item("cost", v.cost)?;
                vouchers.append(h)?;
            }
            for b in &shop.boosters {
                match b {
                    Some(b) => {
                        let h = item(
                            py,
                            BOOSTERS[b.booster as usize].key.to_string(),
                            Edition::None,
                        )?;
                        h.set_item("cost", b.cost)?;
                        packs.append(h)?;
                    }
                    None => packs.append(py.None())?,
                }
            }
        }
        d.set_item("shop", row)?;
        d.set_item("shop_vouchers", vouchers)?;
        d.set_item("shop_packs", packs)?;
        // An open pack's cards.
        let pack = pyo3::types::PyList::empty(py);
        if let Some(p) = r.pack.as_ref() {
            for c in &p.cards {
                let h = match c {
                    PackCard::Joker(j) => joker_item(py, j)?,
                    PackCard::Consumable(c) => consumable_item(py, c)?,
                    PackCard::Card(c) => playing_card(py, c)?,
                };
                pack.append(h)?;
            }
            d.set_item("pack_key", BOOSTERS[p.booster as usize].key)?;
            d.set_item("pack_choices_left", p.choices_left)?;
        }
        d.set_item("pack", pack)?;
        Ok(d)
    }
}

/// A shop or pack item: its key, its name and its edition.
fn item<'py>(py: Python<'py>, key: String, e: Edition) -> PyResult<Bound<'py, PyDict>> {
    let h = PyDict::new(py);
    h.set_item("name", item_name(&key))?;
    h.set_item("key", key)?;
    h.set_item("edition", edition_name(e))?;
    Ok(h)
}

/// A joker offered in the shop or a pack, with its rarity (1 common to 4 legendary).
fn joker_item<'py>(py: Python<'py>, j: &bm_core::jokers::Joker) -> PyResult<Bound<'py, PyDict>> {
    let h = item(py, j.kind.key().to_string(), j.edition)?;
    h.set_item("rarity", j.kind.rarity())?;
    Ok(h)
}

/// A consumable, with its set (Tarot, Planet or Spectral).
fn consumable_item<'py>(
    py: Python<'py>,
    c: &bm_core::create::Consumable,
) -> PyResult<Bound<'py, PyDict>> {
    let h = item(py, c.kind.key().to_string(), c.edition)?;
    h.set_item(
        "set",
        match c.kind.set() {
            bm_core::content::ConsumableSet::Tarot => "Tarot",
            bm_core::content::ConsumableSet::Planet => "Planet",
            bm_core::content::ConsumableSet::Spectral => "Spectral",
        },
    )?;
    Ok(h)
}

/// A readable name for a joker, consumable, voucher, pack or playing card key.
fn item_name(key: &str) -> String {
    use bm_core::content::{ConsumableKind, VoucherKind};
    use bm_core::joker_data::JOKERS;
    if let Some(j) = JOKERS.iter().find(|j| j.key == key) {
        return j.name.to_string();
    }
    if let Some(c) = ConsumableKind::ALL.iter().find(|c| c.key() == key) {
        return c.name().to_string();
    }
    if let Some(v) = VoucherKind::all().find(|v| v.key() == key) {
        return v.name().to_string();
    }
    if let Some(rest) = key.strip_prefix("p_") {
        let mut parts = rest.split('_');
        let kind = parts.next().unwrap_or("");
        let size = parts.next().unwrap_or("");
        let mut kind = kind.to_string();
        if let Some(f) = kind.get_mut(0..1) {
            f.make_ascii_uppercase();
        }
        return match size {
            "jumbo" => format!("Jumbo {kind} Pack"),
            "mega" => format!("Mega {kind} Pack"),
            _ => format!("{kind} Pack"),
        };
    }
    key.to_string()
}

/// A playing card offered in the shop or a pack.
fn playing_card<'py>(py: Python<'py>, c: &bm_core::card::Card) -> PyResult<Bound<'py, PyDict>> {
    let h = item(py, c.key(), c.edition)?;
    h.set_item("enhancement", enh_name(c.enhancement))?;
    h.set_item("seal", seal_name(c.seal))?;
    Ok(h)
}

#[pymodule]
fn _engine(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    // The learner's input (env::POLICY_OBS_LEN: the screen, then its own block); SCREEN_LEN is the screen's alone.
    m.add("OBS_LEN", POLICY_OBS_LEN)?;
    m.add("PRIV_OBS_LEN", PRIV_LEN)?;
    m.add("SCREEN_LEN", OBS_LEN)?;
    m.add("N_MOVE_KINDS", N_MOVE_KINDS)?;
    m.add(
        "HAND_NAMES",
        bm_core::poker::HandType::ALL
            .iter()
            .map(|h| h.name())
            .collect::<Vec<_>>(),
    )?;
    m.add("VALUE_LEN", VALUE_LEN)?;
    m.add("OBS_LAYOUT", policy_layout())?;
    // The play candidates' block (learner::play_candidates): candidates, then the free pick; card columns from CAND_CARDS.
    m.add("PLAY_CANDS", bm_core::learner::PLAY_CANDS)?;
    m.add("CAND_CARDS", bm_core::learner::CAND_CARDS)?;
    m.add("DISCARD_CANDS", bm_core::learner::DISCARD_CANDS)?;
    m.add("DCAND_CARDS", bm_core::learner::DCAND_CARDS)?;
    m.add(
        "CONSUMABLE_SEL_LIMITS",
        bm_core::content::ConsumableKind::ALL
            .iter()
            .map(|c| c.selection_limits().unwrap_or((0, 0)))
            .collect::<Vec<_>>(),
    )?;
    m.add(
        "JOKER_KEYS",
        bm_core::joker_data::JOKERS
            .iter()
            .map(|j| j.key)
            .collect::<Vec<_>>(),
    )?;
    m.add(
        "CONSUMABLE_KEYS",
        bm_core::content::ConsumableKind::ALL
            .iter()
            .map(|c| c.key())
            .collect::<Vec<_>>(),
    )?;
    m.add(
        "VOUCHER_KEYS",
        bm_core::content::VoucherKind::all()
            .map(|v| v.key())
            .collect::<Vec<_>>(),
    )?;
    m.add_function(wrap_pyfunction!(run_seed, m)?)?;
    m.add("VALUE_INPUT_VERSION", VALUE_INPUT_VERSION)?;
    m.add_function(wrap_pyfunction!(pseudohash, m)?)?;
    m.add_function(wrap_pyfunction!(set_rules, m)?)?;
    m.add_function(wrap_pyfunction!(rules_on, m)?)?;
    m.add_function(wrap_pyfunction!(value_net_forward, m)?)?;
    m.add_function(wrap_pyfunction!(lua_random, m)?)?;
    m.add_class::<Streams>()?;
    m.add_class::<VecEnv>()?;
    m.add_class::<RolloutPool>()?;
    m.add_class::<Game>()?;
    Ok(())
}
