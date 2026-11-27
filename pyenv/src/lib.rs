//! Batched Balatro env (the engine) behind docs/contracts/env-abi.md v2.

pub mod env;
pub mod restart;

use numpy::{Element, PyArrayDyn, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use rayon::prelude::*;

use balatro_engine::actions::Action;
use env::{Config, Env, Episode, RestartPoint, A, F, FP, TP};
use restart::Pool;

const ABI_VERSION: u32 = 2;

#[derive(Clone, Copy)]
struct Buf<E>(*mut E);
unsafe impl<E> Send for Buf<E> {}
unsafe impl<E> Sync for Buf<E> {}

impl<E> Buf<E> {
    /// Safety: env rows never overlap and each env is touched by one thread per call.
    unsafe fn row<'a>(self, i: usize, width: usize) -> &'a mut [E] {
        unsafe { std::slice::from_raw_parts_mut(self.0.add(i * width), width) }
    }
}

struct Bufs {
    types: Buf<i32>,
    feats: Buf<f32>,
    type_mask: Buf<bool>,
    ptr_mask: Buf<bool>,
    select_mask: Buf<bool>,
    select_force: Buf<bool>,
    select_range: Buf<i32>,
    ptr_select_range: Buf<i32>,
    priv_types: Buf<i32>,
    priv_feats: Buf<f32>,
    actions: Buf<i32>,
    selection: Buf<bool>,
    rewards: Buf<f32>,
    terminals: Buf<bool>,
    truncations: Buf<bool>,
    discounts: Buf<f32>,
}

#[derive(Default, Clone, Copy)]
struct Log {
    episodes: f64,
    sum_return: f64,
    sum_length: f64,
    sum_actions: f64,
    sum_progress: f64,
    wins: f64,
    restarts: f64,
    fresh_episodes: f64,
    fresh_wins: f64,
    fresh_sum_ante: f64,
    fresh_sum_length: f64,
    illegal: f64,
    unported: f64,
    moves: f64,
    swaps: f64,
    decisions: f64,
}

impl Log {
    fn add(&mut self, o: &Log) {
        self.episodes += o.episodes;
        self.sum_return += o.sum_return;
        self.sum_length += o.sum_length;
        self.sum_actions += o.sum_actions;
        self.sum_progress += o.sum_progress;
        self.wins += o.wins;
        self.restarts += o.restarts;
        self.fresh_episodes += o.fresh_episodes;
        self.fresh_wins += o.fresh_wins;
        self.fresh_sum_ante += o.fresh_sum_ante;
        self.fresh_sum_length += o.fresh_sum_length;
        self.illegal += o.illegal;
        self.unported += o.unported;
        self.moves += o.moves;
        self.swaps += o.swaps;
        self.decisions += o.decisions;
    }

    fn episode(&mut self, e: &Episode) {
        self.episodes += 1.0;
        self.sum_return += e.ret as f64;
        self.sum_length += e.decisions as f64;
        self.sum_actions += e.actions as f64;
        self.sum_progress += e.ante - e.start_ante;
        self.wins += e.won as u8 as f64;
        if e.restart {
            self.restarts += 1.0;
        } else {
            self.fresh_episodes += 1.0;
            self.fresh_wins += e.won as u8 as f64;
            self.fresh_sum_ante += e.ante;
            self.fresh_sum_length += e.decisions as f64;
        }
    }
}

struct Slot {
    env: Env,
    log: Log,
    episodes: Vec<Episode>,
    unported: std::collections::HashMap<String, u64>,
}

#[pyclass(module = "balatro_env")]
struct VecEnv {
    slots: Vec<Slot>,
    bufs: Bufs,
    pool: Pool,
    threadpool: rayon::ThreadPool,
    gamma: f32,
    t: usize,
    chunk: usize,
    _keep: Vec<Py<PyAny>>,
}

fn take<E: Element>(d: &Bound<'_, PyDict>, key: &str, shape: &[usize], keep: &mut Vec<Py<PyAny>>) -> PyResult<Buf<E>> {
    let obj = d.get_item(key)?.ok_or_else(|| PyValueError::new_err(format!("buffers: missing '{key}'")))?;
    let arr = obj
        .cast::<PyArrayDyn<E>>()
        .map_err(|_| PyValueError::new_err(format!("buffers['{key}']: wrong dtype or not an ndarray")))?;
    if arr.shape() != shape {
        return Err(PyValueError::new_err(format!("buffers['{key}']: shape {:?}, want {shape:?}", arr.shape())));
    }
    if !arr.is_c_contiguous() || arr.try_readwrite().is_err() {
        return Err(PyValueError::new_err(format!("buffers['{key}']: must be C-contiguous and writeable")));
    }
    let ptr = arr.data();
    keep.push(obj.unbind());
    Ok(Buf(ptr))
}

fn parse_config(s: &str) -> PyResult<Config> {
    let v: serde_json::Value = serde_json::from_str(if s.trim().is_empty() { "{}" } else { s })
        .map_err(|e| PyValueError::new_err(format!("config: {e}")))?;
    let mut c = Config::default();
    let o = v.as_object().ok_or_else(|| PyValueError::new_err("config must be a JSON object"))?;
    for (k, v) in o {
        let num = || v.as_f64().ok_or_else(|| PyValueError::new_err(format!("config.{k}: number expected")));
        match k.as_str() {
            "deck" => c.deck = v.as_str().and_then(env::parse_deck).ok_or_else(|| PyValueError::new_err("config.deck"))?,
            "stake" => c.stake = v.as_str().and_then(env::parse_stake).ok_or_else(|| PyValueError::new_err("config.stake"))?,
            "n_tokens" => c.n_tokens = num()? as usize,
            "blind_reward" => c.blind_reward = num()? as f32,
            "skip_blind_reward" => c.skip_blind_reward = v.as_bool().ok_or_else(|| PyValueError::new_err("config.skip_blind_reward"))?,
            "win_reward" => c.win_reward = num()? as f32,
            "endless" => c.endless = v.as_bool().ok_or_else(|| PyValueError::new_err("config.endless"))?,
            "endless_ante_reward" => c.endless_ante_reward = num()? as f32,
            "score_reward" => c.score_reward = num()? as f32,
            "max_ante" => c.max_ante = num()?,
            "max_decisions" => c.max_decisions = num()? as u32,
            "restart_frac" => c.restart_frac = num()?,
            "record_prob" => c.record_prob = num()?,
            "record_antes" => {
                let a = v.as_array().filter(|a| a.len() == 2).ok_or_else(|| PyValueError::new_err("config.record_antes: [lo, hi]"))?;
                c.record_antes = (a[0].as_f64().unwrap_or(4.0), a[1].as_f64().unwrap_or(8.0));
            }
            "pool_size" => c.pool_size = num()? as usize,
            "budget" => c.budget = num()? as usize,
            "max_rearranges" => c.max_rearranges = num()? as u32,
            "mix" => {
                let bad = || PyValueError::new_err("config.mix: [[deck, stake], ...]");
                c.mix = v
                    .as_array()
                    .ok_or_else(bad)?
                    .iter()
                    .map(|p| {
                        let p = p.as_array().filter(|p| p.len() == 2).ok_or_else(bad)?;
                        let d = p[0].as_str().and_then(env::parse_deck).ok_or_else(bad)?;
                        let s = p[1].as_str().and_then(env::parse_stake).ok_or_else(bad)?;
                        Ok((d, s))
                    })
                    .collect::<PyResult<_>>()?;
            }
            "random_start_frac" => c.random_start_frac = num()?,
            "combo_start_frac" => c.combo_start_frac = num()?,
            "endless_start_frac" => c.endless_start_frac = num()?,
            "seeds" => {
                c.seeds = v
                    .as_array()
                    .ok_or_else(|| PyValueError::new_err("config.seeds: list"))?
                    .iter()
                    .map(|s| s.as_str().map(String::from).ok_or_else(|| PyValueError::new_err("config.seeds: strings")))
                    .collect::<PyResult<_>>()?;
            }
            _ => return Err(PyValueError::new_err(format!("config: unknown key '{k}'"))),
        }
    }
    if c.n_tokens < env::MIN_TOKENS {
        return Err(PyValueError::new_err(format!("n_tokens must be >= {}", env::MIN_TOKENS)));
    }
    Ok(c)
}

fn spec_dict<'py>(py: Python<'py>, t: usize) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("abi_version", ABI_VERSION)?;
    d.set_item("n_tokens", t)?;
    d.set_item("feat_dim", F)?;
    d.set_item("n_types", env::N_TYPES)?;
    d.set_item("n_action_types", A)?;
    d.set_item("n_priv_tokens", TP)?;
    d.set_item("priv_feat_dim", FP)?;
    d.set_item("n_priv_types", env::N_TYPES)?;
    d.set_item("action_names", env::ACTION_NAMES.to_vec())?;
    d.set_item("select_types", env::SELECT_TYPES.to_vec())?;
    let caps = PyDict::new(py);
    caps.set_item("hand", env::MAX_HAND)?;
    caps.set_item("jokers", env::MAX_JOKERS)?;
    caps.set_item("consumables", env::MAX_CONSUMABLES)?;
    caps.set_item("shop", env::MAX_SHOP)?;
    caps.set_item("min_candidates", env::MIN_CANDIDATES)?;
    d.set_item("caps", caps)?;
    Ok(d)
}

fn action_from_protocol(name: &str, params: &serde_json::Value) -> Option<Action> {
    let idx = |k: &str| params.get(k).and_then(|v| v.as_u64()).map(|v| v as usize);
    let list = |k: &str| -> Option<Vec<usize>> {
        params.get(k)?.as_array()?.iter().map(|v| v.as_u64().map(|x| x as usize)).collect()
    };
    Some(match name {
        "select" => Action::Select,
        "skip" => Action::Skip,
        "reroll_boss" => Action::RerollBoss,
        "play" => Action::Play(list("cards")?),
        "discard" => Action::Discard(list("cards")?),
        "cash_out" => Action::CashOut,
        "next_round" => Action::NextRound,
        "reroll" => Action::Reroll,
        "buy" => match (idx("card"), idx("voucher"), idx("pack")) {
            (Some(i), _, _) => Action::BuyCard(i),
            (_, Some(i), _) => Action::BuyVoucher(i),
            (_, _, Some(i)) => Action::BuyPack(i),
            _ => return None,
        },
        "pack" => match idx("card") {
            Some(card) => Action::PackChoose { card, targets: list("targets").unwrap_or_default() },
            None if params.get("skip").and_then(|v| v.as_bool()) == Some(true) => Action::PackSkip,
            None => return None,
        },
        "sell" => match (idx("joker"), idx("consumable")) {
            (Some(i), _) => Action::SellJoker(i),
            (_, Some(i)) => Action::SellConsumable(i),
            _ => return None,
        },
        "rearrange" => match (list("jokers"), list("hand"), list("consumables")) {
            (Some(v), _, _) => Action::RearrangeJokers(v),
            (_, Some(v), _) => Action::RearrangeHand(v),
            (_, _, Some(v)) => Action::RearrangeConsumables(v),
            _ => return None,
        },
        "use" => Action::Use { consumable: idx("consumable")?, targets: list("cards").unwrap_or_default() },
        "buy_and_use" => Action::BuyAndUse(idx("card")?),
        "sort" => Action::Sort { by_suit: params.get("by")?.as_str()? == "suit" },
        _ => return None,
    })
}

impl VecEnv {
    fn write_env(&self, i: usize, e: &Env) {
        let (b, t) = (&self.bufs, self.t);
        unsafe {
            e.write_obs(
                b.types.row(i, t),
                b.feats.row(i, t * F),
                b.type_mask.row(i, A),
                b.ptr_mask.row(i, A * t),
                b.select_mask.row(i, A * t),
                b.select_force.row(i, t),
                b.select_range.row(i, A * 2),
                b.ptr_select_range.row(i, t * 2),
            );
            e.write_priv(b.priv_types.row(i, TP), b.priv_feats.row(i, TP * FP));
        }
    }

    fn par_each(&mut self, f: impl Fn(&VecEnv, usize, &mut Slot) + Sync) {
        let mut slots = std::mem::take(&mut self.slots);
        let this = &*self;
        this.threadpool.install(|| {
            slots.par_chunks_mut(this.chunk).enumerate().for_each(|(c, chunk)| {
                for (k, s) in chunk.iter_mut().enumerate() {
                    f(this, c * this.chunk + k, s);
                }
            });
        });
        self.slots = slots;
    }
}

#[pymethods]
impl VecEnv {
    #[staticmethod]
    #[pyo3(signature = (config = "{}"))]
    fn spec<'py>(py: Python<'py>, config: &str) -> PyResult<Bound<'py, PyDict>> {
        let c = parse_config(config)?;
        spec_dict(py, c.n_tokens)
    }

    #[new]
    #[pyo3(signature = (n_envs, n_threads, seed, gamma, config, buffers))]
    fn new(n_envs: usize, n_threads: usize, seed: u64, gamma: f32, config: &str, buffers: &Bound<'_, PyDict>) -> PyResult<Self> {
        let cfg = parse_config(config)?;
        let (n, t) = (n_envs, cfg.n_tokens);
        let mut keep = vec![];
        let bufs = Bufs {
            types: take(buffers, "types", &[n, t], &mut keep)?,
            feats: take(buffers, "feats", &[n, t, F], &mut keep)?,
            type_mask: take(buffers, "type_mask", &[n, A], &mut keep)?,
            ptr_mask: take(buffers, "ptr_mask", &[n, A, t], &mut keep)?,
            select_mask: take(buffers, "select_mask", &[n, A, t], &mut keep)?,
            select_force: take(buffers, "select_force", &[n, t], &mut keep)?,
            select_range: take(buffers, "select_range", &[n, A, 2], &mut keep)?,
            ptr_select_range: take(buffers, "ptr_select_range", &[n, t, 2], &mut keep)?,
            priv_types: take(buffers, "priv_types", &[n, TP], &mut keep)?,
            priv_feats: take(buffers, "priv_feats", &[n, TP, FP], &mut keep)?,
            actions: take(buffers, "actions", &[n, 2], &mut keep)?,
            selection: take(buffers, "selection", &[n, t], &mut keep)?,
            rewards: take(buffers, "rewards", &[n], &mut keep)?,
            terminals: take(buffers, "terminals", &[n], &mut keep)?,
            truncations: take(buffers, "truncations", &[n], &mut keep)?,
            discounts: take(buffers, "discounts", &[n], &mut keep)?,
        };
        // Game copies are large and scoring nests a few of them: give workers room.
        let threadpool = rayon::ThreadPoolBuilder::new()
            .num_threads(n_threads)
            .stack_size(32 << 20)
            .build()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        let threads = threadpool.current_num_threads();
        let slots = (0..n)
            .map(|i| Slot { env: Env::new(cfg.clone(), seed, i, n), log: Log::default(), episodes: vec![], unported: Default::default() })
            .collect();
        Ok(VecEnv { slots, bufs, pool: Pool::default(), threadpool, gamma, t, chunk: n.div_ceil(threads * 4).max(1), _keep: keep })
    }

    fn reset(&mut self, py: Python<'_>) {
        py.detach(|| {
            self.par_each(|this, i, s| {
                s.env.reset(&this.pool);
                this.write_env(i, &s.env);
                unsafe {
                    this.bufs.rewards.row(i, 1)[0] = 0.0;
                    this.bufs.terminals.row(i, 1)[0] = false;
                    this.bufs.truncations.row(i, 1)[0] = false;
                    this.bufs.discounts.row(i, 1)[0] = 1.0;
                }
            })
        });
    }

    fn step(&mut self, py: Python<'_>) {
        py.detach(|| {
            self.par_each(|this, i, s| {
                let b = &this.bufs;
                let act = unsafe { b.actions.row(i, 2) };
                let sel = unsafe { b.selection.row(i, this.t) };
                let out = s.env.step(act[0], act[1], sel, &this.pool);
                // An illegal step leaves the obs as it was, unless it ended the
                // episode (a stuck env cut by the env) and a new one began.
                let fresh_obs = !out.illegal || out.episode.is_some();
                unsafe {
                    b.rewards.row(i, 1)[0] = out.reward;
                    b.terminals.row(i, 1)[0] = out.terminal;
                    b.truncations.row(i, 1)[0] = out.truncated;
                    b.discounts.row(i, 1)[0] = this.gamma.powi(out.periods as i32);
                }
                s.log.illegal += out.illegal as u8 as f64;
                s.log.moves += out.moved as u8 as f64;
                s.log.swaps += out.swapped as u8 as f64;
                s.log.decisions += (!out.illegal) as u8 as f64;
                if let Some(m) = out.unported {
                    s.log.unported += 1.0;
                    *s.unported.entry(m).or_insert(0) += 1;
                }
                if let Some(e) = out.episode {
                    s.log.episode(&e);
                    s.episodes.push(e);
                }
                if fresh_obs {
                    this.write_env(i, &s.env);
                }
            })
        });
    }

    fn log<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let mut t = Log::default();
        for s in self.slots.iter_mut() {
            t.add(&s.log);
            s.log = Log::default();
        }
        let d = PyDict::new(py);
        d.set_item("episodes", t.episodes)?;
        d.set_item("sum_return", t.sum_return)?;
        d.set_item("sum_length", t.sum_length)?;
        d.set_item("sum_actions", t.sum_actions)?;
        d.set_item("sum_progress", t.sum_progress)?;
        d.set_item("wins", t.wins)?;
        d.set_item("restarts", t.restarts)?;
        d.set_item("fresh_episodes", t.fresh_episodes)?;
        d.set_item("fresh_wins", t.fresh_wins)?;
        d.set_item("fresh_sum_ante", t.fresh_sum_ante)?;
        d.set_item("fresh_sum_length", t.fresh_sum_length)?;
        d.set_item("illegal", t.illegal)?;
        d.set_item("unported", t.unported)?;
        d.set_item("moves", t.moves)?;
        d.set_item("swaps", t.swaps)?;
        d.set_item("decisions", t.decisions)?;
        d.set_item("pool", self.pool.len())?;
        Ok(d)
    }

    /// Env time by part since the last call (summed over envs), then cleared.
    fn take_timing(&mut self) -> std::collections::HashMap<String, u64> {
        let mut out = std::collections::HashMap::new();
        for s in self.slots.iter() {
            let t = &s.env.timing;
            for (k, c) in [
                ("step_ns", &t.step_ns),
                ("cand_ns", &t.cand_ns),
                ("cand_plays", &t.cand_plays),
                ("cand_calls", &t.cand_calls),
                ("order_ns", &t.order_ns),
                ("enum_ns", &t.enum_ns),
                ("screen_ns", &t.screen_ns),
                ("exact_ns", &t.exact_ns),
                ("order_tried", &t.order_tried),
                ("order_better", &t.order_better),
                ("peek_hits", &t.peek_hits),
                ("probe_ns", &t.probe_ns),
                ("probes", &t.probes),
                ("priv_ns", &t.priv_ns),
                ("reset_ns", &t.reset_ns),
                ("replay_actions", &t.replay_actions),
            ] {
                *out.entry(k.to_string()).or_insert(0) += c.swap(0, std::sync::atomic::Ordering::Relaxed);
            }
        }
        out
    }

    /// Engine panics (unported content) by message since the last call, then cleared.
    fn take_unported(&mut self) -> std::collections::HashMap<String, u64> {
        let mut out = std::collections::HashMap::new();
        for s in self.slots.iter_mut() {
            for (k, v) in s.unported.drain() {
                *out.entry(k).or_insert(0) += v;
            }
            let r = std::mem::take(&mut s.env.unported_resets);
            if r > 0 {
                *out.entry("(episode start)".to_string()).or_insert(0) += r as u64;
            }
        }
        out
    }

    /// Finished episodes since the last call (for evaluation), then cleared.
    /// Play-time search: env pairs[k].1 becomes a copy of src's env
    /// pairs[k].0, determinized with its own seed (seed + k when
    /// same_sample is false, else seed + the copy's sample index
    /// pairs[k].2), so candidates can share samples (common random numbers).
    fn copy_from(&mut self, py: Python<'_>, src: PyRef<'_, VecEnv>, pairs: Vec<(usize, usize, u64)>, seed: u64) -> PyResult<()> {
        let mut from: Vec<Option<(usize, u64)>> = vec![None; self.slots.len()];
        for &(s, d, m) in &pairs {
            if s >= src.slots.len() || d >= self.slots.len() {
                return Err(PyValueError::new_err("copy_from: index out of range"));
            }
            from[d] = Some((s, m));
        }
        let srcs = &src.slots;
        py.detach(|| {
            self.par_each(|this, i, slot| {
                if let Some((s, m)) = from[i] {
                    slot.env = srcs[s].env.clone();
                    slot.env.determinize(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ m.wrapping_add(1));
                    this.write_env(i, &slot.env);
                }
            })
        });
        Ok(())
    }

    fn take_episodes<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let l = PyList::empty(py);
        for s in self.slots.iter_mut() {
            for e in s.episodes.drain(..) {
                let d = PyDict::new(py);
                d.set_item("env", e.env)?;
                d.set_item("seed", e.seed)?;
                d.set_item("return", e.ret)?;
                d.set_item("decisions", e.decisions)?;
                d.set_item("actions", e.actions)?;
                d.set_item("ante", e.ante)?;
                d.set_item("won", e.won)?;
                d.set_item("restart", e.restart)?;
                d.set_item("start_ante", e.start_ante)?;
                d.set_item("deck", e.deck.key())?;
                d.set_item("stake", e.stake.key())?;
                d.set_item("random_start", e.random_start)?;
                d.set_item("max_log10_score", e.max_log10_score)?;
                d.set_item("hit_naneinf", e.hit_naneinf)?;
                d.set_item("jokers", e.jokers.iter().map(|c| c.key()).collect::<Vec<_>>())?;
                l.append(d)?;
            }
        }
        Ok(l)
    }

    /// Engine actions env `i` applied in the last step (policy's and automatic),
    /// as (action, params JSON) in the protocol of docs/contracts/actions.md.
    fn last_actions(&self, i: usize) -> Vec<(String, String)> {
        self.slots[i].env.last_actions.iter().map(env::protocol_action).collect()
    }

    /// Engine actions of env `i`'s current episode so far (protocol form).
    fn history(&self, i: usize) -> Vec<(String, String)> {
        self.slots[i].env.history.iter().map(env::protocol_action).collect()
    }

    /// Token slots of env `i`'s play candidates that carry a card order (debug/tests).
    fn ordered_candidates(&self, i: usize) -> Vec<usize> {
        let Some(d) = &self.slots[i].env.decision else { return vec![] };
        d.slots
            .iter()
            .enumerate()
            .filter_map(|(s, r)| match r {
                env::SlotRef::Candidate(k) if d.candidates[*k].perm.is_some() => Some(s),
                _ => None,
            })
            .collect()
    }

    /// Current seed of env `i`.
    fn seed_of(&self, i: usize) -> String {
        self.slots[i].env.seed.clone()
    }

    /// A few public fields of env `i`, for lockstep checks against the real game.
    fn summary<'py>(&self, py: Python<'py>, i: usize) -> PyResult<Bound<'py, PyDict>> {
        let g = &self.slots[i].env.g;
        let d = PyDict::new(py);
        d.set_item("state", g.run.state.name())?;
        d.set_item("ante", g.ante)?;
        d.set_item("round", g.run.round)?;
        d.set_item("dollars", g.dollars)?;
        d.set_item("chips", g.chips)?;
        d.set_item("hands_left", g.current_round.hands_left)?;
        d.set_item("discards_left", g.current_round.discards_left)?;
        let hand: Vec<String> = g.hand.iter().map(|&id| g.pc(id).card_key()).collect();
        d.set_item("hand", hand)?;
        let jokers: Vec<&str> = g.jokers.iter().map(|c| c.center.key()).collect();
        d.set_item("jokers", jokers)?;
        d.set_item("deck_size", g.deck.len())?;
        Ok(d)
    }

    /// The restart pool as (seed, [(action, params JSON)], deck, stake), for checkpoints.
    /// Sampling weights for the config's deck/stake mix, in its order.
    fn set_mix_weights(&self, w: Vec<f64>) {
        self.pool.set_weights(w);
    }

    fn pool_export(&self) -> Vec<(String, Vec<(String, String)>, String, String)> {
        self.pool
            .snapshot()
            .iter()
            .map(|p| (p.seed.clone(), p.actions.iter().map(env::protocol_action).collect(), p.deck.key().into(), p.stake.key().into()))
            .collect()
    }

    /// Accepts pool_export's tuples, or (seed, actions) pairs from M1 checkpoints (Red / White).
    fn pool_import(&self, points: Vec<Bound<'_, PyTuple>>) -> PyResult<()> {
        let mut out = vec![];
        for t in points {
            let seed: String = t.get_item(0)?.extract()?;
            let acts: Vec<(String, String)> = t.get_item(1)?.extract()?;
            let (deck, stake) = if t.len() >= 4 {
                let (d, s): (String, String) = (t.get_item(2)?.extract()?, t.get_item(3)?.extract()?);
                let bad = || PyValueError::new_err(format!("pool point: deck/stake {d} {s}"));
                (env::parse_deck(&d).ok_or_else(bad)?, env::parse_stake(&s).ok_or_else(bad)?)
            } else {
                (balatro_engine::data::C::b_red, balatro_engine::data::Stake::stake_white)
            };
            let mut actions = vec![];
            for (name, params) in acts {
                let p: serde_json::Value = serde_json::from_str(&params).map_err(|e| PyValueError::new_err(e.to_string()))?;
                actions.push(action_from_protocol(&name, &p).ok_or_else(|| PyValueError::new_err(format!("bad action {name} {params}")))?);
            }
            out.push(RestartPoint { seed, deck, stake, actions });
        }
        self.pool.load(out);
        Ok(())
    }
}

#[pymodule]
fn balatro_env(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<VecEnv>()?;
    Ok(())
}
