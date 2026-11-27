//! One Balatro game behind the decision interface of docs/contracts/env-abi.md (v2).
//!
//! Decisions: PLAY one of the top candidate plays, DISCARD a set of hand cards
//! in one go, and the blind-select / shop actions. Cash out and states with a
//! single legal option are taken here and never reach the policy. Tokens are
//! packed in priority order into `T` slots; each carries its zone and a type id
//! (center / blind / tag id), so slot positions have no fixed meaning.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;

use balatro_engine::actions::{Action, PACK_STATES, SELL_STATES};
use balatro_engine::card::{Card, Edition, PlayingCard, Rank, SealKind};
use balatro_engine::data::{Extra, Set, Stake, C, H, NUM_BLINDS, NUM_CENTERS, NUM_HANDS, NUM_TAGS, T};
use balatro_engine::game::{Game, PcId};
use balatro_engine::round::get_blind_amount;
use balatro_engine::run::{BStatus, GState};

pub const F: usize = 64;
pub const FP: usize = 64;
// Privileged tokens (critic only): next draw-pile cards, the next ante's boss,
// the next shop's stock (in the shop: the next reroll's), and the first cards
// of each of its boosters.
pub const TP: usize = 20;
pub const PRIV_DRAW: usize = 8;
const PRIV_BOSS: usize = PRIV_DRAW;
const PRIV_SHOP: usize = PRIV_BOSS + 1;
const PRIV_SHOP_N: usize = 3;
const PRIV_PACKS: usize = PRIV_SHOP + PRIV_SHOP_N;
const PRIV_PACK_CARDS: usize = 4; // per booster, two boosters

// Action types.
pub const PLAY: usize = 0;
pub const DISCARD: usize = 1;
pub const SELECT: usize = 2;
pub const SKIP: usize = 3;
pub const REROLL_BOSS: usize = 4;
pub const BUY: usize = 5;
pub const REROLL: usize = 6;
pub const NEXT_ROUND: usize = 7;
pub const SELL: usize = 8;
pub const PACK_PICK: usize = 9;
pub const PACK_SKIP: usize = 10;
pub const USE: usize = 11;
pub const BUY_USE: usize = 12;
pub const MOVE_JOKER: usize = 13;
pub const SWAP: usize = 14;
pub const A: usize = 15;
pub const ACTION_NAMES: [&str; A] = [
    "play", "discard", "select", "skip", "reroll_boss", "buy", "reroll", "next_round", "sell", "pack_pick", "pack_skip",
    "use", "buy_and_use", "move_joker", "swap",
];
/// Types whose choice includes a set of slots (`selection`): hand cards, for
/// MOVE_JOKER the one Joker slot to move to, or for SWAP (when Joker slots are
/// full) the one held non-Eternal Joker to sell & replace in one step.
pub const SELECT_TYPES: [usize; 5] = [DISCARD, PACK_PICK, USE, MOVE_JOKER, SWAP];

// Caps per zone (generous, for every deck/stake/voucher; see env-abi.md).
pub const MAX_HAND: usize = 13;
pub const MAX_JOKERS: usize = 10;
pub const MAX_CONSUMABLES: usize = 5;
pub const MAX_SHOP: usize = 10;
pub const MIN_CANDIDATES: usize = 2;
pub const MAX_PLAY: usize = 5;
/// Summary tokens (global, levels, deck, blind, vouchers) plus the zones that are always written in full.
pub const MIN_TOKENS: usize = 5 + MAX_HAND + MAX_JOKERS + MIN_CANDIDATES;

// Type ids: 0 empty, small fixed kinds, then one id per center, blind and tag.
pub const TY_GLOBAL: i32 = 1;
pub const TY_LEVELS: i32 = 2;
pub const TY_DECK: i32 = 3;
pub const TY_CANDIDATE: i32 = 4;
pub const TY_CARD: i32 = 5;
pub const TY_CARD_DOWN: i32 = 6;
pub const TY_VOUCHERS: i32 = 7;
pub const TY_TAGS: i32 = 8;
pub const TY_CENTER0: i32 = 16;
pub const TY_BLIND0: i32 = TY_CENTER0 + NUM_CENTERS as i32;
pub const TY_TAG0: i32 = TY_BLIND0 + NUM_BLINDS as i32;
pub const N_TYPES: usize = TY_TAG0 as usize + NUM_TAGS;

// Zones (feature one-hot at Z0).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Zone {
    Summary = 0,
    Hand = 1,
    Joker = 2,
    Consumable = 3,
    Candidate = 4,
    Shop = 5,
    BlindChoice = 6,
    Tag = 7,
    Pack = 8,
}
const Z0: usize = 0; // zone one-hot occupies feats[0..10]
const B0: usize = 10; // first feature after the zone

/// What a token slot points at, for applying pointer actions.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SlotRef {
    None,
    Hand(usize),
    Joker(usize),
    Consumable(usize, u16),
    /// Reversed-order `Death` (copy left selected card onto right selected card).
    ConsumableRev(usize),
    Candidate(usize),
    ShopCard(usize),
    ShopVoucher(usize),
    ShopPack(usize),
    PackCard(usize),
    /// Reversed-order `Death` inside a pack.
    PackCardRev(usize),
    BlindChoice(usize),
    BlindTag(usize),
    AnteBoss,
    Vouchers,
    HeldTags,
    Other,
}

#[derive(Clone, Debug)]
pub struct Candidate {
    pub positions: Vec<usize>,
    /// Hand permutation applied before playing (best card order), if not the identity.
    pub perm: Option<Vec<usize>>,
    /// Joker permutation applied before playing (+Mult left of xMult), if strictly better.
    pub joker_perm: Option<Vec<usize>>,
    pub hand: Option<H>,
    pub ev: f64,
    pub min: f64,
    pub max: f64,
    pub p_clear: f64,
    pub hidden: bool,
    /// Side-effect bitmask (Blue/Gold/Steel/Glass/GoldSeal/Bus) so dedup never drops value-preserving plays.
    pub sig: u8,
    /// [kept_blue/4, kept_gold/4, played_gold_seal/4, played_glass/4, kept_steel_baron/4, resets_bus].
    pub meta: [f32; 6],
    /// Tiebreak score on equal EV (prefer preserving Blue/Gold/Steel/Glass & playing Gold Seals).
    pub preserve_rank: i32,
}

/// The decision the policy faces: legal options and the slot layout.
#[derive(Clone)]
pub struct Decision {
    pub slots: Vec<SlotRef>,
    pub candidates: Vec<Candidate>,
    pub type_legal: [bool; A],
    /// Per type, which slots are legal pointer targets.
    pub ptr_legal: [Vec<bool>; A],
    /// Hand-card selection: selectable slots, forced slots, and the count
    /// range for DISCARD (no pointer) and per pointer slot for PACK_PICK.
    pub select: Vec<bool>,
    /// MOVE_JOKER destinations (Joker slots).
    pub select_jokers: Vec<bool>,
    /// BUY 1-step Joker swap targets (non-Eternal, non-Negative held Joker slots).
    pub select_swap_jokers: Vec<bool>,
    pub force: Vec<bool>,
    pub select_range: (i32, i32),
    pub ptr_select: Vec<(i32, i32)>,
    /// Public-info simulated marginal scoring contribution per held Joker (Shop/BuffoonPack).
    pub held_joker_eval: Vec<f32>,
    /// Public-info simulated [add_lift, swap_lift, boss_ratio] for Shop/BuffoonPack Jokers.
    pub shop_joker_eval: Vec<[f32; 3]>,
    /// Public-info [next_blind_readiness, boss_readiness] = log10(round_ev / target) / 2 in Shop/BuffoonPack.
    pub build_readiness: [f32; 2],
}

impl Decision {
    /// Number of distinct choices (a discard counts as many).
    pub fn n_options(&self) -> usize {
        let mut n = 0;
        for a in 0..A {
            if !self.type_legal[a] {
                continue;
            }
            n += if a == DISCARD {
                2
            } else {
                let mut k = 0;
                for (s, &on) in self.ptr_legal[a].iter().enumerate() {
                    if on {
                        let (_, hi) = self.ptr_select[s];
                        k += if hi > 0 { 2 } else { 1 };
                    }
                }
                k.max(1)
            };
        }
        n
    }
}

#[derive(Clone, Debug)]
pub struct Config {
    pub deck: C,
    pub stake: Stake,
    pub n_tokens: usize,
    pub blind_reward: f32,
    pub skip_blind_reward: bool,
    pub win_reward: f32,
    pub endless: bool,
    pub endless_ante_reward: f32,
    pub score_reward: f32,
    pub max_ante: f64,
    pub max_decisions: u32,
    pub restart_frac: f64,
    pub record_prob: f64,
    pub record_antes: (f64, f64),
    pub pool_size: usize,
    pub budget: usize,
    pub max_rearranges: u32,
    pub seeds: Vec<String>,
    /// Deck/stake pairs a fresh run is drawn from (weights in the shared
    /// pool, uniform until set); empty: `deck` and `stake`.
    pub mix: Vec<(C, Stake)>,
    /// Fresh runs that start with a random build (training only).
    pub random_start_frac: f64,
    /// Fresh Ante-8 runs that start from a 12-archetype combo / full-slot pivot curriculum (training only).
    pub combo_start_frac: f64,
    /// Fresh endless runs that start from an exponential-engine seed (training only).
    pub endless_start_frac: f64,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            deck: C::b_red,
            stake: Stake::stake_white,
            n_tokens: 32,
            blind_reward: 0.02,
            skip_blind_reward: true,
            win_reward: 1.0,
            endless: false,
            endless_ante_reward: 0.1,
            score_reward: 0.0,
            max_ante: 12.0,
            max_decisions: 3000,
            restart_frac: 0.3,
            record_prob: 0.05,
            record_antes: (4.0, 8.0),
            pool_size: 4096,
            budget: 12,
            max_rearranges: 1,
            seeds: vec![],
            mix: vec![],
            random_start_frac: 0.0,
            combo_start_frac: 0.0,
            endless_start_frac: 0.0,
        }
    }
}

// ---------------------------------------------------------------- features

fn put(f: &mut [f32], i: usize, v: f64) {
    f[i] = v as f32;
}

/// Signed log scale for unbounded quantities (safe for infinity / NaN in Endless).
fn slog(x: f64) -> f64 {
    if x.is_nan() {
        return 0.0;
    }
    if x.is_infinite() {
        return x.signum() * 80.0;
    }
    (x.signum() * (1.0 + x.abs()).ln() / 10.0).clamp(-80.0, 80.0)
}

fn edition_idx(e: Edition) -> usize {
    e as usize // None, Foil, Holo, Polychrome, Negative
}

fn seal_idx(s: Option<SealKind>) -> usize {
    match s {
        None => 0,
        Some(k) => 1 + k as usize,
    }
}

const F_EDITION: usize = 10; // 5
const F_STICKER: usize = 15; // eternal, perishable, perish_tally, rental, debuff
const F_COST: usize = 20; // cost, sell, affordable

fn zone(f: &mut [f32], z: Zone) {
    f[Z0 + z as usize] = 1.0;
}

fn card_feats(f: &mut [f32], g: &Game, c: &PlayingCard, z: Zone, slot_pos: usize) {
    zone(f, z);
    f[F_EDITION + edition_idx(c.edition)] = 1.0;
    put(f, F_STICKER + 4, c.debuff as u8 as f64);
    put(f, 20, c.forced_selection as u8 as f64);
    put(f, 21, slot_pos as f64 / MAX_HAND as f64);
    if c.facing_back {
        return; // identity hidden: rank, suit, enhancement, seal, bonus stay 0
    }
    f[24 + (c.rank as usize - 2)] = 1.0; // 24..37
    f[37 + c.suit as usize] = 1.0; // 37..41
    f[41 + (c.center as usize).min(8)] = 1.0; // c_base, m_* (41..50)
    f[50 + seal_idx(c.seal)] = 1.0; // 50..55
    put(f, 55, c.perma_bonus / 50.0);
    put(f, 56, c.rank.nominal() / 11.0);
    // Round-specific Joker targets (public info, only written for face-up cards).
    put(f, 57, (c.rank == g.current_round.mail_card) as u8 as f64);
    put(f, 58, (c.suit == g.current_round.ancient_card) as u8 as f64);
    put(f, 59, (c.suit == g.current_round.castle_card) as u8 as f64);
    put(f, 60, (c.suit == g.current_round.idol_card.0 && c.rank == g.current_round.idol_card.1) as u8 as f64);
}

fn joker_feats(f: &mut [f32], c: &Card, z: Zone, pos: usize, dollars: f64) {
    zone(f, z);
    f[F_EDITION + edition_idx(c.edition)] = 1.0;
    put(f, F_STICKER, c.ability.eternal as u8 as f64);
    put(f, F_STICKER + 1, c.ability.perishable as u8 as f64);
    put(f, F_STICKER + 2, c.ability.perish_tally / 5.0);
    put(f, F_STICKER + 3, c.ability.rental as u8 as f64);
    put(f, F_STICKER + 4, c.debuff as u8 as f64);
    put(f, F_COST, c.cost / 10.0);
    put(f, F_COST + 1, c.sell_cost / 10.0);
    put(f, F_COST + 2, (dollars >= c.cost) as u8 as f64);
    put(f, 23, pos as f64 / MAX_JOKERS as f64);
    let a = &c.ability;
    put(f, 24, a.mult / 20.0);
    put(f, 25, a.x_mult / 4.0);
    put(f, 26, a.t_chips / 100.0);
    put(f, 27, a.t_mult / 20.0);
    put(f, 28, match a.extra {
        Extra::Num(x) => slog(x),
        Extra::Table(t) => {
            if let Some(x) = t.chips.get() {
                slog(x)
            } else if let Some(x) = t.dollars.get() {
                slog(x)
            } else {
                0.0
            }
        }
        _ => 0.0,
    });
    put(f, 29, a.h_size);
    put(f, 30, a.d_size);
    put(f, 31, a.perma_bonus / 50.0);
    put(f, 32, a.loyalty_remaining / 5.0);
    put(f, 33, a.invis_rounds / 3.0);
    put(f, 34, a.caino_xmult / 4.0);
    put(f, 35, a.yorick_discards / 23.0);
    put(f, 36, a.money / 10.0);
    if let Extra::Table(t) = a.extra {
        if let Some(x) = t.xmult.get().or_else(|| t.Xmult.get()) {
            put(f, 37, x / 4.0);
        }
        if let Some(x) = t.mult.get() {
            put(f, 38, x / 20.0);
        }
        if let Some(x) = t.h_size.get().or_else(|| t.discards.get()) {
            put(f, 39, x / 10.0);
        }
    }
    if let Some(h) = a.type_ {
        f[40 + h as usize] = 1.0; // 40..52
    }
    if let Some(h) = a.to_do_poker_hand {
        f[40 + h as usize] = 1.0;
    }
    let set = c.center.proto().set;
    let k = match set {
        Set::Joker => 0,
        Set::Tarot => 1,
        Set::Planet => 2,
        Set::Spectral => 3,
        Set::Voucher => 4,
        Set::Booster => 5,
        _ => 6,
    };
    f[52 + k] = 1.0; // 52..59
    if let Some((s, r)) = c.front {
        put(f, 59, r as usize as f64 / 14.0);
        put(f, 60, 1.0 + s as usize as f64);
        // Clean one-hot suit (24..28) & seal (28..33) for playing cards in Standard Packs / Shop
        // (cols 24..33 are Joker-only scaling fields, always 0 on playing cards).
        f[24 + (s as usize).min(3)] = 1.0;
        f[28 + seal_idx(c.seal)] = 1.0;
    }
    if let Some(r) = c.center.proto().rarity {
        put(f, 61, r / 4.0);
    }
    if let Some(s) = c.seal {
        put(f, 62, 1.0 + s as usize as f64);
    }
}

fn shop_token(f: &mut [f32], c: &Card, z: Zone, pos: usize, money: f64) -> i32 {
    joker_feats(f, c, z, pos, money);
    TY_CENTER0 + c.center as i32
}

thread_local! {
    static PROBING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static LAST_PANIC: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
}

/// Message of the last panic caught by `probe` on this thread.
pub fn last_panic() -> String {
    LAST_PANIC.with(|m| m.borrow().clone())
}

/// Runs `f`, turning a panic into None without printing it (other panics print as usual).
pub fn probe<R>(f: impl FnOnce() -> R) -> Option<R> {
    static HOOK: std::sync::Once = std::sync::Once::new();
    HOOK.call_once(|| {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if PROBING.with(|p| p.get()) {
                let msg = info
                    .payload()
                    .downcast_ref::<&str>()
                    .map(|s| s.to_string())
                    .or_else(|| info.payload().downcast_ref::<String>().cloned())
                    .unwrap_or_default();
                LAST_PANIC.with(|m| *m.borrow_mut() = msg);
            } else {
                prev(info);
            }
        }));
    });
    let was = PROBING.with(|p| p.replace(true));
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).ok();
    PROBING.with(|p| p.set(was));
    r
}

/// `could_all_score` on precomputed (rank, suit, wild-or-stone) of the visible
/// cards, for the subset `m` (bit i = visible card i). No allocation.
pub fn shape_could_all_score(cards: &[(u8, u8, bool)], m: u32) -> bool {
    let mut n = 0;
    let mut rank_count = [0u8; 15];
    let mut suit = None;
    let mut flush = true;
    let (mut lo, mut hi, mut ace) = (u8::MAX, 0u8, false);
    for (i, &(r, s, special)) in cards.iter().enumerate() {
        if m >> i & 1 == 0 {
            continue;
        }
        if special {
            return true;
        }
        n += 1;
        rank_count[r as usize] += 1;
        match suit {
            None => suit = Some(s),
            Some(x) if x != s => flush = false,
            _ => {}
        }
        lo = lo.min(r);
        hi = hi.max(r);
        ace |= r == Rank::Ace as u8;
    }
    if n == 1 {
        return true;
    }
    let (mut groups, mut singles, mut max) = (0, 0, 0u8);
    for &c in &rank_count {
        if c == 1 {
            singles += 1;
        } else if c >= 2 {
            groups += 1;
        }
        max = max.max(c);
    }
    match n {
        2 | 3 => max as usize == n,
        4 => max == 4 || (groups == 2 && singles == 0),
        5 => {
            let distinct = singles == 5;
            // A-2-3-4-5: ranks 2..5 plus the ace.
            let wheel = distinct && ace && (2..=5).all(|r| rank_count[r] == 1);
            flush || (distinct && hi - lo == 4) || wheel || singles == 0
        }
        _ => singles == 0,
    }
}

/// Necessary condition for every card of a play to score, from ranks and suits
/// alone (the engine decides). Plays with Wild or Stone cards are passed through.
pub fn could_all_score(g: &Game, pos: &[usize]) -> bool {
    let cards: Vec<&PlayingCard> = pos.iter().map(|&p| g.pc(g.hand[p])).collect();
    if cards.iter().any(|c| matches!(c.center, C::m_wild | C::m_stone)) {
        return true;
    }
    let n = cards.len();
    if n == 1 {
        return true;
    }
    let mut ranks: Vec<i32> = cards.iter().map(|c| c.rank as i32).collect();
    ranks.sort_unstable();
    let mut counts: Vec<usize> = vec![];
    let mut k = 0;
    while k < n {
        let r = ranks[k];
        let c = ranks.iter().filter(|&&x| x == r).count();
        counts.push(c);
        k += c;
    }
    counts.sort_unstable_by(|a, b| b.cmp(a));
    let groups_only = counts.iter().all(|&c| c >= 2); // pairs, two pair, trips, full house, quads, five
    match n {
        2 | 3 => counts == [n],
        4 => counts == [4] || counts == [2, 2],
        5 => {
            let flush = cards.iter().all(|c| c.suit == cards[0].suit);
            let distinct = counts.len() == 5;
            let straight = distinct
                && (ranks[4] - ranks[0] == 4 || ranks == [2, 3, 4, 5, Rank::Ace as i32]);
            flush || straight || groups_only
        }
        _ => groups_only,
    }
}

/// Hand targets a pack card takes when chosen: (min, max); (0, 0) for none.
fn targets_range(c: &Card, hand: i32) -> (i32, i32) {
    let cfg = &c.center.proto().config;
    match cfg.max_highlighted {
        Some(mx) if c.front.is_none() => {
            let lo = cfg.min_highlighted.unwrap_or(1.0) as i32;
            (lo, (mx as i32).min(hand))
        }
        _ => (0, 0),
    }
}

// ---------------------------------------------------------------- the env

pub struct Env {
    pub cfg: Config,
    pub g: Game,
    pub seed: String,
    pub history: Vec<Action>,
    pub decisions: u32,
    pub ep_return: f32,
    pub restart: bool,
    pub start_ante: f64,
    pub last_ante: f64,
    pub rng: u64,
    pub seed_cursor: usize,
    pub env_index: usize,
    pub n_envs: usize,
    pub decision: Option<Decision>,
    /// Engine actions applied in the last step (policy's and automatic).
    pub last_actions: Vec<Action>,
    /// Episode starts abandoned because the engine panicked.
    pub unported_resets: u32,
    /// The win-ante boss has been cleared this episode (never `run.won`).
    pub won: bool,
    pub timing: Timing,
    /// Joker moves left in this phase (a shop visit, or until the next play/discard).
    pub rearranges_left: u32,
    /// Illegal steps in a row on the current decision (a stuck env is cut at 8).
    illegal_streak: u32,
    pub deck: C,
    pub stake: Stake,
    /// This episode began from a random build: its actions do not replay it,
    /// so it never feeds the restart pool.
    pub random_start: bool,
    /// Best log10 hand score achieved this episode (315.0 = naneinf).
    pub max_log10_score: f64,
    pub hit_naneinf: bool,
    phase: (u8, f64, f64, f64),
    /// Last computed critic peeks: (key, types, feats) of the privileged slots after the draw pile.
    peek_cache: std::sync::Mutex<Option<(u64, Vec<i32>, Vec<f32>)>>,
}

/// A copy for play-time search: fresh timing and an empty peek cache (the
/// copy is determinized, so its critic peeks must be recomputed).
impl Clone for Env {
    fn clone(&self) -> Self {
        Env {
            cfg: self.cfg.clone(),
            g: self.g.clone(),
            seed: self.seed.clone(),
            history: self.history.clone(),
            decisions: self.decisions,
            ep_return: self.ep_return,
            restart: self.restart,
            start_ante: self.start_ante,
            last_ante: self.last_ante,
            rng: self.rng,
            seed_cursor: self.seed_cursor,
            env_index: self.env_index,
            n_envs: self.n_envs,
            decision: self.decision.clone(),
            last_actions: self.last_actions.clone(),
            unported_resets: self.unported_resets,
            won: self.won,
            timing: Timing::default(),
            rearranges_left: self.rearranges_left,
            illegal_streak: self.illegal_streak,
            deck: self.deck,
            stake: self.stake,
            random_start: self.random_start,
            max_log10_score: self.max_log10_score,
            hit_naneinf: self.hit_naneinf,
            phase: self.phase,
            peek_cache: std::sync::Mutex::new(None),
        }
    }
}

/// Time spent per part of the env, for profiling (nanoseconds and counts).
#[derive(Default)]
pub struct Timing {
    pub step_ns: AtomicU64,
    pub cand_ns: AtomicU64,
    pub cand_plays: AtomicU64,
    pub cand_calls: AtomicU64,
    pub order_ns: AtomicU64,
    pub enum_ns: AtomicU64,
    pub screen_ns: AtomicU64,
    pub exact_ns: AtomicU64,
    pub order_tried: AtomicU64,
    pub peek_hits: AtomicU64,
    pub order_better: AtomicU64,
    pub probe_ns: AtomicU64,
    pub probes: AtomicU64,
    pub priv_ns: AtomicU64,
    pub reset_ns: AtomicU64,
    pub replay_actions: AtomicU64,
}

fn add(c: &AtomicU64, v: u64) {
    c.fetch_add(v, Relaxed);
}

fn since(t: Instant) -> u64 {
    t.elapsed().as_nanos() as u64
}

pub struct StepOut {
    pub reward: f32,
    pub terminal: bool,
    pub truncated: bool,
    pub periods: u32,
    pub illegal: bool,
    pub episode: Option<Episode>,
    /// The engine panicked (content not ported yet): the episode was cut.
    pub unported: Option<String>,
    /// The decision was a Joker move.
    pub moved: bool,
    /// The decision was a 1-step Joker swap.
    pub swapped: bool,
}

#[derive(Clone, Debug)]
pub struct Episode {
    pub env: usize,
    pub seed: String,
    pub ret: f32,
    pub decisions: u32,
    pub actions: usize,
    pub ante: f64,
    pub won: bool,
    pub restart: bool,
    pub start_ante: f64,
    pub deck: C,
    pub stake: Stake,
    pub random_start: bool,
    pub max_log10_score: f64,
    pub hit_naneinf: bool,
    /// Jokers held at the end, for build-variety stats.
    pub jokers: Vec<C>,
}

/// A recorded mid-run state: replaying `actions` from a new run on `seed`.
#[derive(Clone)]
pub struct RestartPoint {
    pub seed: String,
    pub deck: C,
    pub stake: Stake,
    pub actions: Vec<Action>,
}

const SEED_CHARS: &[u8] = b"123456789ABCDEFGHIJKLMNPQRSTUVWXYZ";

fn splitmix(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^ (z >> 31)
}

fn unit(s: &mut u64) -> f64 {
    (splitmix(s) >> 11) as f64 / (1u64 << 53) as f64
}

impl Env {
    /// Play-time search: replace everything a player cannot see with a fresh
    /// sample. Every future random draw comes from a new seed and the draw
    /// pile is reshuffled, so a rollout never sees the real game's future.
    /// What is on screen (hand, shop, packs, boss, tags) stays as it is.
    pub fn determinize(&mut self, seed: u64) {
        let mut x = seed;
        let s: String = (0..8).map(|_| SEED_CHARS[(splitmix(&mut x) % SEED_CHARS.len() as u64) as usize] as char).collect();
        self.g.rng = balatro_engine::rng::PseudoRandom::new(s.as_bytes());
        self.g.rng.math.randomseed(unit(&mut x));
        // Face-down hand cards are unknown too: deal them from the same pool.
        let g = &mut self.g;
        let down: Vec<usize> = (0..g.hand.len()).filter(|&i| g.pc(g.hand[i]).facing_back).collect();
        let mut d: Vec<PcId> = down.iter().map(|&i| g.hand[i]).chain(g.deck.iter().copied()).collect();
        g.rng.shuffle(&mut d, unit(&mut x));
        for (k, &i) in down.iter().enumerate() {
            g.pc_mut(g.hand[i]).facing_back = false;
            g.hand[i] = d[k];
            g.pc_mut(d[k]).facing_back = true;
        }
        g.deck = d[down.len()..].iter().copied().collect();
        self.rng = splitmix(&mut x);
        *self.peek_cache.lock().unwrap() = None;
    }

    pub fn new(cfg: Config, seed: u64, env_index: usize, n_envs: usize) -> Self {
        let rng = seed ^ (env_index as u64).wrapping_mul(0xD1B54A32D192ED03);
        let g = Game::new_run("AAAAAAAA", cfg.deck, cfg.stake);
        let (deck, stake) = (cfg.deck, cfg.stake);
        Env {
            cfg,
            g,
            seed: String::new(),
            history: vec![],
            decisions: 0,
            ep_return: 0.0,
            restart: false,
            start_ante: 1.0,
            last_ante: 1.0,
            rng,
            seed_cursor: env_index,
            env_index,
            n_envs,
            decision: None,
            last_actions: vec![],
            unported_resets: 0,
            won: false,
            timing: Timing::default(),
            rearranges_left: 0,
            illegal_streak: 0,
            deck,
            stake,
            random_start: false,
            max_log10_score: 0.0,
            hit_naneinf: false,
            phase: (255, -1.0, -1.0, -1.0),
            peek_cache: std::sync::Mutex::new(None),
        }
    }

    fn next_seed(&mut self) -> String {
        if !self.cfg.seeds.is_empty() {
            let s = self.cfg.seeds[self.seed_cursor % self.cfg.seeds.len()].clone();
            self.seed_cursor += self.n_envs;
            return s;
        }
        (0..8).map(|_| SEED_CHARS[(splitmix(&mut self.rng) % SEED_CHARS.len() as u64) as usize] as char).collect()
    }

    /// New episode: a fresh run, or a recorded mid-run state replayed. If the
    /// engine panics (unported content) the start is retried with another run.
    pub fn reset(&mut self, pool: &crate::restart::Pool) {
        let t0 = Instant::now();
        self.reset_retry(pool);
        add(&self.timing.reset_ns, since(t0));
    }

    fn reset_retry(&mut self, pool: &crate::restart::Pool) {
        for _ in 0..100 {
            if probe(|| self.reset_once(pool)).is_some() {
                return;
            }
            self.unported_resets += 1;
        }
        panic!("could not start an episode: {}", last_panic());
    }

    fn reset_once(&mut self, pool: &crate::restart::Pool) {
        self.restart = false;
        self.random_start = false;
        self.history.clear();
        let restart = if self.cfg.seeds.is_empty() && unit(&mut self.rng) < self.cfg.restart_frac {
            pool.sample(&mut self.rng)
        } else {
            None
        };
        match restart {
            Some(p) => {
                (self.deck, self.stake) = (p.deck, p.stake);
                self.g = Game::new_run(&p.seed, p.deck, p.stake);
                for a in &p.actions {
                    self.g.step(a).expect("restart replay diverged");
                }
                add(&self.timing.replay_actions, p.actions.len() as u64);
                self.seed = p.seed;
                self.history = p.actions;
                self.restart = true;
            }
            None => {
                self.seed = self.next_seed();
                (self.deck, self.stake) = match self.cfg.mix.len() {
                    0 => (self.cfg.deck, self.cfg.stake),
                    n => self.cfg.mix[pool.pick(&mut self.rng, n)],
                };
                self.g = Game::new_run(&self.seed, self.deck, self.stake);
                if self.cfg.seeds.is_empty() && self.cfg.endless && unit(&mut self.rng) < self.cfg.endless_start_frac {
                    self.endless_build();
                    self.random_start = true;
                } else if self.cfg.seeds.is_empty() && !self.cfg.endless && unit(&mut self.rng) < self.cfg.combo_start_frac {
                    self.combo_build();
                    self.random_start = true;
                } else if self.cfg.seeds.is_empty() && unit(&mut self.rng) < self.cfg.random_start_frac {
                    self.random_build();
                    self.random_start = true;
                }
            }
        }
        self.decisions = 0;
        self.ep_return = 0.0;
        self.max_log10_score = 0.0;
        self.hit_naneinf = false;
        // A restored state is past its win only if its ante is past the win ante.
        self.won = self.g.ante > self.g.run.win_ante;
        self.start_ante = self.g.ante;
        self.last_ante = self.g.ante;
        self.last_actions.clear();
        let mut acc = Acc::default();
        self.advance(&mut acc, pool);
    }

    /// Exponential-engine head start for Endless high-score curriculum (training only).
    /// Teaches the policy how to pilot, econ-farm, copier-swap, and scale high-score
    /// engines so the critic propagates their value back to Ante 1 fresh runs.
    fn endless_build(&mut self) {
        use balatro_engine::card::Suit;
        let arch = (splitmix(&mut self.rng) % 4) as usize;
        let add_j = |g: &mut Game, c: C| {
            if (g.jokers.len() as f64) < g.joker_limit {
                let card = g.new_card(c);
                g.add_joker_to_deck(card);
            }
        };
        let add_v = |g: &mut Game, c: C| {
            g.used_vouchers[c as usize] = true;
            if c == C::v_retcon {
                g.used_vouchers[C::v_directors_cut as usize] = true;
            }
        };
        match arch {
            0 => {
                // Baron + Mime + Blueprint/Brainstorm + Red-Seal Gold/Steel Kings.
                add_j(&mut self.g, C::j_baron);
                add_j(&mut self.g, C::j_mime);
                add_j(&mut self.g, if splitmix(&mut self.rng) % 2 == 0 { C::j_blueprint } else { C::j_brainstorm });
                let n_fix = 6 + (splitmix(&mut self.rng) % 7) as usize;
                for i in 0..n_fix.min(self.g.playing_cards.len()) {
                    let id = self.g.playing_cards[i];
                    let c = self.g.pc_mut(id);
                    c.rank = Rank::King;
                    c.suit = Suit::Hearts;
                    c.seal = Some(SealKind::Red);
                    c.center = if i % 2 == 0 { C::m_steel } else { C::m_gold };
                }
                self.g.level_up_hand(H::HighCard, 4.0);
                if splitmix(&mut self.rng) % 2 == 0 {
                    add_v(&mut self.g, C::v_retcon);
                }
                self.g.dollars += 35.0;
            }
            1 => {
                // Triboulet / Idol + Sock & Buskin + Blueprint + homogenized Red-Seal Kings.
                add_j(&mut self.g, if splitmix(&mut self.rng) % 2 == 0 { C::j_triboulet } else { C::j_idol });
                add_j(&mut self.g, C::j_sock_and_buskin);
                add_j(&mut self.g, C::j_blueprint);
                let n_fix = 14 + (splitmix(&mut self.rng) % 10) as usize;
                for i in 0..n_fix.min(self.g.playing_cards.len()) {
                    let id = self.g.playing_cards[i];
                    let c = self.g.pc_mut(id);
                    c.rank = Rank::King;
                    c.suit = Suit::Hearts;
                    if i < 8 {
                        c.seal = Some(SealKind::Red);
                        c.center = if i % 3 == 0 { C::m_glass } else { C::m_gold };
                    }
                }
                self.g.level_up_hand(H::FlushFive, 3.0);
                self.g.level_up_hand(H::FiveofaKind, 3.0);
                self.g.dollars += 35.0;
            }
            2 => {
                // Perkeo + Blueprint + Observatory/Cryptid negative consumable stack.
                add_j(&mut self.g, C::j_perkeo);
                add_j(&mut self.g, C::j_blueprint);
                add_j(&mut self.g, if splitmix(&mut self.rng) % 2 == 0 { C::j_baron } else { C::j_mime });
                let use_cryptid = splitmix(&mut self.rng) % 2 == 0;
                if !use_cryptid {
                    add_v(&mut self.g, C::v_observatory);
                    add_v(&mut self.g, C::v_telescope);
                }
                let cons_c = if use_cryptid { C::c_cryptid } else { C::c_pluto };
                let n_neg = 4 + (splitmix(&mut self.rng) % 5) as usize;
                for _ in 0..n_neg {
                    if self.g.consumeables.len() < balatro_engine::game::MAX_CONSUMABLES {
                        let mut c = self.g.new_card(cons_c);
                        c.edition = Edition::Negative;
                        self.g.consumeable_limit += 1.0;
                        self.g.consumeables.push(c);
                    }
                }
                for i in 0..4.min(self.g.playing_cards.len()) {
                    let id = self.g.playing_cards[i];
                    let c = self.g.pc_mut(id);
                    c.rank = Rank::King;
                    c.suit = Suit::Hearts;
                    c.seal = Some(SealKind::Red);
                    c.center = C::m_steel;
                }
                self.g.dollars += 35.0;
            }
            _ => {
                // High-econ copier engine: Mail/Ticket + Blueprint + Brainstorm + DNA.
                add_j(&mut self.g, if splitmix(&mut self.rng) % 2 == 0 { C::j_mail } else { C::j_ticket });
                add_j(&mut self.g, C::j_blueprint);
                add_j(&mut self.g, C::j_brainstorm);
                add_j(&mut self.g, C::j_dna);
                for i in 0..6.min(self.g.playing_cards.len()) {
                    let id = self.g.playing_cards[i];
                    let c = self.g.pc_mut(id);
                    c.rank = Rank::King;
                    c.suit = Suit::Hearts;
                    c.seal = Some(if i % 2 == 0 { SealKind::Red } else { SealKind::Purple });
                    c.center = C::m_gold;
                }
                self.g.dollars += 55.0;
            }
        }
    }

    /// Hybrid Deck-Aware Gold-Stake combo & full-slot pivot curriculum (training only).
    /// Combines offline Rust synergy-miner discoveries across all 150 Jokers × deck families
    /// with proven Gold Stake C++ meta builds across all 15 decks × 8 stakes:
    /// - On specialized decks (Plasma, Anaglyph, Black, Painted, Abandoned, Checkered, Ghost,
    ///   Nebula, Green), 50% of combo starts draw from that deck's highest-synergy engines
    ///   (e.g. Chips-first Stuntman/Bull/Arrowhead on Plasma, stacked Double Tags on Anaglyph,
    ///   Burglar/6-slot survival on Black, Stencil/Steel on Painted, Fibonacci/Shortcut/Pareidolia
    ///   on Abandoned, Ancient/Arrowhead/Bloodstone on Checkered).
    /// - 50% full 2-piece combos (piloting + high critic value V(A+B)) / 50% half-combo +
    ///   full-slot weak fillers + $35 cash (active shop rolldowns + 1-step Joker SWAP).
    fn combo_build(&mut self) {
        use balatro_engine::card::Suit;
        let half = (splitmix(&mut self.rng) % 2) == 1;
        let pick = |rng: &mut u64, xs: &[C]| xs[(splitmix(rng) % xs.len() as u64) as usize];
        let add_j = |g: &mut Game, c: C| {
            if (g.jokers.len() as f64) < g.joker_limit && !g.jokers.iter().any(|j| j.center == c) {
                let card = g.new_card(c);
                g.add_joker_to_deck(card);
            }
        };
        let n_pc = self.g.playing_cards.len();
        let set_cards = |g: &mut Game, rng: &mut u64, count: usize, rank: Option<Rank>, suit: Option<Suit>, center: Option<C>, seal: Option<SealKind>| {
            if n_pc == 0 {
                return;
            }
            let off = (splitmix(rng) % n_pc as u64) as usize;
            for k in 0..count.min(n_pc) {
                let id = g.playing_cards[(off + k * 7) % n_pc];
                let c = g.pc_mut(id);
                if let Some(r) = rank {
                    c.rank = r;
                }
                if let Some(s) = suit {
                    c.suit = s;
                }
                if let Some(m) = center {
                    c.center = m;
                }
                if let Some(se) = seal {
                    c.seal = Some(se);
                }
            }
        };

        let mut keep_slots_empty = false;
        let deck_tailored = (splitmix(&mut self.rng) % 2) == 0;
        let mut handled_deck = false;
        if deck_tailored {
            match self.deck {
                C::b_plasma => {
                    handled_deck = true;
                    match splitmix(&mut self.rng) % 6 {
                        0 => {
                            // Mined #1 Plasma (217k): Stuntman + Blueprint/Brainstorm
                            add_j(&mut self.g, C::j_stuntman);
                            if !half {
                                let cp = pick(&mut self.rng, &[C::j_blueprint, C::j_brainstorm]);
                                add_j(&mut self.g, cp);
                            }
                        }
                        1 => {
                            // Plasma Chips+Mult cash engine: Bull + Bootstraps + Econ ($45)
                            add_j(&mut self.g, C::j_bull);
                            if !half {
                                let b = pick(&mut self.rng, &[C::j_bootstraps, C::j_golden, C::j_rocket]);
                                add_j(&mut self.g, b);
                            }
                            self.g.dollars += 45.0;
                        }
                        2 => {
                            // Mined Plasma Spade Chips (36k): Arrowhead + Hanging Chad / Smeared
                            add_j(&mut self.g, C::j_arrowhead);
                            if !half {
                                let r = pick(&mut self.rng, &[C::j_hanging_chad, C::j_smeared, C::j_selzer]);
                                add_j(&mut self.g, r);
                                set_cards(&mut self.g, &mut self.rng, 6, None, Some(Suit::Spades), None, None);
                            }
                        }
                        3 => {
                            // Plasma Wee + Hack/Chad 2s chip scaling
                            add_j(&mut self.g, C::j_wee);
                            if !half {
                                let r = pick(&mut self.rng, &[C::j_hack, C::j_hanging_chad]);
                                add_j(&mut self.g, r);
                            }
                            set_cards(&mut self.g, &mut self.rng, 5, Some(Rank::Two), None, Some(C::m_lucky), None);
                        }
                        4 => {
                            // Mined Plasma (5.0x syn): Scary Face + Pareidolia / Sock & Buskin
                            add_j(&mut self.g, C::j_scary_face);
                            if !half {
                                let r = pick(&mut self.rng, &[C::j_pareidolia, C::j_sock_and_buskin, C::j_hanging_chad]);
                                add_j(&mut self.g, r);
                            }
                        }
                        _ => {
                            // Plasma scaling Chips: Square/Runner/Blue Joker/Banner/Hiker
                            let a = pick(&mut self.rng, &[C::j_runner, C::j_square, C::j_blue_joker, C::j_hiker]);
                            add_j(&mut self.g, a);
                            if !half {
                                let b = pick(&mut self.rng, &[C::j_shortcut, C::j_banner, C::j_stuntman]);
                                add_j(&mut self.g, b);
                            }
                        }
                    }
                }
                C::b_anaglyph => {
                    handled_deck = true;
                    // Queue 2-3 Double Tags so policy practices cashing stacked Double Tags on high-value Skip Tags!
                    let n_tags = 2 + (splitmix(&mut self.rng) % 2) as usize;
                    for _ in 0..n_tags {
                        self.g.add_new_tag(T::tag_double);
                    }
                    let core = pick(&mut self.rng, &[C::j_hologram, C::j_constellation, C::j_card_sharp, C::j_stuntman, C::j_photograph, C::j_blueprint]);
                    add_j(&mut self.g, core);
                    if !half {
                        let p2 = pick(&mut self.rng, &[C::j_hanging_chad, C::j_golden, C::j_green_joker, C::j_certificate]);
                        add_j(&mut self.g, p2);
                        self.g.dollars += 20.0;
                    }
                }
                C::b_black => {
                    handled_deck = true;
                    // Black Deck (-1 Hand, +1 Joker slot): restore hand/discard economy + 6-slot scaling
                    match splitmix(&mut self.rng) % 3 {
                        0 => {
                            add_j(&mut self.g, C::j_burglar);
                            if !half {
                                let s = pick(&mut self.rng, &[C::j_green_joker, C::j_supernova, C::j_card_sharp, C::j_square]);
                                add_j(&mut self.g, s);
                            }
                        }
                        1 => {
                            let u = pick(&mut self.rng, &[C::j_drunkard, C::j_merry_andy]);
                            add_j(&mut self.g, u);
                            if !half {
                                let s = pick(&mut self.rng, &[C::j_mail, C::j_burnt, C::j_card_sharp, C::j_photograph]);
                                add_j(&mut self.g, s);
                                set_cards(&mut self.g, &mut self.rng, 2, None, None, None, Some(SealKind::Blue));
                            }
                        }
                        _ => {
                            let e = pick(&mut self.rng, &[C::j_golden, C::j_mail, C::j_cloud_9]);
                            add_j(&mut self.g, e);
                            if !half {
                                let s1 = pick(&mut self.rng, &[C::j_green_joker, C::j_trousers, C::j_hologram]);
                                let s2 = pick(&mut self.rng, &[C::j_card_sharp, C::j_constellation, C::j_blueprint]);
                                add_j(&mut self.g, s1);
                                add_j(&mut self.g, s2);
                            }
                        }
                    }
                }
                C::b_painted => {
                    handled_deck = true;
                    // Painted Deck (4 slots, +2 hand size): ultra-slot-efficient 2-Joker & held-in-hand engines
                    match splitmix(&mut self.rng) % 4 {
                        0 => {
                            // Mined Stencil + Blueprint with empty slots!
                            add_j(&mut self.g, C::j_stencil);
                            if !half {
                                let cp = pick(&mut self.rng, &[C::j_blueprint, C::j_brainstorm]);
                                add_j(&mut self.g, cp);
                                keep_slots_empty = true;
                            }
                        }
                        1 => {
                            // 10-card hand Baron / Shoot the Moon + Mime + Steel
                            let pay = pick(&mut self.rng, &[C::j_baron, C::j_shoot_the_moon]);
                            add_j(&mut self.g, pay);
                            if !half {
                                add_j(&mut self.g, C::j_mime);
                                self.g.level_up_hand(H::HighCard, 2.0);
                            }
                            let r = if pay == C::j_shoot_the_moon { Rank::Queen } else { Rank::King };
                            set_cards(&mut self.g, &mut self.rng, 6, Some(r), None, Some(C::m_steel), None);
                        }
                        2 => {
                            add_j(&mut self.g, C::j_photograph);
                            if !half {
                                add_j(&mut self.g, C::j_hanging_chad);
                            }
                            set_cards(&mut self.g, &mut self.rng, 3, Some(Rank::King), None, Some(C::m_glass), None);
                        }
                        _ => {
                            // Mined Painted (5.25x syn): Ancient + Hanging Chad / Seltzer
                            add_j(&mut self.g, C::j_ancient);
                            if !half {
                                let r = pick(&mut self.rng, &[C::j_hanging_chad, C::j_selzer, C::j_blueprint]);
                                add_j(&mut self.g, r);
                                self.g.level_up_hand(H::Flush, 2.0);
                            }
                        }
                    }
                }
                C::b_abandoned => {
                    handled_deck = true;
                    // Abandoned Deck (40 cards, no faces): Fibonacci/Hack, Straight, Pareidolia, Wee, Scholar, Blue Seals
                    match splitmix(&mut self.rng) % 5 {
                        0 => {
                            // Fibonacci + Hack (2/3/5 retriggers!)
                            add_j(&mut self.g, C::j_fibonacci);
                            if !half {
                                let r = pick(&mut self.rng, &[C::j_hack, C::j_hanging_chad, C::j_selzer]);
                                add_j(&mut self.g, r);
                            }
                        }
                        1 => {
                            // 40-card Straight machine: Shortcut + Runner + Four Fingers
                            add_j(&mut self.g, C::j_runner);
                            if !half {
                                add_j(&mut self.g, C::j_shortcut);
                                self.g.level_up_hand(H::Straight, 2.0);
                            }
                        }
                        2 => {
                            // Mined Abandoned #1 synergy (5.50x): Pareidolia unlocks face synergies on Abandoned!
                            add_j(&mut self.g, C::j_pareidolia);
                            if !half {
                                let pay = pick(&mut self.rng, &[C::j_smiley, C::j_scary_face, C::j_photograph, C::j_midas_mask]);
                                add_j(&mut self.g, pay);
                                if pay == C::j_midas_mask {
                                    add_j(&mut self.g, C::j_vampire);
                                }
                            }
                        }
                        3 => {
                            // Scholar + Hanging Chad + Aces OR Wee + Hack + 2s
                            if splitmix(&mut self.rng) % 2 == 0 {
                                add_j(&mut self.g, C::j_scholar);
                                if !half {
                                    add_j(&mut self.g, C::j_hanging_chad);
                                }
                            } else {
                                add_j(&mut self.g, C::j_wee);
                                if !half {
                                    add_j(&mut self.g, C::j_hack);
                                }
                                set_cards(&mut self.g, &mut self.rng, 4, Some(Rank::Two), None, Some(C::m_lucky), None);
                            }
                        }
                        _ => {
                            // 40-card Blue Seal / Certificate / Hologram hyper-consistency
                            add_j(&mut self.g, C::j_hologram);
                            if !half {
                                add_j(&mut self.g, C::j_certificate);
                            }
                            set_cards(&mut self.g, &mut self.rng, 3, None, None, None, Some(SealKind::Blue));
                        }
                    }
                }
                C::b_checkered => {
                    handled_deck = true;
                    // Checkered Deck (Spades + Hearts only): mined #1 (833k, 27.7x syn) Ancient + Seltzer/Blueprint!
                    match splitmix(&mut self.rng) % 4 {
                        0 => {
                            add_j(&mut self.g, C::j_ancient);
                            if !half {
                                let r = pick(&mut self.rng, &[C::j_selzer, C::j_blueprint, C::j_brainstorm, C::j_hanging_chad]);
                                add_j(&mut self.g, r);
                                self.g.level_up_hand(H::Flush, 2.0);
                            }
                        }
                        1 => {
                            // Mined Checkered (54.7k, 5.0x syn): Arrowhead + Seltzer / Hanging Chad
                            add_j(&mut self.g, C::j_arrowhead);
                            if !half {
                                let r = pick(&mut self.rng, &[C::j_selzer, C::j_hanging_chad, C::j_blueprint]);
                                add_j(&mut self.g, r);
                                self.g.level_up_hand(H::Flush, 2.0);
                            }
                        }
                        2 => {
                            add_j(&mut self.g, C::j_bloodstone);
                            if !half {
                                let r = pick(&mut self.rng, &[C::j_oops, C::j_hanging_chad, C::j_selzer]);
                                add_j(&mut self.g, r);
                                self.g.level_up_hand(H::Flush, 2.0);
                            }
                        }
                        _ => {
                            // Play Hearts, hold all Spades -> free x3 Blackboard every hand!
                            add_j(&mut self.g, C::j_blackboard);
                            if !half {
                                let s = pick(&mut self.rng, &[C::j_lusty_joker, C::j_bloodstone, C::j_stuntman]);
                                add_j(&mut self.g, s);
                            }
                        }
                    }
                }
                C::b_ghost => {
                    handled_deck = true;
                    // Ghost Deck: Polychrome (Hexed) scaling core + Blue Seals
                    let core = pick(&mut self.rng, &[C::j_hologram, C::j_constellation, C::j_green_joker, C::j_stencil, C::j_wee, C::j_vampire]);
                    if (self.g.jokers.len() as f64) < self.g.joker_limit {
                        let mut card = self.g.new_card(core);
                        card.edition = Edition::Polychrome;
                        self.g.add_joker_to_deck(card);
                    }
                    if !half {
                        if core == C::j_stencil {
                            keep_slots_empty = true;
                        } else {
                            let p2 = pick(&mut self.rng, &[C::j_blueprint, C::j_certificate, C::j_card_sharp, C::j_hanging_chad]);
                            add_j(&mut self.g, p2);
                        }
                    }
                    set_cards(&mut self.g, &mut self.rng, 2, None, None, None, Some(SealKind::Blue));
                }
                C::b_nebula => {
                    handled_deck = true;
                    // Nebula Deck (-1 Discard + Telescope): zero-discard Pair/High Card planet engines
                    let a = pick(&mut self.rng, &[C::j_constellation, C::j_burnt, C::j_green_joker]);
                    add_j(&mut self.g, a);
                    if !half {
                        let b = pick(&mut self.rng, &[C::j_blueprint, C::j_card_sharp, C::j_burglar]);
                        add_j(&mut self.g, b);
                        self.g.level_up_hand(H::Pair, 2.0);
                    }
                    set_cards(&mut self.g, &mut self.rng, 3, None, None, None, Some(SealKind::Blue));
                }
                C::b_green => {
                    handled_deck = true;
                    // Green Deck (no interest, $ per leftover hand/discard): 1-hand burst + cash engines
                    let a = pick(&mut self.rng, &[C::j_stuntman, C::j_bull, C::j_photograph, C::j_burglar]);
                    add_j(&mut self.g, a);
                    if !half {
                        let b = pick(&mut self.rng, &[C::j_blackboard, C::j_bootstraps, C::j_hanging_chad, C::j_green_joker]);
                        add_j(&mut self.g, b);
                        self.g.dollars += 30.0;
                    }
                }
                _ => {}
            }
        }

        if !handled_deck {
            // 20 Universal Gold-Stake Synergy Archetypes (original 12 + 8 newly mined & C++ meta winners)
            let arch = (splitmix(&mut self.rng) % 20) as usize;
            match arch {
                0 => {
                    // 1. Photochad (Photograph + Hanging Chad + Glass/Lucky faces)
                    if half {
                        let c = pick(&mut self.rng, &[C::j_photograph, C::j_hanging_chad]);
                        add_j(&mut self.g, c);
                        set_cards(&mut self.g, &mut self.rng, 2, Some(Rank::King), None, Some(C::m_lucky), None);
                    } else {
                        add_j(&mut self.g, C::j_photograph);
                        add_j(&mut self.g, C::j_hanging_chad);
                        set_cards(&mut self.g, &mut self.rng, 2, Some(Rank::King), None, Some(C::m_glass), None);
                        set_cards(&mut self.g, &mut self.rng, 2, Some(Rank::Queen), None, Some(C::m_lucky), None);
                        self.g.level_up_hand(H::Pair, 1.0);
                    }
                }
                1 => {
                    // 2. Blue Seal Pair / High Card engine
                    set_cards(&mut self.g, &mut self.rng, if half { 2 } else { 3 }, None, None, None, Some(SealKind::Blue));
                    add_j(&mut self.g, C::j_golden);
                    if !half {
                        let c = pick(&mut self.rng, &[C::j_mime, C::j_card_sharp, C::j_hologram]);
                        add_j(&mut self.g, c);
                        self.g.level_up_hand(H::Pair, 2.0);
                        self.g.dollars += 20.0;
                    }
                }
                2 => {
                    // 3. Blueprint / Brainstorm copier + scaling / econ engine
                    let copier = pick(&mut self.rng, &[C::j_blueprint, C::j_brainstorm]);
                    add_j(&mut self.g, copier);
                    if !half {
                        let eng = pick(&mut self.rng, &[C::j_mail, C::j_burnt, C::j_hologram, C::j_constellation, C::j_space]);
                        add_j(&mut self.g, eng);
                        self.g.dollars += 20.0;
                    }
                }
                3 => {
                    // 4. Vampire + Midas Mask / Marble enhancement engine
                    if half {
                        let c = pick(&mut self.rng, &[C::j_vampire, C::j_midas_mask]);
                        add_j(&mut self.g, c);
                        set_cards(&mut self.g, &mut self.rng, 3, Some(Rank::King), None, Some(C::m_mult), None);
                    } else {
                        let maker = pick(&mut self.rng, &[C::j_midas_mask, C::j_marble]);
                        add_j(&mut self.g, maker);
                        add_j(&mut self.g, C::j_vampire);
                        set_cards(&mut self.g, &mut self.rng, 4, Some(Rank::Queen), None, Some(C::m_gold), None);
                    }
                }
                4 => {
                    // 5. Wee Joker + Hack / Hanging Chad retrigger 2s
                    if half {
                        let c = pick(&mut self.rng, &[C::j_wee, C::j_hack]);
                        add_j(&mut self.g, c);
                        set_cards(&mut self.g, &mut self.rng, 3, Some(Rank::Two), None, Some(C::m_lucky), None);
                    } else {
                        add_j(&mut self.g, C::j_wee);
                        let ret = pick(&mut self.rng, &[C::j_hack, C::j_hanging_chad]);
                        add_j(&mut self.g, ret);
                        set_cards(&mut self.g, &mut self.rng, 5, Some(Rank::Two), None, Some(C::m_lucky), None);
                    }
                }
                5 => {
                    // 6. Sock & Buskin face retrigger engine
                    add_j(&mut self.g, C::j_sock_and_buskin);
                    if half {
                        set_cards(&mut self.g, &mut self.rng, 2, Some(Rank::King), None, Some(C::m_mult), None);
                    } else {
                        let pay = pick(&mut self.rng, &[C::j_smiley, C::j_scary_face, C::j_business, C::j_photograph, C::j_triboulet]);
                        add_j(&mut self.g, pay);
                        if pay == C::j_smiley {
                            add_j(&mut self.g, C::j_scary_face);
                        }
                        set_cards(&mut self.g, &mut self.rng, 4, Some(Rank::King), None, Some(C::m_glass), None);
                    }
                }
                6 => {
                    // 7. Held-in-hand Mime + Baron / Shoot the Moon Steel engine
                    if half {
                        let c = pick(&mut self.rng, &[C::j_mime, C::j_baron, C::j_shoot_the_moon]);
                        add_j(&mut self.g, c);
                        let r = if c == C::j_shoot_the_moon { Rank::Queen } else { Rank::King };
                        set_cards(&mut self.g, &mut self.rng, 3, Some(r), None, Some(C::m_steel), None);
                    } else {
                        let pay = pick(&mut self.rng, &[C::j_baron, C::j_shoot_the_moon]);
                        add_j(&mut self.g, pay);
                        add_j(&mut self.g, C::j_mime);
                        let r = if pay == C::j_shoot_the_moon { Rank::Queen } else { Rank::King };
                        set_cards(&mut self.g, &mut self.rng, 5, Some(r), None, Some(C::m_steel), None);
                        self.g.level_up_hand(H::HighCard, 2.0);
                    }
                }
                7 => {
                    // 8. Campfire + Econ buy/sell engine
                    add_j(&mut self.g, C::j_campfire);
                    if !half {
                        let econ = pick(&mut self.rng, &[C::j_chaos, C::j_cloud_9, C::j_rocket]);
                        add_j(&mut self.g, econ);
                        self.g.dollars += 30.0;
                    }
                }
                8 => {
                    // 9. Mined #1 Blue synergy (4.50x): Stuntman + Blackboard / Raised Fist / Card Sharp
                    add_j(&mut self.g, C::j_stuntman);
                    if !half {
                        let mult = pick(&mut self.rng, &[C::j_blackboard, C::j_card_sharp, C::j_raised_fist, C::j_acrobat]);
                        add_j(&mut self.g, mult);
                        self.g.level_up_hand(H::HighCard, 2.0);
                    }
                }
                9 => {
                    // 10. Straight / Flush shape-synergy engine
                    let straight = splitmix(&mut self.rng) % 2 == 0;
                    if straight {
                        add_j(&mut self.g, C::j_runner);
                        if !half {
                            add_j(&mut self.g, C::j_shortcut);
                            self.g.level_up_hand(H::Straight, 2.0);
                        }
                    } else {
                        let pay = pick(&mut self.rng, &[C::j_ancient, C::j_bloodstone]);
                        add_j(&mut self.g, pay);
                        if !half {
                            add_j(&mut self.g, C::j_smeared);
                            add_j(&mut self.g, C::j_four_fingers);
                            self.g.level_up_hand(H::Flush, 2.0);
                        }
                    }
                }
                10 => {
                    // 11. Spare Trousers + Square / Card Sharp Two Pair engine
                    add_j(&mut self.g, C::j_trousers);
                    if !half {
                        let pair = pick(&mut self.rng, &[C::j_square, C::j_card_sharp]);
                        add_j(&mut self.g, pair);
                        self.g.level_up_hand(H::TwoPair, 2.0);
                    }
                }
                11 => {
                    // 12. Lucky Cat + Oops! All 6s / Hanging Chad Lucky engine
                    if half {
                        let c = pick(&mut self.rng, &[C::j_lucky_cat, C::j_oops]);
                        add_j(&mut self.g, c);
                        set_cards(&mut self.g, &mut self.rng, 3, None, None, Some(C::m_lucky), None);
                    } else {
                        add_j(&mut self.g, C::j_lucky_cat);
                        let ret = pick(&mut self.rng, &[C::j_oops, C::j_hanging_chad]);
                        add_j(&mut self.g, ret);
                        set_cards(&mut self.g, &mut self.rng, 5, None, None, Some(C::m_lucky), None);
                    }
                }
                12 => {
                    // 13. Mined empty-slot multiplier: Joker Stencil + Blueprint/Brainstorm (x16!)
                    add_j(&mut self.g, C::j_stencil);
                    if !half {
                        let cp = pick(&mut self.rng, &[C::j_blueprint, C::j_brainstorm]);
                        add_j(&mut self.g, cp);
                        keep_slots_empty = true;
                    }
                }
                13 => {
                    // 14. C++ Meta: Hologram + Certificate / Marble / DNA (card generation + Seals!)
                    add_j(&mut self.g, C::j_hologram);
                    if !half {
                        let gen = pick(&mut self.rng, &[C::j_certificate, C::j_marble, C::j_dna]);
                        add_j(&mut self.g, gen);
                    }
                }
                14 => {
                    // 15. Mined cash-scaling pair: Bull + Bootstraps + $45 cash
                    add_j(&mut self.g, C::j_bull);
                    if !half {
                        add_j(&mut self.g, C::j_bootstraps);
                    }
                    self.g.dollars += 45.0;
                }
                15 => {
                    // 16. Mined top scorer: Ancient + Seltzer / Smeared / Hanging Chad
                    add_j(&mut self.g, C::j_ancient);
                    if !half {
                        let r = pick(&mut self.rng, &[C::j_smeared, C::j_selzer, C::j_hanging_chad]);
                        add_j(&mut self.g, r);
                        self.g.level_up_hand(H::Flush, 2.0);
                    }
                }
                16 => {
                    // 17. Mined universal non-face synergy: Fibonacci + Hack / Hanging Chad
                    add_j(&mut self.g, C::j_fibonacci);
                    if !half {
                        let r = pick(&mut self.rng, &[C::j_hack, C::j_hanging_chad]);
                        add_j(&mut self.g, r);
                    }
                }
                17 => {
                    // 18. C++ Meta: Burnt Joker + Blueprint / Brainstorm free +2 levels/round
                    add_j(&mut self.g, C::j_burnt);
                    if !half {
                        let cp = pick(&mut self.rng, &[C::j_blueprint, C::j_brainstorm]);
                        add_j(&mut self.g, cp);
                        self.g.level_up_hand(H::HighCard, 1.0);
                    }
                }
                18 => {
                    // 19. C++ Meta: Green Joker + Burglar (+7 Mult/round nonstop!)
                    add_j(&mut self.g, C::j_green_joker);
                    if !half {
                        add_j(&mut self.g, C::j_burglar);
                    }
                }
                _ => {
                    // 20. Guaranteed x1.5 Heart engine: Bloodstone + Oops! All 6s
                    add_j(&mut self.g, C::j_bloodstone);
                    if !half {
                        add_j(&mut self.g, C::j_oops);
                        set_cards(&mut self.g, &mut self.rng, 6, None, Some(Suit::Hearts), None, None);
                    }
                }
            }
        }

        if half && !keep_slots_empty {
            // Fill remaining slots up to joker_limit with weak flat fillers + $35 cash
            // so the agent immediately practices active shop rolldowns and 1-step Joker SWAPs!
            const FILLERS: [C; 10] = [
                C::j_joker, C::j_jolly, C::j_zany, C::j_sly, C::j_greedy_joker,
                C::j_lusty_joker, C::j_mystic_summit, C::j_ice_cream, C::j_popcorn, C::j_odd_todd,
            ];
            let mut tries = 0;
            while (self.g.jokers.len() as f64) < self.g.joker_limit && tries < 20 {
                tries += 1;
                let f = pick(&mut self.rng, &FILLERS);
                add_j(&mut self.g, f);
            }
            if (self.stake as usize) >= (Stake::stake_black as usize)
                && self.g.jokers.len() >= 3
                && unit(&mut self.rng) < 0.30
            {
                if let Some(last) = self.g.jokers.last_mut() {
                    last.ability.eternal = true;
                }
            }
            self.g.dollars += 35.0;
        }
    }

    /// A random build on a fresh run, as if earlier choices had gone another
    /// way: 1-3 Jokers at shop rarity odds (70/25/5), one or two hand types
    /// levelled up, a little money. Everything else is the seed's own run.
    fn random_build(&mut self) {
        let mut jokers: [Vec<C>; 3] = Default::default();
        for &c in balatro_engine::data::ALL_CENTERS.iter() {
            let p = c.proto();
            if let (Set::Joker, Some(r)) = (p.set, p.rarity) {
                if (1.0..=3.0).contains(&r) {
                    jokers[r as usize - 1].push(c);
                }
            }
        }
        let n = 1 + (splitmix(&mut self.rng) % 3) as usize;
        let mut have: Vec<C> = vec![];
        while have.len() < n.min(self.g.joker_limit as usize) {
            let u = unit(&mut self.rng);
            let pool = &jokers[if u < 0.70 { 0 } else if u < 0.95 { 1 } else { 2 }];
            let c = pool[(splitmix(&mut self.rng) % pool.len() as u64) as usize];
            if !have.contains(&c) {
                have.push(c);
                let card = self.g.new_card(c);
                self.g.add_joker_to_deck(card);
            }
        }
        for _ in 0..1 + splitmix(&mut self.rng) % 2 {
            let h = balatro_engine::data::ALL_HANDS[3 + (splitmix(&mut self.rng) % 9) as usize]; // the nine base hands
            self.g.level_up_hand(h, (1 + splitmix(&mut self.rng) % 3) as f64);
        }
        self.g.dollars += (splitmix(&mut self.rng) % 11) as f64;
    }

    /// Apply one engine action and account for it. A win is the round that
    /// clears the boss at the win ante (the hand that moves SELECTING_HAND to
    /// ROUND_EVAL). `G.GAME.won` (engine `run.won`) is never read: the game sets
    /// it when the Ante 8 boss is lost too (docs/porting/endless.md).
    fn apply(&mut self, a: Action, acc: &mut Acc) -> bool {
        let before = self.g.run.state;
        let boss = self.g.blind.is_boss_type();
        let ante = self.g.ante;
        let chips_before = self.g.chips;
        let is_skip = matches!(a, Action::Skip);
        let is_play = matches!(a, Action::Play(_));
        if self.g.step(&a).is_err() {
            return false;
        }
        self.history.push(a.clone());
        self.last_actions.push(a);
        let after = self.g.run.state;
        if before == GState::BlindSelect && is_skip && self.cfg.skip_blind_reward {
            acc.reward += self.cfg.blind_reward;
        }
        if before == GState::SelectingHand && is_play {
            let hand_score = if self.g.chips.is_infinite() {
                f64::INFINITY
            } else if self.g.chips.is_nan() {
                0.0
            } else {
                (self.g.chips - chips_before).max(0.0)
            };
            let log10 = if hand_score.is_infinite() {
                self.hit_naneinf = true;
                315.0
            } else if hand_score > 1.0 {
                hand_score.log10().min(310.0)
            } else {
                0.0
            };
            if log10 > self.max_log10_score {
                if self.cfg.score_reward > 0.0 && log10 > 6.0 {
                    let prev = self.max_log10_score.max(6.0);
                    acc.reward += self.cfg.score_reward * (log10 - prev) as f32;
                }
                self.max_log10_score = log10;
            }
        }
        if before == GState::SelectingHand && (after == GState::RoundEval || after == GState::GameOver) {
            acc.periods += 1;
            if after == GState::RoundEval {
                acc.reward += self.cfg.blind_reward;
                if boss && self.won {
                    acc.reward += self.cfg.endless_ante_reward;
                }
                if boss && !self.won && ante >= self.g.run.win_ante {
                    self.won = true;
                    acc.reward += self.cfg.win_reward;
                    if !self.cfg.endless {
                        acc.terminal = true;
                    }
                }
            }
        }
        if after == GState::GameOver {
            acc.terminal = true;
        }
        true
    }

    /// Take automatic moves until the policy has a real choice or the episode ends.
    fn advance(&mut self, acc: &mut Acc, pool: &crate::restart::Pool) {
        loop {
            if acc.terminal {
                self.decision = None;
                return;
            }
            if self.g.ante > self.last_ante {
                self.last_ante = self.g.ante;
                let (lo, hi) = self.cfg.record_antes;
                if self.cfg.seeds.is_empty()
                    && !self.random_start
                    && self.g.ante >= lo
                    && self.g.ante <= hi
                    && unit(&mut self.rng) < self.cfg.record_prob
                {
                    let p = RestartPoint { seed: self.seed.clone(), deck: self.deck, stake: self.stake, actions: self.history.clone() };
                    pool.push(p, &mut self.rng, self.cfg.pool_size);
                }
                if self.cfg.endless && self.g.ante > self.cfg.max_ante {
                    acc.truncated = true;
                    self.decision = None;
                    return;
                }
            }
            match self.g.run.state {
                GState::RoundEval => {
                    let ok = self.apply(Action::CashOut, acc);
                    assert!(ok, "cash_out failed");
                    continue;
                }
                GState::SelectingHand | GState::BlindSelect | GState::Shop => {}
                s if PACK_STATES.contains(&s) => {}
                s => panic!("unexpected state {s:?}"),
            }
            let phase = (
                self.g.run.state as u8,
                self.g.run.round,
                self.g.current_round.hands_played,
                self.g.current_round.discards_used,
            );
            if phase != self.phase {
                self.phase = phase;
                let has_pos = self.g.jokers.iter().any(|j| matches!(j.center, C::j_blueprint | C::j_brainstorm | C::j_ceremonial));
                self.rearranges_left = if has_pos { self.cfg.max_rearranges.max(3) } else { self.cfg.max_rearranges };
            }
            let d = self.build_decision();
            if d.n_options() == 0 {
                // A soft lock the real game has too: e.g. Immolate destroys the
                // whole hand mid-round with cards left in the deck; the game
                // only refills or ends the round when both are empty
                // (Game:update_selecting_hand), so the run is lost.
                eprintln!(
                    "SOFTLOCK seed {} state {} ante {} hand {} deck {}",
                    self.seed,
                    self.g.run.state.name(),
                    self.g.ante,
                    self.g.hand.len(),
                    self.g.deck.len()
                );
                acc.terminal = true;
                self.decision = None;
                return;
            }
            if d.n_options() == 1 {
                for a in self.only_action(&d) {
                    let ok = self.apply(a, acc);
                    assert!(ok, "forced action rejected");
                }
                continue;
            }
            self.decision = Some(d);
            return;
        }
    }

    fn only_action(&self, d: &Decision) -> Vec<Action> {
        for a in 0..A {
            if d.type_legal[a] {
                let ptr = d.ptr_legal[a].iter().position(|&x| x).unwrap_or(0);
                // A forced selection, if any (single option means min == max).
                let range = if a == DISCARD { d.select_range } else { d.ptr_select.get(ptr).copied().unwrap_or((0, 0)) };
                let mut sel = vec![false; d.slots.len()];
                let mut k = 0;
                let pool = if a == MOVE_JOKER {
                    &d.select_jokers
                } else if a == SWAP {
                    &d.select_swap_jokers
                } else {
                    &d.select
                };
                for s in 0..d.slots.len() {
                    if d.force[s] || (pool[s] && k < range.0) {
                        sel[s] = true;
                        k += 1;
                    }
                }
                return self.to_action(d, a, ptr, &sel).expect("only action");
            }
        }
        unreachable!()
    }

    /// Engine actions for a policy decision (an ordered play is a hand
    /// rearrangement then the play), or None if illegal.
    pub fn to_action(&self, d: &Decision, a: usize, ptr: usize, selection: &[bool]) -> Option<Vec<Action>> {
        if a >= A || !d.type_legal[a] {
            return None;
        }
        let has_ptr = d.ptr_legal[a].iter().any(|&x| x);
        if has_ptr && !d.ptr_legal[a].get(ptr).copied().unwrap_or(false) {
            return None;
        }
        let slot = d.slots.get(ptr).copied().unwrap_or(SlotRef::None);
        if a == PLAY {
            let SlotRef::Candidate(k) = slot else { return None };
            let c = &d.candidates[k];
            let mut v = vec![];
            if let Some(jp) = &c.joker_perm {
                v.push(Action::RearrangeJokers(jp.clone()));
            }
            if let Some(p) = &c.perm {
                v.push(Action::RearrangeHand(p.clone()));
            }
            v.push(Action::Play(c.positions.clone()));
            return Some(v);
        }
        if a == MOVE_JOKER {
            let SlotRef::Joker(from) = slot else { return None };
            let chosen: Vec<usize> = (0..d.slots.len()).filter(|&s| selection.get(s).copied().unwrap_or(false)).collect();
            let [s] = chosen[..] else { return None };
            let (true, SlotRef::Joker(to)) = (d.select_jokers[s], d.slots[s]) else { return None };
            let mut perm: Vec<usize> = (0..self.g.jokers.len()).collect();
            let j = perm.remove(from);
            perm.insert(to, j);
            return Some(vec![Action::RearrangeJokers(perm)]);
        }
        if a == SWAP {
            let SlotRef::ShopCard(i) = slot else { return None };
            let chosen: Vec<usize> = (0..d.slots.len()).filter(|&s| selection.get(s).copied().unwrap_or(false)).collect();
            let [s] = chosen[..] else { return None };
            let (true, SlotRef::Joker(old)) = (d.select_swap_jokers[s], d.slots[s]) else { return None };
            return Some(vec![Action::SellJoker(old), Action::BuyCard(i)]);
        }
        if a == PACK_PICK {
            if let SlotRef::PackCardRev(i) = slot {
                let range = d.ptr_select[ptr];
                let targets = Self::selected(d, selection, range)?;
                if targets.len() != 2 {
                    return None;
                }
                let mut perm: Vec<usize> = (0..self.g.hand.len()).collect();
                perm.swap(targets[0], targets[1]);
                return Some(vec![Action::RearrangeHand(perm), Action::PackChoose { card: i, targets }]);
            }
        }
        if a == USE {
            if let SlotRef::ConsumableRev(i) = slot {
                let range = d.ptr_select[ptr];
                let targets = Self::selected(d, selection, range)?;
                if targets.len() != 2 {
                    return None;
                }
                let mut perm: Vec<usize> = (0..self.g.hand.len()).collect();
                perm.swap(targets[0], targets[1]);
                return Some(vec![Action::RearrangeHand(perm), Action::Use { consumable: i, targets }]);
            }
        }
        Some(vec![match a {
            DISCARD => {
                // Forced cards past the visible slots (hand > MAX_HAND) go in implicitly.
                let mut v = Self::selected(d, selection, d.select_range)?;
                v.extend((MAX_HAND..self.g.hand.len()).filter(|&h| self.g.pc(self.g.hand[h]).forced_selection));
                Action::Discard(v)
            }
            PACK_PICK => match slot {
                SlotRef::PackCard(i) => {
                    let range = d.ptr_select[ptr];
                    let targets = if range.1 > 0 { Self::selected(d, selection, range)? } else { vec![] };
                    Action::PackChoose { card: i, targets }
                }
                _ => return None,
            },
            PACK_SKIP => Action::PackSkip,
            USE => match slot {
                SlotRef::Consumable(i, _) => {
                    let range = d.ptr_select[ptr];
                    let targets = if range.1 > 0 { Self::selected(d, selection, range)? } else { vec![] };
                    Action::Use { consumable: i, targets }
                }
                _ => return None,
            },
            BUY_USE => match slot {
                SlotRef::ShopCard(i) => Action::BuyAndUse(i),
                _ => return None,
            },
            SELECT => Action::Select,
            SKIP => Action::Skip,
            REROLL_BOSS => Action::RerollBoss,
            REROLL => Action::Reroll,
            NEXT_ROUND => Action::NextRound,
            BUY => match slot {
                SlotRef::ShopCard(i) => Action::BuyCard(i),
                SlotRef::ShopVoucher(i) => Action::BuyVoucher(i),
                SlotRef::ShopPack(i) => Action::BuyPack(i),
                _ => return None,
            },
            SELL => match slot {
                SlotRef::Joker(i) => Action::SellJoker(i),
                SlotRef::Consumable(i, _) => Action::SellConsumable(i),
                _ => return None,
            },
            _ => return None,
        }])
    }

    /// Targets for a legality probe: the first `n` hand cards (Aura: editionless ones).
    fn probe_targets(&self, c: &Card, n: i32) -> Vec<usize> {
        let g = &self.g;
        let ok = |p: &usize| c.center != C::c_aura || g.pc(g.hand[*p]).edition == Edition::None;
        // Forced cards (Cerulean Bell, or a copy of its card) must be among the
        // targets, as the policy's sampler includes them; probe with them first.
        let n_hand = g.hand.len().min(MAX_HAND);
        let forced = (0..n_hand).filter(|&p| g.pc(g.hand[p]).forced_selection);
        let mut v: Vec<usize> = forced.chain((0..n_hand).filter(|&p| !g.pc(g.hand[p]).forced_selection)).filter(ok).take(n.max(0) as usize).collect();
        v.sort_unstable();
        v
    }

    /// Hand positions of a selection, if it is within `range` and includes forced cards.
    fn selected(d: &Decision, selection: &[bool], range: (i32, i32)) -> Option<Vec<usize>> {
        let mut pos = vec![];
        for (s, &on) in selection.iter().enumerate().take(d.slots.len()) {
            if on {
                if !d.select[s] {
                    return None;
                }
                if let SlotRef::Hand(h) = d.slots[s] {
                    pos.push(h);
                }
            }
        }
        for (s, &f) in d.force.iter().enumerate() {
            if f && !selection.get(s).copied().unwrap_or(false) {
                return None;
            }
        }
        let n = pos.len() as i32;
        if n < range.0 || n > range.1 {
            return None;
        }
        pos.sort_unstable();
        Some(pos)
    }

    /// One policy decision, then automatic moves.
    pub fn step(&mut self, a: i32, ptr: i32, selection: &[bool], pool: &crate::restart::Pool) -> StepOut {
        let t0 = Instant::now();
        let out = self.step_inner(a, ptr, selection, pool);
        add(&self.timing.step_ns, since(t0));
        out
    }

    /// With BALATRO_DEBUG_ILLEGAL set, print each illegal step (mask bugs).
    fn debug_illegal(&self, why: &str, a: i32, ptr: i32, selection: &[bool], d: &Decision) {
        // Always the first of a streak (rare: a mask bug), every one when debugging.
        if self.illegal_streak > 0 && std::env::var_os("BALATRO_DEBUG_ILLEGAL").is_none() {
            return;
        }
        let g = &self.g;
        let sel: Vec<usize> = (0..selection.len()).filter(|&i| selection[i]).collect();
        let jokers: Vec<&str> = g.jokers.iter().map(|c| c.center.key()).collect();
        let cons: Vec<&str> = g.consumeables.iter().map(|c| c.center.key()).collect();
        let slot = d.slots.get(ptr.max(0) as usize).map(|s| format!("{s:?}")).unwrap_or_default();
        eprintln!(
            "ILLEGAL {why}: seed {} state {} ante {} type {a} ptr {ptr} ({slot}) sel {sel:?} legal_types {:?} hand {} deck {} hand_limit {} jokers {jokers:?} cons {cons:?} $ {} history_len {}",
            self.seed, g.run.state.name(), g.ante, (0..A).filter(|&t| d.type_legal[t]).collect::<Vec<_>>(), g.hand.len(), g.deck.len(), g.hand_limit, g.dollars, self.history.len()
        );
        // The whole episode, to replay against the reference (protocol actions).
        let hist: Vec<String> = self.history.iter().map(|x| { let (n, p) = protocol_action(x); format!("[\"{n}\",{}]", if p.is_empty() { "{}".into() } else { p }) }).collect();
        eprintln!(
            "ILLEGAL_HISTORY {{\"seed\":\"{}\",\"deck\":\"{}\",\"stake\":\"{}\",\"random_start\":{},\"actions\":[{}]}}",
            self.seed,
            self.deck.key(),
            self.stake.key(),
            self.random_start,
            hist.join(",")
        );
    }

    fn step_inner(&mut self, a: i32, ptr: i32, selection: &[bool], pool: &crate::restart::Pool) -> StepOut {
        let mut out = StepOut {
            reward: 0.0, terminal: false, truncated: false, periods: 0, illegal: false, episode: None, unported: None, moved: false, swapped: false,
        };
        self.last_actions.clear();
        let Some(d) = self.decision.take() else {
            out.illegal = true;
            return out;
        };
        let action = if a < 0 || ptr < 0 { None } else { self.to_action(&d, a as usize, ptr as usize, selection) };
        let Some(action) = action else {
            self.debug_illegal("to_action refused", a, ptr, selection, &d);
            self.decision = Some(d);
            out.illegal = true;
            return self.on_illegal(out, pool);
        };
        let mut acc = Acc::default();
        let is_move = a as usize == MOVE_JOKER;
        let is_swap = a as usize == SWAP;
        let backup = (action.len() > 1).then(|| (self.g.clone(), self.history.len()));
        let ok = probe(|| {
            for x in action {
                if !self.apply(x, &mut acc) {
                    if let Some((g, h)) = backup {
                        self.g = g;
                        self.history.truncate(h);
                        self.last_actions.clear();
                    }
                    return false;
                }
            }
            if is_move {
                self.rearranges_left = self.rearranges_left.saturating_sub(1);
            }
            self.decisions += 1;
            self.advance(&mut acc, pool);
            true
        });
        self.illegal_streak = 0;
        match ok {
            Some(true) => {
                out.moved = is_move;
                out.swapped = is_swap;
            }
            Some(false) => {
                // Masks said legal but the engine refused: a mask bug. Count it as illegal.
                self.debug_illegal("engine refused", a, ptr, selection, &d);
                self.decision = Some(d);
                out.illegal = true;
                return self.on_illegal(out, pool);
            }
            None => {
                // The engine hit content it has not ported: cut the episode here.
                out.unported = Some(last_panic());
                acc.truncated = true;
                self.decision = None;
            }
        }
        if !acc.terminal && !acc.truncated && self.decisions >= self.cfg.max_decisions {
            acc.truncated = true;
        }
        out.reward = acc.reward;
        out.terminal = acc.terminal;
        out.truncated = acc.truncated && !acc.terminal;
        out.periods = acc.periods;
        self.ep_return += acc.reward;
        if out.terminal || out.truncated {
            self.finish_episode(&mut out, pool);
        }
        out
    }

    /// An illegal step leaves the decision as it was; a policy that keeps
    /// choosing the same refused action would hold the env forever, so cut the
    /// episode (truncation) after 8 in a row.
    fn on_illegal(&mut self, mut out: StepOut, pool: &crate::restart::Pool) -> StepOut {
        self.illegal_streak += 1;
        if self.illegal_streak >= 8 {
            self.illegal_streak = 0;
            out.truncated = true;
            self.finish_episode(&mut out, pool);
        }
        out
    }

    fn finish_episode(&mut self, out: &mut StepOut, pool: &crate::restart::Pool) {
        {
            out.episode = Some(Episode {
                env: self.env_index,
                seed: self.seed.clone(),
                ret: self.ep_return,
                decisions: self.decisions,
                actions: self.history.len(),
                ante: self.g.ante,
                won: self.won,
                restart: self.restart,
                start_ante: self.start_ante,
                deck: self.deck,
                stake: self.stake,
                random_start: self.random_start,
                max_log10_score: self.max_log10_score,
                hit_naneinf: self.hit_naneinf,
                jokers: self.g.jokers.iter().map(|c| c.center).collect(),
            });
            // Keep the finished episode's actions in last_actions (the next
            // episode's opening moves are in history after the reset).
            let ended = std::mem::take(&mut self.last_actions);
            self.reset(pool);
            self.last_actions = ended;
        }
    }

    // ------------------------------------------------------------ decisions

    /// Exact legality: try the action on a copy. Content the engine has not
    /// ported yet panics there; that counts as not legal.
    fn legal(&self, a: &Action) -> bool {
        let t = Instant::now();
        let ok = probe(|| {
            let mut c = self.g.clone();
            c.step(a).is_ok()
        })
        .unwrap_or(false);
        add(&self.timing.probe_ns, since(t));
        add(&self.timing.probes, 1);
        ok
    }

    fn candidates(&self, room: usize) -> Vec<Candidate> {
        let t0 = Instant::now();
        let out = self.candidates_inner(room);
        add(&self.timing.cand_ns, since(t0));
        add(&self.timing.cand_calls, 1);
        out
    }

    /// Candidate plays, best first:
    /// 1. plays where every card scores (the engine's hand detection, so Splash,
    ///    Four Fingers etc. count), screened with a one-sample estimate;
    /// 2. pruned: the best SINGLES_KEEP single-card plays; the best PAD_TOP plays
    ///    also padded to five with the lowest spare cards (playing junk to dig);
    /// 3. the survivors scored exactly (EV, min, max, P(clear) over random
    ///    effects; `budget` outcomes, else that many samples);
    /// 4. for the best ORDER_TOP, a few orderings of the played cards are tried
    ///    and the best kept (the env rearranges the hand before playing).
    /// Every estimate uses the engine's own sampler, never the game's RNG.
    fn candidates_inner(&self, room: usize) -> Vec<Candidate> {
        const SINGLES_KEEP: usize = 2;
        const PAD_TOP: usize = 3;
        const ORDER_TOP: usize = 4;
        let g = &self.g;
        let n = g.hand.len();
        let forced: Vec<usize> = (0..n).filter(|&i| g.pc(g.hand[i]).forced_selection).collect();
        let visible: Vec<usize> = (0..n).filter(|&i| !g.pc(g.hand[i]).facing_back).collect();
        let hidden: Vec<usize> = (0..n).filter(|&i| g.pc(g.hand[i]).facing_back).collect();
        let mut scratch = g.clone();
        let with_forced = |mut p: Vec<usize>| -> Option<Vec<usize>> {
            for f in &forced {
                if !p.contains(f) {
                    p.push(*f);
                }
            }
            p.sort_unstable();
            (p.len() <= MAX_PLAY && !p.iter().any(|x| hidden.contains(x))).then_some(p)
        };

        // 1. Plays where every card scores. A rank/suit check rules out most
        //    subsets first; the engine decides the rest (and everything when
        //    Wild/Stone cards or hand-shape Jokers are involved).
        let t_enum = Instant::now();
        let shape_jokers = g.jokers.iter().any(|j| {
            matches!(j.center, C::j_splash | C::j_four_fingers | C::j_shortcut | C::j_smeared) && !j.debuff
        });
        let mut pure: Vec<Vec<usize>> = vec![];
        let nv = visible.len();
        let shape: Vec<(u8, u8, bool)> = visible
            .iter()
            .map(|&p| {
                let c = g.pc(g.hand[p]);
                (c.rank as u8, c.suit as u8, matches!(c.center, C::m_wild | C::m_stone))
            })
            .collect();
        for m in 1u32..(1u32 << nv) {
            if m.count_ones() as usize > MAX_PLAY {
                continue;
            }
            if !shape_jokers && !shape_could_all_score(&shape, m) {
                continue;
            }
            let pos: Vec<usize> = (0..nv).filter(|i| m >> i & 1 == 1).map(|i| visible[i]).collect();
            let ids: Vec<PcId> = pos.iter().map(|&p| g.hand[p]).collect();
            if scratch.get_poker_hand_info(&ids).2.len() < pos.len() {
                continue;
            }
            let Some(p) = with_forced(pos) else { continue };
            if !pure.contains(&p) {
                pure.push(p);
            }
        }
        add(&self.timing.enum_ns, since(t_enum));

        // 2. Prune single-card plays: keep top scoring singles, plus a junk single
        //    that preserves held-in-hand value cards (Steel, Gold, Blue/Purple Seal,
        //    Baron Kings, etc.), plus Ride the Bus / DNA / Sixth Sense awareness.
        let held = |k: C| g.jokers.iter().any(|j| j.center == k && !j.debuff);
        let is_face_card = |c: &PlayingCard| {
            held(C::j_pareidolia) || matches!(c.rank, Rank::Jack | Rank::Queen | Rank::King)
        };
        let is_held_value = |p: usize| {
            let c = g.pc(g.hand[p]);
            matches!(c.center, C::m_steel | C::m_gold)
                || matches!(c.seal, Some(SealKind::Blue | SealKind::Purple))
                || (held(C::j_baron) && c.rank == Rank::King)
                || (held(C::j_shoot_the_moon) && c.rank == Rank::Queen)
                || (held(C::j_reserved_parking) && is_face_card(c))
        };
        let avoid_junk_play = |p: usize| {
            let c = g.pc(g.hand[p]);
            is_held_value(p)
                || c.seal == Some(SealKind::Red)
                || c.edition != Edition::None
                || c.center == C::m_glass
                || (held(C::j_ride_the_bus) && is_face_card(c))
        };
        let card_value = |p: usize| {
            let c = g.pc(g.hand[p]);
            // Don't let Steel/Gold/Blue-Seal crowd out played-card singles.
            let play_special = (matches!(c.center, C::m_glass | C::m_bonus | C::m_mult | C::m_lucky | C::m_stone | C::m_wild)
                || c.edition != Edition::None
                || c.seal == Some(SealKind::Red)) as u8 as f64;
            play_special * 100.0 + c.rank.nominal() + c.perma_bonus
        };
        let mut singles: Vec<Vec<usize>> = pure.iter().filter(|p| p.len() == 1).cloned().collect();
        singles.sort_by(|a, b| card_value(b[0]).partial_cmp(&card_value(a[0])).unwrap());
        let mut plays: Vec<Vec<usize>> = pure.iter().filter(|p| p.len() > 1).cloned().collect();
        // Jokers that want a particular play on the first hand of a round:
        // DNA copies a single played card (offer more of them), Sixth Sense
        // destroys a single 6 for a Spectral (offer every single 6).
        let first_hand = g.current_round.hands_played == 0.0;
        let keep = if first_hand && held(C::j_dna) { 2 * SINGLES_KEEP } else { SINGLES_KEEP };
        let mut kept: Vec<Vec<usize>> = singles.iter().take(keep).cloned().collect();
        // Always offer a plain junk single (highest non-held-value single) so the policy
        // can play High Card without burning Steel/Gold/Blue-Seal cards or resetting Bus.
        if let Some(p) = singles.iter().find(|p| !avoid_junk_play(p[0])) {
            if !kept.contains(p) {
                kept.push(p.clone());
            }
        }
        if first_hand && held(C::j_sixth_sense) {
            for p in &singles {
                if p.iter().any(|&x| g.pc(g.hand[x]).rank == Rank::Six) && !kept.contains(p) {
                    kept.push(p.clone());
                }
            }
        }
        plays.extend(kept);
        let mut spare_by_value: Vec<usize> = visible.clone();
        spare_by_value.sort_by(|&a, &b| {
            let (x, y) = (g.pc(g.hand[a]), g.pc(g.hand[b]));
            (avoid_junk_play(a) as u8)
                .cmp(&(avoid_junk_play(b) as u8))
                .then((is_held_value(a) as u8).cmp(&(is_held_value(b) as u8)))
                .then(x.rank.nominal().partial_cmp(&y.rank.nominal()).unwrap())
                .then(a.cmp(&b))
        });
        // 3. Exact (or budgeted) distributions; then the best PAD_TOP padded to
        //    five with the lowest spare cards (playing junk to dig) and scored.
        let t_exact = Instant::now();
        let has_bus = held(C::j_ride_the_bus);
        let has_baron = held(C::j_baron);
        let score = |pos: Vec<usize>, scratch: &mut Game| {
            let d = g.score_distribution(&pos, self.cfg.budget);
            let ids: Vec<PcId> = pos.iter().map(|&p| g.hand[p]).collect();
            let (hand, _, scoring, _) = scratch.get_poker_hand_info(&ids);
            let (mut kept_blue, mut kept_gold, mut kept_steel_baron) = (0u8, 0u8, 0u8);
            let (mut played_blue, mut played_gold, mut played_steel_purp) = (0u8, 0u8, 0u8);
            let (mut played_gold_seal, mut played_glass) = (0u8, 0u8);
            let mut resets_bus = false;
            for &p in &visible {
                let id = g.hand[p];
                let c = g.pc(id);
                let in_play = pos.contains(&p);
                let in_score = in_play && scoring.contains(&id);
                if in_play {
                    if c.seal == Some(SealKind::Blue) {
                        played_blue += 1;
                    }
                    if c.center == C::m_gold {
                        played_gold += 1;
                    }
                    if c.center == C::m_steel || c.seal == Some(SealKind::Purple) {
                        played_steel_purp += 1;
                    }
                    if in_score && !c.debuff {
                        if c.seal == Some(SealKind::Gold) {
                            played_gold_seal += 1;
                        }
                        if c.center == C::m_glass {
                            played_glass += 1;
                        }
                        if has_bus && is_face_card(c) {
                            resets_bus = true;
                        }
                    }
                } else {
                    if c.seal == Some(SealKind::Blue) {
                        kept_blue += 1;
                    }
                    if c.center == C::m_gold {
                        kept_gold += 1;
                    }
                    if c.center == C::m_steel || (has_baron && c.rank == Rank::King) {
                        kept_steel_baron += 1;
                    }
                }
            }
            let sig = ((played_blue > 0) as u8)
                | (((played_gold > 0) as u8) << 1)
                | (((played_gold_seal > 0) as u8) << 2)
                | (((played_glass > 0) as u8) << 3)
                | (((played_steel_purp > 0) as u8) << 4)
                | ((resets_bus as u8) << 5);
            let meta = [
                (kept_blue as f32 / 4.0).min(2.0),
                (kept_gold as f32 / 4.0).min(2.0),
                (played_gold_seal as f32 / 4.0).min(2.0),
                (played_glass as f32 / 4.0).min(2.0),
                (kept_steel_baron as f32 / 4.0).min(2.0),
                resets_bus as u8 as f32,
            ];
            let preserve_rank = (played_gold_seal as i32) * 3
                - (played_blue as i32) * 5
                - (played_gold as i32) * 3
                - (played_glass as i32) * 2
                - (played_steel_purp as i32) * 2
                - (resets_bus as i32) * 5;
            Candidate {
                positions: pos,
                perm: None,
                joker_perm: None,
                hand,
                ev: d.ev,
                min: d.min,
                max: d.max,
                p_clear: d.p_clear,
                hidden: false,
                sig,
                meta,
                preserve_rank,
            }
        };
        let mut out: Vec<Candidate> = plays.into_iter().map(|p| score(p, &mut scratch)).collect();
        let is_psychic = g.blind.key == Some(balatro_engine::data::B::bl_psychic) && !g.blind.disabled;
        let hand_rank = |h: Option<H>| -> usize {
            match h {
                Some(H::FlushFive) => 12,
                Some(H::FlushHouse) => 11,
                Some(H::FiveofaKind) => 10,
                Some(H::StraightFlush) => 9,
                Some(H::FourofaKind) => 8,
                Some(H::FullHouse) => 7,
                Some(H::Flush) => 6,
                Some(H::Straight) => 5,
                Some(H::ThreeofaKind) => 4,
                Some(H::TwoPair) => 3,
                Some(H::Pair) => 2,
                Some(H::HighCard) => 1,
                None => 0,
            }
        };
        if is_psychic {
            // On The Psychic, all 1..4-card plays tie at ev=0; rank by poker hand strength first
            // so Four of a Kind / Trips / Two Pair / Pair are always padded to 5 cards.
            out.sort_by(|a, b| {
                b.ev.partial_cmp(&a.ev)
                    .unwrap()
                    .then(hand_rank(b.hand).cmp(&hand_rank(a.hand)))
                    .then(b.positions.len().cmp(&a.positions.len()))
                    .then(b.preserve_rank.cmp(&a.preserve_rank))
            });
        } else {
            out.sort_by(|a, b| b.ev.partial_cmp(&a.ev).unwrap().then(a.positions.len().cmp(&b.positions.len())));
        }
        let mut padded_plays = vec![];
        // Square Joker grows on exactly four played cards: also pad to four.
        let pad_to: &[usize] = if held(C::j_square) { &[4, MAX_PLAY] } else { &[MAX_PLAY] };
        let pad_cap = if is_psychic { 6 } else { PAD_TOP };
        // Pad the best distinct outcomes (copies of one play, e.g. the
        // same straight with another suit, would use up the slots).
        let mut bases: Vec<&Candidate> = vec![];
        for c in &out {
            if bases.len() < pad_cap && !bases.iter().any(|b| b.ev == c.ev && b.hand == c.hand && b.positions.len() == c.positions.len()) {
                bases.push(c);
            }
        }
        for c in bases {
            for &to in pad_to {
                if c.positions.len() >= to {
                    continue;
                }
                let mut padded = c.positions.clone();
                for &x in &spare_by_value {
                    if padded.len() >= to {
                        break;
                    }
                    if !padded.contains(&x) {
                        padded.push(x);
                    }
                }
                if let Some(q) = with_forced(padded) {
                    if !out.iter().any(|c| c.positions == q) && !padded_plays.contains(&q) {
                        padded_plays.push(q);
                    }
                }
            }
        }
        // Pure 5-card junk dig + draw-preserving "hand as discard" digs (keep majority
        // 3-4 card Flush draw or highest Pair/Trips while playing up to 5 off-draw cards).
        let mut push_dig = |dig: Vec<usize>| {
            if dig.is_empty() {
                return;
            }
            if let Some(q) = with_forced(dig) {
                if !out.iter().any(|c| c.positions == q) && !padded_plays.contains(&q) {
                    padded_plays.push(q);
                }
            }
        };
        if spare_by_value.len() >= MAX_PLAY {
            let mut dig: Vec<usize> = forced.clone();
            for &x in &spare_by_value {
                if dig.len() >= MAX_PLAY {
                    break;
                }
                if !dig.contains(&x) {
                    dig.push(x);
                }
            }
            push_dig(dig);
        }
        // Majority-suit draw dig: keep all cards of the dominant 3-4 card suit, play off-suit cards.
        let mut suit_cnt = [0usize; 4];
        for &p in &visible {
            suit_cnt[g.pc(g.hand[p]).suit as usize] += 1;
        }
        if let Some((maj_suit, &cnt)) = suit_cnt.iter().enumerate().max_by_key(|&(_, &c)| c) {
            if (3..=4).contains(&cnt) {
                let mut dig: Vec<usize> = forced.clone();
                for &x in &spare_by_value {
                    if dig.len() >= MAX_PLAY {
                        break;
                    }
                    let c = g.pc(g.hand[x]);
                    if c.suit as usize != maj_suit && c.center != C::m_wild && !dig.contains(&x) {
                        dig.push(x);
                    }
                }
                if dig.len() >= 2 {
                    push_dig(dig);
                }
            }
        }
        // Rank-group dig: keep highest Pair/Trips (2-3 cards), play up to 5 kickers.
        let mut rank_cnt = [0usize; 15];
        for &p in &visible {
            rank_cnt[g.pc(g.hand[p]).rank as usize] += 1;
        }
        if let Some((keep_rank, _)) = rank_cnt
            .iter()
            .enumerate()
            .filter(|&(_, &c)| (2..=3).contains(&c))
            .max_by_key(|&(r, &c)| (c, r))
        {
            let mut dig: Vec<usize> = forced.clone();
            for &x in &spare_by_value {
                if dig.len() >= MAX_PLAY {
                    break;
                }
                if g.pc(g.hand[x]).rank as usize != keep_rank && !dig.contains(&x) {
                    dig.push(x);
                }
            }
            if dig.len() >= 2 {
                push_dig(dig);
            }
        }
        for q in padded_plays {
            let c = score(q, &mut scratch);
            out.push(c);
        }
        add(&self.timing.cand_plays, out.len() as u64);
        add(&self.timing.exact_ns, since(t_exact));
        let by_ev = |a: &Candidate, b: &Candidate| {
            b.ev.partial_cmp(&a.ev)
                .unwrap()
                .then(b.preserve_rank.cmp(&a.preserve_rank))
                .then(a.positions.len().cmp(&b.positions.len()))
                .then(a.positions.cmp(&b.positions))
        };
        out.sort_by(by_ev);

        // 4. Card order (and automatic +Mult-before-xMult Joker order) for the best few.
        let t_order = Instant::now();
        for c in out.iter_mut().take(ORDER_TOP.min(room)) {
            self.best_joker_order(c);
            self.best_order(c);
        }
        add(&self.timing.order_ns, since(t_order));
        out.sort_by(by_ev);

        // Same outcome, card count, and side-effect signature: keep one.
        // Blue Seal / Gold Card / Gold Seal / Glass / Bus-safe variants survive dedup.
        let mut dedup: Vec<Candidate> = vec![];
        for c in out {
            if !dedup.iter().any(|d| {
                d.ev == c.ev && d.min == c.min && d.max == c.max && d.hand == c.hand && d.positions.len() == c.positions.len() && d.sig == c.sig
            }) {
                dedup.push(c);
            }
        }
        // Plays with face-down cards: their outcome is unknown to the player.
        if !hidden.is_empty() {
            for k in [1usize, MAX_PLAY.min(hidden.len())] {
                let mut pos: Vec<usize> = hidden[..k].to_vec();
                for f in &forced {
                    if !pos.contains(f) {
                        pos.push(*f);
                    }
                }
                pos.sort_unstable();
                if pos.len() <= MAX_PLAY && !dedup.iter().any(|c| c.positions == pos) {
                    dedup.push(Candidate {
                        positions: pos,
                        perm: None,
                        joker_perm: None,
                        hand: None,
                        ev: 0.0,
                        min: 0.0,
                        max: 0.0,
                        p_clear: 0.0,
                        hidden: true,
                        sig: 0,
                        meta: [0.0; 6],
                        preserve_rank: 0,
                    });
                }
            }
        }
        dedup
    }

    fn is_xmult_joker(j: &Card) -> bool {
        j.ability.x_mult > 1.0
            || j.edition == Edition::Polychrome
            || j.center.proto().config.Xmult.is_some()
            || matches!(j.ability.extra, Extra::Table(t) if t.Xmult.is_some() || t.xmult.is_some())
    }

    /// Whether moving a Joker can change anything: a Joker that looks at its
    /// neighbours or position is held; or, in a round, the best candidate scores
    /// differently with the Jokers reordered; or, in the shop, there are xMult
    /// Jokers and other Jokers (their order will matter in the next rounds).
    fn joker_order_matters(&self, candidates: &[Candidate]) -> bool {
        let g = &self.g;
        if g.jokers.iter().any(|j| matches!(j.center, C::j_blueprint | C::j_brainstorm | C::j_ceremonial)) {
            return true;
        }
        if g.jokers.iter().any(|j| j.center == C::j_midas_mask) && g.jokers.iter().any(|j| j.center == C::j_vampire) {
            return true;
        }
        if g.run.state == GState::Shop {
            // Only offer reordering in Shop when an xMult/Polychrome Joker sits before a
            // non-xMult Joker (otherwise xMults are already on the right).
            let mut seen_x = false;
            for j in &g.jokers {
                if Self::is_xmult_joker(j) {
                    seen_x = true;
                } else if seen_x {
                    return true;
                }
            }
            return false;
        }
        let Some(best) = candidates.iter().find(|c| !c.hidden) else { return false };
        let n = g.jokers.len();
        let mut x_last: Vec<usize> = (0..n).collect();
        x_last.sort_by_key(|&i| Self::is_xmult_joker(&g.jokers[i]) as u8);
        let reversed: Vec<usize> = (0..n).rev().collect();
        for perm in [x_last, reversed] {
            if perm.iter().enumerate().all(|(k, &i)| k == i) {
                continue;
            }
            let mut sim = g.clone();
            if sim.step(&Action::RearrangeJokers(perm)).is_err() {
                continue;
            }
            if let Some(p) = &best.perm {
                if sim.step(&Action::RearrangeHand(p.clone())).is_err() {
                    continue;
                }
            }
            let d = sim.score_distribution(&best.positions, self.cfg.budget);
            // Offer MOVE_JOKER only when reordering strictly improves EV.
            if d.ev > best.ev + 1e-9 * best.ev.abs().max(1.0) {
                return true;
            }
        }
        false
    }

    /// Automatically puts xMult/Polychrome Jokers on the right when no position-sensitive
    /// Joker (Blueprint/Brainstorm/Ceremonial Dagger) is held and moving them
    /// strictly improves EV. Applied as a legal RearrangeJokers before Play.
    fn best_joker_order(&self, c: &mut Candidate) {
        let g = &self.g;
        if c.hidden || g.jokers.len() < 2 {
            return;
        }
        if g.jokers.iter().any(|j| matches!(j.center, C::j_blueprint | C::j_brainstorm | C::j_ceremonial)) {
            return;
        }
        let mut seen_x = false;
        let mut misordered = false;
        for j in &g.jokers {
            if Self::is_xmult_joker(j) {
                seen_x = true;
            } else if seen_x {
                misordered = true;
                break;
            }
        }
        if !misordered {
            return;
        }
        let mut x_last: Vec<usize> = (0..g.jokers.len()).collect();
        x_last.sort_by_key(|&i| Self::is_xmult_joker(&g.jokers[i]) as u8);
        let mut sim = g.clone();
        if sim.step(&Action::RearrangeJokers(x_last.clone())).is_err() {
            return;
        }
        let d = sim.score_distribution(&c.positions, self.cfg.budget);
        if d.ev > c.ev + 1e-9 * c.ev.abs().max(1.0) {
            c.ev = d.ev;
            c.min = d.min;
            c.max = d.max;
            c.p_clear = d.p_clear;
            c.joker_perm = Some(x_last);
        }
    }

    /// Tries a few orderings of the played cards (scoring is left to right, and
    /// +mult before xMult scores more) AND held-in-hand order (Shoot the Moon /
    /// Raised Fist left of Steel / Baron Kings), keeping the best.
    fn best_order(&self, c: &mut Candidate) {
        let g = &self.g;
        if c.hidden {
            return;
        }
        let card = |p: usize| g.pc(g.hand[p]);
        if c.positions.len() >= 2 {
            // Order changes the score only with per-card xMult/+mult effects or
            // Jokers that look at card positions.
            let card_effects = c.positions.iter().any(|&p| {
                let x = card(p);
                matches!(x.center, C::m_glass | C::m_mult | C::m_lucky) || matches!(x.edition, Edition::Holo | Edition::Polychrome)
            });
            let position_jokers = g.jokers.iter().any(|j| {
                matches!(j.center, C::j_photograph | C::j_hanging_chad | C::j_triboulet | C::j_idol | C::j_ancient | C::j_bloodstone)
            });
            if card_effects || position_jokers {
                add(&self.timing.order_tried, 1);
                // 0: plain/+chips, 1: +mult, 2: xmult; stable.
                let weight = |p: usize| {
                    let x = card(p);
                    if x.center == C::m_glass || x.edition == Edition::Polychrome {
                        2
                    } else if x.center == C::m_mult || x.center == C::m_lucky || x.edition == Edition::Holo {
                        1
                    } else {
                        0
                    }
                };
                let mut mult_last = c.positions.clone();
                mult_last.sort_by_key(|&p| weight(p));
                let reversed: Vec<usize> = c.positions.iter().rev().copied().collect();
                let mut orders = vec![mult_last, reversed];
                // Photograph / Hanging Chad: putting the highest-value card (Glass/Polychrome/Red-Seal
                // Face) first maximizes retriggers on the first scored card.
                if g.jokers.iter().any(|j| matches!(j.center, C::j_photograph | C::j_hanging_chad)) {
                    let mut best_first = c.positions.clone();
                    let pareidolia = g.jokers.iter().any(|j| j.center == C::j_pareidolia && !j.debuff);
                    let first_score = |p: usize| -> i32 {
                        let x = card(p);
                        let face = pareidolia || matches!(x.rank, Rank::Jack | Rank::Queen | Rank::King);
                        let mut s = if face { 100 } else { 0 };
                        s += weight(p) * 10;
                        if x.seal == Some(SealKind::Red) {
                            s += 15;
                        }
                        s
                    };
                    if let Some((idx, _)) = best_first.iter().enumerate().max_by_key(|&(_, &p)| first_score(p)) {
                        if idx != 0 {
                            let top = best_first.remove(idx);
                            best_first.insert(0, top);
                            orders.push(best_first);
                        }
                    }
                }
                for order in orders {
                    if order == c.positions {
                        continue;
                    }
                    // Hand permutation: the played positions take the cards in `order`.
                    let mut perm: Vec<usize> = (0..g.hand.len()).collect();
                    for (k, &p) in c.positions.iter().enumerate() {
                        perm[p] = order[k];
                    }
                    if c.perm.as_ref() == Some(&perm) {
                        continue;
                    }
                    let mut sim = g.clone();
                    if let Some(jp) = &c.joker_perm {
                        if sim.step(&Action::RearrangeJokers(jp.clone())).is_err() {
                            continue;
                        }
                    }
                    if sim.step(&Action::RearrangeHand(perm.clone())).is_err() {
                        continue;
                    }
                    let d = sim.score_distribution(&c.positions, self.cfg.budget);
                    if d.ev > c.ev {
                        c.ev = d.ev;
                        c.min = d.min;
                        c.max = d.max;
                        c.p_clear = d.p_clear;
                        if c.perm.is_none() {
                            add(&self.timing.order_better, 1);
                        }
                        c.perm = Some(perm);
                    }
                }
            }
        }
        // Held-in-hand order: put +Mult held triggers (Shoot the Moon Queens / Raised Fist)
        // left of held xMult triggers (Steel cards / Baron Kings) when strictly better.
        let has_held_plus = g.jokers.iter().any(|j| matches!(j.center, C::j_shoot_the_moon | C::j_raised_fist) && !j.debuff);
        if has_held_plus {
            let has_baron = g.jokers.iter().any(|j| j.center == C::j_baron && !j.debuff);
            let held_pos: Vec<usize> = (0..g.hand.len()).filter(|p| !c.positions.contains(p) && !card(*p).facing_back).collect();
            let is_held_x = |p: usize| {
                let x = card(p);
                x.center == C::m_steel || (has_baron && x.rank == Rank::King)
            };
            if held_pos.len() >= 2 && held_pos.iter().any(|&p| is_held_x(p)) && held_pos.iter().any(|&p| !is_held_x(p)) {
                let mut perm: Vec<usize> = c.perm.clone().unwrap_or_else(|| (0..g.hand.len()).collect());
                let mut held_cards: Vec<usize> = held_pos.iter().map(|&p| perm[p]).collect();
                held_cards.sort_by_key(|&orig| is_held_x(orig) as u8);
                let mut changed = false;
                for (&p, &orig) in held_pos.iter().zip(held_cards.iter()) {
                    if perm[p] != orig {
                        perm[p] = orig;
                        changed = true;
                    }
                }
                if changed {
                    let mut sim = g.clone();
                    if let Some(jp) = &c.joker_perm {
                        if sim.step(&Action::RearrangeJokers(jp.clone())).is_err() {
                            return;
                        }
                    }
                    if sim.step(&Action::RearrangeHand(perm.clone())).is_ok() {
                        let d = sim.score_distribution(&c.positions, self.cfg.budget);
                        if d.ev > c.ev + 1e-9 * c.ev.abs().max(1.0) {
                            c.ev = d.ev;
                            c.min = d.min;
                            c.max = d.max;
                            c.p_clear = d.p_clear;
                            if c.perm.is_none() {
                                add(&self.timing.order_better, 1);
                            }
                            c.perm = Some(perm);
                        }
                    }
                }
            }
        }
    }

    pub fn build_decision(&self) -> Decision {
        let g = &self.g;
        let t = self.cfg.n_tokens;
        let state = g.run.state;
        let in_pack = PACK_STATES.contains(&state);
        // Fixed summary slots: global, levels, deck, blind, owned vouchers.
        let mut slots: Vec<SlotRef> = vec![SlotRef::Other, SlotRef::Other, SlotRef::Other, SlotRef::Other, SlotRef::Vouchers];
        let mut type_legal = [false; A];
        let mut candidates = vec![];

        // Hand cards: in a round, and in packs that deal the hand (Arcana, Spectral).
        let show_hand = state == GState::SelectingHand || in_pack;
        let n_hand = if show_hand { g.hand.len().min(MAX_HAND) } else { 0 };
        for i in 0..n_hand {
            slots.push(SlotRef::Hand(i));
        }
        for i in 0..g.jokers.len().min(MAX_JOKERS) {
            slots.push(SlotRef::Joker(i));
        }
        // Consumables: deduplicate identical Negative stacks when holding > MAX_CONSUMABLES
        // (Perkeo + Cryptid/Planet stacks) so they fit cleanly without overflowing.
        let mut cons_entries: Vec<(usize, u16)> = vec![];
        if g.consumeables.len() <= MAX_CONSUMABLES {
            for i in 0..g.consumeables.len() {
                cons_entries.push((i, 1));
            }
        } else {
            for (i, c) in g.consumeables.iter().enumerate() {
                if c.edition == Edition::Negative {
                    if let Some(e) = cons_entries.iter_mut().find(|e| {
                        let idx = e.0;
                        g.consumeables[idx].edition == Edition::Negative && g.consumeables[idx].center == c.center
                    }) {
                        e.1 = e.1.saturating_add(1);
                        continue;
                    }
                }
                cons_entries.push((i, 1));
            }
        }
        let room = t.saturating_sub(slots.len());
        let ctx_min = if state == GState::SelectingHand { MIN_CANDIDATES } else { 0 };
        // Consumables give way to the minimum number of candidates in the rare overflow.
        let cons_budget = room.saturating_sub(ctx_min).min(MAX_CONSUMABLES + 2);
        for &(i, cnt) in cons_entries.iter().take(cons_budget) {
            slots.push(SlotRef::Consumable(i, cnt));
            if g.consumeables[i].center == C::c_death && n_hand >= 2 && slots.len() + ctx_min < t {
                slots.push(SlotRef::ConsumableRev(i));
            }
        }
        let ctx_room = t.saturating_sub(slots.len()).min(MAX_SHOP.max(ctx_min));

        match state {
            GState::SelectingHand => {
                let room = t.saturating_sub(slots.len());
                let mut c = self.candidates(room);
                c.truncate(room);
                for k in 0..c.len() {
                    slots.push(SlotRef::Candidate(k));
                }
                candidates = c;
                type_legal[PLAY] = !candidates.is_empty();
                type_legal[DISCARD] = g.current_round.discards_left > 0.0 && !g.hand.is_empty();
            }
            GState::Shop => {
                let items = (0..g.shop_jokers.len())
                    .map(SlotRef::ShopCard)
                    .chain((0..g.shop_vouchers.len()).map(SlotRef::ShopVoucher))
                    .chain((0..g.shop_booster.len()).map(SlotRef::ShopPack));
                slots.extend(items.take(ctx_room));
                if slots.len() < t {
                    slots.push(SlotRef::AnteBoss);
                }
                type_legal[REROLL] = self.legal(&Action::Reroll);
                type_legal[NEXT_ROUND] = true;
            }
            GState::BlindSelect => {
                for k in 0..3.min(ctx_room) {
                    slots.push(SlotRef::BlindChoice(k));
                }
                for i in 0..2 {
                    if g.run.blind_tags[i].is_some() && slots.len() < t {
                        slots.push(SlotRef::BlindTag(i));
                    }
                }
                type_legal[SELECT] = true;
                type_legal[SKIP] = self.legal(&Action::Skip);
                type_legal[REROLL_BOSS] = self.legal(&Action::RerollBoss);
            }
            _ if in_pack => {
                for i in (0..g.pack_cards.len()).take(ctx_room) {
                    if slots.len() < t {
                        slots.push(SlotRef::PackCard(i));
                    }
                    if g.pack_cards[i].center == C::c_death && n_hand >= 2 && slots.len() < t {
                        slots.push(SlotRef::PackCardRev(i));
                    }
                }
                type_legal[PACK_SKIP] = self.legal(&Action::PackSkip);
            }
            _ => {}
        }
        // Emit queued-tags summary token whenever untriggered tags exist and a slot is free.
        if slots.len() < t && g.run.tags.iter().any(|tag| !tag.triggered) {
            slots.push(SlotRef::HeldTags);
        }

        let ns = slots.len();
        let mut ptr_legal: [Vec<bool>; A] = std::array::from_fn(|_| vec![false; ns]);
        let mut select = vec![false; ns];
        let mut select_jokers = vec![false; ns];
        let mut select_swap_jokers = vec![false; ns];
        let mut force = vec![false; ns];
        let mut min_swap_sell = f64::INFINITY;
        if state == GState::Shop {
            for (s, r) in slots.iter().enumerate() {
                if let SlotRef::Joker(i) = *r {
                    if i < g.jokers.len() {
                        let j = &g.jokers[i];
                        // Selling Negative doesn't free a slot; ready Invisible duplicates a joker;
                        // selling Credit Card while using debt limit could invalidate affordability.
                        let ready_invis = j.center == C::j_invisible && !j.debuff && j.ability.invis_rounds >= j.ability.extra_n();
                        let debt_cc = j.center == C::j_credit_card && g.run.bankrupt_at < 0.0;
                        if !j.ability.eternal && j.edition != Edition::Negative && !ready_invis && !debt_cc {
                            select_swap_jokers[s] = true;
                            if j.sell_cost < min_swap_sell {
                                min_swap_sell = j.sell_cost;
                            }
                        }
                    }
                }
            }
        }
        let can_swap_joker = state == GState::Shop
            && min_swap_sell.is_finite()
            && (g.jokers.len() as f64) >= g.joker_limit
            && ((g.jokers.len() as f64) - 1.0) < g.joker_limit;
        let has_pos_joker = g.jokers.iter().any(|j| matches!(j.center, C::j_blueprint | C::j_brainstorm | C::j_ceremonial));
        let can_move = (matches!(state, GState::Shop | GState::SelectingHand) || (state == GState::BlindSelect && has_pos_joker))
            && g.jokers.len() >= 2
            && self.rearranges_left > 0
            && self.joker_order_matters(&candidates);
        let mut ptr_select = vec![(0, 0); ns];
        let n_hand_slots = n_hand as i32;
        let n_forced = (0..n_hand).filter(|&p| g.pc(g.hand[p]).forced_selection).count() as i32;
        if type_legal[DISCARD] {
            // Slot 0 = global/unconditional discard plan; hand slots = correlated anchor card.
            ptr_legal[DISCARD][0] = true;
        }
        let mut any_swap_buy = false;
        for (s, r) in slots.iter().enumerate() {
            match *r {
                SlotRef::Candidate(_) => ptr_legal[PLAY][s] = true,
                SlotRef::Hand(h) => {
                    select[s] = true;
                    force[s] = state == GState::SelectingHand && g.pc(g.hand[h]).forced_selection;
                    if type_legal[DISCARD] {
                        ptr_legal[DISCARD][s] = true;
                    }
                }
                SlotRef::ShopCard(i) => {
                    if self.legal(&Action::BuyCard(i)) {
                        ptr_legal[BUY][s] = true;
                    } else if can_swap_joker {
                        let c = &g.shop_jokers[i];
                        let is_non_neg_joker = c.front.is_none()
                            && c.center.proto().set == Set::Joker
                            && c.edition != Edition::Negative;
                        let can_afford_swap = c.cost == 0.0 || c.cost <= g.dollars + min_swap_sell - g.run.bankrupt_at;
                        if is_non_neg_joker && can_afford_swap {
                            ptr_legal[SWAP][s] = true;
                            ptr_select[s] = (1, 1);
                            any_swap_buy = true;
                        }
                    }
                    ptr_legal[BUY_USE][s] = g.shop_jokers[i].center.proto().consumeable && self.legal(&Action::BuyAndUse(i));
                }
                SlotRef::ShopVoucher(i) => ptr_legal[BUY][s] = self.legal(&Action::BuyVoucher(i)),
                SlotRef::ShopPack(i) => ptr_legal[BUY][s] = self.legal(&Action::BuyPack(i)),
                SlotRef::Joker(i) => {
                    // The engine accepts any existing index in these states (no probe needed).
                    ptr_legal[SELL][s] = SELL_STATES.contains(&state) && i < g.jokers.len() && !g.jokers[i].ability.eternal;
                    if can_move {
                        ptr_legal[MOVE_JOKER][s] = true;
                        select_jokers[s] = true;
                        ptr_select[s] = (1, 1);
                    }
                }
                SlotRef::Consumable(i, _) => {
                    ptr_legal[SELL][s] = SELL_STATES.contains(&state) && i < g.consumeables.len();
                    let (lo, hi) = targets_range(&g.consumeables[i], n_hand_slots);
                    let targets = self.probe_targets(&g.consumeables[i], lo);
                    ptr_legal[USE][s] = lo <= hi && n_forced <= hi && self.legal(&Action::Use { consumable: i, targets });
                    ptr_select[s] = (lo, hi);
                }
                SlotRef::ConsumableRev(i) => {
                    let (lo, hi) = targets_range(&g.consumeables[i], n_hand_slots);
                    let targets = self.probe_targets(&g.consumeables[i], lo);
                    ptr_legal[USE][s] = lo == 2 && hi == 2 && n_forced <= 2 && self.legal(&Action::Use { consumable: i, targets });
                    ptr_select[s] = (lo, hi);
                }
                SlotRef::PackCard(i) => {
                    let (lo, hi) = targets_range(&g.pack_cards[i], n_hand_slots);
                    let targets = self.probe_targets(&g.pack_cards[i], lo);
                    ptr_legal[PACK_PICK][s] = lo <= hi && n_forced <= hi && self.legal(&Action::PackChoose { card: i, targets });
                    ptr_select[s] = (lo, hi);
                }
                SlotRef::PackCardRev(i) => {
                    let (lo, hi) = targets_range(&g.pack_cards[i], n_hand_slots);
                    let targets = self.probe_targets(&g.pack_cards[i], lo);
                    ptr_legal[PACK_PICK][s] = lo == 2 && hi == 2 && n_forced <= 2 && self.legal(&Action::PackChoose { card: i, targets });
                    ptr_select[s] = (lo, hi);
                }
                _ => {}
            }
        }
        for a in [BUY, SELL, PACK_PICK, USE, BUY_USE, MOVE_JOKER, SWAP] {
            type_legal[a] = ptr_legal[a].iter().any(|&x| x);
        }
        if ![DISCARD, PACK_PICK, USE].iter().any(|&a| type_legal[a]) {
            select.fill(false);
        }
        if !any_swap_buy {
            select_swap_jokers.fill(false);
        }
        let n_force = force.iter().filter(|&&x| x).count() as i32;
        let hidden_force = (n_hand..g.hand.len()).filter(|&h| state == GState::SelectingHand && g.pc(g.hand[h]).forced_selection).count() as i32;
        let select_range = if type_legal[DISCARD] { (n_force.max(1), (MAX_PLAY as i32 - hidden_force).min(n_hand_slots)) } else { (0, 0) };
        let (held_joker_eval, shop_joker_eval, build_readiness) = self.compute_shop_eval(can_swap_joker, &select_swap_jokers, &slots);
        Decision {
            slots, candidates, type_legal, ptr_legal, select, select_jokers, select_swap_jokers,
            force, select_range, ptr_select, held_joker_eval, shop_joker_eval, build_readiness,
        }
    }

    /// Public-info-only deterministic scoring evaluation of held & shop/pack Jokers.
    /// Uses ONLY the unordered public multiset `g.playing_cards` (canonically sorted) and
    /// a fixed constant RNG seed `b"PUBSHOP0"` — zero hidden deck-order or future-RNG info.
    fn compute_shop_eval(
        &self,
        can_swap_joker: bool,
        select_swap_jokers: &[bool],
        slots: &[SlotRef],
    ) -> (Vec<f32>, Vec<[f32; 3]>, [f32; 2]) {
        let g = &self.g;
        let state = g.run.state;
        if !matches!(state, GState::Shop | GState::BuffoonPack) || g.playing_cards.is_empty() {
            return (vec![], vec![], [0.0, 0.0]);
        }
        let items: &[Card] = if state == GState::Shop { &g.shop_jokers } else { &g.pack_cards };

        // 1. Build a 100% deterministic canonical public hand from the unordered `g.playing_cards`.
        let mut base_sim = g.clone();
        base_sim.rng = balatro_engine::rng::PseudoRandom::new(b"PUBSHOP0");
        base_sim.rng.math.randomseed(0.5);
        base_sim.run.state = GState::SelectingHand;
        base_sim.blind.key = None;
        base_sim.blind.disabled = true;
        base_sim.current_round.hands_left = base_sim.round_resets_hands.max(2.0);
        base_sim.current_round.discards_left = base_sim.run.rr_discards;
        base_sim.current_round.hands_played = 0.0;
        base_sim.chips = 0.0;
        base_sim.discard.clear();

        let mut suit_counts = [0u16; 4];
        for i in 0..base_sim.playing_cards.len() {
            let id = base_sim.playing_cards[i];
            let c = base_sim.pc_mut(id);
            c.facing_back = false;
            c.debuff = false;
            suit_counts[(c.suit as usize).min(3)] += 1;
        }
        let best_suit = (0..4).max_by_key(|&s| (suit_counts[s], 3 - s)).unwrap_or(0);
        let mut ids = base_sim.playing_cards.clone();
        ids.sort_by_key(|&id| {
            let c = base_sim.pc(id);
            let special = matches!(c.center, C::m_glass | C::m_lucky | C::m_mult)
                || matches!(c.edition, Edition::Polychrome | Edition::Holo)
                || c.seal == Some(SealKind::Red);
            let face = matches!(c.rank, Rank::King | Rank::Queen | Rank::Jack);
            (
                (c.suit as usize != best_suit) as u8,
                !special as u8,
                !face as u8,
                15u8.saturating_sub(c.rank as u8),
                c.suit as u8,
                c.center as u16,
                c.edition as u8,
                seal_idx(c.seal) as u8,
                -((c.perma_bonus * 10.0) as i32),
            )
        });
        let mut hand: Vec<PcId> = Vec::with_capacity(8);
        let mut rest: Vec<PcId> = Vec::with_capacity(ids.len());
        for id in ids {
            if hand.len() < 5 && base_sim.pc(id).suit as usize == best_suit {
                hand.push(id);
            } else {
                rest.push(id);
            }
        }
        let lead_rank = hand.first().map(|&id| base_sim.pc(id).rank);
        rest.sort_by_key(|&id| {
            let c = base_sim.pc(id);
            let matches_lead = lead_rank.map(|r| c.rank == r).unwrap_or(false);
            let held_val = c.center == C::m_steel || matches!(c.rank, Rank::King | Rank::Queen);
            (
                !matches_lead as u8,
                !held_val as u8,
                15u8.saturating_sub(c.rank as u8),
                c.suit as u8,
                c.center as u16,
                c.edition as u8,
                seal_idx(c.seal) as u8,
            )
        });
        let mut deck_rem: Vec<PcId> = Vec::with_capacity(rest.len());
        for id in rest {
            if hand.len() < 8 {
                hand.push(id);
            } else {
                deck_rem.push(id);
            }
        }
        if hand.is_empty() {
            return (vec![], vec![], [0.0, 0.0]);
        }
        base_sim.hand.clear();
        base_sim.hand.extend(hand.into_iter().take(base_sim.hand.capacity()));
        base_sim.deck.clear();
        base_sim.deck.extend(deck_rem.into_iter().take(base_sim.deck.capacity()));

        // Build 2 canonical plays: (a) best pair (or high card [0]), (b) 5-card flush/hand [0..5].
        let mut pair_play = vec![0usize];
        'pair: for i in 0..base_sim.hand.len() {
            for j in (i + 1)..base_sim.hand.len() {
                if base_sim.pc(base_sim.hand[i]).rank == base_sim.pc(base_sim.hand[j]).rank {
                    pair_play = vec![i, j];
                    break 'pair;
                }
            }
        }
        let five_play: Option<Vec<usize>> = if base_sim.hand.len() >= 5 { Some(vec![0, 1, 2, 3, 4]) } else { None };

        let eval_jokers = |jokers: &[Card]| -> f64 {
            let mut sim = base_sim.clone();
            sim.jokers.clear();
            sim.jokers.extend(jokers.iter().copied().take(sim.jokers.capacity()));
            let ev1 = sim.score_distribution(&pair_play, 1).ev;
            let ev2 = five_play.as_ref().map(|p| sim.score_distribution(p, 1).ev).unwrap_or(0.0);
            let m = if ev1.is_finite() { ev1 } else { 1e30 }.max(if ev2.is_finite() { ev2 } else { 1e30 });
            m.max(1.0)
        };
        let eval_with_added = |cur: &[Card], added: Card| -> f64 {
            let mut back = cur.to_vec();
            back.push(added);
            let e_back = eval_jokers(&back);
            if cur.is_empty() {
                return e_back;
            }
            let mut front = Vec::with_capacity(cur.len() + 1);
            front.push(added);
            front.extend_from_slice(cur);
            e_back.max(eval_jokers(&front))
        };

        let base_ev = eval_jokers(&g.jokers);
        let log_base = (base_ev + 1.0).log10();
        let n_held = g.jokers.len().min(MAX_JOKERS);
        let mut held_eval = vec![0.0f32; n_held];
        for i in 0..n_held {
            let mut without: Vec<Card> = Vec::with_capacity(g.jokers.len().saturating_sub(1));
            for (k, j) in g.jokers.iter().enumerate() {
                if k != i {
                    without.push(*j);
                }
            }
            let ev_wo = eval_jokers(&without);
            let lift = (log_base - (ev_wo + 1.0).log10()).clamp(-2.0, 4.0) / 4.0;
            held_eval[i] = lift as f32;
        }

        // Identify the single weakest swappable held Joker (lowest marginal scoring contribution).
        let mut weakest_swap: Option<usize> = None;
        if state == GState::Shop && can_swap_joker {
            let mut best_val = f32::INFINITY;
            for (s, r) in slots.iter().enumerate() {
                if select_swap_jokers[s] {
                    if let SlotRef::Joker(i) = *r {
                        let v = held_eval.get(i).copied().unwrap_or(0.0);
                        if v < best_val {
                            best_val = v;
                            weakest_swap = Some(i);
                        }
                    }
                }
            }
        }

        let next_key = g.run.blind_on_deck.map(|s| g.run.blind_choices[s as usize]).or(g.blind.key);
        let next_chips = next_key
            .map(|b| get_blind_amount(g.ante) * b.proto().mult.unwrap_or(1.0))
            .unwrap_or_else(|| get_blind_amount(g.ante))
            .max(1.0);
        let boss_chips = (get_blind_amount(g.ante) * g.run.blind_choices[2].proto().mult.unwrap_or(2.0)).max(1.0);
        let round_ev = (base_ev * g.round_resets_hands.max(1.0)).max(1.0);
        let next_ready = ((round_ev / next_chips).log10().clamp(-2.0, 2.0) / 2.0) as f32;
        let boss_ready = ((round_ev / boss_chips).log10().clamp(-2.0, 2.0) / 2.0) as f32;
        let mut shop_eval = vec![[0.0f32; 3]; items.len()];
        for (i, c) in items.iter().enumerate() {
            if c.front.is_some() || c.center.proto().set != Set::Joker {
                continue;
            }
            let ev_add = eval_with_added(&g.jokers, *c);
            let add_lift = (((ev_add + 1.0).log10() - log_base).clamp(-2.0, 4.0) / 4.0) as f32;
            let swap_lift = if let Some(w) = weakest_swap {
                let mut rem: Vec<Card> = Vec::with_capacity(g.jokers.len().saturating_sub(1));
                for (k, j) in g.jokers.iter().enumerate() {
                    if k != w {
                        rem.push(*j);
                    }
                }
                let ev_sw = eval_with_added(&rem, *c);
                (((ev_sw + 1.0).log10() - log_base).clamp(-2.0, 4.0) / 4.0) as f32
            } else {
                0.0
            };
            let boss_ratio = ((ev_add.max(1.0) / boss_chips).log10().clamp(-3.0, 3.0) / 3.0) as f32;
            shop_eval[i] = [add_lift, swap_lift, boss_ratio];
        }
        (held_eval, shop_eval, [next_ready, boss_ready])
    }

    // ------------------------------------------------------------ observation

    /// Public view. Rows are this env's slices of the buffers; every element is written.
    pub fn write_obs(
        &self,
        types: &mut [i32],
        feats: &mut [f32],
        type_mask: &mut [bool],
        ptr_mask: &mut [bool],
        select_mask: &mut [bool],
        select_force: &mut [bool],
        select_range: &mut [i32],
        ptr_select_range: &mut [i32],
    ) {
        let t = self.cfg.n_tokens;
        types.fill(0);
        feats.fill(0.0);
        type_mask.fill(false);
        ptr_mask.fill(false);
        select_mask.fill(false);
        select_force.fill(false);
        select_range.fill(0);
        ptr_select_range.fill(0);
        let Some(d) = &self.decision else { return };
        for (s, r) in d.slots.iter().enumerate() {
            let f = &mut feats[s * F..(s + 1) * F];
            types[s] = self.write_slot(s, *r, d, f);
        }
        for a in 0..A {
            type_mask[a] = d.type_legal[a];
            for s in 0..d.slots.len() {
                ptr_mask[a * t + s] = d.ptr_legal[a][s];
            }
        }
        for s in 0..d.slots.len() {
            if d.type_legal[DISCARD] {
                select_mask[DISCARD * t + s] = d.select[s];
            }
            for a in [PACK_PICK, USE] {
                if d.type_legal[a] {
                    select_mask[a * t + s] = d.select[s];
                }
            }
            if d.type_legal[MOVE_JOKER] {
                select_mask[MOVE_JOKER * t + s] = d.select_jokers[s];
            }
            if d.type_legal[SWAP] {
                select_mask[SWAP * t + s] = d.select_swap_jokers[s];
            }
            select_force[s] = d.force[s];
            ptr_select_range[s * 2] = d.ptr_select[s].0;
            ptr_select_range[s * 2 + 1] = d.ptr_select[s].1;
        }
        select_range[DISCARD * 2] = d.select_range.0;
        select_range[DISCARD * 2 + 1] = d.select_range.1;
    }

    fn write_slot(&self, s: usize, r: SlotRef, d: &Decision, f: &mut [f32]) -> i32 {
        let g = &self.g;
        let money = g.dollars - g.run.bankrupt_at;
        match (s, r) {
            (0, _) => {
                self.global_feats(f);
                TY_GLOBAL
            }
            (1, _) => {
                zone(f, Zone::Summary);
                for (i, h) in g.hands.iter().enumerate() {
                    put(f, B0 + i * 4, h.level / 10.0);
                    put(f, B0 + 1 + i * 4, slog(h.chips));
                    put(f, B0 + 2 + i * 4, slog(h.mult));
                    put(f, B0 + 3 + i * 4, h.played / 10.0);
                }
                let _ = NUM_HANDS;
                TY_LEVELS
            }
            (2, _) => {
                self.deck_feats(f);
                TY_DECK
            }
            (3, _) => {
                let ty = self.blind_feats(f);
                put(f, 61, d.build_readiness[0] as f64);
                put(f, 62, d.build_readiness[1] as f64);
                ty
            }
            (_, SlotRef::Hand(h)) => {
                let c = g.pc(g.hand[h]);
                card_feats(f, g, c, Zone::Hand, h);
                if c.facing_back { TY_CARD_DOWN } else { TY_CARD }
            }
            (_, SlotRef::Joker(i)) => {
                let c = &g.jokers[i];
                joker_feats(f, c, Zone::Joker, i, money);
                if let Some(&marg) = d.held_joker_eval.get(i) {
                    put(f, 59, marg as f64);
                }
                TY_CENTER0 + c.center as i32
            }
            (_, SlotRef::Consumable(i, cnt)) => {
                let c = &g.consumeables[i];
                joker_feats(f, c, Zone::Consumable, i, money);
                if cnt > 1 {
                    put(f, 63, (cnt as f64).ln_1p() / 4.0);
                }
                TY_CENTER0 + c.center as i32
            }
            (_, SlotRef::ConsumableRev(i)) => {
                let c = &g.consumeables[i];
                joker_feats(f, c, Zone::Consumable, i, money);
                put(f, 63, 1.0); // reversed Death: copy left selected card -> right selected card
                TY_CENTER0 + c.center as i32
            }
            (_, SlotRef::ShopCard(i)) => {
                let ty = shop_token(f, &g.shop_jokers[i], Zone::Shop, i, money);
                if g.run.state == GState::Shop && g.shop_jokers[i].front.is_none() && g.shop_jokers[i].center.proto().set == Set::Joker {
                    if let Some(&[add_l, sw_l, br]) = d.shop_joker_eval.get(i) {
                        put(f, 59, add_l as f64);
                        put(f, 60, sw_l as f64);
                        put(f, 62, br as f64);
                    }
                }
                ty
            }
            (_, SlotRef::ShopVoucher(i)) => shop_token(f, &g.shop_vouchers[i], Zone::Shop, i, money),
            (_, SlotRef::ShopPack(i)) => shop_token(f, &g.shop_booster[i], Zone::Shop, i, money),
            (_, SlotRef::PackCard(i)) => {
                let ty = shop_token(f, &g.pack_cards[i], Zone::Pack, i, money);
                if g.run.state == GState::BuffoonPack && g.pack_cards[i].front.is_none() && g.pack_cards[i].center.proto().set == Set::Joker {
                    if let Some(&[add_l, sw_l, br]) = d.shop_joker_eval.get(i) {
                        put(f, 59, add_l as f64);
                        put(f, 60, sw_l as f64);
                        put(f, 62, br as f64);
                    }
                }
                ty
            }
            (_, SlotRef::PackCardRev(i)) => {
                let ty = shop_token(f, &g.pack_cards[i], Zone::Pack, i, money);
                put(f, 63, 1.0); // reversed Death: copy left selected card -> right selected card
                ty
            }
            (_, SlotRef::Candidate(k)) => {
                self.candidate_feats(f, &d.candidates[k]);
                TY_CANDIDATE
            }
            (_, SlotRef::BlindChoice(k)) => self.blind_choice_feats(k, f),
            (_, SlotRef::BlindTag(i)) => self.blind_tag_feats(i, f),
            (_, SlotRef::AnteBoss) => self.blind_choice_feats(2, f),
            (_, SlotRef::Vouchers) => self.voucher_feats(f),
            (_, SlotRef::HeldTags) => self.held_tags_feats(f),
            (_, SlotRef::Other) => 0,
            _ => 0,
        }
    }

    fn global_feats(&self, f: &mut [f32]) {
        let g = &self.g;
        zone(f, Zone::Summary);
        let st = match g.run.state {
            GState::BlindSelect => 0,
            GState::SelectingHand => 1,
            GState::Shop => 2,
            GState::RoundEval => 3,
            _ => 4, // packs
        };
        f[B0 + st] = 1.0; // 10..15
        put(f, 15, g.ante / 8.0);
        put(f, 16, g.run.round / 24.0);
        put(f, 17, slog(g.dollars));
        put(f, 18, g.current_round.hands_left / 4.0);
        put(f, 19, g.current_round.discards_left / 3.0);
        put(f, 20, slog(g.blind.chips));
        let chips_ratio = if g.blind.chips > 0.0 && g.blind.chips.is_finite() {
            if g.chips.is_infinite() {
                2.0
            } else if g.chips.is_nan() {
                0.0
            } else {
                (g.chips / g.blind.chips).clamp(0.0, 2.0)
            }
        } else {
            0.0
        };
        put(f, 21, chips_ratio);
        put(f, 22, g.jokers.len() as f64 / 10.0);
        put(f, 23, g.joker_limit / 10.0);
        put(f, 24, g.consumeables.len() as f64 / 5.0);
        put(f, 25, g.consumeable_limit / 5.0);
        put(f, 26, g.hand_limit / 13.0);
        put(f, 27, g.current_round.reroll_cost / 10.0);
        put(f, 28, g.playing_cards.len() as f64 / 52.0);
        put(f, 29, g.run.interest_cap / 25.0);
        put(f, 30, self.won as u8 as f64);
        put(f, 31, g.skips / 10.0);
        put(f, 32, g.round_resets_hands / 4.0);
        put(f, 33, g.run.rr_discards / 3.0);
        let back = (g.back as usize).saturating_sub(C::b_red as usize).min(15);
        f[34 + back] = 1.0; // 34..50: deck
        f[50 + g.run.stake as usize] = 1.0; // 50..58: stake
        put(f, 58, self.decisions as f64 / 1000.0);
        put(f, 59, g.current_round.free_rerolls / 2.0);
        put(f, 60, g.run.pack_choices / 2.0);
        put(f, 61, self.rearranges_left as f64 / 2.0);
        // Goal conditioning: 0.0 = Ante 8 win mode, 1.0 = Endless high-score mode.
        put(f, 62, self.cfg.endless as u8 as f64);
        // Interest the money earns now ($1 per $5, capped): the steps a log
        // scale hides. Column 63 is free in every token type.
        put(f, 63, (g.dollars / 5.0).floor().clamp(0.0, g.run.interest_cap / 5.0) / 5.0);
    }

    fn voucher_feats(&self, f: &mut [f32]) -> i32 {
        zone(f, Zone::Summary);
        let v0 = C::v_overstock_norm as usize;
        for k in 0..32 {
            put(f, B0 + k, self.g.used_vouchers[v0 + k] as u8 as f64);
        }
        // The Fool target (`last_tarot_planet`), always visible in unused cols 42..52.
        if let Some(c) = self.g.run.last_tarot_planet {
            if c != C::c_fool {
                put(f, 42, 1.0);
                let is_planet = c.proto().set == Set::Planet;
                put(f, 43, is_planet as u8 as f64);
                if is_planet {
                    let h_idx = match c {
                        C::c_pluto => Some(H::HighCard),
                        C::c_mercury => Some(H::Pair),
                        C::c_uranus => Some(H::TwoPair),
                        C::c_venus => Some(H::ThreeofaKind),
                        C::c_saturn => Some(H::Straight),
                        C::c_jupiter => Some(H::Flush),
                        C::c_earth => Some(H::FullHouse),
                        C::c_mars => Some(H::FourofaKind),
                        C::c_neptune => Some(H::StraightFlush),
                        C::c_planet_x => Some(H::FiveofaKind),
                        C::c_ceres => Some(H::FlushHouse),
                        C::c_eris => Some(H::FlushFive),
                        _ => None,
                    };
                    if let Some(h) = h_idx {
                        put(f, 44, self.g.hands[h as usize].level / 10.0);
                    }
                }
                put(f, 45, (c == C::c_hermit) as u8 as f64);
                put(f, 46, (c == C::c_temperance) as u8 as f64);
                put(f, 47, (c == C::c_death) as u8 as f64);
                put(f, 48, (c == C::c_hanged_man) as u8 as f64);
                put(
                    f,
                    49,
                    matches!(
                        c,
                        C::c_chariot
                            | C::c_justice
                            | C::c_devil
                            | C::c_magician
                            | C::c_empress
                            | C::c_heirophant
                            | C::c_strength
                            | C::c_tower
                    ) as u8 as f64,
                );
                put(
                    f,
                    50,
                    matches!(c, C::c_emperor | C::c_judgement | C::c_high_priestess | C::c_wheel_of_fortune) as u8 as f64,
                );
                put(f, 51, c as usize as f64 / NUM_CENTERS as f64);
            }
        }
        TY_VOUCHERS
    }

    fn held_tags_feats(&self, f: &mut [f32]) -> i32 {
        zone(f, Zone::Summary);
        for tag in &self.g.run.tags {
            if !tag.triggered {
                let idx = B0 + (tag.key as usize).min(NUM_TAGS - 1);
                f[idx] += 0.25;
            }
        }
        TY_TAGS
    }

    fn deck_feats(&self, f: &mut [f32]) {
        // The draw pile's composition is public (the deck view); its order is not.
        let g = &self.g;
        zone(f, Zone::Summary);
        for &id in g.deck.iter() {
            let c = g.pc(id);
            f[B0 + (c.rank as usize - 2)] += 0.25; // 10..23
            f[23 + c.suit as usize] += 1.0 / 13.0; // 23..27
            f[27 + (c.center as usize).min(8)] += 0.1; // 27..36
            f[36 + edition_idx(c.edition)] += 0.1; // 36..41
            f[41 + seal_idx(c.seal)] += 0.1; // 41..46
        }
        put(f, 46, g.deck.len() as f64 / 52.0);
        put(f, 47, g.discard.len() as f64 / 52.0);
        // Full-deck (unordered) concentration & high-value card features (public info):
        // lets the policy see Idol homogeneity, Baron King density, seals, and off-screen hand cards.
        let mut rs = [[0u16; 4]; 13];
        let mut r_cnt = [0u16; 13];
        let mut s_cnt = [0u16; 4];
        let (mut kings, mut faces, mut red_s, mut blue_s, mut purp_s, mut steels, mut golds, mut glasses, mut red_hi) =
            (0u16, 0u16, 0u16, 0u16, 0u16, 0u16, 0u16, 0u16, 0u16);
        for &id in g.playing_cards.iter() {
            let c = g.pc(id);
            let r = (c.rank as usize).saturating_sub(2).min(12);
            let s = (c.suit as usize).min(3);
            rs[r][s] += 1;
            r_cnt[r] += 1;
            s_cnt[s] += 1;
            if c.rank == Rank::King {
                kings += 1;
            }
            if matches!(c.rank, Rank::Jack | Rank::Queen | Rank::King) {
                faces += 1;
            }
            match c.seal {
                Some(SealKind::Red) => {
                    red_s += 1;
                    if matches!(c.center, C::m_steel | C::m_gold | C::m_glass) {
                        red_hi += 1;
                    }
                }
                Some(SealKind::Blue) => blue_s += 1,
                Some(SealKind::Purple) => purp_s += 1,
                _ => {}
            }
            match c.center {
                C::m_steel => steels += 1,
                C::m_gold => golds += 1,
                C::m_glass => glasses += 1,
                _ => {}
            }
        }
        let total = (g.playing_cards.len() as f64).max(1.0);
        let max_rs = rs.iter().flat_map(|row| row.iter()).copied().max().unwrap_or(0) as f64;
        let max_r = r_cnt.iter().copied().max().unwrap_or(0) as f64;
        let max_s = s_cnt.iter().copied().max().unwrap_or(0) as f64;
        put(f, 48, max_rs / total);
        put(f, 49, max_r / total);
        put(f, 50, max_s / total);
        put(f, 51, kings as f64 / total);
        put(f, 52, faces as f64 / total);
        put(f, 53, red_s as f64 / 20.0);
        put(f, 54, blue_s as f64 / 10.0);
        put(f, 55, purp_s as f64 / 10.0);
        put(f, 56, steels as f64 / 20.0);
        put(f, 57, golds as f64 / 20.0);
        put(f, 58, glasses as f64 / 20.0);
        put(f, 59, red_hi as f64 / 20.0);
        let overflow = g.hand.len().saturating_sub(MAX_HAND);
        put(f, 60, overflow as f64 / 20.0);
        let overflow_hi = g.hand.iter().skip(MAX_HAND).filter(|&&id| {
            let c = g.pc(id);
            !c.facing_back && (c.center == C::m_steel || c.rank == Rank::King)
        }).count();
        put(f, 61, overflow_hi as f64 / 20.0);
    }

    fn blind_feats(&self, f: &mut [f32]) -> i32 {
        let g = &self.g;
        zone(f, Zone::Summary);
        // The blind being played, else the one on deck.
        let (key, slot) = if g.blind.key.is_some() && g.run.state == GState::SelectingHand {
            (g.blind.key, g.run.blind_on_deck.map(|s| s as usize))
        } else {
            match g.run.blind_on_deck {
                Some(s) => (Some(g.run.blind_choices[s as usize]), Some(s as usize)),
                None => (g.blind.key, None),
            }
        };
        if let Some(s) = slot {
            f[B0 + s] = 1.0; // 10..13
        }
        let Some(b) = key else { return TY_BLIND0 };
        let p = b.proto();
        let dollars = if slot == Some(0) && (g.run.stake as usize) >= (Stake::stake_red as usize) {
            0.0
        } else {
            p.dollars.unwrap_or(0.0)
        };
        put(f, 13, p.mult.unwrap_or(1.0) / 4.0);
        put(f, 14, dollars / 10.0);
        put(f, 15, slog(get_blind_amount(g.ante) * p.mult.unwrap_or(1.0)));
        put(f, 16, g.blind.disabled as u8 as f64);
        put(f, 17, p.boss.is_some() as u8 as f64);
        // Current ante's Boss Blind target, boss constraints, round targets, held tags & vouchers.
        let boss = g.run.blind_choices[2];
        put(f, 18, slog(get_blind_amount(g.ante) * boss.proto().mult.unwrap_or(2.0)));
        put(f, 19, boss as usize as f64 / NUM_BLINDS as f64);
        for (i, &played) in g.blind.eye_hands.iter().enumerate().take(12) {
            put(f, 20 + i, played as u8 as f64);
        }
        if let Some(h) = g.blind.only_hand {
            put(f, 32 + (h as usize).min(11), 1.0);
        }
        f[44 + g.current_round.ancient_card as usize] = 1.0;
        f[48 + g.current_round.castle_card as usize] = 1.0;
        f[52 + g.current_round.idol_card.0 as usize] = 1.0;
        put(f, 56, (g.current_round.idol_card.1 as usize - 2) as f64 / 12.0);
        put(f, 57, (g.current_round.mail_card as usize - 2) as f64 / 12.0);
        let active_tags = g.run.tags.iter().filter(|t| !t.triggered).count();
        let double_tags = g.run.tags.iter().filter(|t| !t.triggered && t.key == T::tag_double).count();
        put(f, 58, active_tags as f64 / 5.0);
        put(f, 59, double_tags as f64 / 5.0);
        put(f, 60, g.used_vouchers.iter().filter(|&&v| v).count() as f64 / 16.0);
        TY_BLIND0 + b as i32
    }

    fn candidate_feats(&self, f: &mut [f32], c: &Candidate) {
        let g = &self.g;
        zone(f, Zone::Candidate);
        let need = if g.blind.chips.is_finite() && g.chips.is_finite() {
            (g.blind.chips - g.chips).max(1.0)
        } else {
            f64::NAN
        };
        let ratio = |v: f64| -> f64 {
            if v.is_nan() || need.is_nan() {
                0.0
            } else if v.is_infinite() {
                4.0
            } else {
                (v / need).clamp(0.0, 4.0)
            }
        };
        put(f, 10, ratio(c.ev));
        put(f, 11, ratio(c.min));
        put(f, 12, ratio(c.max));
        put(f, 13, if c.p_clear.is_finite() { c.p_clear } else { 0.0 });
        put(f, 14, slog(c.ev));
        put(f, 15, c.positions.len() as f64 / 5.0);
        put(f, 16, c.hidden as u8 as f64);
        put(f, 17, (c.ev.is_infinite() || c.max.is_infinite()) as u8 as f64);
        if let Some(h) = c.hand {
            f[18 + h as usize] = 1.0; // 18..30
        }
        // Which hand cards it plays, by hand position (30..30+MAX_HAND).
        for &p in &c.positions {
            if p < MAX_HAND {
                f[30 + p] = 1.0;
            }
        }
        // Held/played side-effect features (44..50): kept Blue Seals, kept Gold Cards,
        // played Gold Seals (+$3), played Glass risk, kept Steel/Baron, Ride the Bus reset.
        for (i, &v) in c.meta.iter().enumerate() {
            f[44 + i] = v;
        }
    }

    fn blind_choice_feats(&self, k: usize, f: &mut [f32]) -> i32 {
        let g = &self.g;
        zone(f, Zone::BlindChoice);
        let b = g.run.blind_choices[k];
        let p = b.proto();
        f[B0 + k] = 1.0; // 10..13
        let st = match g.run.blind_states[k] {
            BStatus::Select => 0,
            BStatus::Upcoming => 1,
            BStatus::Current => 2,
            BStatus::Defeated => 3,
            BStatus::Skipped => 4,
            BStatus::Hide => 5,
        };
        f[13 + st] = 1.0; // 13..19
        put(f, 19, slog(get_blind_amount(g.ante) * p.mult.unwrap_or(1.0)));
        let dollars = if k == 0 && (g.run.stake as usize) >= (Stake::stake_red as usize) {
            0.0
        } else {
            p.dollars.unwrap_or(0.0)
        };
        put(f, 20, dollars / 10.0);
        TY_BLIND0 + b as i32
    }

    fn blind_tag_feats(&self, i: usize, f: &mut [f32]) -> i32 {
        let g = &self.g;
        zone(f, Zone::Tag);
        f[B0 + i] = 1.0;
        match g.run.blind_tags[i] {
            Some(t) => TY_TAG0 + t as i32,
            None => 0,
        }
    }

    /// Privileged view (critic only): the next draw-pile cards in order, and in
    /// the shop the stock the next reroll would show.
    pub fn write_priv(&self, types: &mut [i32], feats: &mut [f32]) {
        let t0 = Instant::now();
        self.write_priv_inner(types, feats);
        add(&self.timing.priv_ns, since(t0));
    }

    fn write_priv_inner(&self, types: &mut [i32], feats: &mut [f32]) {
        types.fill(0);
        feats.fill(0.0);
        let g = &self.g;
        if self.decision.is_none() {
            return;
        }
        for k in 0..PRIV_DRAW.min(g.deck.len()) {
            let id = g.deck[g.deck.len() - 1 - k]; // top of the deck is the end
            let c = g.pc(id);
            let f = &mut feats[k * FP..(k + 1) * FP];
            let mut c2 = *c;
            c2.facing_back = false;
            card_feats(f, g, &c2, Zone::Hand, k);
            types[k] = TY_CARD;
        }
        // Peeks: recomputed only when something they depend on changed.
        let key = self.peek_key();
        {
            let cache = self.peek_cache.lock().unwrap();
            if let Some((k, t, f)) = cache.as_ref() {
                if *k == key {
                    types[PRIV_BOSS..].copy_from_slice(t);
                    feats[PRIV_BOSS * FP..].copy_from_slice(f);
                    add(&self.timing.peek_hits, 1);
                    return;
                }
            }
        }
        self.write_peeks(types, feats);
        *self.peek_cache.lock().unwrap() = Some((key, types[PRIV_BOSS..].to_vec(), feats[PRIV_BOSS * FP..].to_vec()));
    }

    /// What the peeks depend on, cheaply: ante, blind on deck, phase (round or blind
    /// select, shop, pack), Jokers, consumables, tags, vouchers, and in the shop
    /// the stock and reroll cost. Like the
    /// engine's peeks themselves, a draw from an existing shop stream in the
    /// middle of a round (e.g. 8 Ball) is not seen until the next change.
    fn peek_key(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let g = &self.g;
        let mut h = std::collections::hash_map::DefaultHasher::new();
        g.ante.to_bits().hash(&mut h);
        // The blind on deck changes after each shop, not at blind select, so one
        // round (blind select and hands) shares its next-shop peek.
        g.run.blind_on_deck.map(|b| b as u8).hash(&mut h);
        let shop = g.run.state == GState::Shop;
        let phase: u8 = if shop { 1 } else if PACK_STATES.contains(&g.run.state) { 2 } else { 0 };
        phase.hash(&mut h);
        for j in g.jokers.iter() {
            (j.center as u16, j.edition as u8).hash(&mut h);
        }
        for c in g.consumeables.iter() {
            (c.center as u16).hash(&mut h);
        }
        g.run.tags.len().hash(&mut h);
        g.used_vouchers.iter().filter(|&&v| v).count().hash(&mut h);
        if shop {
            for c in g.shop_jokers.iter().chain(g.shop_booster.iter()).chain(g.shop_vouchers.iter()) {
                (c.center as u16).hash(&mut h);
            }
            g.current_round.reroll_cost.to_bits().hash(&mut h);
            g.current_round.free_rerolls.to_bits().hash(&mut h);
        }
        h.finish()
    }

    fn write_peeks(&self, types: &mut [i32], feats: &mut [f32]) {
        let g = &self.g;
        // The next ante's boss.
        let boss = g.peek_next_boss();
        let f = &mut feats[PRIV_BOSS * FP..(PRIV_BOSS + 1) * FP];
        zone(f, Zone::BlindChoice);
        let p = boss.proto();
        put(f, B0, 1.0); // next ante
        put(f, 19, slog(get_blind_amount(g.ante + 1.0) * p.mult.unwrap_or(1.0)));
        put(f, 20, p.dollars.unwrap_or(0.0) / 10.0);
        types[PRIV_BOSS] = TY_BLIND0 + boss as i32;
        // The next shop (rounds, blind select and shop; not inside a pack).
        if !matches!(g.run.state, GState::SelectingHand | GState::BlindSelect | GState::Shop) {
            return;
        }
        let peek = g.peek_next_shop();
        let mut shop: Vec<Card> = vec![];
        if g.run.state == GState::Shop {
            // The stock is public here; the hidden part is what a reroll shows.
            let mut sim = g.clone();
            sim.dollars = 1e9;
            if sim.step(&Action::Reroll).is_ok() {
                shop.extend(sim.shop_jokers.iter().copied());
            }
        } else {
            shop.extend(peek.jokers.iter().copied());
            shop.extend(peek.vouchers.iter().copied());
        }
        for (j, c) in shop.iter().take(PRIV_SHOP_N).enumerate() {
            let k = PRIV_SHOP + j;
            joker_feats(&mut feats[k * FP..(k + 1) * FP], c, Zone::Shop, j, g.dollars);
            types[k] = TY_CENTER0 + c.center as i32;
        }
        for (b, cards) in peek.booster_contents.iter().take(2).enumerate() {
            for (j, c) in cards.iter().take(PRIV_PACK_CARDS).enumerate() {
                let k = PRIV_PACKS + b * PRIV_PACK_CARDS + j;
                joker_feats(&mut feats[k * FP..(k + 1) * FP], c, Zone::Pack, b, g.dollars);
                types[k] = TY_CENTER0 + c.center as i32;
            }
        }
    }
}

#[derive(Default)]
struct Acc {
    reward: f32,
    terminal: bool,
    truncated: bool,
    periods: u32,
}

/// Protocol form of an engine action (docs/contracts/actions.md), for the live mod.
pub fn protocol_action(a: &Action) -> (String, String) {
    let (name, params) = match a {
        Action::Select => ("select", "{}".to_string()),
        Action::Skip => ("skip", "{}".into()),
        Action::RerollBoss => ("reroll_boss", "{}".into()),
        Action::Play(v) => ("play", format!("{{\"cards\":{v:?}}}")),
        Action::Discard(v) => ("discard", format!("{{\"cards\":{v:?}}}")),
        Action::CashOut => ("cash_out", "{}".into()),
        Action::NextRound => ("next_round", "{}".into()),
        Action::Reroll => ("reroll", "{}".into()),
        Action::BuyCard(i) => ("buy", format!("{{\"card\":{i}}}")),
        Action::BuyVoucher(i) => ("buy", format!("{{\"voucher\":{i}}}")),
        Action::BuyPack(i) => ("buy", format!("{{\"pack\":{i}}}")),
        Action::PackChoose { card, targets } if targets.is_empty() => ("pack", format!("{{\"card\":{card}}}")),
        Action::PackChoose { card, targets } => ("pack", format!("{{\"card\":{card},\"targets\":{targets:?}}}")),
        Action::PackSkip => ("pack", "{\"skip\":true}".into()),
        Action::SellJoker(i) => ("sell", format!("{{\"joker\":{i}}}")),
        Action::SellConsumable(i) => ("sell", format!("{{\"consumable\":{i}}}")),
        Action::RearrangeJokers(v) => ("rearrange", format!("{{\"jokers\":{v:?}}}")),
        Action::RearrangeHand(v) => ("rearrange", format!("{{\"hand\":{v:?}}}")),
        Action::RearrangeConsumables(v) => ("rearrange", format!("{{\"consumables\":{v:?}}}")),
        Action::Use { consumable, targets } if targets.is_empty() => ("use", format!("{{\"consumable\":{consumable}}}")),
        Action::Use { consumable, targets } => ("use", format!("{{\"consumable\":{consumable},\"cards\":{targets:?}}}")),
        Action::BuyAndUse(i) => ("buy_and_use", format!("{{\"card\":{i}}}")),
        Action::Sort { by_suit } => ("sort", format!("{{\"by\":\"{}\"}}", if *by_suit { "suit" } else { "rank" })),
    };
    (name.to_string(), params)
}

pub fn parse_deck(s: &str) -> Option<C> {
    balatro_engine::data::ALL_CENTERS.iter().copied().find(|c| c.key() == s && c.proto().set == Set::Back)
}

pub fn parse_stake(s: &str) -> Option<Stake> {
    balatro_engine::data::ALL_STAKES.iter().copied().find(|k| k.key() == s)
}
