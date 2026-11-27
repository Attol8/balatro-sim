//! Random legal play over full games, and the privileged-information leak test.

use balatro_env::env::{Config, Env, A, DISCARD, F, FP, MOVE_JOKER, PACK_PICK, TP, USE};
use balatro_env::restart::Pool;
use balatro_engine::actions::Action;

struct Obs {
    types: Vec<i32>,
    feats: Vec<f32>,
    type_mask: Vec<bool>,
    ptr_mask: Vec<bool>,
    select_mask: Vec<bool>,
    select_force: Vec<bool>,
    select_range: Vec<i32>,
    ptr_select_range: Vec<i32>,
}

fn public(e: &Env) -> Obs {
    let t = e.cfg.n_tokens;
    let mut o = Obs {
        types: vec![0; t],
        feats: vec![0.0; t * F],
        type_mask: vec![false; A],
        ptr_mask: vec![false; A * t],
        select_mask: vec![false; A * t],
        select_force: vec![false; t],
        select_range: vec![0; A * 2],
        ptr_select_range: vec![0; t * 2],
    };
    e.write_obs(
        &mut o.types,
        &mut o.feats,
        &mut o.type_mask,
        &mut o.ptr_mask,
        &mut o.select_mask,
        &mut o.select_force,
        &mut o.select_range,
        &mut o.ptr_select_range,
    );
    o
}

fn privileged(e: &Env) -> (Vec<i32>, Vec<f32>) {
    let mut t = vec![0; TP];
    let mut f = vec![0.0; TP * FP];
    e.write_priv(&mut t, &mut f);
    (t, f)
}

fn same(a: &Obs, b: &Obs) -> bool {
    a.types == b.types
        && a.feats == b.feats
        && a.type_mask == b.type_mask
        && a.ptr_mask == b.ptr_mask
        && a.select_mask == b.select_mask
        && a.select_force == b.select_force
        && a.select_range == b.select_range
        && a.ptr_select_range == b.ptr_select_range
}

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        ((z ^ (z >> 31)) % n.max(1) as u64) as usize
    }
}

const PLAY: usize = 0;
const SELECT: usize = 2;
const BUY: usize = 5;
const NEXT_ROUND: usize = 7;
const PACK_SKIP: usize = 10;

/// A legal decision from the observation alone (as the policy sees it): mostly a
/// scripted player that reaches later antes (top candidate, select, some buys and
/// pack picks), sometimes uniformly random.
fn random_decision(o: &Obs, t: usize, rng: &mut Rng) -> (i32, i32, Vec<bool>) {
    let legal: Vec<usize> = (0..A).filter(|&a| o.type_mask[a]).collect();
    let mut a = legal[rng.below(legal.len())];
    if rng.below(10) < 8 {
        let has = |x: usize| o.type_mask[x];
        a = if has(PLAY) {
            if has(DISCARD) && rng.below(5) == 0 { DISCARD } else { PLAY }
        } else if has(SELECT) {
            SELECT
        } else if has(BUY) && rng.below(3) == 0 {
            BUY
        } else if has(NEXT_ROUND) {
            NEXT_ROUND
        } else if has(MOVE_JOKER) && rng.below(4) == 0 {
            MOVE_JOKER
        } else if has(USE) && rng.below(2) == 0 {
            USE
        } else if has(PACK_PICK) && rng.below(4) != 0 {
            PACK_PICK
        } else if has(PACK_SKIP) {
            PACK_SKIP
        } else {
            a
        };
        if a == PLAY {
            let top = (0..t).find(|&s| o.ptr_mask[PLAY * t + s]).unwrap();
            return (PLAY as i32, top as i32, vec![false; t]);
        }
    }
    let ptrs: Vec<usize> = (0..t).filter(|&s| o.ptr_mask[a * t + s]).collect();
    let ptr = if ptrs.is_empty() { 0 } else { ptrs[rng.below(ptrs.len())] };
    let mut sel = vec![false; t];
    // The contract's rule: a set only for types with a select row; its range is
    // per pointer when the type takes one and that range is nonzero, else per type.
    let has_select = (0..t).any(|s| o.select_mask[a * t + s]);
    let by_ptr = (o.ptr_select_range[ptr * 2], o.ptr_select_range[ptr * 2 + 1]);
    let range = if !has_select {
        (0, 0)
    } else if !ptrs.is_empty() && by_ptr.1 > 0 {
        by_ptr
    } else {
        (o.select_range[a * 2], o.select_range[a * 2 + 1])
    };
    if range.1 > 0 {
        let mut slots: Vec<usize> = (0..t).filter(|&s| o.select_mask[a * t + s] && !o.select_force[s]).collect();
        let forced: Vec<usize> = (0..t).filter(|&s| o.select_force[s] && o.select_mask[a * t + s]).collect();
        for &s in &forced {
            sel[s] = true;
        }
        let lo = (range.0 as usize).saturating_sub(forced.len());
        let hi = (range.1 as usize).saturating_sub(forced.len()).min(slots.len());
        let k = lo + rng.below(hi.saturating_sub(lo) + 1);
        for _ in 0..k {
            let j = rng.below(slots.len());
            sel[slots.remove(j)] = true;
        }
    }
    (a as i32, ptr as i32, sel)
}

#[test]
fn random_games_are_legal_and_end() {
    random_games(Config { restart_frac: 0.0, ..Config::default() }, 200);
}

#[test]
fn random_games_on_every_deck_and_stake_with_random_starts() {
    use balatro_engine::data::{Set, ALL_CENTERS, ALL_STAKES};
    let decks = ALL_CENTERS.iter().copied().filter(|c| c.proto().set == Set::Back && c.key() != "b_challenge");
    let mix = decks.flat_map(|d| ALL_STAKES.iter().map(move |&s| (d, s))).collect::<Vec<_>>();
    assert_eq!(mix.len(), 120);
    random_games(Config { restart_frac: 0.3, record_prob: 0.5, mix, random_start_frac: 0.5, ..Config::default() }, 400);
}

fn random_games(cfg: Config, n_games: u32) {
    let pool = Pool::default();
    let mut e = Env::new(cfg, 7, 0, 1);
    e.reset(&pool);
    let mut rng = Rng(1);
    let (mut games, mut decisions, mut actions, mut discard_cards) = (0, 0u64, 0u64, 0u64);
    let (mut max_ante, mut sum_ante) = (0u32, 0.0);
    let t = e.cfg.n_tokens;
    while games < n_games {
        let o = public(&e);
        assert!(o.type_mask.iter().any(|&x| x), "no legal type");
        let (a, ptr, sel) = random_decision(&o, t, &mut rng);
        if a as usize == DISCARD {
            discard_cards += sel.iter().filter(|&&x| x).count() as u64;
        }
        let out = e.step(a, ptr, &sel, &pool);
        assert!(!out.illegal, "engine rejected a masked-legal action (state {:?})", e.g.run.state);
        if let Some(ep) = out.episode {
            games += 1;
            decisions += ep.decisions as u64;
            actions += ep.actions as u64;
            max_ante = max_ante.max(ep.ante as u32);
            sum_ante += ep.ante;
        }
    }
    let g = games as f64;
    eprintln!(
        "scripted play: {games} games, mean ante {:.2}, max ante {max_ante}; per game: {:.1} policy decisions, \
         {:.1} engine actions (incl. automatic), {:.1} if each discarded card were a decision plus a stop",
        sum_ante / g,
        decisions as f64 / g,
        actions as f64 / g,
        (decisions + discard_cards) as f64 / g,
    );
}

#[test]
fn policy_view_has_no_hidden_information() {
    let cfg = Config { restart_frac: 0.0, ..Config::default() };
    let pool = Pool::default();
    let mut e = Env::new(cfg, 11, 0, 1);
    e.reset(&pool);
    let mut rng = Rng(5);
    let t = e.cfg.n_tokens;
    let (mut checked, mut priv_changed, mut facedown) = (0, 0, 0);
    let mut by_state = std::collections::BTreeMap::new();
    let (mut boss_changed, mut shop_changed, mut packs_changed) = (0u32, 0u32, 0u32);
    let mut games = 0;
    while games < 60 {
        let o = public(&e);
        let p = privileged(&e);
        // Same public state, different hidden state.
        let mut h = Env::new(e.cfg.clone(), 0, 0, 1);
        h.g = e.g.clone();
        h.seed = e.seed.clone();
        h.decisions = e.decisions;
        h.rearranges_left = e.rearranges_left;
        h.won = e.won;
        let n = h.g.deck.len();
        for i in (1..n).rev() {
            let j = rng.below(i + 1);
            h.g.deck.swap(i, j);
        }
        let _ = h.g.rng.pseudoseed(b"leak_test");
        // A different RNG altogether: changes the next boss, the next shop and
        // booster contents (the critic's peeks), none of which a player sees.
        if checked % 2 == 1 {
            h.g.rng = balatro_engine::rng::PseudoRandom::new(b"ZZZZZZZZ");
        }
        let down: Vec<usize> = (0..h.g.hand.len()).filter(|&i| h.g.pc(h.g.hand[i]).facing_back).collect();
        if down.len() >= 2 {
            h.g.hand.swap(down[0], down[1]);
            facedown += 1;
        }
        h.decision = Some(h.build_decision());
        let o2 = public(&h);
        assert!(same(&o, &o2), "public view changed with hidden state (state {:?})", e.g.run.state);
        let p2 = privileged(&h);
        if p2 != p {
            priv_changed += 1;
        }
        // Which privileged parts moved (slots: 8 draw, boss, 3 shop, 8 booster cards).
        let part_changed = |lo: usize, hi: usize| {
            p.0[lo..hi] != p2.0[lo..hi] || p.1[lo * FP..hi * FP] != p2.1[lo * FP..hi * FP]
        };
        boss_changed += part_changed(8, 9) as u32;
        shop_changed += part_changed(9, 12) as u32;
        packs_changed += part_changed(12, 20) as u32;
        checked += 1;
        *by_state.entry(e.g.run.state.name()).or_insert(0) += 1;
        let (a, ptr, sel) = random_decision(&o, t, &mut rng);
        if e.step(a, ptr, &sel, &pool).episode.is_some() {
            games += 1;
        }
    }
    eprintln!(
        "leak test: {checked} decisions checked {by_state:?}, privileged view changed in {priv_changed} \
         (boss {boss_changed}, next shop {shop_changed}, boosters {packs_changed}), face-down swaps {facedown}"
    );
    assert!(priv_changed > checked / 2);
    // The perturbation reaches the peeks, so the public-view check above covers them.
    assert!(boss_changed > 0 && shop_changed > 0 && packs_changed > 0, "peeks never changed under RNG perturbation");
    let _ = Action::Select;
}

/// An env at Ante 8 (the win ante) with the boss blind on deck.
fn ante8_boss_env() -> (Env, Pool) {
    use balatro_engine::data::B;
    use balatro_engine::run::Slot;
    let cfg = Config { restart_frac: 0.0, ..Config::default() };
    let pool = Pool::default();
    let mut e = Env::new(cfg, 3, 0, 1);
    e.reset(&pool);
    assert_eq!(e.g.run.state.name(), "BLIND_SELECT");
    e.g.ante = e.g.run.win_ante;
    e.g.run.blind_on_deck = Some(Slot::Boss);
    e.g.run.blind_choices[2] = B::bl_final_vessel;
    e.decision = Some(e.build_decision());
    (e, pool)
}

const SELECT_T: i32 = 2;

#[test]
fn losing_the_ante8_boss_is_not_a_win() {
    let (mut e, pool) = ante8_boss_env();
    let t = e.cfg.n_tokens;
    let out = e.step(SELECT_T, 0, &vec![false; t], &pool);
    assert!(out.episode.is_none());
    assert_eq!(e.g.run.state.name(), "SELECTING_HAND");
    let mut ret = out.reward;
    loop {
        let o = public(&e);
        let top = (0..t).find(|&s| o.ptr_mask[PLAY * t + s]).unwrap();
        // The game's trap: the final losing hand sets G.GAME.won anyway.
        if e.g.current_round.hands_left <= 1.0 {
            let d = e.decision.as_ref().unwrap();
            let a = e.to_action(d, PLAY, top, &vec![false; t]).unwrap();
            let mut probe = e.g.clone();
            for x in &a {
                probe.step(x).unwrap();
            }
            assert_eq!(probe.run.state.name(), "GAME_OVER");
            assert!(probe.run.won, "expected the engine to set run.won on an Ante 8 boss loss");
        }
        let out = e.step(PLAY as i32, top as i32, &vec![false; t], &pool);
        ret += out.reward;
        if let Some(ep) = out.episode {
            assert!(out.terminal);
            assert!(!ep.won, "a lost Ante 8 boss counted as a win");
            assert!(ret < 0.5, "win reward paid on a loss: {ret}");
            assert_eq!(ep.ante, 8.0);
            break;
        }
    }
}

#[test]
fn clearing_the_ante8_boss_is_a_win() {
    let (mut e, pool) = ante8_boss_env();
    let t = e.cfg.n_tokens;
    e.step(SELECT_T, 0, &vec![false; t], &pool);
    e.g.blind.chips = 1.0; // any hand clears it
    e.decision = Some(e.build_decision());
    let o = public(&e);
    let top = (0..t).find(|&s| o.ptr_mask[PLAY * t + s]).unwrap();
    let out = e.step(PLAY as i32, top as i32, &vec![false; t], &pool);
    let ep = out.episode.expect("a win ends the episode");
    assert!(out.terminal && ep.won);
    assert!(out.reward >= 1.0, "win reward missing: {}", out.reward);
}

/// An env in its first shop holding the given Jokers.
fn shop_with(jokers: &[balatro_engine::data::C], max_rearranges: u32) -> (Env, Pool) {
    let cfg = Config { restart_frac: 0.0, max_rearranges, ..Config::default() };
    let pool = Pool::default();
    let mut e = Env::new(cfg, 9, 0, 1);
    e.reset(&pool);
    let t = e.cfg.n_tokens;
    let mut guard = 0;
    while e.g.run.state.name() != "SHOP" {
        let o = public(&e);
        let (a, ptr) = if o.type_mask[0] { (0, (0..t).find(|&s| o.ptr_mask[s]).unwrap()) } else { (2, 0) };
        e.g.blind.chips = 1.0;
        e.step(a as i32, ptr as i32, &vec![false; t], &pool);
        guard += 1;
        assert!(guard < 50);
    }
    e.g.jokers.clear();
    for &c in jokers {
        let j = e.g.new_card(c);
        e.g.add_joker_to_deck(j);
    }
    e.rearranges_left = max_rearranges;
    e.decision = Some(e.build_decision());
    (e, pool)
}

#[test]
fn move_joker_reorders_and_is_capped() {
    use balatro_engine::data::C;
    let (mut e, pool) = shop_with(&[C::j_blueprint, C::j_joker], 2);
    let t = e.cfg.n_tokens;
    let before: Vec<C> = e.g.jokers.iter().map(|j| j.center).collect();
    for k in 0..3 {
        let o = public(&e);
        if k == 2 {
            assert!(!o.type_mask[MOVE_JOKER], "more than max_rearranges moves allowed");
            break;
        }
        assert!(o.type_mask[MOVE_JOKER]);
        let slots: Vec<usize> = (0..t).filter(|&s| o.ptr_mask[MOVE_JOKER * t + s]).collect();
        let (from, to) = (slots[0], *slots.last().unwrap());
        assert_eq!(o.ptr_select_range[from * 2..from * 2 + 2], [1, 1]);
        let mut sel = vec![false; t];
        sel[to] = true;
        let out = e.step(MOVE_JOKER as i32, from as i32, &sel, &pool);
        assert!(!out.illegal && out.moved);
        let now: Vec<C> = e.g.jokers.iter().map(|j| j.center).collect();
        if k == 0 {
            assert_eq!(now, vec![before[1], before[0]], "first Joker moved to the end");
        } else {
            assert_eq!(now, before, "moved back");
        }
    }
}

#[test]
fn move_joker_only_when_order_can_matter() {
    use balatro_engine::data::C;
    // Two additive Jokers: order cannot change anything.
    let (e, _) = shop_with(&[C::j_joker, C::j_greedy_joker], 1);
    assert!(!public(&e).type_mask[MOVE_JOKER], "move offered with order-independent Jokers");
    // An xMult Joker with another: order matters; default cap is one move.
    let (mut e, pool) = shop_with(&[C::j_cavendish, C::j_joker], 1);
    let t = e.cfg.n_tokens;
    let o = public(&e);
    assert!(o.type_mask[MOVE_JOKER], "no move offered with an xMult Joker");
    let slots: Vec<usize> = (0..t).filter(|&s| o.ptr_mask[MOVE_JOKER * t + s]).collect();
    let mut sel = vec![false; t];
    sel[*slots.last().unwrap()] = true;
    assert!(e.step(MOVE_JOKER as i32, slots[0] as i32, &sel, &pool).moved);
    assert!(!public(&e).type_mask[MOVE_JOKER], "second move in the same shop with cap 1");
    // Already-ordered [additive, xMult] in Shop needs no move.
    let (e_ok, _) = shop_with(&[C::j_joker, C::j_cavendish], 1);
    assert!(!public(&e_ok).type_mask[MOVE_JOKER], "move offered when xMult is already last");
}

#[test]
fn blind_select_shows_all_blinds_and_both_tags() {
    use balatro_env::env::{F, TY_BLIND0, TY_TAG0};
    let cfg = Config { restart_frac: 0.0, ..Config::default() };
    let pool = Pool::default();
    let mut e = Env::new(cfg, 42, 0, 1);
    e.reset(&pool);
    assert_eq!(e.g.run.state.name(), "BLIND_SELECT");
    let o = public(&e);
    let mut blinds = vec![];
    let mut tags = vec![];
    for (s, &ty) in o.types.iter().enumerate().skip(4) {
        if ty == 0 {
            continue;
        }
        let f = &o.feats[s * F..(s + 1) * F];
        if f[6] > 0.5 {
            // Zone::BlindChoice
            let idx = (0..3).find(|&k| f[10 + k] > 0.5).unwrap();
            blinds.push((idx, ty - TY_BLIND0));
        } else if f[7] > 0.5 {
            // Zone::Tag
            let idx = (0..2).find(|&i| f[10 + i] > 0.5).unwrap();
            tags.push((idx, ty - TY_TAG0));
        }
    }
    assert_eq!(blinds.len(), 3, "expected Small, Big, Boss blind tokens, got {blinds:?}");
    assert_eq!(blinds.iter().map(|x| x.0).collect::<Vec<_>>(), vec![0, 1, 2]);
    assert_eq!(blinds[2].1, e.g.run.blind_choices[2] as i32, "Boss blind id mismatch");
    assert_eq!(tags.len(), 2, "expected Small and Big skip tag tokens, got {tags:?}");
    assert_eq!(tags[0], (0, e.g.run.blind_tags[0].unwrap() as i32));
    assert_eq!(tags[1], (1, e.g.run.blind_tags[1].unwrap() as i32));
    // Shop should also expose the current Ante's Boss Blind token.
    let (shop, _) = shop_with(&[], 1);
    let so = public(&shop);
    let boss_id = TY_BLIND0 + shop.g.run.blind_choices[2] as i32;
    assert!(so.types[4..].contains(&boss_id), "Shop missing current Ante Boss Blind token");
}

#[test]
fn auto_joker_order_fixes_xmult_before_plus_mult() {
    use balatro_engine::data::C;
    // Cavendish (x3) placed BEFORE Joker (+4 mult): candidate play should auto-reorder.
    let mut e = round_with(&[C::j_cavendish, C::j_joker]);
    let top = &e.decision.as_ref().unwrap().candidates[0];
    assert!(top.joker_perm.is_some(), "expected auto joker_perm to move Cavendish after Joker");
    let t = e.cfg.n_tokens;
    let o = public(&e);
    let slot = (0..t).find(|&s| o.ptr_mask[PLAY * t + s]).unwrap();
    let out = e.step(PLAY as i32, slot as i32, &vec![false; t], &Pool::default());
    assert!(!out.illegal, "auto-ordered Joker play must be legal");
    assert_eq!(
        e.g.jokers.iter().map(|j| j.center).collect::<Vec<_>>(),
        vec![C::j_joker, C::j_cavendish],
        "Jokers should now be ordered [+Mult, xMult]"
    );
}

#[test]
fn prefilter_never_drops_an_all_scoring_play() {
    use balatro_env::env::{could_all_score, shape_could_all_score};
    let cfg = Config { restart_frac: 0.0, ..Config::default() };
    let pool = Pool::default();
    let mut e = Env::new(cfg, 17, 0, 1);
    e.reset(&pool);
    let mut rng = Rng(3);
    let t = e.cfg.n_tokens;
    let (mut checked, mut pure, mut games) = (0u64, 0u64, 0);
    while games < 40 {
        if e.g.run.state.name() == "SELECTING_HAND" {
            let mut g = e.g.clone();
            let n = g.hand.len();
            for m in 1u32..(1 << n) {
                if m.count_ones() > 5 {
                    continue;
                }
                let pos: Vec<usize> = (0..n).filter(|i| m >> i & 1 == 1).collect();
                let ids: Vec<u16> = pos.iter().map(|&p| g.hand[p]).collect();
                let shape: Vec<(u8, u8, bool)> = (0..n)
                    .map(|p| {
                        let c = e.g.pc(e.g.hand[p]);
                        (c.rank as u8, c.suit as u8, matches!(c.center, balatro_engine::data::C::m_wild | balatro_engine::data::C::m_stone))
                    })
                    .collect();
                assert_eq!(could_all_score(&e.g, &pos), shape_could_all_score(&shape, m), "fast and slow pre-filters disagree");
                if g.get_poker_hand_info(&ids).2.len() == pos.len() {
                    let shape_jokers = e.g.jokers.iter().any(|j| {
                        matches!(
                            j.center,
                            balatro_engine::data::C::j_splash
                                | balatro_engine::data::C::j_four_fingers
                                | balatro_engine::data::C::j_shortcut
                                | balatro_engine::data::C::j_smeared
                        ) && !j.debuff
                    });
                    pure += 1;
                    if !shape_jokers {
                        assert!(
                            could_all_score(&e.g, &pos),
                            "pre-filter dropped an all-scoring play {pos:?} (jokers: {:?})",
                            e.g.jokers.iter().map(|j| j.center.key()).collect::<Vec<_>>()
                        );
                    }
                }
                checked += 1;
            }
        }
        let o = public(&e);
        let (a, ptr, sel) = random_decision(&o, t, &mut rng);
        if e.step(a, ptr, &sel, &pool).episode.is_some() {
            games += 1;
        }
    }
    eprintln!("pre-filter: {checked} subsets checked, {pure} all-scoring, none dropped");
}

/// An env at the first hand of a round with the given Jokers and the first
/// hand card turned into a 6 of Spades.
fn round_with(jokers: &[balatro_engine::data::C]) -> Env {
    let cfg = Config { restart_frac: 0.0, ..Config::default() };
    let pool = Pool::default();
    let mut e = Env::new(cfg, 5, 0, 1);
    e.reset(&pool);
    let t = e.cfg.n_tokens;
    while e.g.run.state.name() != "SELECTING_HAND" {
        e.step(2, 0, &vec![false; t], &pool);
    }
    for &c in jokers {
        let j = e.g.new_card(c);
        e.g.add_joker_to_deck(j);
    }
    let id = e.g.hand[0];
    e.g.pc_mut(id).rank = balatro_engine::card::Rank::Six;
    e.decision = Some(e.build_decision());
    e
}

#[test]
fn joker_aware_candidates() {
    use balatro_engine::data::C;
    let plays = |e: &Env| -> Vec<Vec<usize>> { e.decision.as_ref().unwrap().candidates.iter().map(|c| c.positions.clone()).collect() };
    let e = round_with(&[C::j_sixth_sense]);
    assert!(plays(&e).contains(&vec![0]), "Sixth Sense: the single 6 is offered");
    let e = round_with(&[C::j_square]);
    assert!(plays(&e).iter().any(|p| p.len() == 4), "Square Joker: a 4-card play is offered");
    let e = round_with(&[]);
    let c = &e.decision.as_ref().unwrap().candidates;
    assert!(
        c.iter().any(|a| c.iter().any(|b| b.positions.len() > a.positions.len() && a.positions.iter().all(|x| b.positions.contains(x)) && b.ev == a.ev)),
        "a padded play survives next to its base play"
    );
}

#[test]
fn discard_takes_a_forced_card_past_the_visible_slots() {
    use balatro_env::env::MAX_HAND;
    let mut e = round_with(&[]);
    let t = e.cfg.n_tokens;
    let n = MAX_HAND + 1 - e.g.hand.len();
    e.g.draw_n_to_hand(n);
    assert_eq!(e.g.hand.len(), MAX_HAND + 1);
    let hidden = e.g.hand[MAX_HAND];
    e.g.pc_mut(hidden).forced_selection = true;
    e.decision = Some(e.build_decision());
    assert_eq!(e.decision.as_ref().unwrap().select_range.1, 4, "room is kept for the hidden forced card");
    let mut sel = vec![false; t];
    let h0 = e.decision.as_ref().unwrap().slots.iter().position(|r| matches!(r, balatro_env::env::SlotRef::Hand(0))).unwrap();
    sel[h0] = true; // Hand(0)
    let out = e.step(DISCARD as i32, 0, &sel, &Pool::default());
    assert!(!out.illegal, "a discard of one visible card plus the forced one is accepted");
    assert!(!e.g.hand.contains(&hidden));
}

#[test]
fn mixed_decks_and_random_starts() {
    use balatro_engine::data::{Stake, C};
    let mix = vec![(C::b_checkered, Stake::stake_gold), (C::b_plasma, Stake::stake_black), (C::b_red, Stake::stake_white)];
    let cfg = Config { restart_frac: 0.0, mix: mix.clone(), random_start_frac: 1.0, ..Config::default() };
    let pool = Pool::default();
    pool.set_weights(vec![0.0, 1.0, 0.0]);
    let mut e = Env::new(cfg, 7, 0, 1);
    e.reset(&pool);
    assert_eq!((e.deck, e.stake), (C::b_plasma, Stake::stake_black), "weights pick the pair");
    assert_eq!(e.g.back, C::b_plasma);
    assert!(e.random_start && !e.g.jokers.is_empty(), "random start has Jokers at Ante 1");
    pool.set_weights(vec![]);
    let mut seen = std::collections::HashSet::new();
    for _ in 0..40 {
        e.reset(&pool);
        seen.insert(e.deck);
    }
    assert_eq!(seen.len(), 3, "uniform without weights");
}

#[test]
fn a_destroyed_hand_mid_round_loses_the_run() {
    use balatro_engine::data::C;
    let mut e = round_with(&[]);
    let t = e.cfg.n_tokens;
    while e.g.hand.len() > 5 {
        let id = e.g.hand.pop().unwrap();
        e.g.deck.push(id);
    }
    let c = e.g.new_card(C::c_immolate);
    e.g.consumeables.push(c);
    e.decision = Some(e.build_decision());
    let slot = e.decision.as_ref().unwrap().slots.iter().position(|r| matches!(r, balatro_env::env::SlotRef::Consumable(0, _))).unwrap();
    let out = e.step(USE as i32, slot as i32, &vec![false; t], &Pool::default());
    assert!(!out.illegal);
    let ep = out.episode.expect("the soft-locked run ends");
    assert!(!ep.won);
}

#[test]
fn determinized_copies_look_the_same_and_play_on() {
    let cfg = Config { restart_frac: 0.0, ..Config::default() };
    let pool = Pool::default();
    let mut e = Env::new(cfg, 23, 0, 1);
    e.reset(&pool);
    let mut rng = Rng(9);
    let t = e.cfg.n_tokens;
    let (mut checked, mut priv_changed, mut games) = (0, 0, 0);
    while games < 30 {
        let o = public(&e);
        let mut c = e.clone();
        c.determinize(checked as u64);
        assert!(same(&o, &public(&c)), "determinize changed the public view (state {:?})", e.g.run.state);
        let cards = |g: &balatro_engine::game::Game| {
            let mut v: Vec<_> = g.deck.iter().chain(g.hand.iter()).copied().collect();
            v.sort();
            v
        };
        assert_eq!(cards(&e.g), cards(&c.g));
        priv_changed += (privileged(&e) != privileged(&c)) as u32;
        checked += 1;
        // The copy plays on legally for a few decisions.
        for _ in 0..5 {
            let oc = public(&c);
            let (ty, ptr, sel) = random_decision(&oc, t, &mut rng);
            let out = c.step(ty, ptr, &sel, &pool);
            assert!(!out.illegal);
            if out.terminal {
                break;
            }
        }
        let (ty, ptr, sel) = random_decision(&o, t, &mut rng);
        let out = e.step(ty, ptr, &sel, &pool);
        assert!(!out.illegal);
        if out.terminal || out.truncated {
            games += 1;
        }
    }
    assert!(priv_changed * 2 > checked, "hidden state rarely changed: {priv_changed}/{checked}");
}

#[test]
fn vouchers_and_held_tags_are_visible() {
    use balatro_engine::data::{C, T};
    use balatro_env::env::{F, TY_TAGS, TY_VOUCHERS};
    let (mut e, _) = shop_with(&[], 1);
    e.g.used_vouchers[C::v_observatory as usize] = true;
    e.g.used_vouchers[C::v_retcon as usize] = true;
    e.g.run.tags.push(balatro_engine::run::TagState { key: T::tag_investment, tally: 0.0, triggered: false, orbital_hand: None });
    e.decision = Some(e.build_decision());
    let o = public(&e);
    let vs = o.types.iter().position(|&ty| ty == TY_VOUCHERS).expect("missing TY_VOUCHERS token");
    let vf = &o.feats[vs * F..(vs + 1) * F];
    let v0 = C::v_overstock_norm as usize;
    assert_eq!(vf[10 + (C::v_observatory as usize - v0)], 1.0);
    assert_eq!(vf[10 + (C::v_retcon as usize - v0)], 1.0);
    assert_eq!(vf[10 + (C::v_blank as usize - v0)], 0.0);
    let ts = o.types.iter().position(|&ty| ty == TY_TAGS).expect("missing TY_TAGS token");
    let tf = &o.feats[ts * F..(ts + 1) * F];
    assert!(tf[10 + T::tag_investment as usize] > 0.0, "queued investment tag missing");
}

#[test]
fn death_reversed_copies_left_onto_right() {
    use balatro_engine::card::{Rank, SealKind};
    use balatro_engine::data::C;
    use balatro_env::env::SlotRef;
    let mut e = round_with(&[]);
    let t = e.cfg.n_tokens;
    // Left card (0): Red-Seal Steel King. Right card (1): plain 2.
    let left_id = e.g.hand[0];
    let right_id = e.g.hand[1];
    {
        let c = e.g.pc_mut(left_id);
        c.rank = Rank::King;
        c.center = C::m_steel;
        c.seal = Some(SealKind::Red);
    }
    {
        let c = e.g.pc_mut(right_id);
        c.rank = Rank::Two;
        c.center = C::c_base;
        c.seal = None;
    }
    let death = e.g.new_card(C::c_death);
    e.g.consumeables.push(death);
    e.decision = Some(e.build_decision());
    let d = e.decision.as_ref().unwrap();
    let rev_slot = d.slots.iter().position(|r| matches!(r, SlotRef::ConsumableRev(0))).expect("missing reversed Death slot");
    let h0 = d.slots.iter().position(|r| matches!(r, SlotRef::Hand(0))).unwrap();
    let h1 = d.slots.iter().position(|r| matches!(r, SlotRef::Hand(1))).unwrap();
    let mut sel = vec![false; t];
    sel[h0] = true;
    sel[h1] = true;
    let out = e.step(USE as i32, rev_slot as i32, &sel, &Pool::default());
    assert!(!out.illegal, "reversed Death must be legal");
    // Both cards 0 and 1 in hand must now be Red-Seal Steel Kings!
    for idx in [0usize, 1usize] {
        let c = e.g.pc(e.g.hand[idx]);
        assert_eq!(c.rank, Rank::King);
        assert_eq!(c.center, C::m_steel);
        assert_eq!(c.seal, Some(SealKind::Red));
    }
}

#[test]
fn blueprint_can_rearrange_in_blind_select() {
    use balatro_engine::data::C;
    let cfg = Config { restart_frac: 0.0, ..Config::default() };
    let pool = Pool::default();
    let mut e = Env::new(cfg, 13, 0, 1);
    e.reset(&pool);
    assert_eq!(e.g.run.state.name(), "BLIND_SELECT");
    // Plain Jokers: no MOVE_JOKER in BlindSelect.
    for c in [C::j_joker, C::j_cavendish] {
        let j = e.g.new_card(c);
        e.g.add_joker_to_deck(j);
    }
    e.decision = Some(e.build_decision());
    assert!(!public(&e).type_mask[MOVE_JOKER]);
    // With Blueprint: MOVE_JOKER is legal in BlindSelect.
    let bp = e.g.new_card(C::j_blueprint);
    e.g.add_joker_to_deck(bp);
    e.rearranges_left = 3;
    e.decision = Some(e.build_decision());
    assert!(public(&e).type_mask[MOVE_JOKER]);
}

#[test]
fn skip_reward_and_endless_starts_and_inf_safety() {
    use balatro_env::env::SKIP;
    let cfg = Config {
        restart_frac: 0.0,
        n_tokens: 40,
        endless: true,
        endless_start_frac: 1.0,
        score_reward: 0.05,
        blind_reward: 0.02,
        skip_blind_reward: true,
        ..Config::default()
    };
    let pool = Pool::default();
    let mut e = Env::new(cfg, 29, 0, 1);
    for _ in 0..12 {
        e.reset(&pool);
        assert!(e.random_start);
        assert!(!e.g.jokers.is_empty());
        let o = public(&e);
        assert!(o.feats.iter().all(|x| x.is_finite()), "non-finite feature on endless start");
        if o.type_mask[SKIP] {
            let out = e.step(SKIP as i32, 0, &vec![false; e.cfg.n_tokens], &pool);
            assert!(!out.illegal);
            assert!((out.reward - 0.02).abs() < 1e-6, "skip should receive blind_reward, got {}", out.reward);
        }
    }
    // Ensure naneinf / infinite chips never produce NaN/inf observations.
    let mut e2 = round_with(&[]);
    e2.g.chips = f64::INFINITY;
    e2.g.blind.chips = f64::NAN;
    e2.decision = Some(e2.build_decision());
    let o2 = public(&e2);
    assert!(o2.feats.iter().all(|x| x.is_finite()), "inf/NaN chips leaked non-finite obs");
}

#[test]
fn candidates_preserve_held_value_cards() {
    use balatro_engine::card::SealKind;
    use balatro_engine::data::C;
    let mut e = round_with(&[]);
    // Mark first 3 cards as Blue Seal / Steel / Gold.
    for i in 0..3 {
        let id = e.g.hand[i];
        let c = e.g.pc_mut(id);
        c.center = if i == 0 { C::m_steel } else { C::m_gold };
        c.seal = Some(SealKind::Blue);
    }
    e.decision = Some(e.build_decision());
    let cands = &e.decision.as_ref().unwrap().candidates;
    // There must be a single-card play that does NOT play any of the 3 held-value cards.
    assert!(
        cands.iter().any(|c| c.positions.len() == 1 && c.positions[0] >= 3),
        "expected a junk single-card candidate preserving held-value cards"
    );
    // And a 5-card dig candidate that avoids the held-value cards as much as possible.
    assert!(
        cands.iter().any(|c| c.positions.len() == 5 && c.positions.iter().filter(|&&p| p < 3).count() <= 1),
        "expected a 5-card junk dig candidate preserving held-value cards"
    );
}

#[test]
fn balatro_v3_discard_anchor_fool_polychrome_and_blue_seal_dedup() {
    use balatro_engine::card::{Edition, Rank, SealKind, Suit};
    use balatro_engine::data::C;
    use balatro_env::env::{SlotRef, DISCARD, F, TY_CANDIDATE, TY_VOUCHERS};

    // 1. Correlated DISCARD anchor pointers: slot 0 + every hand slot legal, and step succeeds.
    let mut e = round_with(&[]);
    let d = e.decision.as_ref().unwrap();
    assert!(d.ptr_legal[DISCARD][0], "slot 0 (global discard anchor) must be legal");
    let hand_slots: Vec<usize> = d.slots.iter().enumerate().filter_map(|(s, r)| matches!(r, SlotRef::Hand(_)).then_some(s)).collect();
    assert!(!hand_slots.is_empty());
    for &s in &hand_slots {
        assert!(d.ptr_legal[DISCARD][s], "hand slot {s} must be a legal discard anchor");
    }
    let mut sel = vec![false; e.cfg.n_tokens];
    sel[hand_slots[0]] = true;
    let out = e.step(DISCARD as i32, hand_slots[1] as i32, &sel, &Pool::default());
    assert!(!out.illegal, "DISCARD with hand-slot anchor pointer must succeed");

    // 2. Blue Seal preservation survives dedup & ranks above equal-EV Blue-Seal-burning pair.
    let mut e2 = round_with(&[]);
    // Three 10s: index 0 has Blue Seal, indices 1 and 2 are plain 10s -> (1,2) keeps Blue Seal, (0,1) burns it.
    for i in 0..3 {
        let id = e2.g.hand[i];
        let c = e2.g.pc_mut(id);
        c.rank = Rank::Ten;
        c.suit = [Suit::Spades, Suit::Hearts, Suit::Clubs][i];
        c.center = C::c_base;
        c.edition = Edition::None;
        c.seal = if i == 0 { Some(SealKind::Blue) } else { None };
    }
    for i in 3..e2.g.hand.len() {
        let id = e2.g.hand[i];
        let c = e2.g.pc_mut(id);
        c.rank = Rank::Two;
        c.suit = Suit::Diamonds;
        c.center = C::c_base;
        c.edition = Edition::None;
        c.seal = None;
    }
    e2.decision = Some(e2.build_decision());
    let cands2 = &e2.decision.as_ref().unwrap().candidates;
    let pair_keep = cands2.iter().position(|c| c.positions == vec![1, 2]).expect("Blue-Seal-preserving pair [1,2] missing");
    let pair_burn = cands2.iter().position(|c| c.positions == vec![0, 1]).or_else(|| cands2.iter().position(|c| c.positions == vec![0, 2]));
    assert!(pair_burn.is_some(), "distinct-sig pair should survive dedup");
    assert!(pair_keep < pair_burn.unwrap(), "Blue-Seal-preserving pair must rank ahead of equal-EV burning pair");
    let o2 = public(&e2);
    let cand_slot = e2.decision.as_ref().unwrap().slots.iter().position(|r| matches!(r, SlotRef::Candidate(k) if *k == pair_keep)).unwrap();
    assert_eq!(o2.types[cand_slot], TY_CANDIDATE);
    assert!(o2.feats[cand_slot * F + 44] > 0.0, "kept_blue_seals feature col 44 must be > 0");

    // 3. The Fool (`last_tarot_planet`) visibility in TY_VOUCHERS[42..52].
    let (mut e3, _) = shop_with(&[], 1);
    e3.g.run.last_tarot_planet = Some(C::c_hermit);
    e3.decision = Some(e3.build_decision());
    let o3 = public(&e3);
    let vs = o3.types.iter().position(|&ty| ty == TY_VOUCHERS).unwrap();
    let vf = &o3.feats[vs * F..(vs + 1) * F];
    assert_eq!(vf[42], 1.0, "Fool usable flag");
    assert_eq!(vf[45], 1.0, "Fool Hermit flag");
    assert_eq!(vf[43], 0.0, "Hermit is not a Planet");

    // 4. Polychrome Joker auto-sorts right of +Mult Joker in best_joker_order.
    let mut e4 = round_with(&[C::j_sly, C::j_joker]);
    e4.g.jokers[0].edition = Edition::Polychrome; // Polychrome Sly left of +4 Mult Joker
    e4.decision = Some(e4.build_decision());
    let best4 = &e4.decision.as_ref().unwrap().candidates[0];
    assert_eq!(best4.joker_perm.as_deref(), Some(&[1, 0][..]), "Polychrome Joker must auto-sort right of +Mult Joker");

    // 5. Held-in-hand order: Shoot the Moon Queen moves left of Steel card for strictly higher EV.
    let mut e5 = round_with(&[C::j_shoot_the_moon]);
    // Distinct ranks & mixed suits so no pairs/straights/flushes beat single Ace.
    let ranks5 = [Rank::Two, Rank::Queen, Rank::Ace, Rank::Four, Rank::Six, Rank::Eight, Rank::Ten, Rank::Jack];
    let suits5 = [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds];
    for i in 0..e5.g.hand.len() {
        let c = e5.g.pc_mut(e5.g.hand[i]);
        c.rank = ranks5[i % ranks5.len()];
        c.suit = suits5[i % suits5.len()];
        c.center = if i == 0 { C::m_steel } else { C::c_base };
        c.edition = Edition::None;
        c.seal = None;
    }
    e5.decision = Some(e5.build_decision());
    let c5 = e5.decision.as_ref().unwrap().candidates.iter().find(|c| c.positions == vec![2]).expect("single Ace candidate");
    assert!(c5.perm.is_some(), "Shoot the Moon Queen right of Steel card should trigger held-in-hand reorder");
    let perm5 = c5.perm.as_ref().unwrap();
    assert_eq!(perm5[0], 1, "Queen (orig 1) must be moved left of Steel card (orig 0)");
}

#[test]
fn psychic_pads_quads_and_flush_draw_dig_preserves_spades() {
    use balatro_engine::card::{Edition, Rank, Suit};
    use balatro_engine::data::{B, C, H};

    // 1. On The Psychic (must play 5 cards), Four of a Kind (4 Kings) must be padded to 5 cards and score > 0!
    let mut e = round_with(&[]);
    e.g.blind.key = Some(B::bl_psychic);
    e.g.blind.disabled = false;
    let ranks = [Rank::King, Rank::King, Rank::King, Rank::King, Rank::Two, Rank::Four, Rank::Seven, Rank::Nine];
    let suits = [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds, Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds];
    for i in 0..e.g.hand.len() {
        let c = e.g.pc_mut(e.g.hand[i]);
        c.rank = ranks[i % ranks.len()];
        c.suit = suits[i % suits.len()];
        c.center = C::c_base;
        c.edition = Edition::None;
        c.seal = None;
    }
    e.decision = Some(e.build_decision());
    let best = &e.decision.as_ref().unwrap().candidates[0];
    assert_eq!(best.positions.len(), 5, "The Psychic must pad top play to 5 cards");
    assert_eq!(best.hand, Some(H::FourofaKind), "The Psychic must pad Four of a Kind, not drop it behind High Card ties");
    assert!(best.ev > 0.0, "Padded Four of a Kind on The Psychic must score > 0");

    // 2. Majority-suit draw dig: 4 low Spades (2,3,4,5) + 4 high non-Spades (J,Q,K,A) ->
    //    must offer playing the 4 off-suit cards while keeping all 4 Spades!
    let mut e2 = round_with(&[]);
    let r2 = [Rank::Two, Rank::Three, Rank::Four, Rank::Five, Rank::Jack, Rank::Queen, Rank::King, Rank::Ace];
    let s2 = [Suit::Spades, Suit::Spades, Suit::Spades, Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds, Suit::Hearts];
    for i in 0..e2.g.hand.len() {
        let c = e2.g.pc_mut(e2.g.hand[i]);
        c.rank = r2[i % r2.len()];
        c.suit = s2[i % s2.len()];
        c.center = C::c_base;
        c.edition = Edition::None;
        c.seal = None;
    }
    e2.decision = Some(e2.build_decision());
    let cands2 = &e2.decision.as_ref().unwrap().candidates;
    assert!(
        cands2.iter().any(|c| c.positions == vec![4, 5, 6, 7]),
        "expected Flush-draw-preserving dig play [4,5,6,7] keeping all 4 low Spades"
    );
}

#[test]
fn joker_swap_and_combo_curriculum_all_decks_stakes() {
    use balatro_engine::card::Edition;
    use balatro_engine::data::{Set, ALL_CENTERS, ALL_STAKES, C};
    use balatro_env::env::{SlotRef, SWAP};

    // 1. 1-step Joker SWAP (dedicated action SWAP=14) when Joker slots are full (5 regular + 1 Negative = 6/6, including 1 Eternal).
    let (mut e, pool) = shop_with(&[C::j_joker, C::j_jolly, C::j_zany, C::j_sly, C::j_mad], 1);
    let mut neg = e.g.new_card(C::j_banner);
    neg.edition = Edition::Negative;
    e.g.add_joker_to_deck(neg);
    e.g.jokers[0].ability.eternal = true; // Joker 0 is Eternal (must NOT be selectable for swap)
    // Put a $6 Blueprint in shop_jokers[0] and give $5 cash (affordable ONLY with sell refund >= $1!).
    let mut shop_bp = e.g.new_card(C::j_blueprint);
    shop_bp.cost = 6.0;
    e.g.shop_jokers.clear();
    e.g.shop_jokers.push(shop_bp);
    e.g.dollars = 5.0;
    e.decision = Some(e.build_decision());

    let t = e.cfg.n_tokens;
    let o = public(&e);
    let d = e.decision.as_ref().unwrap();
    let shop_slot = d.slots.iter().position(|r| matches!(r, SlotRef::ShopCard(0))).unwrap();
    assert!(!o.ptr_mask[BUY * t + shop_slot], "Normal BUY must NOT be overloaded on full-slot shop Joker");
    assert!(o.type_mask[SWAP], "SWAP must be legal when Joker slots are full");
    assert!(o.ptr_mask[SWAP * t + shop_slot], "Shop Blueprint must be legal SWAP pointer");
    assert_eq!(o.ptr_select_range[shop_slot * 2..shop_slot * 2 + 2], [1, 1], "SWAP pointer must require 1 Joker selection");

    // Eternal (Joker 0) and Negative (Joker 5) must NOT be selectable; Jokers 1..=4 MUST be selectable.
    let joker_slot = |idx: usize| d.slots.iter().position(|r| matches!(r, SlotRef::Joker(i) if *i == idx)).unwrap();
    assert!(!o.select_mask[SWAP * t + joker_slot(0)], "Eternal Joker must not be swappable");
    assert!(!o.select_mask[SWAP * t + joker_slot(5)], "Negative Joker must not be swappable");
    for idx in 1..=4 {
        assert!(o.select_mask[SWAP * t + joker_slot(idx)], "Regular non-Eternal Joker {idx} must be swappable");
    }

    // Execute 1-step SWAP: sell Joker 2 (j_zany) and buy Blueprint in one decision!
    let mut sel = vec![false; t];
    sel[joker_slot(2)] = true;
    let out = e.step(SWAP as i32, shop_slot as i32, &sel, &pool);
    assert!(!out.illegal, "1-step Joker SWAP must succeed legally");
    assert!(e.g.jokers.iter().any(|j| j.center == C::j_blueprint), "Blueprint must now be in Joker slots");
    assert!(!e.g.jokers.iter().any(|j| j.center == C::j_zany), "Swapped-out Joker must be sold");
    assert_eq!(e.g.jokers.len(), 6, "Total Joker count must remain 6 (5 regular + 1 Negative)");

    // 2. All-Eternal 5/5 Jokers must NOT allow swap.
    let (mut e_et, _) = shop_with(&[C::j_joker, C::j_jolly, C::j_zany, C::j_sly, C::j_mad], 1);
    for j in &mut e_et.g.jokers {
        j.ability.eternal = true;
    }
    let mut shop_bp2 = e_et.g.new_card(C::j_blueprint);
    shop_bp2.cost = 6.0;
    e_et.g.shop_jokers.clear();
    e_et.g.shop_jokers.push(shop_bp2);
    e_et.g.dollars = 20.0;
    e_et.decision = Some(e_et.build_decision());
    let d_et = e_et.decision.as_ref().unwrap();
    let shop_slot2 = d_et.slots.iter().position(|r| matches!(r, SlotRef::ShopCard(0))).unwrap();
    assert!(!d_et.ptr_legal[SWAP][shop_slot2], "All-Eternal full slots must not offer Joker swap");

    // 3. Combo curriculum across all 15 decks × 8 stakes: 0 illegal actions, finite obs, random_start=true.
    let decks = ALL_CENTERS.iter().copied().filter(|c| c.proto().set == Set::Back && c.key() != "b_challenge");
    let mix = decks.flat_map(|d| ALL_STAKES.iter().map(move |&s| (d, s))).collect::<Vec<_>>();
    assert_eq!(mix.len(), 120);
    random_games(
        Config { restart_frac: 0.0, combo_start_frac: 1.0, mix: mix.clone(), n_tokens: 40, ..Config::default() },
        180,
    );

    // 4. Combo curriculum must NEVER fire when fixed eval seeds are provided.
    let cfg_eval = Config {
        restart_frac: 0.0,
        combo_start_frac: 1.0,
        seeds: vec!["EVALSEED".into()],
        ..Config::default()
    };
    let mut ev = Env::new(cfg_eval, 13, 0, 1);
    ev.reset(&Pool::default());
    assert!(!ev.random_start, "combo_start_frac must never fire on fixed eval seeds");
    assert!(ev.g.jokers.is_empty(), "fixed eval seed must start with 0 jokers");
}

#[test]
fn public_shop_joker_eval_lights_up_synergies_and_swaps() {
    use balatro_engine::data::C;
    use balatro_env::env::{SlotRef, F};

    // 1. Holding Photograph -> Hanging Chad in Shop must show strong positive synergy lift in col 59!
    let (mut e, _) = shop_with(&[C::j_photograph], 1);
    let chad = e.g.new_card(C::j_hanging_chad);
    let egg = e.g.new_card(C::j_egg); // zero direct scoring
    e.g.shop_jokers.clear();
    e.g.shop_jokers.push(chad);
    e.g.shop_jokers.push(egg);
    e.decision = Some(e.build_decision());
    let o = public(&e);
    let d = e.decision.as_ref().unwrap();
    let s_chad = d.slots.iter().position(|r| matches!(r, SlotRef::ShopCard(0))).unwrap();
    let s_egg = d.slots.iter().position(|r| matches!(r, SlotRef::ShopCard(1))).unwrap();
    let lift_chad = o.feats[s_chad * F + 59];
    let lift_egg = o.feats[s_egg * F + 59];
    assert!(lift_chad > 0.10, "Hanging Chad + Photograph must show strong positive lift, got {lift_chad}");
    assert!(lift_chad > lift_egg + 0.08, "Hanging Chad ({lift_chad}) must outrank Egg ({lift_egg})");

    // 2. Full 5/5 slots (4 weak eggs + 1 Cavendish): Cavendish held marginal (col 59) > Egg,
    //    and Blueprint in Shop shows strong positive SWAP lift (col 60 > 0)!
    let (mut e2, _) = shop_with(&[C::j_cavendish, C::j_egg, C::j_egg, C::j_egg, C::j_egg], 1);
    let bp = e2.g.new_card(C::j_blueprint);
    e2.g.shop_jokers.clear();
    e2.g.shop_jokers.push(bp);
    e2.g.dollars = 20.0;
    e2.decision = Some(e2.build_decision());
    let o2 = public(&e2);
    let d2 = e2.decision.as_ref().unwrap();
    let s_cav = d2.slots.iter().position(|r| matches!(r, SlotRef::Joker(0))).unwrap();
    let s_egg_held = d2.slots.iter().position(|r| matches!(r, SlotRef::Joker(1))).unwrap();
    let s_bp = d2.slots.iter().position(|r| matches!(r, SlotRef::ShopCard(0))).unwrap();
    assert!(
        o2.feats[s_cav * F + 59] > o2.feats[s_egg_held * F + 59] + 0.05,
        "Cavendish held marginal ({}) must exceed Egg ({})",
        o2.feats[s_cav * F + 59],
        o2.feats[s_egg_held * F + 59]
    );
    assert!(
        o2.feats[s_bp * F + 60] > 0.05,
        "Blueprint SWAP lift (col 60) replacing Egg next to Cavendish must be > 0.05, got {}",
        o2.feats[s_bp * F + 60]
    );
}
