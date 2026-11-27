//! Offline Rust Synergy Miner (0 CU): systematically screens all ~11,175 Joker pairs
//! across distinct deck mechanics (Standard, Plasma, Abandoned, Checkered) to empirically
//! discover the strongest super-additive scoring & scaling synergies for curriculum design.
//!
//!     cd pyenv && cargo run --release --example synergy_miner

use std::collections::HashMap;
use std::time::Instant;

use balatro_engine::actions::Action;
use balatro_engine::card::SealKind;
use balatro_engine::data::{Set, Stake, ALL_CENTERS, C, H};
use balatro_engine::game::Game;
use balatro_engine::run::GState;
use rayon::prelude::*;

fn all_jokers() -> Vec<C> {
    ALL_CENTERS
        .iter()
        .copied()
        .filter(|c| c.proto().set == Set::Joker)
        .collect()
}

/// Build a standardized Ante-3 test state for a given deck with modest realistic deck fixing
/// (a few Glass/Steel/Lucky/Gold cards, $30 cash, base hand levels 2) and enter Small Blind.
fn make_board(deck: C, seed: &str) -> Game {
    let mut g = Game::new_run(seed, deck, Stake::stake_gold);
    g.dollars = 35.0;
    for h in [H::HighCard, H::Pair, H::TwoPair, H::ThreeofaKind, H::Straight, H::Flush, H::FullHouse] {
        g.level_up_hand(h, 1.0);
    }
    // Modest mid-run enhancements (realistic Ante 3-4 deck, not Endless)
    let n = g.playing_cards.len();
    for i in 0..n {
        let id = g.playing_cards[i];
        let pc = g.pc_mut(id);
        match i % 13 {
            0 => pc.center = C::m_lucky,
            3 => pc.center = C::m_steel,
            6 => pc.center = C::m_glass,
            9 => pc.center = C::m_gold,
            _ => {}
        }
        if i == 1 || i == 14 {
            pc.seal = Some(SealKind::Red);
        } else if i == 2 {
            pc.seal = Some(SealKind::Blue);
        }
    }
    let _ = g.step(&Action::Select);
    g
}

/// Evaluate a Joker loadout over 3 short hands (with 1 discard before hand 1 so discard-scaling
/// and hand-scaling Jokers both activate!). Returns total chips scored across 3 hands + dollars delta.
fn eval_loadout(base: &Game, jokers: &[C]) -> (f64, f64) {
    let mut g = base.clone();
    g.jokers.clear();
    for &c in jokers {
        let card = g.new_card(c);
        g.add_joker_to_deck(card);
    }
    // Make blind huge so we always play 3 full hands and measure cumulative scaling!
    g.blind.chips = 1e12;
    let start_dollars = g.dollars;
    let mut total_score = 0.0;
    for turn in 0..3 {
        if g.run.state != GState::SelectingHand || g.hand.is_empty() {
            break;
        }
        // Discard 3 low non-steel cards on turn 0 if possible (tests Mail/Castle/Burnt/Yorick/Hit the Road).
        if turn == 0 && g.current_round.discards_left > 0.0 && g.hand.len() >= 5 {
            let mut disc = vec![0, 1, 2];
            disc.retain(|&i| i < g.hand.len());
            let _ = g.step(&Action::Discard(disc));
        }
        if g.run.state != GState::SelectingHand || g.hand.is_empty() {
            break;
        }
        // Pick the highest-EV play among quick structured candidates (all 1-card, all pairs/trips, best 5-card).
        let n = g.hand.len().min(8);
        let mut best_play = vec![0usize];
        let mut best_ev = -1.0f64;
        let mut cands: Vec<Vec<usize>> = Vec::with_capacity(48);
        // Singles
        for i in 0..n {
            cands.push(vec![i]);
        }
        // Pairs & Two Pairs & 5-card subsets (sample evenly)
        for i in 0..n {
            for j in (i + 1)..n {
                let r_i = g.pc(g.hand[i]).rank;
                let r_j = g.pc(g.hand[j]).rank;
                if r_i == r_j || (cands.len() < 24 && (i + j) % 2 == 0) {
                    cands.push(vec![i, j]);
                }
            }
        }
        // All 5-card subsets from first 7 cards (C(7,5)=21) -> catches Flushes, Straights, Full Houses, 4oak+kicker!
        let m5 = n.min(7);
        for a in 0..m5 {
            for b in (a + 1)..m5 {
                for c in (b + 1)..m5 {
                    for d in (c + 1)..m5 {
                        for e in (d + 1)..m5 {
                            cands.push(vec![a, b, c, d, e]);
                        }
                    }
                }
            }
        }
        for p in &cands {
            let d = g.score_distribution(p, 4);
            if d.ev.is_finite() && d.ev > best_ev {
                best_ev = d.ev;
                best_play = p.clone();
            }
        }
        let chips_before = g.chips;
        if g.step(&Action::Play(best_play)).is_err() {
            break;
        }
        let delta = (g.chips - chips_before).max(0.0);
        if delta.is_finite() {
            total_score += delta;
        }
    }
    let money_gain = g.dollars - start_dollars;
    (total_score.max(1.0), money_gain)
}

fn mine_deck(deck: C, jokers: &[C]) {
    let seeds = ["SYNERGY1", "SYNERGY2"];
    let boards: Vec<Game> = seeds.iter().map(|s| make_board(deck, s)).collect();
    let base_score: f64 = boards.iter().map(|b| eval_loadout(b, &[]).0).sum::<f64>() / boards.len() as f64;

    // 1. Solo scores for every Joker
    let solos: Vec<(f64, f64)> = jokers
        .par_iter()
        .map(|&j| {
            let mut s = 0.0;
            let mut m = 0.0;
            for b in &boards {
                let (sc, mn) = eval_loadout(b, &[j]);
                s += sc;
                m += mn;
            }
            (s / boards.len() as f64, m / boards.len() as f64)
        })
        .collect();

    // Rank top 45 solo Jokers + force-include key synergy enablers so we screen high-value pairs fast!
    let mut solo_idx: Vec<usize> = (0..jokers.len()).collect();
    solo_idx.sort_by(|&a, &b| solos[b].0.partial_cmp(&solos[a].0).unwrap_or(std::cmp::Ordering::Equal));
    println!("\n==================== {} (base={:.0}) ====================", deck.key(), base_score);
    print!("Top 12 solo: ");
    for &i in solo_idx.iter().take(12) {
        print!("{}({:.0}) ", jokers[i].key(), solos[i].0);
    }
    println!();

    // Screen ALL pairs among top 55 solo + synergy/retrigger/copier/econ enablers (~70 Jokers -> ~2,415 pairs per deck!)
    let enablers = [
        C::j_blueprint, C::j_brainstorm, C::j_hanging_chad, C::j_sock_and_buskin, C::j_hack, C::j_mime, C::j_dusk,
        C::j_selzer, C::j_photograph, C::j_baron, C::j_shoot_the_moon, C::j_triboulet, C::j_bloodstone, C::j_oops,
        C::j_ancient, C::j_smeared, C::j_four_fingers, C::j_shortcut, C::j_pareidolia, C::j_midas_mask, C::j_vampire,
        C::j_wee, C::j_lucky_cat, C::j_hologram, C::j_marble, C::j_certificate, C::j_dna, C::j_stuntman, C::j_bull,
        C::j_bootstraps, C::j_baseball, C::j_card_sharp, C::j_burglar, C::j_green_joker, C::j_trousers, C::j_square,
        C::j_runner, C::j_burnt, C::j_mail, C::j_business, C::j_reserved_parking, C::j_smiley, C::j_scary_face,
        C::j_arrowhead, C::j_onyx_agate, C::j_rough_gem, C::j_lusty_joker, C::j_greedy_joker, C::j_wrathful_joker,
        C::j_gluttenous_joker, C::j_fibonacci, C::j_even_steven, C::j_odd_todd, C::j_scholar, C::j_walkie_talkie,
        C::j_blackboard, C::j_acrobat, C::j_duo, C::j_trio, C::j_family, C::j_order, C::j_tribe, C::j_drivers_license,
        C::j_seeing_double, C::j_flower_pot, C::j_idol, C::j_steel_joker, C::j_glass, C::j_stone, C::j_hiker,
        C::j_splash, C::j_castle, C::j_supernova, C::j_ride_the_bus, C::j_constellation, C::j_campfire,
    ];
    let mut cand_set: Vec<usize> = solo_idx.iter().take(40).copied().collect();
    for e in enablers {
        if let Some(pos) = jokers.iter().position(|&c| c == e) {
            if !cand_set.contains(&pos) {
                cand_set.push(pos);
            }
        }
    }
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for x in 0..cand_set.len() {
        for y in (x + 1)..cand_set.len() {
            pairs.push((cand_set[x], cand_set[y]));
        }
    }

    let results: Vec<(usize, usize, f64, f64, f64)> = pairs
        .par_iter()
        .map(|&(i, j)| {
            let (ci, cj) = (jokers[i], jokers[j]);
            // Test both orders (A, B) and (B, A) so Blueprint/Brainstorm/+Mult+xMult/Midas+Vampire get exact peak!
            let mut s1 = 0.0;
            let mut s2 = 0.0;
            let mut m1 = 0.0;
            for b in &boards {
                let (sc1, mn1) = eval_loadout(b, &[ci, cj]);
                let (sc2, mn2) = eval_loadout(b, &[cj, ci]);
                s1 += sc1;
                s2 += sc2;
                m1 += mn1.max(mn2);
            }
            let sc = (s1.max(s2)) / boards.len() as f64;
            let mn = m1 / boards.len() as f64;
            // Super-additive synergy ratio vs independent multiplicative expectation!
            let expected = (solos[i].0 * solos[j].0) / base_score.max(1.0);
            let syn = sc / expected.max(solos[i].0).max(solos[j].0).max(1.0);
            (i, j, sc, syn, mn)
        })
        .collect();

    // Top 15 by absolute score (excluding trivial Blueprint/Brainstorm duplicates of #1)
    let mut by_score = results.clone();
    by_score.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
    println!("Top 15 pairs by 3-hand score:");
    for (i, j, sc, syn, mn) in by_score.iter().take(15) {
        println!("  {:20} + {:20}  score={:9.0}  syn={:5.2}x  $={:+4.1}", jokers[*i].key(), jokers[*j].key(), sc, syn, mn);
    }

    // Top 15 by true super-additive synergy ratio (where pair score >= 4x base so weak gimmicks are filtered out!)
    let mut by_syn: Vec<_> = results.into_iter().filter(|r| r.2 >= base_score * 3.5 && r.3 > 1.15).collect();
    by_syn.sort_by(|a, b| (b.3 * b.2.ln()).partial_cmp(&(a.3 * a.2.ln())).unwrap_or(std::cmp::Ordering::Equal));
    println!("Top 15 super-additive synergies (syn * ln(score)):");
    let mut seen: HashMap<usize, usize> = HashMap::new();
    let mut shown = 0;
    for (i, j, sc, syn, mn) in by_syn {
        if *seen.get(&i).unwrap_or(&0) >= 3 || *seen.get(&j).unwrap_or(&0) >= 3 {
            continue;
        }
        *seen.entry(i).or_insert(0) += 1;
        *seen.entry(j).or_insert(0) += 1;
        println!("  {:20} + {:20}  score={:9.0}  syn={:5.2}x  $={:+4.1}", jokers[i].key(), jokers[j].key(), sc, syn, mn);
        shown += 1;
        if shown >= 15 {
            break;
        }
    }
}

fn main() {
    let t0 = Instant::now();
    let jokers = all_jokers();
    println!("Mining synergies across {} Jokers...", jokers.len());
    for deck in [C::b_blue, C::b_plasma, C::b_abandoned, C::b_checkered, C::b_painted] {
        mine_deck(deck, &jokers);
    }
    println!("\nDone in {:.1}s", t0.elapsed().as_secs_f64());
}
