//! Accuracy of candidate scores vs the outcome budget, on hands with random effects.
//!
//!     cd pyenv && cargo run --release --example ev_budget
//!
//! Plays scripted games; at each hand decision gives the hand some Lucky and
//! Glass cards and random-effect Jokers (Misprint, Bloodstone, Space Joker,
//! Business Card, Reserved Parking), then scores every candidate play with
//! budgets 12, 64 and 256 (reference) and reports errors and how often the best
//! play changes.

use balatro_engine::card::Card;
use balatro_engine::data::C;
use balatro_env::env::{Config, Env};
use balatro_env::restart::Pool;
use std::time::Instant;

fn main() {
    let pool = Pool::default();
    let mut e = Env::new(Config { restart_frac: 0.0, ..Config::default() }, 21, 0, 1);
    e.reset(&pool);
    let jokers = [C::j_misprint, C::j_bloodstone, C::j_space, C::j_business, C::j_reserved_parking];
    let (mut n, mut hands, mut flips) = (0usize, 0usize, 0usize);
    let mut err: Vec<(usize, f64, f64, f64)> = vec![]; // budget, sum rel err EV, max rel err EV, sum abs err P(clear)
    for b in [12usize, 24, 64] {
        err.push((b, 0.0, 0.0, 0.0));
    }
    let mut t_budget = [0f64; 4];
    let mut step = 0u64;
    while hands < 40 {
        step += 1;
        if e.g.run.state.name() == "SELECTING_HAND" {
            let mut g = e.g.clone();
            // Random-effect content.
            for (k, &id) in g.hand.clone().iter().enumerate() {
                match k % 4 {
                    0 => g.set_pc_ability(id, C::m_lucky),
                    1 => g.set_pc_ability(id, C::m_glass),
                    _ => {}
                }
            }
            g.jokers.clear();
            for (k, &c) in jokers.iter().enumerate() {
                if (step as usize + k) % 2 == 0 || k == 0 {
                    let j: Card = g.new_card(c);
                    g.add_joker_to_deck(j);
                }
            }
            let n_hand = g.hand.len();
            let mut plays = vec![];
            for m in 1u32..(1 << n_hand) {
                if (1..=5).contains(&m.count_ones()) && plays.len() < 15 && m % 7 == step as u32 % 7 {
                    plays.push((0..n_hand).filter(|i| m >> i & 1 == 1).collect::<Vec<_>>());
                }
            }
            let mut best = [(f64::MIN, 0usize); 4];
            for (pi, p) in plays.iter().enumerate() {
                let t0 = Instant::now();
                let r = g.score_distribution(p, 256);
                t_budget[3] += t0.elapsed().as_secs_f64();
                if r.ev > best[3].0 {
                    best[3] = (r.ev, pi);
                }
                for (k, b) in [12usize, 24, 64].iter().enumerate() {
                    let t0 = Instant::now();
                    let d = g.score_distribution(p, *b);
                    t_budget[k] += t0.elapsed().as_secs_f64();
                    let rel = (d.ev - r.ev).abs() / r.ev.max(1.0);
                    err[k].1 += rel;
                    err[k].2 = err[k].2.max(rel);
                    err[k].3 += (d.p_clear - r.p_clear).abs();
                    if d.ev > best[k].0 {
                        best[k] = (d.ev, pi);
                    }
                }
                n += 1;
            }
            if !plays.is_empty() && best[0].1 != best[3].1 {
                flips += 1;
            }
            hands += 1;
        }
        // Advance with the top candidate / first legal action; lower blinds so games go on.
        e.g.blind.chips = e.g.blind.chips.min(1.0e9);
        let d = e.decision.as_ref().unwrap();
        let a = (0..14).find(|&a| d.type_legal[a]).unwrap();
        let ptr = d.ptr_legal[a].iter().position(|&x| x).unwrap_or(0);
        let t = e.cfg.n_tokens;
        let mut sel = vec![false; t];
        if a == 1 {
            sel[d.slots.iter().position(|s| matches!(s, balatro_env::env::SlotRef::Hand(_))).unwrap()] = true;
        }
        e.step(a as i32, ptr as i32, &sel, &pool);
    }
    for (k, (b, s, mx, pc)) in err.iter().enumerate() {
        println!(
            "budget {b}: mean rel EV error {:.4}, max {:.3}, mean |P(clear) error| {:.4}, {:.1} us/play",
            s / n as f64,
            mx,
            pc / n as f64,
            t_budget[k] / n as f64 * 1e6
        );
    }
    println!("budget 256: {:.1} us/play; {n} plays over {hands} hands; best play differs at budget 12 in {flips} hands", t_budget[3] / n as f64 * 1e6);
}
