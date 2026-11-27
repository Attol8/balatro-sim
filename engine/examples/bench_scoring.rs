//! Scorings per second: score_preview over every 1-5 card subset of an
//! 8-card hand, with a typical mid-game Joker line-up.
use balatro_engine::card::Edition;
use balatro_engine::data::{B, C, H};
use balatro_engine::game::Game;
use std::time::Instant;

fn state(jokers: &[C]) -> Game {
    let mut g = Game::empty(b"BENCH123");
    g.blind.key = Some(B::bl_small);
    g.blind.chips = 1e9;
    g.current_round.hands_left = 3.0;
    g.current_round.discards_left = 2.0;
    g.dollars = 20.0;
    for k in ["H_A", "S_A", "D_K", "C_Q", "H_T", "H_9", "S_5", "H_2"] {
        g.add_hand_card(k, C::c_base, Edition::None, None);
    }
    g.pc_mut(g.hand[2]).center = C::m_steel;
    g.pc_mut(g.hand[4]).center = C::m_glass;
    for _ in 0..44 {
        g.add_deck_card("S_3", C::c_base);
    }
    for &j in jokers {
        g.add_joker(j, Edition::None);
    }
    g.jokers[0].edition = Edition::Polychrome;
    g.set_hand_level(H::Pair, 3.0);
    g
}

fn main() {
    let lineups: [&[C]; 3] = [
        &[C::j_joker, C::j_greedy_joker, C::j_scholar, C::j_baron, C::j_mime],
        &[C::j_blueprint, C::j_photograph, C::j_bloodstone, C::j_lucky_cat, C::j_hanging_chad],
        &[C::j_brainstorm, C::j_fibonacci, C::j_odd_todd, C::j_even_steven, C::j_abstract],
    ];
    let mut subsets = vec![];
    for m in 1u32..256 {
        if (1..=5).contains(&m.count_ones()) {
            subsets.push((0..8).filter(|i| m & (1 << i) != 0).collect::<Vec<usize>>());
        }
    }
    let mut total = 0usize;
    let mut sink = 0.0;
    let t = Instant::now();
    for _ in 0..40 {
        for l in lineups {
            let g = state(l);
            for s in &subsets {
                sink += g.score_preview(s).score;
                total += 1;
            }
        }
    }
    let dt = t.elapsed().as_secs_f64();
    let g = state(lineups[0]);
    let tc = Instant::now();
    let mut n = 0;
    for _ in 0..100_000 {
        let c = std::hint::black_box(&g).clone();
        n += std::hint::black_box(&c).hand.len();
    }
    let clone_ns = tc.elapsed().as_nanos() as f64 / 1e5;
    println!(
        "{total} previews in {dt:.2}s: {:.0} scorings/s per core ({:.2} us each); Game clone {clone_ns:.0} ns, size {} bytes [{sink:.0} {n}]",
        total as f64 / dt,
        dt / total as f64 * 1e6,
        std::mem::size_of::<Game>()
    );
}
