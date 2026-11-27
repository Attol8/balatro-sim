//! Hand-computed sanity cases (parity is checked against the reference).
use balatro_engine::card::{Edition, SealKind};
use balatro_engine::data::{B, C, H};
use balatro_engine::game::Game;

fn game(cards: &[&str]) -> Game {
    let mut g = Game::empty(b"TESTSEED");
    g.blind.key = Some(B::bl_small);
    g.current_round.hands_left = 4.0;
    g.current_round.discards_left = 3.0;
    for c in cards {
        g.add_hand_card(c, C::c_base, Edition::None, None);
    }
    for _ in 0..30 {
        g.add_deck_card("S_2", C::c_base);
    }
    g
}

#[test]
fn pair_of_aces() {
    let g = game(&["H_A", "S_A", "D_5", "C_9", "H_3"]);
    let o = g.score_preview(&[0, 1]);
    assert_eq!(o.hand, Some(H::Pair));
    assert_eq!((o.chips, o.mult, o.score), (32.0, 2.0, 64.0));
}

#[test]
fn joker_and_editions() {
    let mut g = game(&["H_A", "S_A", "D_5", "C_9", "H_3"]);
    g.add_joker(C::j_joker, Edition::Polychrome);
    let o = g.score_preview(&[0, 1]);
    assert_eq!((o.chips, o.mult), (32.0, 9.0)); // (2+4)*1.5
    let mut g2 = g.clone();
    g2.add_joker(C::j_blueprint, Edition::Foil); // Blueprint at the end copies nothing
    let o = g2.score_preview(&[0, 1]);
    assert_eq!((o.chips, o.mult), (82.0, 9.0));
    let mut g3 = game(&["H_A", "S_A", "D_5", "C_9", "H_3"]);
    g3.add_joker(C::j_blueprint, Edition::None);
    g3.add_joker(C::j_joker, Edition::None);
    let o = g3.score_preview(&[0, 1]);
    assert_eq!((o.chips, o.mult), (32.0, 10.0));
}

#[test]
fn stone_and_red_seal() {
    let mut g = game(&["H_A", "S_K", "D_5", "C_9", "H_3"]);
    g.pc_mut(g.hand[3]).center = C::m_stone;
    g.pc_mut(g.hand[0]).seal = Some(SealKind::Red);
    let o = g.score_preview(&[0, 3]);
    assert_eq!(o.hand, Some(H::HighCard));
    assert_eq!(o.scoring_hand.len(), 2);
    assert_eq!((o.chips, o.mult), (5.0 + 11.0 + 11.0 + 50.0, 1.0));
}

#[test]
fn held_steel_and_baron() {
    let mut g = game(&["H_A", "S_A", "D_K", "C_K", "H_3"]);
    g.pc_mut(g.hand[2]).center = C::m_steel;
    g.add_joker(C::j_baron, Edition::None);
    g.add_joker(C::j_mime, Edition::None);
    let o = g.score_preview(&[0, 1]);
    // Held: D_K steel (x1.5, Baron x1.5) twice via Mime; C_K Baron x1.5 twice.
    let m = 2.0 * 1.5 * 1.5 * 1.5 * 1.5 * 1.5 * 1.5;
    assert_eq!((o.chips, o.mult), (32.0, m));
}

#[test]
fn flush_and_straight() {
    let g = game(&["H_2", "H_7", "H_9", "H_J", "H_K"]);
    let o = g.score_preview(&[0, 1, 2, 3, 4]);
    assert_eq!(o.hand, Some(H::Flush));
    assert_eq!(o.chips, 35.0 + 2.0 + 7.0 + 9.0 + 10.0 + 10.0);
    let g = game(&["H_A", "S_2", "D_3", "C_4", "H_5"]);
    assert_eq!(g.score_preview(&[0, 1, 2, 3, 4]).hand, Some(H::Straight));
    let mut g = game(&["H_2", "S_3", "D_5", "C_9", "H_K"]);
    g.add_joker(C::j_shortcut, Edition::None);
    assert_eq!(g.score_preview(&[0, 1, 2, 3, 4]).hand, Some(H::HighCard));
    let mut g = game(&["S_2", "D_3", "C_5", "H_6", "H_8"]);
    g.add_joker(C::j_shortcut, Edition::None);
    assert_eq!(g.score_preview(&[0, 1, 2, 3, 4]).hand, Some(H::Straight));
}

#[test]
fn lucky_distribution() {
    let mut g = game(&["H_A", "S_K", "D_5", "C_9", "H_3"]);
    g.pc_mut(g.hand[0]).center = C::m_lucky;
    let d = g.score_distribution(&[0], 1000);
    assert!(d.exact);
    assert_eq!(d.n, 4); // lucky_mult x lucky_money
    assert_eq!((d.min, d.max), (16.0, 336.0));
    assert!((d.ev - (0.8 * 16.0 + 0.2 * 336.0)).abs() < 1e-9);
    // Misprint: 24 equally likely mults.
    let mut g = game(&["H_A", "S_K", "D_5", "C_9", "H_3"]);
    g.add_joker(C::j_misprint, Edition::None);
    let d = g.score_distribution(&[0], 1000);
    assert_eq!(d.n, 24);
    assert_eq!((d.min, d.max), (16.0, 16.0 * 24.0));
    assert!((d.ev - 16.0 * 12.5).abs() < 1e-9);
}
