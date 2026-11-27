//! Building states directly (tests, scoring parity scenarios).

use crate::card::{Edition, Rank, SealKind, Suit};
use crate::data::{H, C};
use crate::game::{Game, PcId};

/// Parse a `P_CARDS` key such as `H_T`.
pub fn parse_card_key(k: &str) -> Option<(Suit, Rank)> {
    let (s, r) = k.split_once('_')?;
    let suit = match s {
        "H" => Suit::Hearts,
        "C" => Suit::Clubs,
        "D" => Suit::Diamonds,
        "S" => Suit::Spades,
        _ => return None,
    };
    Some((suit, Rank::from_letter(r)?))
}

impl Game {
    /// Create a playing card into `G.hand`.
    pub fn add_hand_card(&mut self, key: &str, center: C, edition: Edition, seal: Option<SealKind>) -> PcId {
        let (s, r) = parse_card_key(key).expect("card key");
        let id = self.new_playing_card(s, r, center);
        let c = self.pc_mut(id);
        c.edition = edition;
        c.seal = seal;
        self.hand.push(id);
        self.debuff_card(id);
        id
    }

    /// Create a playing card into `G.deck`.
    pub fn add_deck_card(&mut self, key: &str, center: C) -> PcId {
        let (s, r) = parse_card_key(key).expect("card key");
        let id = self.new_playing_card(s, r, center);
        self.deck.push(id);
        self.debuff_card(id);
        id
    }

    /// Create a Joker into `G.jokers`; returns its position.
    pub fn add_joker(&mut self, center: C, edition: Edition) -> usize {
        let mut c = self.new_card(center);
        c.edition = edition;
        self.set_cost(&mut c);
        self.jokers.push(c);
        self.jokers.len() - 1
    }

    /// Create a consumable into `G.consumeables`.
    pub fn add_consumable(&mut self, center: C, edition: Edition) -> usize {
        let mut c = self.new_card(center);
        c.edition = edition;
        self.consumeables.push(c);
        self.consumeables.len() - 1
    }

    /// Set a hand's level as repeated `level_up_hand`.
    pub fn set_hand_level(&mut self, h: H, level: f64) {
        let cur = self.hand_stats(h).level;
        self.level_up_hand(h, level - cur);
    }
}

impl Game {
    /// The reference's test-only `setup` (reference/harness/headless/testing.lua),
    /// for replaying recorded scenarios: vouchers, levels, deck, hand, money,
    /// hands_left, discards_left. Jokers/consumables/blind/game are not supported.
    pub fn apply_reference_setup(&mut self, req: &serde_json::Value) -> Result<(), String> {
        for k in ["blind", "jokers", "consumables", "blind_state", "game"] {
            if req.get(k).is_some() {
                return Err(format!("setup field {k} is not supported"));
            }
        }
        if let Some(vs) = req["vouchers"].as_array() {
            for v in vs {
                let c = C::from_key(v.as_str().unwrap()).ok_or("unknown voucher")?;
                self.used_vouchers[c as usize] = true;
                // A real voucher card: created, applied, removed.
                let _card = self.new_card(c);
                self.mark_used(c);
                self.apply_voucher(c);
                self.unmark_used(c);
            }
        }
        if let Some(ls) = req["levels"].as_object() {
            for (h, l) in ls {
                self.set_hand_level(H::from_name(h).ok_or("unknown hand")?, l.as_f64().unwrap());
            }
        }
        for (field, to_hand) in [("deck", false), ("hand", true)] {
            if let Some(specs) = req[field].as_array() {
                let old: Vec<PcId> = if to_hand { self.hand.iter().copied().collect() } else { self.deck.iter().copied().collect() };
                for &id in old.iter().rev() {
                    let center = self.pc(id).center;
                    self.remove_playing_card(id);
                    self.unmark_used(center);
                }
                for spec in specs {
                    let (s, r) = parse_card_key(spec["card"].as_str().unwrap()).ok_or("bad card")?;
                    let center = spec["enhancement"].as_str().map_or(Some(C::c_base), C::from_key).ok_or("bad enhancement")?;
                    let id = self.new_playing_card(s, r, center);
                    if to_hand {
                        self.hand.push(id);
                    } else {
                        self.deck.push(id);
                    }
                    let c = self.pc_mut(id);
                    if let Some(e) = spec["edition"].as_str() {
                        c.edition = Edition::from_key(e).ok_or("bad edition")?;
                    }
                    if let Some(sl) = spec["seal"].as_str() {
                        let mut t = sl.to_lowercase();
                        t[..1].make_ascii_uppercase();
                        c.seal = SealKind::from_name(&t);
                    }
                    if let Some(pb) = spec["ability"]["perma_bonus"].as_f64() {
                        c.perma_bonus = pb;
                    }
                    self.debuff_card(id);
                    let c = self.pc_mut(id);
                    if let Some(d) = spec["debuff"].as_bool() {
                        c.debuff = d;
                    }
                    if let Some(f) = spec["facing"].as_str() {
                        c.facing_back = f == "back";
                    }
                }
            }
        }
        if let Some(m) = req["money"].as_f64() {
            self.dollars = m;
        }
        if let Some(h) = req["hands_left"].as_f64() {
            self.current_round.hands_left = h;
        }
        if let Some(d) = req["discards_left"].as_f64() {
            self.current_round.discards_left = d;
        }
        // The harness settles: frames run Card:update.
        self.update_all();
        Ok(())
    }
}
