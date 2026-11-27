//! Booster packs: `Card:open`, choosing (`G.FUNCS.use_card` in a pack),
//! skipping (`G.FUNCS.skip_booster`), `G.FUNCS.end_consumeable`, and Planet
//! use. Pack tags open packs at blind select.

use crate::card::{Card, Edition, SealKind};
use crate::data::{Set, C, H, T};
use crate::game::{Game, PcId};
use crate::pools::Dest;
use crate::run::GState;

/// Pack kind from the booster's name.
pub fn pack_state(c: C) -> GState {
    let n = c.proto().name.unwrap_or("");
    if n.contains("Arcana") {
        GState::TarotPack
    } else if n.contains("Celestial") {
        GState::PlanetPack
    } else if n.contains("Spectral") {
        GState::SpectralPack
    } else if n.contains("Standard") {
        GState::StandardPack
    } else {
        GState::BuffoonPack
    }
}

impl Game {
    /// Buying shop pack `i` (`use_card` -> `Card:open`).
    pub fn buy_pack(&mut self, i: usize) {
        let c = self.shop_booster.remove(i);
        if let Some(pos) = c.booster_pos {
            self.run.used_packs[pos] = Some(None);
        }
        self.open_pack(c);
    }

    /// `G.FUNCS.use_card` on a booster + `Card:open()`.
    pub fn open_pack(&mut self, pack: Card) {
        self.run.pack_interrupt = Some(self.run.state);
        let st = pack_state(pack.center);
        self.run.state = st;
        let extra = pack.ability.extra_n();
        self.run.pack_size = extra;
        self.run.pack_choices = pack.center.proto().config.choose.unwrap_or(1.0);
        if pack.cost > 0.0 {
            self.dollars += -pack.cost;
        }
        // The booster card explodes (Card:remove).
        self.unmark_used(pack.center);
        // open_booster: Hallucination (copyable).
        let mut halu = 0;
        for k in 0..self.jokers.len() {
            if self.jokers[k].debuff {
                continue;
            }
            let a = self.copy_target(k);
            if self.jokers[a].center == C::j_hallucination
                && (self.consumeables.len() as f64) + self.consumeable_buffer < self.consumeable_limit
            {
                let key = self.ante_key_pub("halu");
                let odds = self.jokers[a].ability.extra_n();
                if self.chance(&key, self.probabilities_normal / odds) {
                    self.consumeable_buffer += 1.0;
                    halu += 1;
                }
            }
        }
        // Pack contents (a delayed event; Hallucination's Tarot lands after it).
        self.pack_cards.clear();
        for i in 0..extra as usize {
            let c = match st {
                GState::TarotPack => {
                    // pseudorandom('omen_globe'): no ante in the key.
                    if self.used_vouchers[C::v_omen_globe as usize] && self.rng.pseudorandom(b"omen_globe") > 0.8 {
                        self.create_card(Set::Spectral, Dest::PackCards, false, None, true, None, "ar2")
                    } else {
                        self.create_card(Set::Tarot, Dest::PackCards, false, None, true, None, "ar1")
                    }
                }
                GState::PlanetPack => {
                    let mut forced = None;
                    if self.used_vouchers[C::v_telescope as usize] && i == 0 {
                        let mut best: Option<H> = None;
                        let mut tally = 0.0;
                        for h in crate::data::ALL_HANDS {
                            let s = self.hand_stats(h);
                            if s.visible && s.played > tally {
                                best = Some(h);
                                tally = s.played;
                            }
                        }
                        if let Some(h) = best {
                            forced = crate::data::pools::PLANET
                                .iter()
                                .copied()
                                .find(|p| p.proto().config.hand_type == Some(h.name()));
                        }
                    }
                    self.create_card(Set::Planet, Dest::PackCards, false, None, true, forced, "pl1")
                }
                GState::SpectralPack => self.create_card(Set::Spectral, Dest::PackCards, false, None, true, None, "spe"),
                GState::StandardPack => {
                    let k = self.ante_key_pub("stdset");
                    let enhanced = {
                        let s = self.rng.pseudoseed(&k);
                        self.rng.pseudorandom_seeded(s)
                    } > 0.6;
                    let mut c = self.create_playing_card_item(enhanced, "sta");
                    let k = self.ante_key_pub("standard_edition");
                    c.edition = self.poll_edition(&k, 2.0, true, false);
                    self.set_cost_shop(&mut c);
                    let k = self.ante_key_pub("stdseal");
                    let poll = {
                        let s = self.rng.pseudoseed(&k);
                        self.rng.pseudorandom_seeded(s)
                    };
                    if poll > 1.0 - 0.02 * 10.0 {
                        let k = self.ante_key_pub("stdsealtype");
                        let t = {
                            let s = self.rng.pseudoseed(&k);
                            self.rng.pseudorandom_seeded(s)
                        };
                        c.seal = Some(if t > 0.75 {
                            SealKind::Red
                        } else if t > 0.5 {
                            SealKind::Blue
                        } else if t > 0.25 {
                            SealKind::Gold
                        } else {
                            SealKind::Purple
                        });
                    }
                    c
                }
                _ => self.create_card(Set::Joker, Dest::PackCards, false, None, true, None, "buf"),
            };
            self.pack_cards.push(c);
        }
        self.create_queued_tarots(halu, "hal");
        // Arcana and Spectral packs deal a hand.
        if matches!(st, GState::TarotPack | GState::SpectralPack) {
            let n = (self.deck.len() as f64).min(self.hand_limit - self.hand.len() as f64).max(0.0) as usize;
            self.draw_n_to_hand(n);
        }
    }

    /// The `pack` action choosing pack card `i` (targets: hand positions).
    pub fn pack_choose(&mut self, i: usize, targets: &[usize]) {
        let c = self.pack_cards.remove(i);
        let set = c.center.proto().set;
        if let Some((suit, rank)) = c.front {
            self.next_playing_card += 1;
            let mut pc = crate::card::PlayingCard::new(suit, rank, c.center, c.node_id, c.sort_id, self.next_playing_card);
            pc.edition = c.edition;
            pc.seal = c.seal;
            let id = self.pcards.len() as PcId;
            self.pcards.push(pc);
            self.deck.insert(0, id);
            self.playing_card_joker_effects(1);
            self.playing_cards.push(id);
        } else if set == Set::Joker {
            self.add_joker_to_deck(c);
        } else {
            self.use_consumeable(c, targets);
            // The used card dissolves.
            self.unmark_used(c.center);
        }
        if self.run.pack_choices > 1.0 {
            self.run.pack_choices -= 1.0;
        } else {
            self.end_pack();
        }
    }

    /// The `pack` action with `skip`.
    pub fn pack_skip(&mut self) {
        for k in 0..self.jokers.len() {
            let j = self.jokers[k];
            if !j.debuff && j.center == C::j_red_card {
                self.jokers[k].ability.mult += j.ability.extra_n();
            }
        }
        self.end_pack();
    }

    /// `G.FUNCS.end_consumeable`.
    fn end_pack(&mut self) {
        // draw_from_hand_to_deck: each first hand card goes to the deck's front.
        while !self.hand.is_empty() {
            let id = self.hand.remove(0);
            self.pc_mut(id).facing_back = false;
            self.deck.insert(0, id);
        }
        // The pack area goes away with its cards.
        let gone: Vec<C> = self.pack_cards.drain(..).map(|c| c.center).collect();
        for c in gone {
            self.unmark_used(c);
        }
        self.run.state = self.run.pack_interrupt.take().unwrap_or(GState::Shop);
        self.apply_tags_new_blind_choice();
        self.run.tags.retain(|t| !t.triggered);
    }

    /// A pack tag at blind select: a free mega/normal pack, opened at once.
    pub fn open_tag_pack_now(&mut self, key: T) {
        let center = match key {
            T::tag_charm => {
                if self.rng.math.random2(1.0, 2.0) == 1.0 { C::p_arcana_mega_1 } else { C::p_arcana_mega_2 }
            }
            T::tag_meteor => {
                if self.rng.math.random2(1.0, 2.0) == 1.0 { C::p_celestial_mega_1 } else { C::p_celestial_mega_2 }
            }
            T::tag_ethereal => C::p_spectral_normal_1,
            T::tag_standard => C::p_standard_mega_1,
            _ => C::p_buffoon_mega_1,
        };
        let mut c = self.new_card(center);
        self.mark_used(center);
        self.set_cost_shop(&mut c);
        c.cost = 0.0;
        self.open_pack(c);
    }

    /// `set_consumeable_usage(card)`.
    pub fn set_consumeable_usage(&mut self, c: C) {
        let set = c.proto().set;
        if !self.run.consumeable_usage[c as usize] {
            self.run.consumeable_usage[c as usize] = true;
            if set == Set::Planet {
                self.run.planets_used += 1;
            }
        }
        if set == Set::Tarot {
            self.tarot_usage_total = Some(self.tarot_usage_total.unwrap_or(0.0) + 1.0);
        } else if self.tarot_usage_total.is_none() {
            self.tarot_usage_total = Some(0.0);
        }
    }

    /// `Card:use_consumeable(area)` and the `using_consumeable` Joker pass.
    pub fn use_consumeable(&mut self, c: Card, targets: &[usize]) {
        self.set_consumeable_usage(c.center);
        self.last_hanged_glass = 0;
        if !c.debuff {
            let p = c.center.proto();
            if c.center == C::c_black_hole {
                for h in crate::data::pairs_order::HANDS {
                    self.level_up_hand(h, 1.0);
                }
            } else if let Some(ht) = p.config.hand_type {
                let h = H::from_name(ht).unwrap();
                self.level_up_hand(h, 1.0);
            } else {
                self.use_tarot_or_spectral(&c, targets);
            }
        }
        // using_consumeable: Constellation (Planets), Glass Joker (Hanged Man).
        for k in 0..self.jokers.len() {
            let j = self.jokers[k];
            if j.debuff {
                continue;
            }
            match j.center {
                C::j_constellation if c.center.proto().set == Set::Planet => {
                    self.jokers[k].ability.x_mult += j.ability.extra_n();
                }
                C::j_glass if c.center == C::c_hanged_man => {
                    let n = self.last_hanged_glass as f64;
                    if n > 0.0 {
                        self.jokers[k].ability.x_mult += j.ability.extra_n() * n;
                    }
                }
                _ => {}
            }
        }
        // G.GAME.last_tarot_planet: a nested event, after the card's own effects.
        let set = c.center.proto().set;
        if set == Set::Tarot || set == Set::Planet {
            self.run.last_tarot_planet = Some(c.center);
        }
    }

    pub fn _edition_none(&self) -> Edition {
        Edition::None
    }
}
