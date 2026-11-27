//! `get_current_pool`, `create_card`, `poll_edition`, `create_card_for_shop`
//! (common_events.lua, UI_definitions.lua).

use crate::card::{Card, Edition};
use crate::data::{pools, Set, C};
use crate::game::Game;

/// Where a created card goes (affects shop/pack polls and discovery).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Dest {
    ShopJokers,
    PackCards,
    Jokers,
    Consumeables,
}

impl Game {
    fn lua_key(&self, parts: &[&str]) -> Vec<u8> {
        let mut s = String::new();
        for p in parts {
            s.push_str(p);
        }
        s.into_bytes()
    }

    fn ante_str(&self) -> String {
        crate::rng::lua_number_to_string(self.ante)
    }

    /// `get_current_pool(_type, _rarity, _legendary, _append)` for card sets:
    /// (pool with None = 'UNAVAILABLE', pool key).
    pub fn get_current_pool(&mut self, set: Set, rarity: Option<f64>, legendary: bool, append: &str) -> (Vec<Option<C>>, Vec<u8>) {
        let (start, key): (&[C], String) = match set {
            Set::Joker => {
                let r = match rarity {
                    Some(r) => r,
                    None => {
                        let k = self.lua_key(&["rarity", &self.ante_str(), append]);
                        self.rng.pseudorandom(&k)
                    }
                };
                let rar = if legendary {
                    4
                } else if r > 0.95 {
                    3
                } else if r > 0.7 {
                    2
                } else {
                    1
                };
                // A given _rarity goes through the same thresholds (Rare Tag passes 1).
                let k = format!("Joker{}{}", rar, if legendary { "" } else { append });
                (pools::RARITY[rar - 1], k)
            }
            Set::Tarot => (&pools::TAROT, format!("Tarot{append}")),
            Set::Planet => (&pools::PLANET, format!("Planet{append}")),
            Set::Spectral => (&pools::SPECTRAL, format!("Spectral{append}")),
            Set::Enhanced => (&pools::ENHANCED, format!("Enhanced{append}")),
            other => panic!("get_current_pool({other:?}) not ported"),
        };
        let showman = self.has_joker(C::j_ring_master);
        let mut pool = Vec::with_capacity(start.len());
        let mut size = 0;
        for &v in start {
            let p = v.proto();
            let mut add = false;
            if set == Set::Enhanced {
                add = true;
            } else if !(self.run.used_jokers[v as usize] && !showman) {
                // All centers are unlocked in the reference profile.
                if p.set == Set::Planet {
                    let soft = p.config.softlock;
                    let ht = p.config.hand_type.and_then(crate::data::H::from_name).unwrap();
                    add = !soft || self.hand_stats(ht).played > 0.0;
                } else if let Some(gate) = p.enhancement_gate {
                    add = self.playing_cards.iter().any(|&c| self.pc(c).center == gate);
                } else {
                    add = true;
                }
                if v == C::c_black_hole || v == C::c_soul {
                    add = false;
                }
            }
            if p.no_pool_flag == Some("gros_michel_extinct") && self.run.gros_michel_extinct {
                add = false;
            }
            if p.yes_pool_flag == Some("gros_michel_extinct") && !self.run.gros_michel_extinct {
                add = false;
            }
            if add {
                pool.push(Some(v));
                size += 1;
            } else {
                pool.push(None);
            }
        }
        if size == 0 {
            pool = vec![Some(match set {
                Set::Tarot => C::c_strength,
                Set::Planet => C::c_pluto,
                Set::Spectral => C::c_incantation,
                _ => C::j_joker,
            })];
        }
        let mut key = key.into_bytes();
        if !legendary {
            key.extend_from_slice(self.ante_str().as_bytes());
        }
        (pool, key)
    }

    /// `poll_edition(key, mod, no_neg, guaranteed)`.
    pub fn poll_edition(&mut self, key: &[u8], m: f64, no_neg: bool, guaranteed: bool) -> Edition {
        let poll = {
            let s = self.rng.pseudoseed(key);
            self.rng.pseudorandom_seeded(s)
        };
        let er = self.run.edition_rate;
        if guaranteed {
            if poll > 1.0 - 0.003 * 25.0 && !no_neg {
                return Edition::Negative;
            } else if poll > 1.0 - 0.006 * 25.0 {
                return Edition::Polychrome;
            } else if poll > 1.0 - 0.02 * 25.0 {
                return Edition::Holo;
            } else if poll > 1.0 - 0.04 * 25.0 {
                return Edition::Foil;
            }
        } else if poll > 1.0 - 0.003 * m && !no_neg {
            return Edition::Negative;
        } else if poll > 1.0 - 0.006 * er * m {
            return Edition::Polychrome;
        } else if poll > 1.0 - 0.02 * er * m {
            return Edition::Holo;
        } else if poll > 1.0 - 0.04 * er * m {
            return Edition::Foil;
        }
        Edition::None
    }

    /// `create_card(type, area, legendary, rarity, skip_materialize, soulable, forced_key, key_append)`
    /// for non-playing cards.
    pub fn create_card(&mut self, set: Set, dest: Dest, legendary: bool, rarity: Option<f64>, soulable: bool, forced: Option<C>, append: &str) -> Card {
        let mut forced = forced;
        let mut set = set;
        if forced.is_none() && soulable {
            let showman = self.has_joker(C::j_ring_master);
            let sname = match set {
                Set::Tarot => "Tarot",
                Set::Spectral => "Spectral",
                Set::Planet => "Planet",
                _ => "",
            };
            if matches!(set, Set::Tarot | Set::Spectral) && !(self.run.used_jokers[C::c_soul as usize] && !showman) {
                let k = self.lua_key(&["soul_", sname, &self.ante_str()]);
                if self.rng.pseudorandom(&k) > 0.997 {
                    forced = Some(C::c_soul);
                }
            }
            if matches!(set, Set::Planet | Set::Spectral) && !(self.run.used_jokers[C::c_black_hole as usize] && !showman) {
                let k = self.lua_key(&["soul_", sname, &self.ante_str()]);
                if self.rng.pseudorandom(&k) > 0.997 {
                    forced = Some(C::c_black_hole);
                }
            }
        }
        let center = match forced {
            Some(f) => {
                if f.proto().set != Set::Default {
                    set = f.proto().set;
                }
                f
            }
            None => {
                let (pool, key) = self.get_current_pool(set, rarity, legendary, append);
                let n = pool.len();
                let seed = self.rng.pseudoseed(&key);
                let mut c = pool[self.rng.element_index(n, seed)];
                let mut it = 1;
                while c.is_none() {
                    it += 1;
                    let mut k = key.clone();
                    k.extend_from_slice(format!("_resample{it}").as_bytes());
                    let seed = self.rng.pseudoseed(&k);
                    c = pool[self.rng.element_index(n, seed)];
                }
                c.unwrap()
            }
        };
        let mut card = self.new_card(center);
        self.mark_used(center);
        if set == Set::Joker {
            if matches!(dest, Dest::ShopJokers | Dest::PackCards) {
                let pack = dest == Dest::PackCards;
                let k = self.lua_key(&[if pack { "packetper" } else { "etperpoll" }, &self.ante_str()]);
                let poll = self.rng.pseudorandom(&k);
                let p = center.proto();
                if self.modifiers.enable_eternals_in_shop && poll > 0.7 {
                    // set_eternal(true)
                    if p.eternal_compat && !card.ability.perishable {
                        card.ability.eternal = true;
                    }
                } else if self.modifiers.enable_perishables_in_shop && poll > 0.4 && poll <= 0.7 {
                    // set_perishable
                    if p.perishable_compat && !card.ability.eternal {
                        card.ability.perishable = true;
                        card.ability.perish_tally = 5.0;
                    }
                }
                if self.modifiers.enable_rentals_in_shop {
                    let k = self.lua_key(&[if pack { "packssjr" } else { "ssjr" }, &self.ante_str()]);
                    if self.rng.pseudorandom(&k) > 0.7 {
                        card.ability.rental = true;
                        self.set_cost_shop(&mut card);
                    }
                }
            }
            let k = self.lua_key(&["edi", append, &self.ante_str()]);
            card.edition = self.poll_edition(&k, 1.0, false, false);
        }
        self.set_cost_shop(&mut card);
        card
    }

    /// `create_card('Base' | 'Enhanced', area, ..., key_append)`: a playing card item.
    pub fn create_playing_card_item(&mut self, enhanced: bool, append: &str) -> Card {
        let center = if enhanced {
            let (pool, key) = self.get_current_pool(Set::Enhanced, None, false, append);
            let n = pool.len();
            let seed = self.rng.pseudoseed(&key);
            pool[self.rng.element_index(n, seed)].unwrap()
        } else {
            C::c_base
        };
        let k = self.lua_key(&["front", append, &self.ante_str()]);
        let front = self.random_front(&k);
        let mut c = self.new_card(center);
        self.mark_used(center);
        c.front = Some(front);
        self.set_cost_shop(&mut c);
        c
    }

    /// `create_card_for_shop(G.shop_jokers)`.
    pub fn create_card_for_shop(&mut self) -> Card {
        // store_joker_create: Rare / Uncommon Tag, first that makes a card.
        for i in 0..self.run.tags.len() {
            let t = self.run.tags[i];
            if t.triggered {
                continue;
            }
            match t.key {
                crate::data::T::tag_rare => {
                    self.run.tags[i].triggered = true;
                    let mut rares: Vec<C> = vec![];
                    for j in self.jokers.iter() {
                        if j.center.proto().rarity == Some(3.0) && !rares.contains(&j.center) {
                            rares.push(j.center);
                        }
                    }
                    if pools::RARITY_3.len() > rares.len() {
                        let mut c = self.create_card(Set::Joker, Dest::ShopJokers, false, Some(1.0), false, None, "rta");
                        c.ability.couponed = true;
                        self.set_cost_in_shop(&mut c);
                        return c;
                    }
                }
                crate::data::T::tag_uncommon => {
                    self.run.tags[i].triggered = true;
                    let mut c = self.create_card(Set::Joker, Dest::ShopJokers, false, Some(0.9), false, None, "uta");
                    c.ability.couponed = true;
                    self.set_cost_in_shop(&mut c);
                    return c;
                }
                _ => {}
            }
        }
        let r = &self.run;
        let total = r.joker_rate + r.tarot_rate + r.planet_rate + r.playing_card_rate + r.spectral_rate;
        let k = self.lua_key(&["cdt", &self.ante_str()]);
        let polled = {
            let s = self.rng.pseudoseed(&k);
            self.rng.pseudorandom_seeded(s)
        } * total;
        let pc_set = if self.used_vouchers[C::v_illusion as usize] && {
            let s = self.rng.pseudoseed(b"illusion");
            self.rng.pseudorandom_seeded(s)
        } > 0.6
        {
            Set::Enhanced
        } else {
            Set::Default
        };
        let r = &self.run;
        let rates = [
            (Set::Joker, r.joker_rate),
            (Set::Tarot, r.tarot_rate),
            (Set::Planet, r.planet_rate),
            (pc_set, r.playing_card_rate),
            (Set::Spectral, r.spectral_rate),
        ];
        let mut check = 0.0;
        for (set, val) in rates {
            if polled > check && polled <= check + val {
                if set == Set::Default || set == Set::Enhanced {
                    let mut c = self.create_playing_card_item(set == Set::Enhanced, "sho");
                    if self.used_vouchers[C::v_illusion as usize] && {
                        let s = self.rng.pseudoseed(b"illusion");
                        self.rng.pseudorandom_seeded(s)
                    } > 0.8
                    {
                        let s = self.rng.pseudoseed(b"illusion");
                        let poll = self.rng.pseudorandom_seeded(s);
                        c.edition = if poll > 1.0 - 0.15 {
                            Edition::Polychrome
                        } else if poll > 0.5 {
                            Edition::Holo
                        } else {
                            Edition::Foil
                        };
                        self.set_cost_shop(&mut c);
                    }
                    return c;
                }
                return self.create_card(set, Dest::ShopJokers, false, None, false, None, "sho");
            }
            check += val;
        }
        unreachable!("create_card_for_shop: no type polled")
    }
}
