//! `legal_actions()`: the reference's `core/legal.lua`, entry for entry.
//! Fixed entries are complete actions; the rest are domains (card subsets,
//! consumable targets, permutations). As in the reference, a listed targeted
//! action can still be rejected by `step` for a particular target choice.

use crate::actions::{Action, PACK_STATES};
use crate::data::{Set, C};
use crate::game::Game;
use crate::run::{GState, Slot};

#[derive(Clone, Debug, PartialEq)]
pub enum Legal {
    /// A complete action.
    Fixed(Action),
    /// `play` / `discard`: any 1..=max distinct hand positions containing all `forced`.
    Cards { discard: bool, hand_size: usize, max: usize, forced: Vec<usize> },
    /// `use` a held consumable on min..=max hand targets.
    UseTargets { consumable: usize, min: usize, max: usize, hand_size: usize },
    /// `pack` choose card `card` with min..=max hand targets.
    PackTargets { card: usize, min: usize, max: usize, hand_size: usize },
    /// `rearrange` an area: any permutation of `size`.
    Rearrange { field: RearrangeField, size: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RearrangeField {
    Jokers,
    Consumables,
    Hand,
}

impl Game {
    /// Card:check_use() without the alert: Ankh with no free Joker slot.
    fn no_space(&self, c: &crate::card::Card) -> bool {
        c.center == C::c_ankh && (self.jokers.len() as f64) >= self.joker_limit
    }

    fn add_common(&self, out: &mut Vec<Legal>) {
        let st = self.run.state;
        for i in 0..self.jokers.len() {
            if !self.jokers[i].ability.eternal {
                out.push(Legal::Fixed(Action::SellJoker(i)));
            }
        }
        for i in 0..self.consumeables.len() {
            out.push(Legal::Fixed(Action::SellConsumable(i)));
        }
        let hand_ok = st == GState::SelectingHand || PACK_STATES.contains(&st);
        for (i, c) in self.consumeables.iter().enumerate() {
            let cfg = &c.center.proto().config;
            let aura = c.center == C::c_aura;
            if cfg.max_highlighted.is_some() || aura {
                if hand_ok && !self.hand.is_empty() {
                    let (min, max) = if aura {
                        (1, 1)
                    } else {
                        (cfg.min_highlighted.unwrap_or(1.0) as usize, cfg.max_highlighted.unwrap() as usize)
                    };
                    out.push(Legal::UseTargets { consumable: i, min, max, hand_size: self.hand.len() });
                }
            } else if self.can_use_consumeable(c, 0, true) && !self.no_space(c) {
                out.push(Legal::Fixed(Action::Use { consumable: i, targets: vec![] }));
            }
        }
        if self.jokers.len() > 1 {
            out.push(Legal::Rearrange { field: RearrangeField::Jokers, size: self.jokers.len() });
        }
        if self.consumeables.len() > 1 {
            out.push(Legal::Rearrange { field: RearrangeField::Consumables, size: self.consumeables.len() });
        }
        if hand_ok && self.hand.len() > 1 {
            out.push(Legal::Rearrange { field: RearrangeField::Hand, size: self.hand.len() });
        }
    }

    /// Legal actions in the current state (reference `legal`).
    pub fn legal_actions(&self) -> Vec<Legal> {
        let mut out = vec![];
        let st = self.run.state;
        let money = self.dollars - self.run.bankrupt_at;
        match st {
            GState::GameOver => {}
            GState::BlindSelect => {
                out.push(Legal::Fixed(Action::Select));
                if matches!(self.run.blind_on_deck, Some(s) if s != Slot::Boss) {
                    out.push(Legal::Fixed(Action::Skip));
                }
                let v = &self.used_vouchers;
                if (v[C::v_retcon as usize] || (v[C::v_directors_cut as usize] && !self.run.boss_rerolled))
                    && self.dollars - self.run.bankrupt_at - 10.0 >= 0.0
                {
                    out.push(Legal::Fixed(Action::RerollBoss));
                }
                self.add_common(&mut out);
            }
            GState::SelectingHand => {
                let forced: Vec<usize> =
                    (0..self.hand.len()).filter(|&i| self.pc(self.hand[i]).forced_selection).collect();
                let hand_size = self.hand.len();
                out.push(Legal::Cards { discard: false, hand_size, max: 5, forced: forced.clone() });
                if self.current_round.discards_left > 0.0 {
                    out.push(Legal::Cards { discard: true, hand_size, max: 5, forced });
                }
                out.push(Legal::Fixed(Action::Sort { by_suit: false }));
                out.push(Legal::Fixed(Action::Sort { by_suit: true }));
                self.add_common(&mut out);
            }
            GState::Shop => {
                out.push(Legal::Fixed(Action::NextRound));
                let cost = self.current_round.reroll_cost;
                if !(cost > 0.0 && money < cost) {
                    out.push(Legal::Fixed(Action::Reroll));
                }
                for (i, c) in self.shop_jokers.iter().enumerate() {
                    if c.cost > 0.0 && c.cost > money {
                        continue;
                    }
                    let set = c.center.proto().set;
                    let ok = if c.front.is_some() {
                        true
                    } else if set == Set::Joker {
                        (self.jokers.len() as f64) < self.joker_limit
                    } else if matches!(set, Set::Planet | Set::Tarot | Set::Spectral) {
                        (self.consumeables.len() as f64) < self.consumeable_limit
                    } else {
                        true
                    };
                    if ok {
                        out.push(Legal::Fixed(Action::BuyCard(i)));
                    }
                    if c.front.is_none() && c.center.proto().consumeable && self.can_use_consumeable(c, 0, false) {
                        out.push(Legal::Fixed(Action::BuyAndUse(i)));
                    }
                }
                for (i, c) in self.shop_vouchers.iter().enumerate() {
                    if !(c.cost > 0.0 && c.cost > money) {
                        out.push(Legal::Fixed(Action::BuyVoucher(i)));
                    }
                }
                for (i, c) in self.shop_booster.iter().enumerate() {
                    if !(c.cost > 0.0 && c.cost > money) {
                        out.push(Legal::Fixed(Action::BuyPack(i)));
                    }
                }
                self.add_common(&mut out);
            }
            s if PACK_STATES.contains(&s) => {
                out.push(Legal::Fixed(Action::PackSkip));
                for (i, c) in self.pack_cards.iter().enumerate() {
                    let mut ok = true;
                    if c.front.is_none() && c.is_joker() {
                        ok = (self.jokers.len() as f64) < self.joker_limit;
                    }
                    let cfg = &c.center.proto().config;
                    let targeted = c.center == C::c_aura || cfg.max_highlighted.is_some();
                    if c.center == C::c_ankh && self.jokers.is_empty() {
                        ok = false;
                    }
                    if ok && !targeted && c.front.is_none() && c.center.proto().consumeable && !self.can_use_consumeable(c, 0, false) {
                        ok = false;
                    }
                    if ok && self.no_space(c) {
                        ok = false;
                    }
                    if ok {
                        if targeted {
                            let (min, max) = if c.center == C::c_aura {
                                (1, 1)
                            } else {
                                (cfg.min_highlighted.unwrap_or(1.0) as usize, cfg.max_highlighted.unwrap() as usize)
                            };
                            out.push(Legal::PackTargets { card: i, min, max, hand_size: self.hand.len() });
                        } else {
                            out.push(Legal::Fixed(Action::PackChoose { card: i, targets: vec![] }));
                        }
                    }
                }
                self.add_common(&mut out);
            }
            GState::RoundEval => {
                out.push(Legal::Fixed(Action::CashOut));
                self.add_common(&mut out);
            }
            _ => {}
        }
        out
    }
}
