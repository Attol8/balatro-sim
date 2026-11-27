//! Shop actions: buy (cards, vouchers), sell, reroll, boss reroll,
//! rearrange (button_callbacks.lua, card.lua `redeem`/`apply_to_run`).

use crate::card::{Card, Edition};
use crate::data::{Set, C};
use crate::game::Game;
use crate::pools::Dest;

impl Game {
    /// `check_for_buy_space(card)`.
    pub fn has_buy_space(&self, c: &Card) -> bool {
        let set = c.center.proto().set;
        let neg = if c.edition == Edition::Negative { 1.0 } else { 0.0 };
        if matches!(set, Set::Voucher | Set::Enhanced | Set::Default) || c.front.is_some() {
            return true;
        }
        if set == Set::Joker && (self.jokers.len() as f64) < self.joker_limit + neg {
            return true;
        }
        if c.center.proto().consumeable && (self.consumeables.len() as f64) < self.consumeable_limit + neg {
            return true;
        }
        false
    }

    pub fn can_afford(&self, cost: f64) -> bool {
        cost == 0.0 || cost <= self.dollars - self.run.bankrupt_at
    }

    /// `G.FUNCS.buy_from_shop` for shop Joker/consumable `i`.
    pub fn buy_card(&mut self, i: usize) {
        let mut c = self.shop_jokers.remove(i);
        if let Some((suit, rank)) = c.front {
            // A playing card: into the deck's front and G.playing_cards.
            self.next_playing_card += 1;
            let mut pc = crate::card::PlayingCard::new(suit, rank, c.center, c.node_id, c.sort_id, self.next_playing_card);
            pc.edition = c.edition;
            let id = self.pcards.len() as crate::game::PcId;
            self.pcards.push(pc);
            self.deck.insert(0, id);
            self.playing_card_joker_effects(1);
            self.playing_cards.push(id);
            if c.cost != 0.0 {
                self.dollars += -c.cost;
            }
            return;
        }
        if c.center.proto().consumeable {
            self.add_to_deck(&mut c, false);
            self.consumeables.push(c);
        } else {
            self.add_to_deck(&mut c, false);
            self.jokers.push(c);
            let n = self.jokers.iter().filter(|j| j.is_joker()).count() as f64;
            if n > self.run.max_jokers {
                self.run.max_jokers = n;
            }
            self.run.jokers_purchased += 1.0;
        }
        if c.cost != 0.0 {
            self.dollars += -c.cost;
        }
    }

    /// Buying shop voucher `i` (`use_card` -> `Card:redeem`).
    pub fn buy_voucher(&mut self, i: usize) {
        let c = self.shop_vouchers.remove(i);
        self.used_vouchers[c.center as usize] = true;
        self.dollars += -c.cost;
        self.run.voucher = None;
        self.apply_voucher(c.center);
        // The card dissolves (Card:remove).
        self.unmark_used(c.center);
    }

    /// `Card:apply_to_run(center)` for a voucher.
    pub fn apply_voucher(&mut self, v: C) {
        let p = v.proto();
        let extra = p.config.extra_num();
        match v {
            C::v_overstock_norm | C::v_overstock_plus => self.change_shop_size(1.0),
            C::v_tarot_merchant | C::v_tarot_tycoon => self.run.tarot_rate = 4.0 * extra.unwrap(),
            C::v_planet_merchant | C::v_planet_tycoon => self.run.planet_rate = 4.0 * extra.unwrap(),
            C::v_hone | C::v_glow_up => self.run.edition_rate = extra.unwrap(),
            C::v_magic_trick | C::v_illusion => self.run.playing_card_rate = extra.unwrap(),
            C::v_crystal_ball => self.consumeable_limit += 1.0,
            C::v_clearance_sale | C::v_liquidation => {
                self.run.discount_percent = extra.unwrap();
                self.recost_all();
            }
            C::v_reroll_surplus | C::v_reroll_glut => {
                self.run.rr_reroll_cost -= extra.unwrap();
                self.current_round.reroll_cost = (self.current_round.reroll_cost - extra.unwrap()).max(0.0);
            }
            C::v_seed_money | C::v_money_tree => self.run.interest_cap = extra.unwrap(),
            C::v_grabber | C::v_nacho_tong => {
                self.round_resets_hands += extra.unwrap();
                self.current_round.hands_left += extra.unwrap();
            }
            C::v_paint_brush | C::v_palette => self.change_hand_size(1.0),
            C::v_wasteful | C::v_recyclomancy => {
                self.run.rr_discards += extra.unwrap();
                self.ease_discard(extra.unwrap());
            }
            C::v_antimatter => self.joker_limit += 1.0,
            C::v_hieroglyph | C::v_petroglyph => {
                let e = extra.unwrap();
                self.ante -= e;
                self.run.blind_ante -= e;
                if v == C::v_hieroglyph {
                    self.round_resets_hands -= e;
                    self.current_round.hands_left -= e;
                } else {
                    self.run.rr_discards -= e;
                    self.ease_discard(-e);
                }
            }
            _ => {}
        }
    }

    /// `change_shop_size(mod)`.
    pub fn change_shop_size(&mut self, m: f64) {
        self.run.shop_joker_max += m;
        if self.run.state == crate::run::GState::Shop {
            if m < 0.0 {
                while self.shop_jokers.len() as f64 > self.run.shop_joker_max {
                    let c = self.shop_jokers.pop().unwrap();
                    self.unmark_used(c.center);
                }
            }
            if m > 0.0 {
                while (self.shop_jokers.len() as f64) < self.run.shop_joker_max {
                    let c = self.create_card_for_shop();
                    self.shop_jokers.push(c);
                    let i = self.shop_jokers.len() - 1;
                    self.apply_tags_store_joker_modify_pub(i);
                }
            }
        }
        self.run.tags.retain(|t| !t.triggered);
    }

    /// Sell consumable `i`.
    pub fn sell_consumable(&mut self, i: usize) {
        let c = self.consumeables[i];
        for k in 0..self.jokers.len() {
            if !self.jokers[k].debuff && self.jokers[k].center == C::j_campfire {
                let e = self.jokers[k].ability.extra_n();
                self.jokers[k].ability.x_mult += e;
            }
        }
        self.dollars += c.sell_cost;
        let mut c = self.consumeables.remove(i);
        self.remove_from_deck(&mut c, false);
        self.unmark_used(c.center);
    }

    /// `G.FUNCS.reroll_shop`.
    pub fn reroll_shop(&mut self) {
        if self.current_round.reroll_cost > 0.0 {
            self.dollars += -self.current_round.reroll_cost;
        }
        let final_free = self.current_round.free_rerolls > 0.0;
        self.current_round.free_rerolls = (self.current_round.free_rerolls - 1.0).max(0.0);
        self.calculate_reroll_cost(final_free);
        let gone: Vec<C> = self.shop_jokers.drain(..).rev().map(|c| c.center).collect();
        for c in gone {
            self.unmark_used(c);
        }
        self.run.tags.retain(|t| !t.triggered);
        let n = (self.run.shop_joker_max as usize).saturating_sub(self.shop_jokers.len());
        for _ in 0..n {
            let c = self.create_card_for_shop();
            self.shop_jokers.push(c);
            let i = self.shop_jokers.len() - 1;
            self.apply_tags_store_joker_modify_pub(i);
        }
        self.run.tags.retain(|t| !t.triggered);
        for k in 0..self.jokers.len() {
            let actor = self.copy_target(k);
            if !self.jokers[k].debuff && actor == k && self.jokers[k].center == C::j_flash {
                let e = self.jokers[k].ability.extra_n();
                self.jokers[k].ability.mult += e;
            }
        }
    }

    /// Creating a card into an area outside the shop (helpers for tags etc).
    pub fn _dest_jokers(&self) -> Dest {
        Dest::Jokers
    }
}
