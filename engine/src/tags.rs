//! Tags (tag.lua) and blind skipping (`G.FUNCS.skip_blind`).
//!
//! `Tag:yep` queues the tag's effect and its removal as events; they all run
//! before the action settles, in the order the tags were applied, so effects
//! are applied in that order here and triggered tags are dropped at the end.

use crate::data::{H, T};
use crate::game::Game;
use crate::run::{BStatus, GState, Slot, TagState};

impl Game {
    /// `Tag(key, nil, blind_type)`: tag_tally += 1; Orbital Tag's hand.
    fn new_tag(&mut self, key: T, blind_type: Option<Slot>, orbital: Option<H>) -> TagState {
        let tally = self.run.tag_tally;
        self.run.tag_tally += 1.0;
        let mut orbital_hand = orbital;
        if key == T::tag_orbital && orbital_hand.is_none() {
            if let Some(bt) = blind_type {
                let ante = self.ante;
                orbital_hand = self.run.orbital_choices.iter().find(|(a, _)| *a == ante).and_then(|(_, c)| c[bt as usize]);
            }
        }
        TagState { key, tally, triggered: false, orbital_hand }
    }

    /// `add_tag(tag)`: earlier tags see it (`tag_add`, Double Tag), then it is appended.
    fn add_tag(&mut self, tag: TagState) {
        let mut copies = 0;
        for i in 0..self.run.tags.len() {
            let t = &mut self.run.tags[i];
            if !t.triggered && t.key == T::tag_double && tag.key != T::tag_double {
                t.triggered = true;
                copies += 1;
            }
        }
        self.run.tags.push(tag);
        // Each Double Tag's yep event adds a copy (G.orbital_hand carries the hand).
        for _ in 0..copies {
            let c = self.new_tag(tag.key, None, tag.orbital_hand);
            // add_tag(copy): every Double Tag is already triggered.
            self.run.tags.push(c);
        }
    }

    /// `add_tag(Tag(key))` for a new tag (Diet Cola).
    pub fn add_new_tag(&mut self, key: T) {
        let t = self.new_tag(key, None, None);
        self.add_tag(t);
        self.remove_triggered_tags();
    }

    /// Drop triggered tags (their `Tag:remove` events).
    fn remove_triggered_tags(&mut self) {
        self.run.tags.retain(|t| !t.triggered);
    }

    /// `G.FUNCS.skip_blind`.
    pub fn skip_blind(&mut self) {
        self.skips += 1.0;
        let on_deck = self.run.blind_on_deck.unwrap_or(Slot::Small);
        if let Some(key) = self.run.blind_tags.get(on_deck as usize).copied().flatten() {
            // The tag object the blind select UI built for this blind.
            let tally = self.run.ui_tag_tally[on_deck as usize];
            let mut tag = TagState { key, tally, triggered: false, orbital_hand: None };
            if key == T::tag_orbital {
                let ante = self.ante;
                tag.orbital_hand =
                    self.run.orbital_choices.iter().find(|(a, _)| *a == ante).and_then(|(_, c)| c[on_deck as usize]);
            }
            self.add_tag(tag);
            let skip_to = match on_deck {
                Slot::Small => Slot::Big,
                _ => Slot::Boss,
            };
            self.run.blind_states[on_deck as usize] = BStatus::Skipped;
            self.run.blind_states[skip_to as usize] = BStatus::Select;
            self.run.blind_on_deck = Some(skip_to);
            self.apply_tags_immediate();
            self.apply_tags_new_blind_choice();
            self.remove_triggered_tags();
        }
    }

    /// `apply_to_run({type = 'immediate'})` over all tags.
    pub fn apply_tags_immediate(&mut self) {
        for i in 0..self.run.tags.len() {
            let t = self.run.tags[i];
            if t.triggered {
                continue;
            }
            match t.key {
                T::tag_top_up => {
                    self.run.tags[i].triggered = true;
                    let n = T::tag_top_up.proto().config.spawn_jokers.unwrap() as usize;
                    for _ in 0..n {
                        if (self.jokers.len() as f64) < self.joker_limit {
                            let c = self.create_card(crate::data::Set::Joker, crate::pools::Dest::Jokers, false, Some(0.0), false, None, "top");
                            self.add_joker_to_deck(c);
                        }
                    }
                }
                T::tag_skip => {
                    self.run.tags[i].triggered = true;
                    self.dollars += self.skips * T::tag_skip.proto().config.skip_bonus.unwrap();
                }
                T::tag_garbage => {
                    self.run.tags[i].triggered = true;
                    self.dollars += self.run.unused_discards * T::tag_garbage.proto().config.dollars_per_discard.unwrap();
                }
                T::tag_handy => {
                    self.run.tags[i].triggered = true;
                    self.dollars += self.hands_played * T::tag_handy.proto().config.dollars_per_hand.unwrap();
                }
                T::tag_economy => {
                    self.run.tags[i].triggered = true;
                    let max = T::tag_economy.proto().config.max.unwrap();
                    self.dollars += max.min(self.dollars.max(0.0));
                }
                T::tag_orbital => {
                    self.run.tags[i].triggered = true;
                    let h = t.orbital_hand.expect("Orbital Tag without a hand");
                    self.level_up_hand(h, T::tag_orbital.proto().config.levels.unwrap());
                }
                _ => {}
            }
        }
    }

    /// `apply_to_run({type = 'new_blind_choice'})` until one applies.
    pub fn apply_tags_new_blind_choice(&mut self) {
        for i in 0..self.run.tags.len() {
            let t = self.run.tags[i];
            if t.triggered {
                continue;
            }
            match t.key {
                T::tag_boss => {
                    self.run.tags[i].triggered = true;
                    self.reroll_boss(true);
                    return;
                }
                T::tag_charm | T::tag_meteor | T::tag_ethereal | T::tag_standard | T::tag_buffoon => {
                    self.run.tags[i].triggered = true;
                    self.open_tag_pack(t.key);
                    return;
                }
                _ => {}
            }
        }
    }

    /// `G.FUNCS.reroll_boss` (from a Boss Tag: free).
    pub fn reroll_boss(&mut self, from_tag: bool) {
        self.run.boss_rerolled = true;
        if !from_tag {
            self.dollars += -10.0;
        }
        self.run.blind_choices[Slot::Boss as usize] = self.get_new_boss();
        // The rebuilt Boss choice UI: orbital (already rolled) and
        // blind_states[blind_on_deck] = 'Select'.
        let on_deck = self.run.blind_on_deck.unwrap();
        self.run.blind_states[on_deck as usize] = BStatus::Select;
        // Its event ends with another new_blind_choice pass (a second Boss Tag fires here).
        self.apply_tags_new_blind_choice();
    }

    fn open_tag_pack(&mut self, key: T) {
        self.open_tag_pack_now(key);
    }

    /// `apply_to_run({type = 'eval'})`: Investment Tag money.
    pub fn apply_tags_eval(&mut self) -> f64 {
        let mut dollars = 0.0;
        for i in 0..self.run.tags.len() {
            let t = self.run.tags[i];
            if !t.triggered && t.key == T::tag_investment && self.run.last_blind_boss {
                self.run.tags[i].triggered = true;
                dollars += T::tag_investment.proto().config.dollars.unwrap();
            }
        }
        dollars
    }

    /// `apply_to_run({type = 'round_start_bonus'})`: Juggle Tag.
    pub fn apply_tags_round_start(&mut self) {
        for i in 0..self.run.tags.len() {
            let t = self.run.tags[i];
            if !t.triggered && t.key == T::tag_juggle {
                self.run.tags[i].triggered = true;
                let h = T::tag_juggle.proto().config.h_size.unwrap();
                self.change_hand_size(h);
                self.run.temp_handsize = Some(self.run.temp_handsize.unwrap_or(0.0) + h);
            }
        }
        self.remove_triggered_tags();
    }

    pub fn is_blind_select(&self) -> bool {
        self.run.state == GState::BlindSelect
    }
}

impl Game {
    /// `card:add_to_deck(); G.jokers:emplace(card)`.
    pub fn add_joker_to_deck(&mut self, mut c: crate::card::Card) {
        self.add_to_deck(&mut c, false);
        self.jokers.push(c);
        let n = self.jokers.iter().filter(|j| j.is_joker()).count() as f64;
        if n > self.run.max_jokers {
            self.run.max_jokers = n;
        }
    }

    /// `Card:add_to_deck(from_debuff)` for a Joker or consumable.
    pub fn add_to_deck(&mut self, c: &mut crate::card::Card, from_debuff: bool) {
        use crate::data::C;
        if c.added_to_deck {
            return;
        }
        c.added_to_deck = true;
        let a = c.ability;
        if a.h_size != 0.0 {
            self.change_hand_size(a.h_size);
        }
        if a.d_size > 0.0 {
            self.run.rr_discards += a.d_size;
            self.ease_discard(a.d_size);
        }
        match c.center {
            C::j_credit_card => self.run.bankrupt_at -= a.extra_n(),
            C::j_chicot => {
                if self.blind.boss && !self.blind.disabled {
                    self.disable_blind();
                }
            }
            C::j_chaos => {
                self.current_round.free_rerolls += 1.0;
                self.calculate_reroll_cost(true);
            }
            C::j_turtle_bean => self.change_hand_size(a.ext().h_size.unwrap()),
            C::j_oops => self.probabilities_normal *= 2.0,
            C::j_to_the_moon => self.run.interest_amount += a.extra_n(),
            C::j_troubadour => {
                self.change_hand_size(a.ext().h_size.unwrap());
                self.round_resets_hands += a.ext().h_plays.unwrap();
            }
            C::j_stuntman => self.change_hand_size(-a.ext().h_size.unwrap()),
            _ => {}
        }
        if c.edition == crate::card::Edition::Negative && from_debuff {
            c.ability.queue_negative_removal = false;
        } else if c.edition == crate::card::Edition::Negative {
            if c.center.proto().consumeable {
                self.consumeable_limit += 1.0;
            } else {
                self.joker_limit += 1.0;
            }
        }
        // Astronomer re-costs every card (event); then set_blind(nil, true):
        // playing-card debuffs are re-evaluated.
        self.after_deck_change(c.center == C::j_astronomer);
    }

    /// `Card:remove_from_deck(from_debuff)`.
    pub fn remove_from_deck(&mut self, c: &mut crate::card::Card, from_debuff: bool) {
        use crate::data::C;
        if !c.added_to_deck {
            return;
        }
        c.added_to_deck = false;
        let a = c.ability;
        if a.h_size != 0.0 {
            self.change_hand_size(-a.h_size);
        }
        if a.d_size > 0.0 {
            self.run.rr_discards -= a.d_size;
            match self.eor_hold.as_mut() {
                // Negative deltas: their clamped sum is the sequence's result.
                Some(h) => h.discards -= a.d_size,
                None => self.ease_discard(-a.d_size),
            }
        }
        match c.center {
            C::j_credit_card => self.run.bankrupt_at += a.extra_n(),
            C::j_chaos => {
                self.current_round.free_rerolls -= 1.0;
                self.calculate_reroll_cost(true);
            }
            C::j_turtle_bean => self.change_hand_size(-a.ext().h_size.unwrap()),
            C::j_oops => self.probabilities_normal /= 2.0,
            C::j_to_the_moon => self.run.interest_amount -= a.extra_n(),
            C::j_troubadour => {
                self.change_hand_size(-a.ext().h_size.unwrap());
                self.round_resets_hands -= a.ext().h_plays.unwrap();
            }
            C::j_stuntman => self.change_hand_size(a.ext().h_size.unwrap()),
            _ => {}
        }
        if c.edition == crate::card::Edition::Negative && from_debuff {
            c.ability.queue_negative_removal = true;
        } else if c.edition == crate::card::Edition::Negative {
            if c.center.proto().consumeable {
                self.consumeable_limit -= 1.0;
            } else {
                self.joker_limit -= 1.0;
            }
        }
        self.after_deck_change(c.center == C::j_astronomer);
    }

    fn after_deck_change(&mut self, recost: bool) {
        if let Some(h) = self.eor_hold.as_mut() {
            h.recost |= recost;
            h.redebuff = true;
            return;
        }
        if recost {
            // An event: runs once the card is in (or out of) its area.
            self.pending_recost = true;
        }
        if self.blind.key.is_some() || true {
            for k in 0..self.playing_cards.len() {
                let id = self.playing_cards[k];
                self.debuff_card(id);
            }
        }
    }

    /// `set_cost()` on every card (Astronomer).
    pub fn recost_all(&mut self) {
        for k in 0..self.jokers.len() {
            let mut c = self.jokers[k];
            self.set_cost_shop(&mut c);
            self.jokers[k] = c;
        }
        for k in 0..self.consumeables.len() {
            let mut c = self.consumeables[k];
            self.set_cost_shop(&mut c);
            self.consumeables[k] = c;
        }
        for k in 0..self.shop_jokers.len() {
            let mut c = self.shop_jokers[k];
            self.set_cost_in_shop(&mut c);
            self.shop_jokers[k] = c;
        }
        for k in 0..self.shop_vouchers.len() {
            let mut c = self.shop_vouchers[k];
            self.set_cost_shop(&mut c);
            self.shop_vouchers[k] = c;
        }
        for k in 0..self.shop_booster.len() {
            let mut c = self.shop_booster[k];
            self.set_cost_in_shop(&mut c);
            self.shop_booster[k] = c;
        }
        for k in 0..self.pack_cards.len() {
            let mut c = self.pack_cards[k];
            self.set_cost_shop(&mut c);
            self.pack_cards[k] = c;
        }
    }

    pub fn disable_blind(&mut self) {
        self.disable_blind_now();
    }
}
