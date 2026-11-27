//! The round loop: blind select, `new_round`, drawing, play and discard
//! transitions, `end_round`, `evaluate_round`, cash out, the shop's stock and
//! the next blind (state_events.lua, button_callbacks.lua, game.lua
//! `update_*`). Effects that the game runs as queued events are applied here
//! in the order the event queue would run them.

use crate::card::Card;
use crate::data::{Set, B, C};
use crate::game::{BlindState, Game, PcId};
use crate::run::{BStatus, GState};

/// `get_blind_amount(ante)` for `modifiers.scaling` 1, 2 or 3 (misc_functions.lua:919).
pub fn get_blind_amount_scaled(ante: f64, scaling: u8) -> f64 {
    let amounts: [f64; 8] = match scaling {
        2 => [300.0, 900.0, 2600.0, 8000.0, 20000.0, 36000.0, 60000.0, 100000.0],
        3 => [300.0, 1000.0, 3200.0, 9000.0, 25000.0, 60000.0, 110000.0, 200000.0],
        _ => [300.0, 800.0, 2000.0, 5000.0, 11000.0, 20000.0, 35000.0, 50000.0],
    };
    let k = 0.75;
    if ante < 1.0 {
        return 100.0;
    }
    if ante <= 8.0 {
        return amounts[ante as usize - 1];
    }
    let (a, b, c, d) = (amounts[7], 1.6, ante - 8.0, 1.0 + 0.2 * (ante - 8.0));
    use crate::luamath::{lua_log10, lua_pow};
    let amount = (a * lua_pow(b + lua_pow(k * c, d), c)).floor();
    amount - crate::rng::lua_mod(amount, lua_pow(10.0, (lua_log10(amount) - 1.0).floor()))
}

/// `get_blind_amount(ante)` with scaling 1 (White and Red Stake).
pub fn get_blind_amount(ante: f64) -> f64 {
    get_blind_amount_scaled(ante, 1)
}

impl Game {
    /// A blind's chips at `ante` for this run: `get_blind_amount(ante) * mult *
    /// starting_params.ante_scaling`, with the stake's scaling table.
    pub fn blind_chips_at(&self, ante: f64, mult: f64) -> f64 {
        get_blind_amount_scaled(ante, self.modifiers.scaling) * mult * self.run.ante_scaling
    }

    /// `G.FUNCS.select_blind` and what it queues, up to SELECTING_HAND.
    pub fn select_blind(&mut self) {
        self.run.facing_blind = true;
        self.run.round += 1.0;
        let slot = self.run.blind_on_deck.expect("blind_on_deck");
        self.run.rr_blind = Some(self.run.blind_choices[slot as usize]);
        self.run.blind_states[slot as usize] = BStatus::Current;
        self.new_round();
    }

    /// `new_round()`.
    fn new_round(&mut self) {
        let r = &mut self.run;
        self.current_round.discards_left = (r.rr_discards + r.bonus_discards).max(0.0);
        self.current_round.hands_left = (self.round_resets_hands + r.bonus_next_hands).max(1.0);
        self.current_round.hands_played = 0.0;
        self.current_round.discards_used = 0.0;
        r.reroll_cost_increase = 0.0;
        r.used_packs = [None, None];
        for h in self.hands.iter_mut() {
            h.played_this_round = 0.0;
        }
        for c in self.pcards.iter_mut() {
            c.wheel_flipped = false;
        }
        let chaos = self.jokers.iter().filter(|j| j.center == C::j_chaos && !j.debuff).count()
            + self.consumeables.iter().filter(|j| j.center == C::j_chaos && !j.debuff).count();
        self.current_round.free_rerolls = chaos as f64;
        self.calculate_reroll_cost(true);
        self.run.bonus_next_hands = 0.0;
        self.run.bonus_discards = 0.0;
        let b = self.run.rr_blind.unwrap();
        match b {
            B::bl_small => {
                self.run.blind_states[0] = BStatus::Current;
                self.run.current_boss_streak = 0.0;
            }
            B::bl_big => {
                self.run.blind_states[1] = BStatus::Current;
                self.run.current_boss_streak = 0.0;
            }
            _ => self.run.blind_states[2] = BStatus::Current,
        }
        self.set_blind(Some(b));
        let tarots = self.jokers_setting_blind();
        // STATE = DRAW_TO_HAND; deck:shuffle('nr'..ante)
        let key = self.ante_key_pub("nr");
        self.shuffle_deck(&key);
        if std::mem::take(&mut self.run.acorn_shuffles) {
            self.acorn_shuffle();
        }
        self.create_queued_tarots(tarots, "car");
        if std::mem::take(&mut self.run.pending_chicot) {
            self.disable_blind_now();
        }
        self.draw_to_hand();
    }

    pub fn ante_key_pub(&self, prefix: &str) -> Vec<u8> {
        let mut s = String::from(prefix);
        crate::rng::push_lua_number(&mut s, self.ante);
        s.into_bytes()
    }

    /// `calculate_reroll_cost(skip_increment)`.
    pub fn calculate_reroll_cost(&mut self, skip_increment: bool) {
        if self.current_round.free_rerolls < 0.0 {
            self.current_round.free_rerolls = 0.0;
        }
        if self.current_round.free_rerolls > 0.0 {
            self.current_round.reroll_cost = 0.0;
            return;
        }
        if !skip_increment {
            self.run.reroll_cost_increase += 1.0;
        }
        self.current_round.reroll_cost =
            self.run.temp_reroll_cost.unwrap_or(self.run.rr_reroll_cost) + self.run.reroll_cost_increase;
    }

    /// `CardArea:change_size(delta)` for the hand.
    pub fn change_hand_size(&mut self, delta: f64) {
        if delta == 0.0 {
            return;
        }
        let real = self.hand_real_limit.unwrap_or(self.hand_limit) + delta;
        self.hand_real_limit = Some(real);
        self.hand_limit = real.max(0.0);
        if delta > 0.0 && real > 1.0 && !self.hand.is_empty() && matches!(self.run.state, GState::SelectingHand) {
            for _ in 0..delta as usize {
                self.draw_one_to_hand(false);
                self.sort_hand();
            }
        }
    }

    /// `Blind:set_blind(blind, nil, silent)`; `None` clears the blind.
    pub fn set_blind(&mut self, blind: Option<B>) {
        let mut st = BlindState::none();
        if let Some(b) = blind {
            let p = b.proto();
            st.key = Some(b);
            st.dollars = p.dollars.unwrap_or(0.0);
            if b == B::bl_small && self.modifiers.no_blind_reward_small {
                st.dollars = 0.0;
            }
            st.mult = p.mult.unwrap_or(0.0);
            st.boss = p.boss.is_some();
            st.chips = self.blind_chips_at(self.ante, st.mult);
        }
        st.prepped = true;
        self.run.last_blind_boss = st.boss;
        self.blind = st;
        match blind {
            Some(B::bl_fish) => self.blind.prepped = false,
            Some(B::bl_water) => {
                self.blind.discards_sub = self.current_round.discards_left;
                self.current_round.discards_left -= self.blind.discards_sub;
            }
            Some(B::bl_needle) => {
                self.blind.hands_sub = self.round_resets_hands - 1.0;
                self.current_round.hands_left -= self.blind.hands_sub;
            }
            Some(B::bl_manacle) => self.change_hand_size(-1.0),
            Some(B::bl_final_acorn) if !self.jokers.is_empty() => {
                for j in self.jokers.iter_mut() {
                    j.facing_back = true;
                }
                // Three 'aajk' shuffles, queued after the deck's 'nr' shuffle.
                self.run.acorn_shuffles = self.jokers.len() > 1;
            }
            _ => {}
        }
        for k in 0..self.playing_cards.len() {
            let id = self.playing_cards[k];
            self.debuff_card(id);
        }
        // Jokers: debuff_card -> set_debuff(false), unless Crimson Heart holds them.
        if !(blind == Some(B::bl_final_heart) && !self.blind.disabled) {
            for k in 0..self.jokers.len() {
                self.set_joker_debuff(k, false);
            }
        }
    }

    /// Amber Acorn's three `G.jokers:shuffle('aajk')`.
    fn acorn_shuffle(&mut self) {
        for _ in 0..3 {
            let seed = self.rng.pseudoseed(b"aajk");
            let mut v: Vec<crate::card::Card> = self.jokers.iter().copied().collect();
            v.sort_by_key(|c| c.sort_id);
            self.rng.shuffle(&mut v, seed);
            self.jokers = v.into_iter().collect();
        }
    }

    pub fn sort_hand_pub(&mut self) {
        self.sort_hand();
    }

    /// `G.FUNCS.draw_from_deck_to_hand(n)`.
    pub fn draw_n_to_hand(&mut self, n: usize) {
        for _ in 0..n.min(self.deck.len()) {
            self.draw_one_to_hand(true);
        }
    }

    /// `G.FUNCS.sort_hand_value` / `sort_hand_suit`: sets the hand's sort mode and sorts.
    pub fn sort_hand_by(&mut self, by_suit: bool) {
        self.hand_sort_suit = by_suit;
        self.sort_hand();
    }

    fn sort_hand(&mut self) {
        if self.hand_sort_suit {
            let mut h: Vec<PcId> = self.hand.iter().copied().collect();
            h.sort_by(|&a, &b| self.pc(b).get_nominal(true).partial_cmp(&self.pc(a).get_nominal(true)).unwrap());
            self.hand = h.into_iter().collect();
            return;
        }
        // CardArea:sort('desc'): by get_nominal(), descending.
        let mut h: Vec<PcId> = self.hand.iter().copied().collect();
        h.sort_by(|&a, &b| self.pc(b).get_nominal(false).partial_cmp(&self.pc(a).get_nominal(false)).unwrap());
        self.hand = h.into_iter().collect();
    }

    /// One `draw_card(G.deck, G.hand)` (from the deck's end), with
    /// `Blind:stay_flipped`.
    fn draw_one_to_hand(&mut self, sort: bool) {
        let Some(id) = self.deck.pop() else { return };
        let flipped = self.blind_stay_flipped(id);
        let c = self.pc_mut(id);
        if flipped {
            c.wheel_flipped = true;
            c.facing_back = true;
        } else {
            c.facing_back = false;
        }
        self.hand.push(id);
        if sort {
            self.sort_hand();
        }
    }

    /// `Blind:stay_flipped(G.hand, card)`.
    fn blind_stay_flipped(&mut self, id: PcId) -> bool {
        if self.blind.disabled {
            return false;
        }
        match self.blind.key {
            Some(B::bl_wheel) => {
                let s = self.rng.pseudoseed(b"wheel");
                self.rng.pseudorandom_seeded(s) < self.probabilities_normal / 7.0
            }
            Some(B::bl_house) => self.current_round.hands_played == 0.0 && self.current_round.discards_used == 0.0,
            Some(B::bl_mark) => self.is_face(id, true),
            Some(B::bl_fish) => self.blind.prepped,
            _ => false,
        }
    }

    /// DRAW_TO_HAND: draw up to the hand size, first-hand Jokers, then
    /// SELECTING_HAND and `Blind:drawn_to_hand()`.
    fn draw_to_hand(&mut self) {
        self.apply_tags_round_start();
        if self.hand_limit <= 0.0 && self.hand.is_empty() {
            self.run.state = GState::GameOver;
            return;
        }
        let mut space = (self.deck.len() as f64).min(self.hand_limit - self.hand.len() as f64);
        if self.blind.key == Some(B::bl_serpent)
            && !self.blind.disabled
            && (self.current_round.hands_played > 0.0 || self.current_round.discards_used > 0.0)
        {
            space = (self.deck.len() as f64).min(3.0);
        }
        for _ in 0..space.max(0.0) as usize {
            self.draw_one_to_hand(true);
        }
        if self.current_round.hands_played == 0.0 && self.current_round.discards_used == 0.0 && self.run.facing_blind {
            self.jokers_first_hand_drawn();
            for _ in 0..std::mem::take(&mut self.pending_certificates) {
                self.certificate_card();
            }
        }
        self.run.state = GState::SelectingHand;
        self.blind_drawn_to_hand();
        // update_selecting_hand: nothing left to draw or play ends the round.
        if self.hand.is_empty() && self.deck.is_empty() {
            self.end_round();
        }
    }

    /// `Blind:drawn_to_hand()`.
    fn blind_drawn_to_hand(&mut self) {
        if !self.blind.disabled && self.blind.key == Some(B::bl_final_bell) {
            let any = self.hand.iter().any(|&c| self.pc(c).forced_selection);
            if !any && !self.hand.is_empty() {
                let mut v: Vec<PcId> = self.hand.iter().copied().collect();
                v.sort_by_key(|&c| self.pc(c).sort_id);
                let seed = self.rng.pseudoseed(b"cerulean_bell");
                let i = self.rng.element_index(v.len(), seed);
                self.pc_mut(v[i]).forced_selection = true;
            }
        }
        if !self.blind.disabled && self.blind.key == Some(B::bl_final_heart) && self.blind.prepped && !self.jokers.is_empty() {
            let n = self.jokers.len();
            let mut cands: Vec<(u32, usize)> = vec![];
            for k in 0..n {
                if !self.jokers[k].debuff || n < 2 {
                    cands.push((self.jokers[k].sort_id, k));
                }
                self.set_joker_debuff(k, false);
            }
            if !cands.is_empty() {
                cands.sort();
                let seed = self.rng.pseudoseed(b"crimson_heart");
                let k = cands[self.rng.element_index(cands.len(), seed)].1;
                self.set_joker_debuff(k, true);
            }
        }
        self.blind.prepped = false;
    }

    /// The `play` action from SELECTING_HAND (hand positions).
    pub fn play_action(&mut self, positions: &[usize]) {
        self.play_hand(positions);
        // update_hand_played
        if self.chips - self.blind.chips >= 0.0 || self.current_round.hands_left < 1.0 {
            self.end_round();
        } else {
            self.draw_to_hand();
        }
    }

    /// The `discard` action.
    pub fn discard_action(&mut self, positions: &[usize]) {
        let mut pos: Vec<usize> = positions.to_vec();
        pos.sort_unstable();
        let ids: Vec<PcId> = pos.iter().map(|&p| self.hand[p]).collect();
        self.discard_cards(&ids, false);
        self.run_deferred();
        self.draw_to_hand();
    }

    /// `end_round()`, then ROUND_EVAL and `evaluate_round`.
    pub fn end_round(&mut self) {
        // `game_over = true; if chips - blind.chips >= 0 then game_over = false` (NaN stays over).
        let mut game_over = !(self.chips - self.blind.chips >= 0.0);
        let queued = self.jokers_end_of_round(game_over);
        if queued.saved {
            game_over = false;
        }
        let boss_type = self.blind.is_boss_type();
        if self.ante == self.run.win_ante && boss_type {
            self.run.won = true;
        }
        if game_over {
            // update_game_over pauses: the queued events never run.
            self.run.state = GState::GameOver;
            return;
        }
        game_over = false;
        let _ = game_over;
        self.run.unused_discards += self.current_round.discards_left;
        if boss_type {
            let mut name = crate::data::H::HighCard;
            let mut played = -1.0;
            for h in crate::data::pairs_order::HANDS {
                let v = self.hand_stats(h);
                if v.played > played || (v.played == played && 100.0 > h.proto().order) {
                    played = v.played;
                    name = h;
                }
            }
            self.current_round.most_played_poker_hand = name;
        }
        // Held cards: get_end_of_round_effect (Gold Card money, Blue Seal
        // planets) per repetition; Red Seal and Mime repeat it.
        let mut planets: Vec<C> = vec![];
        for i in 0..self.hand.len() {
            let id = self.hand[i];
            let mut reps = 1usize;
            let mut r = 0usize;
            while r < reps {
                let c = *self.pc(id);
                let mut any = false;
                let mut hd = 0.0;
                if !c.debuff {
                    if c.ability_h_dollars() > 0.0 {
                        hd = c.ability_h_dollars();
                        any = true;
                    }
                    if c.seal == Some(crate::card::SealKind::Blue)
                        && (self.consumeables.len() as f64) + self.consumeable_buffer < self.consumeable_limit
                    {
                        self.consumeable_buffer += 1.0;
                        if let Some(h) = self.last_hand_played {
                            let p = crate::data::pools::PLANET
                                .iter()
                                .copied()
                                .find(|p| p.proto().config.hand_type == Some(h.name()))
                                .unwrap();
                            planets.push(p);
                        }
                        any = true;
                    }
                }
                if r == 0 {
                    if let Some(x) = self.seal_repetition_pub(id) {
                        if any {
                            reps += x as usize;
                        }
                    }
                    for j in 0..self.jokers.len() {
                        let mut ctx = crate::scoring::Ctx::new(crate::scoring::Kind::Repetition, crate::scoring::Area::Hand);
                        ctx.other_card = Some(id);
                        ctx.card_effects_any = any;
                        if let Some(e) = self.calculate_joker(crate::scoring::Owner::Joker(j), &mut ctx) {
                            reps += e.repetitions.unwrap_or(0.0) as usize;
                        }
                    }
                }
                if hd > 0.0 {
                    self.dollars += hd;
                }
                r += 1;
            }
        }
        self.run_eor_queued(queued);
        for p in planets {
            let mut card = self.create_card(Set::Planet, crate::pools::Dest::Consumeables, false, None, false, Some(p), "blusl");
            self.add_to_deck(&mut card, false);
            self.consumeables.push(card);
            self.consumeable_buffer = 0.0;
        }
        // draw_from_hand_to_discard
        while !self.hand.is_empty() {
            let id = self.hand.remove(0);
            self.discard.push(id);
        }
        if boss_type {
            self.ante += 1.0;
        }
        // draw_from_discard_to_deck: discard pile goes on top of the deck's front.
        let mut d: Vec<PcId> = self.discard.drain(..).collect();
        d.extend(self.deck.iter().copied());
        self.deck = d.into_iter().collect();
        for k in 0..self.deck.len() {
            let id = self.deck[k];
            self.pc_mut(id).facing_back = false;
        }
        self.run.state = GState::RoundEval;
        match self.run.rr_blind {
            Some(B::bl_small) => self.run.blind_states[0] = BStatus::Defeated,
            Some(B::bl_big) => self.run.blind_states[1] = BStatus::Defeated,
            _ => {
                self.run.voucher = Some(self.get_next_voucher_key(false));
                self.run.blind_states[2] = BStatus::Defeated;
                for c in self.pcards.iter_mut() {
                    c.played_this_ante = false;
                }
            }
        }
        if let Some(t) = self.run.temp_handsize.take() {
            self.change_hand_size(-t);
        }
        if self.run.temp_reroll_cost.take().is_some() {
            self.calculate_reroll_cost(true);
        }
        self.reset_idol_card();
        self.reset_mail_rank();
        self.reset_ancient_card(false);
        self.reset_castle_card();
        for c in self.pcards.iter_mut() {
            c.forced_selection = false;
        }
        self.run.facing_blind = false;
        self.evaluate_round();
    }

    /// `G.FUNCS.evaluate_round()` and the blind's defeat.
    fn evaluate_round(&mut self) {
        let mut dollars = 0.0;
        if self.chips - self.blind.chips >= 0.0 {
            dollars += self.blind.dollars;
        }
        if self.current_round.hands_left > 0.0 {
            dollars += self.current_round.hands_left * self.modifiers.money_per_hand.unwrap_or(1.0);
        }
        if self.current_round.discards_left > 0.0 {
            if let Some(m) = self.modifiers.money_per_discard {
                dollars += self.current_round.discards_left * m;
            }
        }
        for j in 0..self.jokers.len() {
            if let Some(d) = self.dollar_bonus(j) {
                dollars += d;
            }
        }
        dollars += self.apply_tags_eval();
        self.run.tags.retain(|t| !t.triggered);
        if self.dollars >= 5.0 && !self.modifiers.no_interest {
            dollars += self.run.interest_amount * (self.dollars / 5.0).floor().min(self.run.interest_cap / 5.0);
        }
        self.current_round.dollars = dollars;
        // Anaglyph Deck: a Double Tag after a Boss (an event after the tag pass).
        if self.back == C::b_anaglyph && self.run.last_blind_boss {
            self.add_new_tag(crate::data::T::tag_double);
            self.rng.math.random();
            self.rng.math.random();
        }
        // Blind:defeat(): Jokers face up, The Manacle gives the hand size back; set_blind(nil).
        for j in self.jokers.iter_mut() {
            j.facing_back = false;
        }
        if self.blind.key == Some(B::bl_manacle) && !self.blind.disabled {
            self.change_hand_size(1.0);
        }
        self.set_blind(None);
    }

    /// `G.FUNCS.cash_out` and the shop it opens.
    pub fn cash_out(&mut self) {
        let key = self.ante_key_pub("cashout");
        self.shuffle_deck(&key);
        self.run.jokers_purchased = 0.0;
        self.current_round.discards_left = (self.run.rr_discards + self.run.bonus_discards).max(0.0);
        self.current_round.hands_left = (self.round_resets_hands + self.run.bonus_next_hands).max(1.0);
        self.run.state = GState::Shop;
        self.run.shop_free = false;
        self.run.shop_d6ed = false;
        if self.run.blind_states[2] == BStatus::Defeated {
            self.run.blind_ante = self.ante;
            self.run.blind_tags[0] = Some(self.get_next_tag_key(""));
            self.run.blind_tags[1] = Some(self.get_next_tag_key(""));
        }
        self.reset_blinds();
        // Queued: ease_dollars, previous_round, ease_chips(0).
        self.dollars += self.current_round.dollars;
        self.run.previous_round_dollars = self.dollars;
        self.chips = 0.0;
        self.open_shop();
    }

    pub fn open_shop_pub(&mut self) {
        self.open_shop();
    }

    /// `Game:update_shop` for a fresh shop.
    fn open_shop(&mut self) {
        // shop_start: D6 Tag
        for i in 0..self.run.tags.len() {
            let t = self.run.tags[i];
            if !t.triggered && t.key == crate::data::T::tag_d_six && !self.run.shop_d6ed {
                self.run.shop_d6ed = true;
                self.run.tags[i].triggered = true;
                self.run.temp_reroll_cost = Some(0.0);
                self.calculate_reroll_cost(true);
            }
        }
        let n = self.run.shop_joker_max as usize - self.shop_jokers.len().min(self.run.shop_joker_max as usize);
        for _ in 0..n {
            let c = self.create_card_for_shop();
            self.shop_jokers.push(c);
            let i = self.shop_jokers.len() - 1;
            self.apply_tags_store_joker_modify(i);
        }
        if let Some(v) = self.run.voucher {
            let c = self.new_shop_card(v);
            self.shop_vouchers.push(c);
        }
        for i in 0..2 {
            if self.run.used_packs[i].is_none() {
                self.run.used_packs[i] = Some(Some(self.get_pack("shop_pack")));
            }
            if let Some(Some(p)) = self.run.used_packs[i] {
                let mut c = self.new_shop_card(p);
                c.booster_pos = Some(i);
                self.shop_booster.push(c);
            }
        }
        // voucher_add: Voucher Tag
        for i in 0..self.run.tags.len() {
            let t = self.run.tags[i];
            if !t.triggered && t.key == crate::data::T::tag_voucher {
                self.run.tags[i].triggered = true;
                let v = self.get_next_voucher_key(true);
                let c = self.new_shop_card(v);
                self.shop_vouchers.push(c);
            }
        }
        // shop_final_pass: Coupon Tag
        for i in 0..self.run.tags.len() {
            let t = self.run.tags[i];
            if !t.triggered && t.key == crate::data::T::tag_coupon && !self.run.shop_free {
                self.run.shop_free = true;
                self.run.tags[i].triggered = true;
                for k in 0..self.shop_jokers.len() {
                    let mut c = self.shop_jokers[k];
                    c.ability.couponed = true;
                    self.set_cost_in_shop(&mut c);
                    self.shop_jokers[k] = c;
                }
                for k in 0..self.shop_booster.len() {
                    let mut c = self.shop_booster[k];
                    c.ability.couponed = true;
                    self.set_cost_in_shop(&mut c);
                    self.shop_booster[k] = c;
                }
            }
        }
        self.run.tags.retain(|t| !t.triggered);
    }

    pub fn apply_tags_store_joker_modify_pub(&mut self, i: usize) {
        self.apply_tags_store_joker_modify(i)
    }

    /// `store_joker_modify` over the tags for shop Joker `i` (first that applies).
    fn apply_tags_store_joker_modify(&mut self, i: usize) {
        use crate::card::Edition;
        use crate::data::T;
        for k in 0..self.run.tags.len() {
            let t = self.run.tags[k];
            if t.triggered {
                continue;
            }
            let ed = match t.key {
                T::tag_foil => Edition::Foil,
                T::tag_holo => Edition::Holo,
                T::tag_polychrome => Edition::Polychrome,
                T::tag_negative => Edition::Negative,
                _ => continue,
            };
            let mut c = self.shop_jokers[i];
            if c.edition != Edition::None || !c.is_joker() {
                continue;
            }
            self.run.tags[k].triggered = true;
            c.edition = ed;
            c.ability.couponed = true;
            self.set_cost_in_shop(&mut c);
            self.shop_jokers[i] = c;
            return;
        }
    }

    /// `Card:set_cost()` for a card in a shop area (couponed is free).
    pub fn set_cost_in_shop(&self, c: &mut Card) {
        self.set_cost_shop(c);
        if c.ability.couponed {
            c.cost = 0.0;
        }
    }

    /// `Card(...)` for a shop item: init, used_jokers, cost.
    fn new_shop_card(&mut self, center: C) -> Card {
        let mut c = self.new_card(center);
        self.mark_used(center);
        self.set_cost_shop(&mut c);
        c
    }

    /// `Card:set_cost()` with the run's inflation and discount.
    pub fn set_cost_shop(&self, c: &mut Card) {
        use crate::card::Edition;
        c.extra_cost = 0.0 + self.run.inflation;
        c.extra_cost += match c.edition {
            Edition::Holo => 3.0,
            Edition::Foil => 2.0,
            Edition::Polychrome | Edition::Negative => 5.0,
            Edition::None => 0.0,
        };
        c.cost = ((c.base_cost + c.extra_cost + 0.5) * (100.0 - self.run.discount_percent) / 100.0).floor().max(1.0);
        let set = c.center.proto().set;
        let celestial = set == Set::Booster && c.center.proto().name.map_or(false, |n| n.contains("Celestial"));
        if (set == Set::Planet || celestial) && self.has_joker(C::j_astronomer) {
            c.cost = 0.0;
        }
        if c.ability.rental {
            c.cost = 1.0;
        }
        c.sell_cost = (c.cost / 2.0).floor().max(1.0) + c.ability.extra_value;
    }

    /// `get_pack(key, type)`.
    pub fn get_pack(&mut self, key: &str) -> C {
        if !self.run.first_shop_buffoon {
            self.run.first_shop_buffoon = true;
            // math.random(1, 2): unseeded, not comparable with the game.
            let k = self.rng.math.random2(1.0, 2.0);
            return if k == 1.0 { C::p_buffoon_normal_1 } else { C::p_buffoon_normal_2 };
        }
        let pool = crate::data::pools::BOOSTER;
        let mut cume = 0.0;
        for v in pool {
            cume += v.proto().weight.unwrap_or(1.0);
        }
        let mut k = String::from(key);
        crate::rng::push_lua_number(&mut k, self.ante);
        let poll = self.rng.pseudorandom(k.as_bytes()) * cume;
        let mut it = 0.0;
        for v in pool {
            let w = v.proto().weight.unwrap_or(1.0);
            it += w;
            if it >= poll && it - w <= poll {
                return v;
            }
        }
        unreachable!()
    }

    /// `G.FUNCS.toggle_shop`: leave the shop for the next blind select.
    pub fn next_round(&mut self) {
        // ending_shop: Perkeo (and copies) duplicate a random consumable as Negative.
        for k in 0..self.jokers.len() {
            if self.jokers[k].debuff {
                continue;
            }
            let actor = self.copy_target(k);
            if self.jokers[actor].center == C::j_perkeo && !self.consumeables.is_empty() {
                let mut v: Vec<(u32, usize)> = (0..self.consumeables.len()).map(|i| (self.consumeables[i].sort_id, i)).collect();
                v.sort();
                let seed = self.rng.pseudoseed(b"perkeo");
                let i = v[self.rng.element_index(v.len(), seed)].1;
                let src = self.consumeables[i];
                let mut c = self.copy_other_card(&src, false);
                c.edition = crate::card::Edition::Negative;
                self.set_cost_shop(&mut c);
                self.add_to_deck(&mut c, false);
                self.consumeables.push(c);
            }
        }
        // The shop's cards are removed (Card:remove each).
        let gone: Vec<C> = self.shop_jokers.iter().chain(self.shop_vouchers.iter()).chain(self.shop_booster.iter()).map(|c| c.center).collect();
        self.shop_jokers.clear();
        self.shop_vouchers.clear();
        self.shop_booster.clear();
        for c in gone {
            self.unmark_used(c);
        }
        self.enter_blind_select();
    }
}
