//! Joker contexts outside scoring (card.lua `calculate_joker`:
//! setting_blind, first_hand_drawn, end_of_round, selling_self,
//! selling_card, reroll_shop, ending_shop), `calculate_dollar_bonus`,
//! `Card:update` values, and `Blind:disable`.

use crate::card::Edition;
use crate::data::{Set, B, C};
use crate::game::Game;
use crate::pools::Dest;

/// Events queued by end_round's Joker loop.
pub struct EorQueued {
    pub saved: bool,
    rent: f64,
    size_events: Vec<f64>,
    remove: Vec<u32>,
    held: crate::game::EorHeld,
}

impl Game {
    /// `ease_discard(mod)`: clamped at zero.
    pub fn ease_discard(&mut self, m: f64) {
        let dl = self.current_round.discards_left;
        if dl.max(m).abs() == 0.0 {
            return;
        }
        let m = (-dl).max(m);
        self.current_round.discards_left = dl + m;
    }

    /// Index of the Joker with this sort_id.
    pub fn joker_by_sort(&self, sort_id: u32) -> Option<usize> {
        self.jokers.iter().position(|j| j.sort_id == sort_id)
    }

    /// Destroy a Joker (`start_dissolve` -> `Card:remove`).
    pub fn destroy_joker(&mut self, sort_id: u32) {
        if let Some(i) = self.joker_by_sort(sort_id) {
            let mut c = self.jokers.remove(i);
            self.remove_from_deck(&mut c, false);
            if c.ability.queue_negative_removal {
                self.joker_limit -= 1.0;
            }
            self.unmark_used(c.center);
        }
    }

    /// `setting_blind` for every Joker, in order (new_round), plus the events
    /// it queues that run before the deck's 'nr' shuffle. Returns work that
    /// runs after the shuffle (Cartomancer's inner event).
    pub fn jokers_setting_blind(&mut self) -> u32 {
        let boss = self.blind.boss;
        let mut after_shuffle_tarots = 0;
        let mut riff: Vec<usize> = vec![];
        let n_jokers = self.jokers.len();
        let mut i = 0;
        while i < n_jokers {
            let me = self.jokers[i];
            if me.debuff || me.getting_sliced {
                i += 1;
                continue;
            }
            let mut targets: Vec<usize> = vec![i];
            // Blueprint/Brainstorm copy the setting_blind effects of their target.
            let mut bp_depth = 0;
            let mut t = i;
            loop {
                let c = self.jokers[t].center;
                let next = match c {
                    C::j_blueprint => if t + 1 < self.jokers.len() { Some(t + 1) } else { None },
                    C::j_brainstorm => Some(0),
                    _ => None,
                };
                match next {
                    Some(n) if n != t && !self.jokers[n].debuff && bp_depth <= self.jokers.len() => {
                        bp_depth += 1;
                        targets.push(n);
                        t = n;
                    }
                    _ => break,
                }
            }
            let actor = *targets.last().unwrap();
            let blueprint = actor != i;
            let a = self.jokers[actor];
            match a.center {
                C::j_chicot if !blueprint && boss => {
                    // Nested events: runs after the shuffle; disable has no RNG.
                    self.run.pending_chicot = true;
                }
                C::j_madness if !blueprint && !boss => {
                    let e = a.ability.extra_n();
                    self.jokers[actor].ability.x_mult += e;
                    let mut cands: Vec<(u32, usize)> = (0..self.jokers.len())
                        .filter(|&k| k != actor && !self.jokers[k].ability.eternal && !self.jokers[k].getting_sliced)
                        .map(|k| (self.jokers[k].sort_id, k))
                        .collect();
                    cands.sort();
                    if !cands.is_empty() {
                        let seed = self.rng.pseudoseed(b"madness");
                        let k = self.rng.element_index(cands.len(), seed);
                        if !self.jokers[i].getting_sliced {
                            let victim = cands[k].1;
                            self.jokers[victim].getting_sliced = true;
                        }
                    }
                }
                C::j_burglar if !self.jokers[i].getting_sliced => {
                    let dl = self.current_round.discards_left;
                    self.ease_discard(-dl);
                    self.current_round.hands_left += a.ability.extra_n();
                }
                C::j_riff_raff
                    if !self.jokers[i].getting_sliced && (self.jokers.len() as f64) + self.joker_buffer < self.joker_limit =>
                {
                    let n = 2f64.min(self.joker_limit - (self.jokers.len() as f64 + self.joker_buffer));
                    self.joker_buffer += n;
                    riff.push(n as usize);
                }
                C::j_cartomancer
                    if !self.jokers[i].getting_sliced
                        && (self.consumeables.len() as f64) + self.consumeable_buffer < self.consumeable_limit =>
                {
                    self.consumeable_buffer += 1.0;
                    after_shuffle_tarots += 1;
                }
                C::j_ceremonial if !blueprint => {
                    if i + 1 < self.jokers.len()
                        && !self.jokers[i].getting_sliced
                        && !self.jokers[i + 1].ability.eternal
                        && !self.jokers[i + 1].getting_sliced
                    {
                        self.jokers[i + 1].getting_sliced = true;
                        self.joker_buffer -= 1.0;
                        let sell = self.jokers[i + 1].sell_cost;
                        self.jokers[i].ability.mult += sell * 2.0;
                    }
                }
                C::j_marble if !self.jokers[i].getting_sliced => {
                    riff.push(usize::MAX); // Marble's event, in queue order with Riff-raff's
                    self.playing_card_joker_effects(1);
                }
                _ => {}
            }
            i += 1;
        }
        // Riff-raff's events create its Jokers; sliced Jokers finish dissolving later.
        for n in riff {
            if n == usize::MAX {
                self.marble_stone_card();
                continue;
            }
            for _ in 0..n {
                let c = self.create_card(Set::Joker, Dest::Jokers, false, Some(0.0), false, None, "rif");
                self.add_joker_to_deck(c);
                self.joker_buffer = 0.0;
            }
        }
        if self.jokers.iter().any(|j| j.getting_sliced) {
            self.joker_buffer = 0.0;
        }
        let sliced: Vec<u32> = self.jokers.iter().filter(|j| j.getting_sliced).map(|j| j.sort_id).collect();
        for s in sliced {
            self.destroy_joker(s);
        }
        after_shuffle_tarots
    }

    /// Marble Joker's event: a Stone card with a random front, into the deck's front.
    fn marble_stone_card(&mut self) {
        let (suit, rank) = self.random_front(b"marb_fr");
        let id = self.new_playing_card(suit, rank, C::m_stone);
        self.deck.insert(0, id);
        // Not debuffed until the next recompute.
    }

    /// `pseudorandom_element(G.P_CARDS, pseudoseed(key))`: keys sorted bytewise.
    pub fn random_front(&mut self, key: &[u8]) -> (crate::card::Suit, crate::card::Rank) {
        let mut keys: Vec<(String, crate::card::Suit, crate::card::Rank)> = vec![];
        for s in crate::card::Suit::ALL {
            for r in crate::card::Rank::ALL {
                keys.push((format!("{}_{}", s.letter(), r.letter()), s, r));
            }
        }
        keys.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
        let seed = self.rng.pseudoseed(key);
        let k = self.rng.element_index(keys.len(), seed);
        (keys[k].1, keys[k].2)
    }

    /// Tarots queued by Cartomancer, created after the deck shuffle.
    pub fn create_queued_tarots(&mut self, n: u32, key_append: &'static str) {
        for _ in 0..n {
            let c = self.create_card(Set::Tarot, Dest::Consumeables, false, None, false, None, key_append);
            let mut c = c;
            self.add_to_deck(&mut c, false);
            self.consumeables.push(c);
            self.consumeable_buffer = 0.0;
        }
    }

    /// `first_hand_drawn` (Certificate).
    pub fn jokers_first_hand_drawn(&mut self) {
        for j in 0..self.jokers.len() {
            let c = self.jokers[j];
            if c.debuff {
                continue;
            }
            let actor = self.copy_target(j);
            if self.jokers[actor].center == C::j_certificate {
                // playing_card_joker_effects now, the card in an event.
                self.playing_card_joker_effects(1);
                self.pending_certificates += 1;
            }
        }
    }

    /// Certificate's event: a base card with a random front and seal into the hand.
    pub fn certificate_card(&mut self) {
        let (suit, rank) = self.random_front(b"cert_fr");
        let id = self.new_playing_card(suit, rank, C::c_base);
        self.hand.push(id);
        let s = self.rng.pseudoseed(b"certsl");
        let t = self.rng.pseudorandom_seeded(s);
        use crate::card::SealKind;
        self.pc_mut(id).seal = Some(if t > 0.75 {
            SealKind::Red
        } else if t > 0.5 {
            SealKind::Blue
        } else if t > 0.25 {
            SealKind::Gold
        } else {
            SealKind::Purple
        });
        self.debuff_card(id);
        self.sort_hand_pub();
    }

    /// `copy_card(other)` for a Joker or consumable (`strip_edition` drops it).
    pub fn copy_other_card(&mut self, src: &crate::card::Card, strip_edition: bool) -> crate::card::Card {
        // Card(..., c_base) marks c_base; set_ability(center) marks the center.
        self.mark_used(C::c_base);
        let mut c = self.new_card(src.center);
        self.mark_used(src.center);
        let sort = c.sort_id;
        let node = c.node_id;
        c.ability = src.ability;
        c.sort_id = sort;
        c.node_id = node;
        c.edition = if strip_edition { Edition::None } else { src.edition };
        c.debuff = src.debuff;
        c.pinned = src.pinned;
        self.set_cost_shop(&mut c);
        c
    }

    /// `Card:set_debuff(should_debuff)` for Joker `j`.
    pub fn set_joker_debuff(&mut self, j: usize, d: bool) {
        let mut c = self.jokers[j];
        if c.ability.perishable && c.ability.perish_tally <= 0.0 {
            if !c.debuff {
                c.debuff = true;
                self.remove_from_deck(&mut c, true);
            }
            self.jokers[j] = c;
            return;
        }
        if d != c.debuff {
            if d {
                self.remove_from_deck(&mut c, true);
            } else {
                self.add_to_deck(&mut c, true);
            }
            c.debuff = d;
        }
        self.jokers[j] = c;
    }

    /// The Joker whose effect `j` uses (Blueprint/Brainstorm chains).
    pub fn copy_target(&self, j: usize) -> usize {
        let mut t = j;
        for _ in 0..=self.jokers.len() {
            let next = match self.jokers[t].center {
                C::j_blueprint => if t + 1 < self.jokers.len() { Some(t + 1) } else { None },
                C::j_brainstorm => Some(0),
                _ => None,
            };
            match next {
                Some(n) if n != t && !self.jokers[n].debuff => t = n,
                _ => return t,
            }
        }
        t
    }

    /// `end_of_round` Joker effects (end_round). Returns true if Mr. Bones saved the run.
    /// `end_round`'s Joker loop. Effects and perishable ticks happen now; what
    /// the game queues as events (rent, hand-size changes, removals,
    /// remove_from_deck's events) is returned for `run_eor_queued`.
    pub fn jokers_end_of_round(&mut self, game_over: bool) -> EorQueued {
        let mut saved = false;
        let mut remove: Vec<u32> = vec![];
        let mut size_events: Vec<f64> = vec![];
        let mut rent = 0.0;
        self.eor_hold = Some(Default::default());
        for j in 0..self.jokers.len() {
            if !self.jokers[j].debuff {
                self.joker_end_of_round_effect(j, game_over, &mut saved, &mut remove, &mut size_events);
            }
            // calculate_rental (an ease_dollars event) and calculate_perishable (now),
            // for every Joker, debuffed or not.
            if self.jokers[j].ability.rental {
                rent += 3.0;
            }
            let a = self.jokers[j].ability;
            if a.perishable && a.perish_tally > 0.0 {
                if a.perish_tally == 1.0 {
                    self.jokers[j].ability.perish_tally = 0.0;
                    self.set_joker_debuff(j, true);
                } else {
                    self.jokers[j].ability.perish_tally -= 1.0;
                }
            }
        }
        let held = self.eor_hold.take().unwrap();
        EorQueued { saved, rent, size_events, remove, held }
    }

    /// Run the events end_round's Joker loop queued (they follow the held-card loop).
    pub fn run_eor_queued(&mut self, q: EorQueued) {
        self.dollars += -q.rent;
        for d in q.size_events {
            self.change_hand_size(d);
        }
        for s in q.remove {
            self.destroy_joker(s);
        }
        if q.held.discards != 0.0 {
            self.ease_discard(q.held.discards);
        }
        if q.held.redebuff {
            // set_blind(nil, true): playing-card debuffs re-evaluated.
            for k in 0..self.playing_cards.len() {
                let id = self.playing_cards[k];
                self.debuff_card(id);
            }
        }
        if q.held.recost {
            self.pending_recost = true;
        }
    }

    fn joker_end_of_round_effect(&mut self, j: usize, game_over: bool, saved: &mut bool, remove: &mut Vec<u32>, size_events: &mut Vec<f64>) {
        {
            let c = self.jokers[j].center;
            let a = self.jokers[j].ability;
            let boss = self.blind.boss;
            match c {
                C::j_campfire if boss && a.x_mult > 1.0 => self.jokers[j].ability.x_mult = 1.0,
                C::j_rocket if boss => {
                    let t = self.jokers[j].ability.ext_mut();
                    t.dollars = crate::data::Of64::some(t.dollars.unwrap() + t.increase.unwrap());
                }
                C::j_turtle_bean => {
                    let t = *a.ext();
                    if t.h_size.unwrap() - t.h_mod.unwrap() <= 0.0 {
                        remove.push(self.jokers[j].sort_id);
                    } else {
                        self.jokers[j].ability.ext_mut().h_size = crate::data::Of64::some(t.h_size.unwrap() - t.h_mod.unwrap());
                        // CardArea:change_size is an event.
                        size_events.push(-t.h_mod.unwrap());
                    }
                }
                C::j_invisible => self.jokers[j].ability.invis_rounds += 1.0,
                C::j_popcorn => {
                    if a.mult - a.extra_n() <= 0.0 {
                        remove.push(self.jokers[j].sort_id);
                    } else {
                        self.jokers[j].ability.mult -= a.extra_n();
                    }
                }
                C::j_todo_list => {
                    // Visible hands other than the current one; one draw.
                    let old = a.to_do_poker_hand;
                    let hands: Vec<crate::data::H> = crate::data::pairs_order::HANDS
                        .iter()
                        .copied()
                        .filter(|&h| self.hand_stats(h).visible && Some(h) != old)
                        .collect();
                    let seed = self.rng.pseudoseed(b"to_do");
                    let k = self.rng.element_index(hands.len(), seed);
                    self.jokers[j].ability.to_do_poker_hand = Some(hands[k]);
                }
                C::j_egg => {
                    self.jokers[j].ability.extra_value += a.extra_n();
                    let mut cc = self.jokers[j];
                    self.set_cost_shop(&mut cc);
                    self.jokers[j] = cc;
                }
                C::j_gift => {
                    let e = a.extra_n();
                    for k in 0..self.jokers.len() {
                        let mut cc = self.jokers[k];
                        cc.ability.extra_value += e;
                        self.set_cost_shop(&mut cc);
                        self.jokers[k] = cc;
                    }
                    for k in 0..self.consumeables.len() {
                        let mut cc = self.consumeables[k];
                        cc.ability.extra_value += e;
                        self.set_cost_shop(&mut cc);
                        self.consumeables[k] = cc;
                    }
                }
                C::j_hit_the_road if a.x_mult > 1.0 => self.jokers[j].ability.x_mult = 1.0,
                C::j_gros_michel | C::j_cavendish => {
                    let key: &[u8] = if c == C::j_cavendish { b"cavendish" } else { b"gros_michel" };
                    if self.chance(key, self.probabilities_normal / a.ext().odds.unwrap()) {
                        remove.push(self.jokers[j].sort_id);
                        if c == C::j_gros_michel {
                            self.run.gros_michel_extinct = true;
                        }
                    }
                }
                C::j_mr_bones if game_over && self.chips / self.blind.chips >= 0.25 => {
                    *saved = true;
                    remove.push(self.jokers[j].sort_id);
                }
                _ => {}
            }
            // Blueprint/Brainstorm: only Mime's held-card repetition copies here.
        }
    }

    /// `Card:calculate_dollar_bonus()` for Joker `j`.
    pub fn dollar_bonus(&self, j: usize) -> Option<f64> {
        let c = &self.jokers[j];
        if c.debuff {
            return None;
        }
        let a = c.ability;
        match c.center {
            C::j_golden => Some(a.extra_n()),
            C::j_cloud_9 if a.nine_tally > 0.0 => Some(a.extra_n() * a.nine_tally),
            C::j_rocket => Some(a.ext().dollars.unwrap()),
            C::j_satellite => {
                let n = self.run.planets_used as f64;
                if n == 0.0 {
                    None
                } else {
                    Some(a.extra_n() * n)
                }
            }
            C::j_delayed_grat if self.current_round.discards_used == 0.0 && self.current_round.discards_left > 0.0 => {
                Some(self.current_round.discards_left * a.extra_n())
            }
            _ => None,
        }
    }

    /// `Blind:disable()`.
    pub fn disable_blind_now(&mut self) {
        self.blind.disabled = true;
        for j in self.jokers.iter_mut() {
            j.facing_back = false;
        }
        match self.blind.key {
            Some(B::bl_water) => {
                let s = self.blind.discards_sub;
                self.ease_discard(s);
            }
            Some(B::bl_wheel) | Some(B::bl_house) | Some(B::bl_mark) | Some(B::bl_fish) => {
                for k in 0..self.hand.len() {
                    let id = self.hand[k];
                    self.pc_mut(id).facing_back = false;
                }
                for c in self.pcards.iter_mut() {
                    c.wheel_flipped = false;
                }
            }
            Some(B::bl_needle) => self.current_round.hands_left += self.blind.hands_sub,
            Some(B::bl_wall) => self.blind.chips /= 2.0,
            Some(B::bl_final_bell) => {
                for c in self.pcards.iter_mut() {
                    c.forced_selection = false;
                }
            }
            Some(B::bl_manacle) => {
                self.change_hand_size(1.0);
                // G.FUNCS.draw_from_deck_to_hand(1)
                if self.run.state == crate::run::GState::SelectingHand {
                    self.draw_n_to_hand(1);
                }
            }
            Some(B::bl_final_vessel) => self.blind.chips /= 3.0,
            _ => {}
        }
        for k in 0..self.playing_cards.len() {
            let id = self.playing_cards[k];
            self.debuff_card(id);
        }
        for j in 0..self.jokers.len() {
            // debuff_card on Jokers (now disabled): set_debuff(false).
            self.set_joker_debuff(j, false);
        }
        if self.blind.boss && self.chips - self.blind.chips >= 0.0 && self.run.state == crate::run::GState::SelectingHand {
            self.end_round();
        }
    }

    /// `Card:update` values for every card (every frame).
    pub fn update_all(&mut self) {
        self.update_cards();
    }

    /// Selling Joker `j` (`Card:sell_card` + `G.FUNCS.sell_card`).
    pub fn sell_joker(&mut self, j: usize) {
        let c = self.jokers[j];
        if !c.debuff {
            let actor = self.copy_target(j);
            let a = self.jokers[actor];
            let bp = actor != j;
            match a.center {
                C::j_luchador => {
                    if self.blind.key.is_some() && !self.blind.disabled && self.blind.is_boss_type() {
                        self.disable_blind_now();
                    }
                }
                C::j_diet_cola => self.pending_double_tags += 1,
                C::j_invisible if !bp && a.ability.invis_rounds >= a.ability.extra_n() => {
                    let mut others: Vec<(u32, usize)> =
                        (0..self.jokers.len()).filter(|&k| k != j).map(|k| (self.jokers[k].sort_id, k)).collect();
                    if !others.is_empty() && (self.jokers.len() as f64) <= self.joker_limit {
                        others.sort();
                        let seed = self.rng.pseudoseed(b"invisible");
                        let k = others[self.rng.element_index(others.len(), seed)].1;
                        let src = self.jokers[k];
                        let mut c = self.copy_other_card(&src, src.edition == Edition::Negative);
                        if c.center == C::j_invisible {
                            c.ability.invis_rounds = 0.0;
                        }
                        self.add_joker_to_deck(c);
                    }
                }
                _ => {}
            }
        }
        for k in 0..self.jokers.len() {
            if k != j && !self.jokers[k].debuff && self.jokers[k].center == C::j_campfire {
                let e = self.jokers[k].ability.extra_n();
                self.jokers[k].ability.x_mult += e;
            }
        }
        let sell = self.jokers[j].sell_cost;
        let sort = self.jokers[j].sort_id;
        // Events: Diet Cola's Double Tag, then ease_dollars + dissolve.
        for _ in 0..std::mem::take(&mut self.pending_double_tags) {
            self.add_new_tag(crate::data::T::tag_double);
        }
        self.dollars += sell;
        if self.blind.key == Some(B::bl_final_leaf) && c.is_joker() && !self.blind.disabled {
            self.disable_blind_now();
        }
        self.destroy_joker(sort);
    }

    /// Edition for cards created by Jokers (e.g. Riff-raff) handled in create_card.
    pub fn _edition_noop(&self) -> Edition {
        Edition::None
    }
}
