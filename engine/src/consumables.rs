//! Tarot and Spectral cards (`Card:use_consumeable`, `can_use_consumeable`,
//! `check_use`) and the `use` / `buy_and_use` actions.
//!
//! `targets` are hand positions in the order they were highlighted
//! (`G.hand.highlighted`).

use crate::card::{Card, Edition, Rank, SealKind, Suit};
use crate::data::{Set, C};
use crate::game::{Game, PcId};
use crate::pools::Dest;
use crate::run::GState;

impl Game {
    /// Jokers with no edition (`eligible_strength_jokers`, `eligible_editionless_jokers`).
    fn editionless_jokers(&self) -> Vec<usize> {
        (0..self.jokers.len()).filter(|&k| self.jokers[k].is_joker() && self.jokers[k].edition == Edition::None).collect()
    }

    /// `Card:can_use_consumeable()` with `n_targets` highlighted.
    pub fn can_use_consumeable(&self, c: &Card, n_targets: usize, in_consumeables: bool) -> bool {
        let p = c.center.proto();
        let cfg = &p.config;
        if c.center == C::c_hermit || cfg.hand_type.is_some() || c.center == C::c_temperance || c.center == C::c_black_hole {
            return true;
        }
        if c.center == C::c_wheel_of_fortune && !self.editionless_jokers().is_empty() {
            return true;
        }
        if c.center == C::c_ankh && self.jokers.iter().any(|j| j.is_joker()) && self.joker_limit > 1.0 {
            return true;
        }
        if c.center == C::c_aura && n_targets == 1 && self.hand_targets_editionless_first {
            return true;
        }
        if (c.center == C::c_ectoplasm || c.center == C::c_hex) && !self.editionless_jokers().is_empty() {
            return true;
        }
        if (c.center == C::c_emperor || c.center == C::c_high_priestess)
            && ((self.consumeables.len() as f64) < self.consumeable_limit || in_consumeables)
        {
            return true;
        }
        if c.center == C::c_fool
            && ((self.consumeables.len() as f64) < self.consumeable_limit || in_consumeables)
            && self.run.last_tarot_planet.map_or(false, |l| l != C::c_fool)
        {
            return true;
        }
        if matches!(c.center, C::c_judgement | C::c_soul | C::c_wraith) {
            return (self.jokers.len() as f64) < self.joker_limit;
        }
        let st = self.run.state;
        if matches!(st, GState::SelectingHand | GState::TarotPack | GState::SpectralPack | GState::PlanetPack) {
            if let Some(mx) = cfg.max_highlighted {
                let mod_num = mx.min(5.0);
                if mod_num >= n_targets as f64 && n_targets as f64 >= cfg.min_highlighted.unwrap_or(1.0) {
                    return true;
                }
            }
            if matches!(c.center, C::c_familiar | C::c_grim | C::c_incantation | C::c_immolate | C::c_sigil | C::c_ouija)
                && self.hand.len() > 1
            {
                return true;
            }
        }
        false
    }

    /// `Card:check_use()`: Ankh needs a free Joker slot.
    pub fn check_use(&self, c: &Card) -> bool {
        c.center == C::c_ankh && (self.jokers.len() as f64) >= self.joker_limit
    }

    /// The `use` action for consumable `i`.
    pub fn use_from_consumeables(&mut self, i: usize, targets: &[usize]) {
        let mut c = self.consumeables.remove(i);
        self.use_consumeable(c, targets);
        // The card dissolves afterwards (Card:remove -> remove_from_deck).
        self.remove_from_deck(&mut c, false);
        self.unmark_used(c.center);
    }

    /// `set_base(P_CARDS[...])` on a playing card (suit/rank change) + debuff_card.
    fn set_base(&mut self, id: PcId, suit: Suit, rank: Rank) {
        let c = self.pc_mut(id);
        c.suit = suit;
        c.rank = rank;
        self.debuff_card(id);
    }

    /// Remove a playing card from the game (shatter / dissolve).
    fn destroy_playing_card(&mut self, id: PcId) {
        if self.pc(id).center == C::m_glass {
            self.pc_mut(id).shattered = true;
        }
        let center = self.pc(id).center;
        self.remove_playing_card(id);
        self.unmark_used(center);
    }

    /// `remove_playing_cards` for the Jokers (Caino, Glass Joker).
    fn jokers_removed_cards(&mut self, removed: &[PcId]) {
        for j in 0..self.jokers.len() {
            let mut ctx = crate::scoring::Ctx::new(crate::scoring::Kind::RemovePlayingCards, crate::scoring::Area::Jokers);
            ctx.removed = removed;
            self.calculate_joker(crate::scoring::Owner::Joker(j), &mut ctx);
        }
        self.run_deferred();
    }

    /// `create_playing_card({front, center}, G.hand)`.
    fn create_card_in_hand(&mut self, suit: Suit, rank: Rank, center: C) -> PcId {
        let id = self.new_playing_card(suit, rank, center);
        self.hand.push(id);
        id
    }

    fn pick_suit(&mut self, key: &[u8]) -> Suit {
        // pseudorandom_element({'S','H','D','C'}): array order.
        let s = [Suit::Spades, Suit::Hearts, Suit::Diamonds, Suit::Clubs];
        let seed = self.rng.pseudoseed(key);
        s[self.rng.element_index(4, seed)]
    }

    fn pick_rank(&mut self, ranks: &[Rank], key: &[u8]) -> Rank {
        let seed = self.rng.pseudoseed(key);
        ranks[self.rng.element_index(ranks.len(), seed)]
    }

    /// Tarot and Spectral effects.
    pub fn use_tarot_or_spectral(&mut self, c: &Card, targets: &[usize]) {
        let p = c.center.proto();
        let cfg = &p.config;
        let hl: Vec<PcId> = targets.iter().map(|&t| self.hand[t]).collect();
        self.hand_targets_editionless_first = false;
        // flip() twice: a face-down card's back->front flip clears wheel_flipped.
        let flipped: Vec<PcId> = if cfg.mod_conv.is_some() || cfg.suit_conv.is_some() {
            hl.clone()
        } else if matches!(c.center, C::c_sigil | C::c_ouija) {
            self.hand.iter().copied().collect()
        } else {
            vec![]
        };
        for id in flipped {
            if self.pc(id).facing_back {
                self.pc_mut(id).wheel_flipped = false;
            }
        }
        // Targeted enhancement/suit/rank changes.
        if cfg.mod_conv.is_some() || cfg.suit_conv.is_some() {
            if c.center == C::c_death {
                let pos = |g: &Game, id: PcId| g.hand.iter().position(|&x| x == id).unwrap();
                let mut right = hl[0];
                for &h in &hl {
                    if pos(self, h) > pos(self, right) {
                        right = h;
                    }
                }
                for &h in &hl {
                    if h != right {
                        let src = *self.pc(right);
                        self.mark_used(src.center);
                        let t = self.pc_mut(h);
                        t.center = src.center;
                        t.suit = src.suit;
                        t.rank = src.rank;
                        t.perma_bonus = src.perma_bonus;
                        t.edition = src.edition;
                        t.seal = src.seal;
                        t.played_this_ante = src.played_this_ante;
                        t.forced_selection = src.forced_selection;
                        t.wheel_flipped = src.wheel_flipped;
                        t.debuff = src.debuff;
                        self.debuff_card(h);
                        self.pc_mut(h).debuff = src.debuff;
                    }
                }
            } else if c.center == C::c_strength {
                for &h in &hl {
                    let card = *self.pc(h);
                    let id = card.rank.id();
                    let next = if id == 14 { 2 } else { (id + 1).min(14) };
                    self.set_base(h, card.suit, Rank::from_id(next).unwrap());
                }
            } else if let Some(sc) = cfg.suit_conv {
                let suit = Suit::from_name(sc).unwrap();
                for &h in &hl {
                    let r = self.pc(h).rank;
                    self.set_base(h, suit, r);
                }
            } else {
                let center = C::from_key(cfg.mod_conv.unwrap()).unwrap();
                for &h in &hl {
                    self.set_pc_ability(h, center);
                }
            }
        }
        match c.center {
            C::c_talisman | C::c_deja_vu | C::c_trance | C::c_medium => {
                let seal = SealKind::from_name(match cfg.extra {
                    crate::data::Extra::Str(s) => s,
                    _ => unreachable!(),
                })
                .unwrap();
                self.pc_mut(hl[0]).seal = Some(seal);
            }
            C::c_aura => {
                let e = self.poll_edition(b"aura", 1.0, true, true);
                self.pc_mut(hl[0]).edition = e;
            }
            C::c_cryptid => {
                let mut n = 0;
                for _ in 0..c.ability.extra_n() as usize {
                    let id = self.copy_playing_card(hl[0]);
                    self.hand.push(id);
                    n += 1;
                }
                self.playing_card_joker_effects(n);
            }
            C::c_sigil | C::c_ouija => {
                if c.center == C::c_sigil {
                    let s = self.pick_suit(b"sigil");
                    for k in 0..self.hand.len() {
                        let h = self.hand[k];
                        let r = self.pc(h).rank;
                        self.set_base(h, s, r);
                    }
                } else {
                    let r = self.pick_rank(&Rank::ALL, b"ouija");
                    for k in 0..self.hand.len() {
                        let h = self.hand[k];
                        let s = self.pc(h).suit;
                        self.set_base(h, s, r);
                    }
                    self.change_hand_size(-1.0);
                }
            }
            C::c_hanged_man => {
                let destroyed: Vec<PcId> = hl.iter().rev().copied().collect();
                self.last_hanged_glass = hl.iter().filter(|&&h| self.pc(h).center == C::m_glass).count() as u32;
                // `shattered` is only set by the later shatter event.
                self.jokers_removed_cards(&destroyed);
                for &d in &destroyed {
                    self.destroy_playing_card(d);
                }
            }
            C::c_familiar | C::c_grim | C::c_incantation => {
                let mut v: Vec<PcId> = self.hand.iter().copied().collect();
                v.sort_by_key(|&h| self.pc(h).sort_id);
                let seed = self.rng.pseudoseed(b"random_destroy");
                let d = v[self.rng.element_index(v.len(), seed)];
                self.jokers_removed_cards(&[d]);
                let n = c.ability.extra_n() as usize;
                for _ in 0..n {
                    let (suit, rank) = match c.center {
                        C::c_familiar => {
                            let r = self.pick_rank(&[Rank::Jack, Rank::Queen, Rank::King], b"familiar_create");
                            (self.pick_suit(b"familiar_create"), r)
                        }
                        C::c_grim => (self.pick_suit(b"grim_create"), Rank::Ace),
                        _ => {
                            let r = self.pick_rank(&Rank::ALL[..9], b"incantation_create");
                            (self.pick_suit(b"incantation_create"), r)
                        }
                    };
                    let pool: Vec<C> = crate::data::pools::ENHANCED.iter().copied().filter(|&e| e != C::m_stone).collect();
                    let seed = self.rng.pseudoseed(b"spe_card");
                    let center = pool[self.rng.element_index(pool.len(), seed)];
                    self.create_card_in_hand(suit, rank, center);
                }
                self.playing_card_joker_effects(n as u32);
                // The destroyed card's dissolve ends after the new cards exist.
                self.destroy_playing_card(d);
            }
            C::c_immolate => {
                let mut v: Vec<PcId> = self.hand.iter().copied().collect();
                v.sort_by_key(|&h| self.pc(h).sort_id);
                let seed = self.rng.pseudoseed(b"immolate");
                self.rng.shuffle(&mut v, seed);
                let n = (c.ability.ext().destroy.unwrap() as usize).min(v.len());
                let destroyed: Vec<PcId> = v[..n].to_vec();
                self.dollars += c.ability.ext().dollars.unwrap();
                self.jokers_removed_cards(&destroyed);
                for &d in &destroyed {
                    self.destroy_playing_card(d);
                }
            }
            C::c_fool => {
                if self.consumeable_limit > self.consumeables.len() as f64 {
                    let f = self.run.last_tarot_planet;
                    let mut card = self.create_card(Set::Tarot, Dest::Consumeables, false, None, false, f, "fool");
                    self.add_to_deck(&mut card, false);
                    self.consumeables.push(card);
                }
            }
            C::c_hermit => {
                self.dollars += self.dollars.min(c.ability.extra_n()).max(0.0);
            }
            C::c_temperance => {
                self.dollars += c.ability.money;
            }
            C::c_emperor | C::c_high_priestess => {
                let n = (cfg.tarots.or(cfg.planets).unwrap()).min(self.consumeable_limit - self.consumeables.len() as f64);
                for _ in 0..n.max(0.0) as usize {
                    if self.consumeable_limit > self.consumeables.len() as f64 {
                        let (set, key) = if c.center == C::c_emperor { (Set::Tarot, "emp") } else { (Set::Planet, "pri") };
                        let mut card = self.create_card(set, Dest::Consumeables, false, None, false, None, key);
                        self.add_to_deck(&mut card, false);
                        self.consumeables.push(card);
                    }
                }
            }
            C::c_judgement | C::c_soul => {
                let soul = c.center == C::c_soul;
                let card = self.create_card(Set::Joker, Dest::Jokers, soul, None, false, None, if soul { "sou" } else { "jud" });
                self.add_joker_to_deck(card);
            }
            C::c_ankh => {
                let deletable: Vec<u32> =
                    self.jokers.iter().filter(|j| !j.ability.eternal).map(|j| j.sort_id).collect();
                let mut all: Vec<(u32, usize)> = (0..self.jokers.len()).map(|k| (self.jokers[k].sort_id, k)).collect();
                all.sort();
                let seed = self.rng.pseudoseed(b"ankh_choice");
                let chosen = all[self.rng.element_index(all.len(), seed)].1;
                let src = self.jokers[chosen];
                let neg = src.edition == Edition::Negative;
                let mut copy = self.copy_other_card(&src, neg);
                self.add_to_deck(&mut copy, false);
                if copy.edition == Edition::Negative {
                    copy.edition = Edition::None;
                }
                self.jokers.push(copy);
                for s in deletable {
                    if s != src.sort_id {
                        self.destroy_joker(s);
                    }
                }
            }
            C::c_wraith => {
                let card = self.create_card(Set::Joker, Dest::Jokers, false, Some(0.99), false, None, "wra");
                self.add_joker_to_deck(card);
                if self.dollars != 0.0 {
                    self.dollars = self.dollars + (-self.dollars);
                }
            }
            C::c_wheel_of_fortune | C::c_ectoplasm | C::c_hex => {
                let mut pool: Vec<(u32, usize)> =
                    self.editionless_jokers().into_iter().map(|k| (self.jokers[k].sort_id, k)).collect();
                pool.sort();
                let hit = c.center != C::c_wheel_of_fortune
                    || self.chance(b"wheel_of_fortune", self.probabilities_normal / c.ability.extra_n());
                if hit {
                    let key: &[u8] = match c.center {
                        C::c_wheel_of_fortune => b"wheel_of_fortune",
                        C::c_ectoplasm => b"ectoplasm",
                        _ => b"hex",
                    };
                    let seed = self.rng.pseudoseed(key);
                    let k = pool[self.rng.element_index(pool.len(), seed)].1;
                    let ed = match c.center {
                        C::c_ectoplasm => Edition::Negative,
                        C::c_hex => Edition::Polychrome,
                        _ => self.poll_edition(b"wheel_of_fortune", 1.0, true, true),
                    };
                    self.set_joker_edition(k, ed);
                    if c.center == C::c_hex {
                        let keep = self.jokers[k].sort_id;
                        let gone: Vec<u32> =
                            self.jokers.iter().filter(|j| j.sort_id != keep && !j.ability.eternal).map(|j| j.sort_id).collect();
                        for s in gone {
                            self.destroy_joker(s);
                        }
                    }
                    if c.center == C::c_ectoplasm {
                        let m = self.run.ecto_minus;
                        self.change_hand_size(-m);
                        self.run.ecto_minus += 1.0;
                    }
                }
            }
            _ => {}
        }
    }

    /// `Card:set_edition(edition)` on Joker `k` (Negative adds a slot once added).
    fn set_joker_edition(&mut self, k: usize, e: Edition) {
        let was = self.jokers[k].edition;
        self.jokers[k].edition = e;
        if e == Edition::Negative && was == Edition::None && self.jokers[k].added_to_deck {
            self.joker_limit += 1.0;
        }
        let mut c = self.jokers[k];
        self.set_cost_shop(&mut c);
        self.jokers[k] = c;
    }

    /// `buy_and_use` for shop card `i`.
    pub fn buy_and_use(&mut self, i: usize) {
        let c = self.shop_jokers.remove(i);
        if c.cost != 0.0 {
            self.dollars += -c.cost;
        }
        self.use_consumeable(c, &[]);
        self.unmark_used(c.center);
    }

    /// Validate and run `use` / `pack` targets for consumable `c`.
    pub fn check_targets(&mut self, c: &Card, targets: &[usize], in_consumeables: bool) -> Result<(), String> {
        let cfg = &c.center.proto().config;
        let (min, max) = if c.center == C::c_aura {
            (1.0, 1.0)
        } else {
            match cfg.max_highlighted {
                Some(mx) => (cfg.min_highlighted.unwrap_or(1.0), mx),
                None => (0.0, f64::INFINITY),
            }
        };
        if cfg.max_highlighted.is_some() || c.center == C::c_aura {
            let n = targets.len() as f64;
            if n < min || n > max {
                return Err("BAD_REQUEST: wrong number of targets".into());
            }
            for &t in targets {
                if t >= self.hand.len() {
                    return Err("BAD_REQUEST: no such target".into());
                }
            }
        }
        if c.center == C::c_ankh && self.jokers.is_empty() {
            return Err("NOT_ALLOWED: requires a joker".into());
        }
        self.hand_targets_editionless_first = targets.len() == 1 && self.pc(self.hand[targets[0]]).edition == Edition::None;
        if !self.can_use_consumeable(c, targets.len(), in_consumeables) {
            return Err("NOT_ALLOWED: cannot be used".into());
        }
        if self.check_use(c) {
            return Err("NOT_ALLOWED: insufficient space".into());
        }
        Ok(())
    }
}
