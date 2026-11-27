//! Run-level state and `Game:start_run` (game.lua) for a fresh run.

use arrayvec::ArrayVec;

use crate::card::{Rank, Suit};
use crate::data::{pairs_order, Stake, B, C, H, NUM_BLINDS, NUM_CENTERS, T};
use crate::game::{Game, PcId};

/// `G.STATE` (the states the rules reach headless).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GState {
    BlindSelect,
    SelectingHand,
    RoundEval,
    Shop,
    GameOver,
    TarotPack,
    PlanetPack,
    SpectralPack,
    StandardPack,
    BuffoonPack,
}

impl GState {
    pub fn name(self) -> &'static str {
        match self {
            GState::BlindSelect => "BLIND_SELECT",
            GState::SelectingHand => "SELECTING_HAND",
            GState::RoundEval => "ROUND_EVAL",
            GState::Shop => "SHOP",
            GState::GameOver => "GAME_OVER",
            GState::TarotPack => "TAROT_PACK",
            GState::PlanetPack => "PLANET_PACK",
            GState::SpectralPack => "SPECTRAL_PACK",
            GState::StandardPack => "STANDARD_PACK",
            GState::BuffoonPack => "BUFFOON_PACK",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Slot {
    Small = 0,
    Big = 1,
    Boss = 2,
}

impl Slot {
    pub fn name(self) -> &'static str {
        ["Small", "Big", "Boss"][self as usize]
    }
}

/// `round_resets.blind_states[...]`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BStatus {
    Select,
    Upcoming,
    Current,
    Defeated,
    Skipped,
    Hide,
}

impl BStatus {
    pub fn name(self) -> &'static str {
        match self {
            BStatus::Select => "Select",
            BStatus::Upcoming => "Upcoming",
            BStatus::Current => "Current",
            BStatus::Defeated => "Defeated",
            BStatus::Skipped => "Skipped",
            BStatus::Hide => "Hide",
        }
    }
}

/// A tag the run holds (`G.GAME.tags`).
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct TagState {
    pub key: T,
    pub tally: f64,
    pub triggered: bool,
    pub orbital_hand: Option<H>,
}

/// `G.GAME` fields beyond scoring.
#[derive(Clone, Debug)]
pub struct RunState {
    pub state: GState,
    pub stake: Stake,
    pub round: f64,
    pub won: bool,
    pub win_ante: f64,
    pub seeded: bool,
    // round_resets
    pub rr_discards: f64,
    pub rr_reroll_cost: f64,
    pub temp_reroll_cost: Option<f64>,
    pub temp_handsize: Option<f64>,
    pub blind_ante: f64,
    pub blind_states: [BStatus; 3],
    pub blind_choices: [B; 3],
    pub boss_rerolled: bool,
    /// `round_resets.blind`: the blind being played or last played.
    pub rr_blind: Option<B>,
    pub blind_tags: [Option<T>; 2],
    // round_bonus
    pub bonus_next_hands: f64,
    pub bonus_discards: f64,
    pub blind_on_deck: Option<Slot>,
    pub bosses_used: [f64; NUM_BLINDS],
    pub used_jokers: [bool; NUM_CENTERS],
    pub gros_michel_extinct: bool,
    pub voucher: Option<C>,
    pub jokers_purchased: f64,
    pub reroll_cost_increase: f64,
    /// `current_round.used_packs` (None = not rolled; Some(None) = 'USED').
    pub used_packs: [Option<Option<C>>; 2],
    pub interest_cap: f64,
    pub interest_amount: f64,
    pub inflation: f64,
    pub discount_percent: f64,
    pub edition_rate: f64,
    pub joker_rate: f64,
    pub tarot_rate: f64,
    pub planet_rate: f64,
    pub spectral_rate: f64,
    pub playing_card_rate: f64,
    pub pack_size: f64,
    pub shop_joker_max: f64,
    pub unused_discards: f64,
    pub previous_round_dollars: f64,
    pub max_jokers: f64,
    pub base_reroll_cost: f64,
    pub tag_tally: f64,
    /// `G.GAME.orbital_choices[ante][type]`.
    pub orbital_choices: ArrayVec<(f64, [Option<H>; 3]), 64>,
    pub facing_blind: bool,
    pub first_shop_buffoon: bool,
    pub bankrupt_at: f64,
    pub tags: ArrayVec<TagState, 32>,
    pub current_boss_streak: f64,
    /// `G.GAME.last_blind.boss`.
    pub last_blind_boss: bool,
    /// `starting_params.ante_scaling` (Plasma Deck: 2).
    pub ante_scaling: f64,
    pub start_vouchers: Vec<C>,
    pub start_consumables: Vec<C>,
    /// tally of the Tag objects the blind select UI built (Small, Big).
    pub ui_tag_tally: [f64; 2],
    pub shop_free: bool,
    pub shop_d6ed: bool,
    /// Chicot's nested event (runs after the deck shuffle).
    pub pending_chicot: bool,
    /// Distinct Planet cards used (`G.GAME.consumeable_usage`, Satellite).
    pub planets_used: u32,
    pub consumeable_usage: [bool; NUM_CENTERS],
    pub last_tarot_planet: Option<C>,
    /// `G.GAME.PACK_INTERRUPT`: the state to return to after a pack.
    pub pack_interrupt: Option<GState>,
    pub pack_choices: f64,
    pub ecto_minus: f64,
    pub acorn_shuffles: bool,
}

impl RunState {
    pub fn new() -> Self {
        RunState {
            state: GState::BlindSelect,
            stake: Stake::stake_white,
            round: 0.0,
            won: false,
            win_ante: 8.0,
            seeded: false,
            rr_discards: 1.0,
            rr_reroll_cost: 1.0,
            temp_reroll_cost: None,
            temp_handsize: None,
            blind_ante: 1.0,
            blind_states: [BStatus::Select, BStatus::Upcoming, BStatus::Upcoming],
            blind_choices: [B::bl_small, B::bl_big, B::bl_small],
            boss_rerolled: false,
            rr_blind: None,
            blind_tags: [None, None],
            bonus_next_hands: 0.0,
            bonus_discards: 0.0,
            blind_on_deck: None,
            bosses_used: [0.0; NUM_BLINDS],
            used_jokers: [false; NUM_CENTERS],
            gros_michel_extinct: false,
            voucher: None,
            jokers_purchased: 0.0,
            reroll_cost_increase: 0.0,
            used_packs: [None, None],
            interest_cap: 25.0,
            interest_amount: 1.0,
            inflation: 0.0,
            discount_percent: 0.0,
            edition_rate: 1.0,
            joker_rate: 20.0,
            tarot_rate: 4.0,
            planet_rate: 4.0,
            spectral_rate: 0.0,
            playing_card_rate: 0.0,
            pack_size: 2.0,
            shop_joker_max: 2.0,
            unused_discards: 0.0,
            previous_round_dollars: 4.0,
            max_jokers: 0.0,
            base_reroll_cost: 5.0,
            tag_tally: 0.0,
            orbital_choices: ArrayVec::new(),
            facing_blind: false,
            first_shop_buffoon: false,
            bankrupt_at: 0.0,
            tags: ArrayVec::new(),
            current_boss_streak: 0.0,
            last_blind_boss: false,
            ante_scaling: 1.0,
            start_vouchers: vec![],
            start_consumables: vec![],
            ui_tag_tally: [0.0; 2],
            shop_free: false,
            shop_d6ed: false,
            pending_chicot: false,
            planets_used: 0,
            consumeable_usage: [false; NUM_CENTERS],
            last_tarot_planet: None,
            pack_interrupt: None,
            pack_choices: 0.0,
            ecto_minus: 1.0,
            acorn_shuffles: false,
        }
    }
}

impl Default for RunState {
    fn default() -> Self {
        Self::new()
    }
}

impl Game {
    /// `G.FUNCS.start_run(nil, {stake, seed})` for a new run (Red Deck,
    /// White Stake supported), up to BLIND_SELECT with the blind select
    /// screen built.
    pub fn new_run(seed: &str, back: C, stake: Stake) -> Game {
        let mut g = Game::empty(seed.as_bytes());
        g.run.stake = stake;
        g.run.seeded = true;
        g.back = back;
        // init_game_object + get_starting_params
        let (mut sp_dollars, mut sp_hand_size, mut sp_discards, mut sp_hands, sp_reroll, mut sp_jokers, mut sp_cons) =
            (4.0, 8.0, 3.0, 4.0, 5.0, 5.0, 2.0);
        let mut ante_scaling = 1.0;
        // Stake modifiers (game.lua:2050-2059), before the deck.
        let level = stake as u8 + 1;
        let m = &mut g.modifiers;
        if level >= 2 {
            m.no_blind_reward_small = true;
        }
        if level >= 3 {
            m.scaling = 2;
        }
        if level >= 4 {
            m.enable_eternals_in_shop = true;
        }
        if level >= 5 {
            sp_discards -= 1.0;
        }
        if level >= 6 {
            m.scaling = 3;
        }
        if level >= 7 {
            m.enable_perishables_in_shop = true;
        }
        if level >= 8 {
            m.enable_rentals_in_shop = true;
        }
        // Back:apply_to_run (back.lua:174-278), in source order.
        let cfg = back.proto().config;
        let mut start_vouchers: Vec<C> = vec![];
        if let Some(v) = cfg.voucher {
            let v = C::from_key(v).unwrap();
            g.used_vouchers[v as usize] = true;
            start_vouchers.push(v);
        }
        if let Some(h) = cfg.hands {
            sp_hands += h;
        }
        let start_consumables: Vec<C> = cfg.consumables.iter().map(|k| C::from_key(k).unwrap()).collect();
        if let Some(d) = cfg.dollars {
            sp_dollars += d;
        }
        let no_faces = cfg.remove_faces;
        if let Some(r) = cfg.spectral_rate {
            g.run.spectral_rate = r;
        }
        if let Some(d) = cfg.discards {
            sp_discards += d;
        }
        for v in cfg.vouchers {
            let v = C::from_key(v).unwrap();
            g.used_vouchers[v as usize] = true;
            start_vouchers.push(v);
        }
        let erratic = cfg.randomize_rank_suit;
        if let Some(j) = cfg.joker_slot {
            sp_jokers += j;
        }
        if let Some(h) = cfg.hand_size {
            sp_hand_size += h;
        }
        if let Some(a) = cfg.ante_scaling {
            ante_scaling = a;
        }
        if let Some(c) = cfg.consumable_slot {
            sp_cons += c;
        }
        if cfg.no_interest {
            g.modifiers.no_interest = true;
        }
        if let Some(x) = cfg.extra_hand_bonus {
            g.modifiers.money_per_hand = Some(x);
        }
        if let Some(x) = cfg.extra_discard_bonus {
            g.modifiers.money_per_discard = Some(x);
        }
        g.run.ante_scaling = ante_scaling;
        g.round_resets_hands = sp_hands;
        g.run.rr_discards = sp_discards;
        g.run.rr_reroll_cost = sp_reroll;
        g.dollars = sp_dollars;
        g.run.base_reroll_cost = sp_reroll;
        g.current_round.reroll_cost = sp_reroll;
        g.joker_limit = sp_jokers;
        g.consumeable_limit = sp_cons;
        g.hand_limit = sp_hand_size;
        g.ante = 1.0;

        let boss = g.get_new_boss();
        g.run.blind_choices[Slot::Boss as usize] = boss;
        g.run.voucher = Some(g.get_next_voucher_key(false));
        g.run.blind_tags[0] = Some(g.get_next_tag_key(""));
        g.run.blind_tags[1] = Some(g.get_next_tag_key(""));

        // Starting deck: P_CARDS (or Erratic draws), Abandoned drops faces,
        // sorted by suit..rank string, emplaced at the deck's front one by one.
        let mut sorted_keys: Vec<(String, Suit, Rank)> = vec![];
        for s in Suit::ALL {
            for r in Rank::ALL {
                sorted_keys.push((format!("{}_{}", s.letter(), r.letter()), s, r));
            }
        }
        sorted_keys.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
        let mut protos: Vec<(String, Suit, Rank)> = Vec::with_capacity(52);
        for (_, s, r) in sorted_keys.clone() {
            let (s, r) = if erratic {
                let seed = g.rng.pseudoseed(b"erratic");
                let k = g.rng.element_index(52, seed);
                (sorted_keys[k].1, sorted_keys[k].2)
            } else {
                (s, r)
            };
            if no_faces && matches!(r, Rank::Jack | Rank::Queen | Rank::King) {
                continue;
            }
            protos.push((format!("{}{}", s.letter(), r.letter()), s, r));
        }
        protos.sort_by(|a, b| a.0.as_bytes().cmp(b.0.as_bytes()));
        g.overlay_menu = true;
        for (_, s, r) in protos {
            let id = g.new_playing_card(s, r, C::c_base);
            g.deck.insert(0, id);
        }
        g.overlay_menu = false;
        g.run.start_vouchers = start_vouchers;
        g.run.start_consumables = start_consumables;
        g.starting_deck_size = g.playing_cards.len() as f64;

        g.current_round.discards_left = g.run.rr_discards;
        g.current_round.hands_left = g.round_resets_hands;
        g.shuffle_deck(b"shuffle");
        g.reset_idol_card();
        g.reset_mail_rank();
        g.reset_ancient_card(true);
        g.reset_castle_card();
        // Blind:set_blind(nil, nil, true); reset_blinds()
        g.set_blind(None);
        g.reset_blinds();
        // Queued events: starting vouchers' effects (Crystal Ball slot, Zodiac
        // rates and shop size), starting consumables, Checkered suits.
        for v in std::mem::take(&mut g.run.start_vouchers) {
            g.apply_voucher(v);
        }
        for c in std::mem::take(&mut g.run.start_consumables) {
            let mut card = g.create_card(crate::data::Set::Tarot, crate::pools::Dest::Consumeables, false, None, false, Some(c), "deck");
            g.add_to_deck(&mut card, false);
            g.consumeables.push(card);
        }
        if back == C::b_checkered {
            for k in 0..g.playing_cards.len() {
                let id = g.playing_cards[k];
                let c = g.pc_mut(id);
                match c.suit {
                    Suit::Clubs => c.suit = Suit::Spades,
                    Suit::Diamonds => c.suit = Suit::Hearts,
                    _ => {}
                }
            }
        }
        g.enter_blind_select();
        g
    }

    /// `G.GAME.used_jokers[k] = true` for every center sharing the name
    /// (Card:set_ability).
    pub fn mark_used(&mut self, center: C) {
        let name = center.proto().name;
        for c in crate::data::ALL_CENTERS {
            if c.proto().name == name {
                self.run.used_jokers[c as usize] = true;
            }
        }
    }

    /// `Card:remove()`: un-mark `used_jokers` for the card's name unless a
    /// Joker or consumable of that name (debuffed or not) is still held.
    pub fn unmark_used(&mut self, center: C) {
        let name = center.proto().name;
        let held = self.jokers.iter().chain(self.consumeables.iter()).any(|c| c.center.proto().name == name);
        if held {
            return;
        }
        for c in crate::data::ALL_CENTERS {
            if c.proto().name == name {
                self.run.used_jokers[c as usize] = false;
            }
        }
    }

    /// `CardArea:shuffle(seed)` on the deck.
    pub fn shuffle_deck(&mut self, key: &[u8]) {
        let seed = self.rng.pseudoseed(key);
        let mut d: Vec<PcId> = self.deck.iter().copied().collect();
        d.sort_by_key(|&c| self.pc(c).sort_id);
        self.rng.shuffle(&mut d, seed);
        self.deck = d.into_iter().collect();
    }

    fn ante_key(&self, prefix: &str) -> Vec<u8> {
        let mut s = String::from(prefix);
        crate::rng::push_lua_number(&mut s, self.ante);
        s.into_bytes()
    }

    /// Live, non-Stone playing cards sorted by sort_id (pseudorandom_element order).
    fn non_stone_cards(&self) -> Vec<PcId> {
        let mut v: Vec<PcId> = self.playing_cards.iter().copied().filter(|&c| !self.pc(c).is_stone()).collect();
        v.sort_by_key(|&c| self.pc(c).sort_id);
        v
    }

    pub fn reset_idol_card(&mut self) {
        self.current_round.idol_card = (Suit::Spades, Rank::Ace);
        let v = self.non_stone_cards();
        if !v.is_empty() {
            let key = self.ante_key("idol");
            let seed = self.rng.pseudoseed(&key);
            let i = self.rng.element_index(v.len(), seed);
            let c = *self.pc(v[i]);
            self.current_round.idol_card = (c.suit, c.rank);
        }
    }

    pub fn reset_mail_rank(&mut self) {
        self.current_round.mail_card = Rank::Ace;
        let v = self.non_stone_cards();
        if !v.is_empty() {
            let key = self.ante_key("mail");
            let seed = self.rng.pseudoseed(&key);
            let i = self.rng.element_index(v.len(), seed);
            let c = *self.pc(v[i]);
            self.current_round.mail_card = c.rank;
        }
    }

    /// `reset_ancient_card`; `fresh` = the start of a run (suit cleared first).
    pub fn reset_ancient_card(&mut self, fresh: bool) {
        let cur = if fresh { None } else { Some(self.current_round.ancient_card) };
        let suits: ArrayVec<Suit, 4> = Suit::ALL.iter().copied().filter(|&s| Some(s) != cur).collect();
        let key = self.ante_key("anc");
        let seed = self.rng.pseudoseed(&key);
        self.current_round.ancient_card = suits[self.rng.element_index(suits.len(), seed)];
    }

    pub fn reset_castle_card(&mut self) {
        self.current_round.castle_card = Suit::Spades;
        let v = self.non_stone_cards();
        if !v.is_empty() {
            let key = self.ante_key("cas");
            let seed = self.rng.pseudoseed(&key);
            let i = self.rng.element_index(v.len(), seed);
            let c = *self.pc(v[i]);
            self.current_round.castle_card = c.suit;
        }
    }

    /// `reset_blinds()`.
    pub fn reset_blinds(&mut self) {
        if self.run.blind_states[2] == BStatus::Defeated {
            self.run.blind_states = [BStatus::Upcoming, BStatus::Upcoming, BStatus::Upcoming];
            self.run.blind_on_deck = Some(Slot::Small);
            self.run.blind_choices[2] = self.get_new_boss();
            self.run.boss_rerolled = false;
        }
    }

    /// `get_new_boss()`.
    pub fn get_new_boss(&mut self) -> B {
        let ante = self.ante;
        let mut eligible: [Option<f64>; NUM_BLINDS] = [None; NUM_BLINDS];
        for b in crate::data::ALL_BLINDS {
            let Some(boss) = b.proto().boss else { continue };
            let a = ante.max(1.0);
            if !boss.showdown && boss.min <= a && (crate::rng::lua_mod(a, self.run.win_ante) != 0.0 || ante < 2.0) {
                eligible[b as usize] = Some(1.0);
            } else if boss.showdown && crate::rng::lua_mod(ante, self.run.win_ante) == 0.0 && ante >= 2.0 {
                eligible[b as usize] = Some(1.0);
            }
        }
        let mut min_use = 100.0;
        for b in crate::data::ALL_BLINDS {
            if eligible[b as usize].is_some() {
                let u = self.run.bosses_used[b as usize];
                eligible[b as usize] = Some(u);
                if u <= min_use {
                    min_use = u;
                }
            }
        }
        let mut keys: Vec<B> = crate::data::ALL_BLINDS
            .iter()
            .copied()
            .filter(|&b| matches!(eligible[b as usize], Some(u) if u <= min_use))
            .collect();
        keys.sort_by(|a, b| a.key().as_bytes().cmp(b.key().as_bytes()));
        let seed = self.rng.pseudoseed(b"boss");
        let boss = keys[self.rng.element_index(keys.len(), seed)];
        self.run.bosses_used[boss as usize] += 1.0;
        boss
    }

    /// `get_current_pool(type, nil, nil, append)` for Voucher and Tag: the
    /// pool (None = 'UNAVAILABLE') and the pool key.
    fn voucher_pool(&self) -> Vec<Option<C>> {
        crate::data::pools::VOUCHER
            .iter()
            .map(|&v| {
                let p = v.proto();
                let used_ok = !(self.run.used_jokers[v as usize] && !self.has_joker(C::j_ring_master));
                let mut add = false;
                if used_ok && !self.used_vouchers[v as usize] {
                    let mut include = true;
                    for r in p.requires {
                        if !self.used_vouchers[*r as usize] {
                            include = false;
                        }
                    }
                    if self.shop_vouchers.iter().any(|c| c.center == v) {
                        include = false;
                    }
                    add = include;
                }
                if add {
                    Some(v)
                } else {
                    None
                }
            })
            .collect()
    }

    /// `get_next_voucher_key(from_tag)`.
    pub fn get_next_voucher_key(&mut self, from_tag: bool) -> C {
        let mut pool = self.voucher_pool();
        if pool.iter().all(|x| x.is_none()) {
            pool = vec![Some(C::v_blank)];
        }
        let mut key = if from_tag { b"Voucher_fromtag".to_vec() } else { self.ante_key("Voucher") };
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
        key.clear();
        c.unwrap()
    }

    /// `get_next_tag_key(append)`.
    pub fn get_next_tag_key(&mut self, append: &str) -> T {
        let mut pool: Vec<Option<T>> = crate::data::pools::TAG
            .iter()
            .map(|&t| {
                let p = t.proto();
                // All centers are discovered in the reference profile.
                let ok = p.min_ante.map_or(true, |m| m <= self.ante);
                if ok {
                    Some(t)
                } else {
                    None
                }
            })
            .collect();
        if pool.iter().all(|x| x.is_none()) {
            pool = vec![Some(T::tag_handy)];
        }
        let mut s = format!("Tag{append}");
        crate::rng::push_lua_number(&mut s, self.ante);
        let key = s.into_bytes();
        let n = pool.len();
        let seed = self.rng.pseudoseed(&key);
        let mut t = pool[self.rng.element_index(n, seed)];
        let mut it = 1;
        while t.is_none() {
            it += 1;
            let mut k = key.clone();
            k.extend_from_slice(format!("_resample{it}").as_bytes());
            let seed = self.rng.pseudoseed(&k);
            t = pool[self.rng.element_index(n, seed)];
        }
        t.unwrap()
    }

    /// Entering BLIND_SELECT: `create_UIBox_blind_select` runs (blind_on_deck,
    /// Orbital choices, a Tag object per shown Small/Big tag), then tags apply
    /// (`immediate`, `new_blind_choice`).
    pub fn enter_blind_select(&mut self) {
        self.run.state = GState::BlindSelect;
        let bs = self.run.blind_states;
        let done = |s: BStatus| matches!(s, BStatus::Defeated | BStatus::Skipped | BStatus::Hide);
        self.run.blind_on_deck = Some(if !done(bs[0]) {
            Slot::Small
        } else if !done(bs[1]) {
            Slot::Big
        } else {
            Slot::Boss
        });
        let on_deck = self.run.blind_on_deck.unwrap();
        for slot in [Slot::Small, Slot::Big, Slot::Boss] {
            if bs[slot as usize] == BStatus::Hide {
                continue;
            }
            // create_UIBox_blind_choice: blind_states[blind_on_deck] = 'Select'
            self.run.blind_states[on_deck as usize] = BStatus::Select;
            self.orbital_choice(slot);
            if slot != Slot::Boss && self.run.blind_tags[slot as usize].is_some() {
                // Tag(...) for the UI: tag_tally += 1
                self.run.ui_tag_tally[slot as usize] = self.run.tag_tally;
                self.run.tag_tally += 1.0;
            }
        }
        self.apply_tags_immediate();
        self.apply_tags_new_blind_choice();
        self.run.tags.retain(|t| !t.triggered);
    }

    /// `G.GAME.orbital_choices[ante][type]`, rolled once per ante and type.
    fn orbital_choice(&mut self, slot: Slot) {
        let ante = self.ante;
        let idx = match self.run.orbital_choices.iter().position(|(a, _)| *a == ante) {
            Some(i) => i,
            None => {
                self.run.orbital_choices.push((ante, [None; 3]));
                self.run.orbital_choices.len() - 1
            }
        };
        if self.run.orbital_choices[idx].1[slot as usize].is_none() {
            let hands: Vec<H> = pairs_order::HANDS.iter().copied().filter(|&h| self.hand_stats(h).visible).collect();
            let seed = self.rng.pseudoseed(b"orbital");
            let h = hands[self.rng.element_index(hands.len(), seed)];
            self.run.orbital_choices[idx].1[slot as usize] = Some(h);
        }
    }
}
