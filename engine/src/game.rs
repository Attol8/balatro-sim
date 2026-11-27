//! Flat game state: `G.GAME` plus the card areas the rules read.
//!
//! Field names follow the game (`G.GAME.current_round.hands_left` ->
//! `game.current_round.hands_left`). Only rules state lives here; anything
//! purely visual is dropped.

use arrayvec::ArrayVec;

use crate::card::{Card, PlayingCard, Rank, Suit};
use crate::data::{B, C, H, NUM_CENTERS, NUM_HANDS};
use crate::rng::PseudoRandom;

/// Capacity of the playing-card arena (every playing card created this run,
/// live or removed).
pub const MAX_PCARDS: usize = 512;
pub const MAX_JOKERS: usize = 48;
pub const MAX_CONSUMABLES: usize = 32;

/// Index into `Game::pcards`.
pub type PcId = u16;
pub type Area = ArrayVec<PcId, MAX_PCARDS>;

/// `G.GAME.hands[name]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HandStats {
    pub visible: bool,
    pub level: f64,
    pub mult: f64,
    pub chips: f64,
    pub played: f64,
    pub played_this_round: f64,
}

/// `G.GAME.current_round`, rules part.
#[derive(Clone, Copy, Debug)]
pub struct CurrentRound {
    pub hands_left: f64,
    pub hands_played: f64,
    pub discards_left: f64,
    pub discards_used: f64,
    pub idol_card: (Suit, Rank),
    pub mail_card: Rank,
    pub ancient_card: Suit,
    pub castle_card: Suit,
    pub most_played_poker_hand: H,
    pub reroll_cost: f64,
    pub free_rerolls: f64,
    pub dollars: f64,
}

/// `G.GAME.blind` (rules part).
#[derive(Clone, Copy, Debug)]
pub struct BlindState {
    pub key: Option<B>,
    pub chips: f64,
    pub mult: f64,
    pub dollars: f64,
    pub disabled: bool,
    pub triggered: bool,
    pub prepped: bool,
    pub boss: bool,
    /// The Eye: hands already played this round.
    pub eye_hands: [bool; NUM_HANDS],
    /// The Mouth: `only_hand`.
    pub only_hand: Option<H>,
    pub discards_sub: f64,
    pub hands_sub: f64,
}

impl BlindState {
    pub fn none() -> Self {
        BlindState {
            key: None,
            chips: 0.0,
            mult: 0.0,
            dollars: 0.0,
            disabled: false,
            triggered: false,
            prepped: false,
            boss: false,
            eye_hands: [false; NUM_HANDS],
            only_hand: None,
            discards_sub: 0.0,
            hands_sub: 0.0,
        }
    }
    /// `Blind:get_type()`.
    pub fn is_boss_type(&self) -> bool {
        matches!(self.key, Some(k) if k != B::bl_small && k != B::bl_big)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Modifiers {
    pub chips_dollar_cap: bool,
    /// `no_blind_reward.Small` (Red Stake and up).
    pub no_blind_reward_small: bool,
    /// `get_blind_amount` table: 1, 2 (Green) or 3 (Purple).
    pub scaling: u8,
    pub enable_eternals_in_shop: bool,
    pub enable_perishables_in_shop: bool,
    pub enable_rentals_in_shop: bool,
    /// Green Deck.
    pub no_interest: bool,
    pub money_per_hand: Option<f64>,
    pub money_per_discard: Option<f64>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EorHeld {
    pub discards: f64,
    pub redebuff: bool,
    pub recost: bool,
}

#[derive(Clone)]
pub struct Game {
    pub rng: PseudoRandom,
    /// `G.ID`-like counter for Node IDs (unique_val), `G.sort_id`, `G.playing_card`.
    pub next_node_id: u32,
    pub next_sort_id: u32,
    pub next_playing_card: u32,

    pub pcards: ArrayVec<PlayingCard, MAX_PCARDS>,
    /// `G.playing_cards` in game order.
    pub playing_cards: Area,
    pub deck: Area,
    pub hand: Area,
    pub play: Area,
    pub discard: Area,
    pub jokers: ArrayVec<Card, MAX_JOKERS>,
    pub consumeables: ArrayVec<Card, MAX_CONSUMABLES>,
    pub joker_limit: f64,
    pub consumeable_limit: f64,
    pub hand_limit: f64,
    /// `G.hand.config.real_card_limit` (set by change_size).
    pub hand_real_limit: Option<f64>,
    /// Work queued by Joker effects for their events.
    pub pending_certificates: u32,
    pub pending_double_tags: u32,
    pub pending_recost: bool,
    /// end_round's Joker loop: remove_from_deck's queued events (ease_discard,
    /// set_blind(nil, true), Astronomer's recost) are held, then run after the
    /// held-card loop, or never on a game over (the pause skips them).
    pub eor_hold: Option<EorHeld>,
    /// `G.OVERLAY_MENU` is up (start_run): set_ability does not mark used_jokers.
    pub overlay_menu: bool,
    /// `G.hand.config.sort` is 'suit desc' (else 'desc').
    pub hand_sort_suit: bool,

    pub hands: [HandStats; NUM_HANDS],
    pub last_hand_played: Option<H>,
    pub dollars: f64,
    pub dollar_buffer: f64,
    pub probabilities_normal: f64,
    pub used_vouchers: [bool; NUM_CENTERS],
    pub current_round: CurrentRound,
    pub hands_played: f64,
    pub skips: f64,
    pub starting_deck_size: f64,
    pub consumeable_buffer: f64,
    pub joker_buffer: f64,
    /// `G.GAME.consumeable_usage_total.tarot` (None until first use).
    pub tarot_usage_total: Option<f64>,
    pub modifiers: Modifiers,
    pub back: C,
    pub blind: BlindState,
    pub chips: f64,
    pub round_resets_hands: f64,
    pub ante: f64,
    /// `G.GAME.cards_played[value]`: total and suits seen.
    pub cards_played: [(f64, [bool; 4]); 13],
    /// Events queued during the current action (see `scoring::Deferred`).
    pub deferred: ArrayVec<crate::scoring::Deferred, 256>,
    /// Consumable creations not yet executed (needs create_card).
    pub pending_creates: ArrayVec<crate::scoring::Deferred, 32>,
    /// Outcome override for previews (off in play).
    pub oracle: crate::preview::Oracle,
    /// Run-level `G.GAME` state (round loop, shop, tags).
    pub run: crate::run::RunState,
    pub shop_jokers: ArrayVec<Card, 16>,
    /// The shop voucher plus one per Voucher Tag: the game has no limit, and
    /// skipped blinds with Double Tags can stack many (at most all 32 tags).
    pub shop_vouchers: ArrayVec<Card, 33>,
    pub shop_booster: ArrayVec<Card, 8>,
    pub pack_cards: ArrayVec<Card, 8>,
    /// Glass Cards destroyed by the last Hanged Man (for Glass Joker).
    pub last_hanged_glass: u32,
    /// Aura's check: the single highlighted card has no edition.
    pub hand_targets_editionless_first: bool,
}

impl Game {
    /// An empty in-blind state for a given seed (no deck yet).
    pub fn empty(seed: &[u8]) -> Self {
        let mut hands = [HandStats { visible: false, level: 1.0, mult: 0.0, chips: 0.0, played: 0.0, played_this_round: 0.0 };
            NUM_HANDS];
        for (i, h) in crate::data::ALL_HANDS.iter().enumerate() {
            let p = h.proto();
            hands[i] = HandStats {
                visible: p.visible,
                level: p.level,
                mult: p.mult,
                chips: p.chips,
                played: p.played,
                played_this_round: p.played_this_round,
            };
        }
        Game {
            rng: PseudoRandom::new(seed),
            next_node_id: 1,
            next_sort_id: 0,
            next_playing_card: 0,
            pcards: ArrayVec::new(),
            playing_cards: ArrayVec::new(),
            deck: ArrayVec::new(),
            hand: ArrayVec::new(),
            play: ArrayVec::new(),
            discard: ArrayVec::new(),
            jokers: ArrayVec::new(),
            consumeables: ArrayVec::new(),
            joker_limit: 5.0,
            consumeable_limit: 2.0,
            hand_limit: 8.0,
            hand_real_limit: None,
            hand_sort_suit: false,
            overlay_menu: false,
            pending_certificates: 0,
            pending_double_tags: 0,
            pending_recost: false,
            eor_hold: None,
            hands,
            last_hand_played: None,
            dollars: 0.0,
            dollar_buffer: 0.0,
            probabilities_normal: 1.0,
            used_vouchers: [false; NUM_CENTERS],
            current_round: CurrentRound {
                hands_left: 0.0,
                hands_played: 0.0,
                discards_left: 0.0,
                discards_used: 0.0,
                idol_card: (Suit::Spades, Rank::Ace),
                mail_card: Rank::Ace,
                ancient_card: Suit::Spades,
                castle_card: Suit::Spades,
                most_played_poker_hand: H::HighCard,
                reroll_cost: 5.0,
                free_rerolls: 0.0,
                dollars: 0.0,
            },
            hands_played: 0.0,
            skips: 0.0,
            starting_deck_size: 52.0,
            consumeable_buffer: 0.0,
            joker_buffer: 0.0,
            tarot_usage_total: None,
            modifiers: Modifiers::default(),
            back: C::b_red,
            blind: BlindState::none(),
            chips: 0.0,
            round_resets_hands: 4.0,
            ante: 1.0,
            cards_played: [(0.0, [false; 4]); 13],
            deferred: ArrayVec::new(),
            pending_creates: ArrayVec::new(),
            oracle: Default::default(),
            run: Default::default(),
            shop_jokers: ArrayVec::new(),
            shop_vouchers: ArrayVec::new(),
            shop_booster: ArrayVec::new(),
            pack_cards: ArrayVec::new(),
            last_hanged_glass: 0,
            hand_targets_editionless_first: false,
        }
    }

    #[inline]
    pub fn hand_stats(&self, h: H) -> &HandStats {
        &self.hands[h as usize]
    }
    #[inline]
    pub fn hand_stats_mut(&mut self, h: H) -> &mut HandStats {
        &mut self.hands[h as usize]
    }

    #[inline]
    pub fn pc(&self, id: PcId) -> &PlayingCard {
        &self.pcards[id as usize]
    }
    #[inline]
    pub fn pc_mut(&mut self, id: PcId) -> &mut PlayingCard {
        &mut self.pcards[id as usize]
    }

    /// Set a playing card's `unique_val` (= 1 - ID/1603301) from the live game
    /// or the reference, e.g. when replaying in lockstep with an external process.
    pub fn set_unique_val(&mut self, id: PcId, unique_val: f64) {
        self.pc_mut(id).node_id = ((1.0 - unique_val) * 1603301.0).round() as u32;
    }

    /// Allocate a Node ID as `Node:init` does.
    pub fn new_node_id(&mut self) -> u32 {
        let id = self.next_node_id;
        self.next_node_id += 1;
        id
    }

    /// Create a playing card the way `Card:init` does (sort_id, three
    /// cosmetic `math.random` draws for `discard_pos`), added to the arena and
    /// `G.playing_cards` but to no area.
    pub fn new_playing_card(&mut self, suit: Suit, rank: Rank, center: C) -> PcId {
        self.next_playing_card += 1;
        let pcn = self.next_playing_card;
        let node = self.new_node_id();
        self.next_sort_id += 1;
        let sort_id = self.next_sort_id;
        // discard_pos = {r = 3.6*(math.random()-0.5), x = math.random(), y = math.random()}
        self.rng.math.random();
        self.rng.math.random();
        self.rng.math.random();
        let id = self.pcards.len() as PcId;
        self.pcards.push(PlayingCard::new(suit, rank, center, node, sort_id, pcn));
        self.playing_cards.push(id);
        if !self.overlay_menu {
            self.mark_used(center);
        }
        id
    }

    /// Create a Joker/consumable card (`Card:init` + `set_ability`), without
    /// placing it.
    pub fn new_card(&mut self, center: C) -> Card {
        let node = self.new_node_id();
        self.next_sort_id += 1;
        let sort_id = self.next_sort_id;
        let ability = Card::ability_for(center, self.hands_played);
        self.rng.math.random();
        self.rng.math.random();
        self.rng.math.random();
        let mut ability = ability;
        if center == C::j_todo_list {
            ability.to_do_poker_hand = Some(self.roll_to_do(None, b"to_do"));
        }
        let mut c = Card {
            center,
            node_id: node,
            sort_id,
            edition: Default::default(),
            ability,
            debuff: false,
            base_cost: center.proto().cost.unwrap_or(1.0),
            extra_cost: 0.0,
            cost: 0.0,
            sell_cost: 0.0,
            facing_back: false,
            getting_sliced: false,
            pinned: false,
            added_to_deck: false,
            front: None,
            seal: None,
            booster_pos: None,
        };
        self.set_cost(&mut c);
        c
    }

    /// To Do List's hand: a visible hand (pairs(G.GAME.hands) order) other than `old`.
    pub fn roll_to_do(&mut self, old: Option<crate::data::H>, key: &[u8]) -> crate::data::H {
        let hands: Vec<crate::data::H> = crate::data::pairs_order::HANDS.iter().copied().filter(|&h| self.hand_stats(h).visible).collect();
        loop {
            let seed = self.rng.pseudoseed(key);
            let h = hands[self.rng.element_index(hands.len(), seed)];
            if Some(h) != old {
                return h;
            }
        }
    }

    /// `Card:set_cost` (no shop context: inflation 0, no discount yet).
    pub fn set_cost(&self, c: &mut Card) {
        use crate::card::Edition;
        c.extra_cost = 0.0;
        c.extra_cost += match c.edition {
            Edition::Holo => 3.0,
            Edition::Foil => 2.0,
            Edition::Polychrome | Edition::Negative => 5.0,
            Edition::None => 0.0,
        };
        c.cost = ((c.base_cost + c.extra_cost + 0.5) * 100.0 / 100.0).floor().max(1.0);
        if c.ability.rental {
            c.cost = 1.0;
        }
        c.sell_cost = (c.cost / 2.0).floor().max(1.0) + c.ability.extra_value;
    }

    /// `find_joker(name)` non-empty (non-debuffed jokers and consumables).
    #[inline]
    pub fn has_joker(&self, center: C) -> bool {
        self.jokers.iter().any(|j| j.center == center && !j.debuff)
            || self.consumeables.iter().any(|j| j.center == center && !j.debuff)
    }

    /// `Card:update` for one card; `me` is its index in `G.jokers` if there.
    pub fn update_card(&mut self, c: &mut Card, me: Option<usize>) {
        let jl = self.jokers.len();
        match c.center {
            C::j_throwback => {
                let e = c.ability.extra_n();
                c.ability.x_mult = 1.0 + self.skips * e;
            }
            C::j_drivers_license => {
                let n = self.playing_cards.iter().filter(|&&p| self.pc(p).center != C::c_base).count();
                c.ability.driver_tally = Some(n as f64);
            }
            C::j_steel_joker => {
                let n = self.playing_cards.iter().filter(|&&p| self.pc(p).center == C::m_steel).count();
                c.ability.steel_tally = n as f64;
            }
            C::j_cloud_9 => {
                // get_id draws from math.random for Stone cards.
                let mut n = 0.0;
                for k in 0..self.playing_cards.len() {
                    let p = self.playing_cards[k];
                    let pc = self.pcards[p as usize];
                    if pc.get_id(&mut self.rng.math) == 9 {
                        n += 1.0;
                    }
                }
                c.ability.nine_tally = n;
            }
            C::j_stone => {
                let n = self.playing_cards.iter().filter(|&&p| self.pc(p).center == C::m_stone).count();
                c.ability.stone_tally = n as f64;
            }
            C::j_stencil => {
                let mut x = self.joker_limit - jl as f64;
                for j in 0..jl {
                    if self.jokers[j].center == C::j_stencil {
                        x += 1.0;
                    }
                }
                c.ability.x_mult = x;
            }
            C::j_swashbuckler => {
                let mut s = 0.0;
                for j in 0..jl {
                    if Some(j) != me {
                        s += self.jokers[j].sell_cost;
                    }
                }
                c.ability.mult = s;
            }
            C::c_temperance => {
                let mut m = 0.0;
                for j in self.jokers.iter() {
                    if j.is_joker() {
                        m += j.sell_cost;
                    }
                }
                c.ability.money = m.min(c.ability.extra_n());
            }
            _ => {}
        }
    }

    /// Recompute the values `Card:update` derives every frame (tallies,
    /// Stencil, Throwback, Swashbuckler).
    pub fn update_cards(&mut self) {
        // Card:update runs for every Card (G.I.CARD): Jokers, consumables, shop cards.
        for i in 0..self.jokers.len() {
            let mut c = self.jokers[i];
            self.update_card(&mut c, Some(i));
            self.jokers[i] = c;
        }
        for i in 0..self.consumeables.len() {
            let mut c = self.consumeables[i];
            self.update_card(&mut c, None);
            self.consumeables[i] = c;
        }
        for i in 0..self.shop_jokers.len() {
            let mut c = self.shop_jokers[i];
            self.update_card(&mut c, None);
            self.shop_jokers[i] = c;
        }
        for i in 0..self.pack_cards.len() {
            let mut c = self.pack_cards[i];
            self.update_card(&mut c, None);
            self.pack_cards[i] = c;
        }
        for c in self.pcards.iter_mut() {
            if c.perma_debuff {
                c.debuff = true;
            }
        }
    }
}
