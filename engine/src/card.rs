//! Cards: playing cards (compact) and everything else (Jokers, consumables,
//! vouchers, boosters), mirroring `card.lua`.

use crate::data::{Extra, ExtraTable, Set, C, H};
use crate::rng::LuaRandom;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum Suit {
    Spades,
    Hearts,
    Clubs,
    Diamonds,
}

impl Suit {
    pub const ALL: [Suit; 4] = [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds];
    pub fn name(self) -> &'static str {
        match self {
            Suit::Spades => "Spades",
            Suit::Hearts => "Hearts",
            Suit::Clubs => "Clubs",
            Suit::Diamonds => "Diamonds",
        }
    }
    pub fn from_name(s: &str) -> Option<Suit> {
        match s {
            "Spades" => Some(Suit::Spades),
            "Hearts" => Some(Suit::Hearts),
            "Clubs" => Some(Suit::Clubs),
            "Diamonds" => Some(Suit::Diamonds),
            _ => None,
        }
    }
    /// `P_CARDS` key prefix.
    pub fn letter(self) -> char {
        match self {
            Suit::Spades => 'S',
            Suit::Hearts => 'H',
            Suit::Clubs => 'C',
            Suit::Diamonds => 'D',
        }
    }
    /// `base.suit_nominal` (set_base).
    pub fn nominal(self) -> f64 {
        match self {
            Suit::Diamonds => 0.01,
            Suit::Clubs => 0.02,
            Suit::Hearts => 0.03,
            Suit::Spades => 0.04,
        }
    }
    /// `base.suit_nominal_original` default.
    pub fn nominal_original(self) -> f64 {
        match self {
            Suit::Diamonds => 0.001,
            Suit::Clubs => 0.002,
            Suit::Hearts => 0.003,
            Suit::Spades => 0.004,
        }
    }
    pub fn is_red(self) -> bool {
        matches!(self, Suit::Hearts | Suit::Diamonds)
    }
}

/// `base.value`; the discriminant is `base.id`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum Rank {
    Two = 2,
    Three,
    Four,
    Five,
    Six,
    Seven,
    Eight,
    Nine,
    Ten,
    Jack,
    Queen,
    King,
    Ace,
}

impl Rank {
    pub const ALL: [Rank; 13] = [
        Rank::Two,
        Rank::Three,
        Rank::Four,
        Rank::Five,
        Rank::Six,
        Rank::Seven,
        Rank::Eight,
        Rank::Nine,
        Rank::Ten,
        Rank::Jack,
        Rank::Queen,
        Rank::King,
        Rank::Ace,
    ];
    pub fn id(self) -> i32 {
        self as i32
    }
    pub fn from_id(id: i32) -> Option<Rank> {
        if (2..=14).contains(&id) {
            Some(Rank::ALL[(id - 2) as usize])
        } else {
            None
        }
    }
    /// `base.value` string.
    pub fn value(self) -> &'static str {
        ["2", "3", "4", "5", "6", "7", "8", "9", "10", "Jack", "Queen", "King", "Ace"][self as usize - 2]
    }
    pub fn from_value(s: &str) -> Option<Rank> {
        Rank::ALL.iter().copied().find(|r| r.value() == s)
    }
    /// `P_CARDS` key suffix.
    pub fn letter(self) -> &'static str {
        ["2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"][self as usize - 2]
    }
    pub fn from_letter(s: &str) -> Option<Rank> {
        Rank::ALL.iter().copied().find(|r| r.letter() == s)
    }
    /// `base.nominal`.
    pub fn nominal(self) -> f64 {
        match self {
            Rank::Jack | Rank::Queen | Rank::King => 10.0,
            Rank::Ace => 11.0,
            r => r as i32 as f64,
        }
    }
    /// `base.face_nominal`.
    pub fn face_nominal(self) -> f64 {
        match self {
            Rank::Jack => 0.1,
            Rank::Queen => 0.2,
            Rank::King => 0.3,
            Rank::Ace => 0.4,
            _ => 0.0,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash, Default)]
#[repr(u8)]
pub enum Edition {
    #[default]
    None,
    Foil,
    Holo,
    Polychrome,
    Negative,
}

impl Edition {
    pub fn key(self) -> Option<&'static str> {
        match self {
            Edition::None => None,
            Edition::Foil => Some("foil"),
            Edition::Holo => Some("holo"),
            Edition::Polychrome => Some("polychrome"),
            Edition::Negative => Some("negative"),
        }
    }
    pub fn from_key(s: &str) -> Option<Edition> {
        match s {
            "foil" | "e_foil" => Some(Edition::Foil),
            "holo" | "e_holo" => Some(Edition::Holo),
            "polychrome" | "e_polychrome" => Some(Edition::Polychrome),
            "negative" | "e_negative" => Some(Edition::Negative),
            "" | "base" | "e_base" => Some(Edition::None),
            _ => None,
        }
    }
    /// `edition.chips` (foil).
    pub fn chips(self) -> Option<f64> {
        if self == Edition::Foil {
            C::e_foil.proto().config.extra_num()
        } else {
            None
        }
    }
    /// `edition.mult` (holo).
    pub fn mult(self) -> Option<f64> {
        if self == Edition::Holo {
            C::e_holo.proto().config.extra_num()
        } else {
            None
        }
    }
    /// `edition.x_mult` (polychrome).
    pub fn x_mult(self) -> Option<f64> {
        if self == Edition::Polychrome {
            C::e_polychrome.proto().config.extra_num()
        } else {
            None
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
#[repr(u8)]
pub enum SealKind {
    Gold,
    Red,
    Blue,
    Purple,
}

impl SealKind {
    pub fn name(self) -> &'static str {
        match self {
            SealKind::Gold => "Gold",
            SealKind::Red => "Red",
            SealKind::Blue => "Blue",
            SealKind::Purple => "Purple",
        }
    }
    pub fn from_name(s: &str) -> Option<SealKind> {
        match s {
            "Gold" => Some(SealKind::Gold),
            "Red" => Some(SealKind::Red),
            "Blue" => Some(SealKind::Blue),
            "Purple" => Some(SealKind::Purple),
            _ => None,
        }
    }
}

/// `Node` ID -> `unique_val = 1 - ID/1603301` (Card:init).
#[inline]
pub fn unique_val(node_id: u32) -> f64 {
    1.0 - node_id as f64 / 1603301.0
}

/// A playing card. Ability fields that only depend on the enhancement
/// (`config.center`) are read from the prototype; only mutable state is
/// stored.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PlayingCard {
    /// `G.playing_card` counter value (params.playing_card).
    pub playing_card: u32,
    /// Node ID (for `unique_val`).
    pub node_id: u32,
    pub sort_id: u32,
    /// `base.suit` / `base.value`.
    pub suit: Suit,
    pub rank: Rank,
    /// `base.original_value`.
    pub original_rank: Rank,
    /// `base.suit_nominal_original`.
    pub suit_nominal_original: f64,
    pub times_played: u32,
    /// Enhancement center: `c_base` or an `m_*`.
    pub center: C,
    pub edition: Edition,
    pub seal: Option<SealKind>,
    pub debuff: bool,
    pub perma_debuff: bool,
    pub perma_bonus: f64,
    pub forced_selection: bool,
    pub played_this_ante: bool,
    pub wheel_flipped: bool,
    pub facing_back: bool,
    pub vampired: bool,
    pub lucky_trigger: bool,
    pub shattered: bool,
    pub destroyed: bool,
    /// Removed from the game (dissolved/shattered); kept in the arena.
    pub removed: bool,
}

impl PlayingCard {
    pub fn new(suit: Suit, rank: Rank, center: C, node_id: u32, sort_id: u32, playing_card: u32) -> Self {
        PlayingCard {
            playing_card,
            node_id,
            sort_id,
            suit,
            rank,
            original_rank: rank,
            suit_nominal_original: suit.nominal_original(),
            times_played: 0,
            center,
            edition: Edition::None,
            seal: None,
            debuff: false,
            perma_debuff: false,
            perma_bonus: 0.0,
            forced_selection: false,
            played_this_ante: false,
            wheel_flipped: false,
            facing_back: false,
            vampired: false,
            lucky_trigger: false,
            shattered: false,
            destroyed: false,
            removed: false,
        }
    }

    #[inline]
    pub fn is_stone(&self) -> bool {
        self.center == C::m_stone
    }
    #[inline]
    pub fn is_wild(&self) -> bool {
        self.center == C::m_wild
    }

    /// `ability.bonus`.
    #[inline]
    pub fn bonus(&self) -> f64 {
        self.center.proto().config.bonus.unwrap_or(0.0)
    }
    /// `ability.mult`.
    #[inline]
    pub fn ability_mult(&self) -> f64 {
        self.center.proto().config.mult.unwrap_or(0.0)
    }
    /// `ability.x_mult`.
    #[inline]
    pub fn ability_x_mult(&self) -> f64 {
        self.center.proto().config.Xmult.unwrap_or(1.0)
    }
    #[inline]
    pub fn ability_h_mult(&self) -> f64 {
        0.0
    }
    #[inline]
    pub fn ability_h_x_mult(&self) -> f64 {
        self.center.proto().config.h_x_mult.unwrap_or(0.0)
    }
    #[inline]
    pub fn ability_h_dollars(&self) -> f64 {
        self.center.proto().config.h_dollars.unwrap_or(0.0)
    }
    #[inline]
    pub fn ability_p_dollars(&self) -> f64 {
        self.center.proto().config.p_dollars.unwrap_or(0.0)
    }
    /// Glass Card `ability.extra` (odds).
    #[inline]
    pub fn ability_extra_num(&self) -> f64 {
        self.center.proto().config.extra_num().unwrap_or(0.0)
    }

    /// `Card:get_id()`. Stone cards draw from the global `math.random`.
    #[inline]
    pub fn get_id(&self, math: &mut LuaRandom) -> i32 {
        if self.is_stone() && !self.vampired {
            return -(math.random2(100.0, 1000000.0) as i32);
        }
        self.rank.id()
    }

    /// `Card:get_nominal(mod)`.
    pub fn get_nominal(&self, suit_mod: bool) -> f64 {
        let mut mult = 1.0;
        if suit_mod {
            mult = 1000.0;
        }
        if self.is_stone() {
            mult = -1000.0;
        }
        self.rank.nominal() + self.suit.nominal() * mult + self.suit_nominal_original * 0.0001 * mult + self.rank.face_nominal()
            + 0.000001 * unique_val(self.node_id)
    }

    /// `Card:get_chip_bonus()`.
    pub fn get_chip_bonus(&self) -> f64 {
        if self.debuff {
            return 0.0;
        }
        if self.is_stone() {
            return self.bonus() + self.perma_bonus;
        }
        self.rank.nominal() + self.bonus() + self.perma_bonus
    }

    /// `Card:get_chip_x_mult()`.
    pub fn get_chip_x_mult(&self) -> f64 {
        if self.debuff {
            return 0.0;
        }
        let x = self.ability_x_mult();
        if x <= 1.0 {
            return 0.0;
        }
        x
    }

    pub fn get_chip_h_mult(&self) -> f64 {
        if self.debuff {
            return 0.0;
        }
        self.ability_h_mult()
    }

    pub fn get_chip_h_x_mult(&self) -> f64 {
        if self.debuff {
            return 0.0;
        }
        self.ability_h_x_mult()
    }

    /// `Card:get_seal(bypass_debuff)`.
    pub fn get_seal(&self, bypass_debuff: bool) -> Option<SealKind> {
        if self.debuff && !bypass_debuff {
            return None;
        }
        self.seal
    }

    /// `P_CARDS` key, e.g. `H_T`.
    pub fn card_key(&self) -> String {
        format!("{}_{}", self.suit.letter(), self.rank.letter())
    }
}

/// `card.ability` for non-playing cards.
#[derive(Clone, Copy, Debug)]
pub struct Ability {
    pub mult: f64,
    pub h_mult: f64,
    pub h_x_mult: f64,
    pub h_dollars: f64,
    pub p_dollars: f64,
    pub t_mult: f64,
    pub t_chips: f64,
    pub x_mult: f64,
    pub h_size: f64,
    pub d_size: f64,
    pub extra: Extra,
    pub extra_value: f64,
    /// `ability.type` ('' -> None): a poker hand for Jokers.
    pub type_: Option<H>,
    pub perma_bonus: f64,
    pub bonus: f64,
    pub forced_selection: bool,
    pub eternal: bool,
    pub perishable: bool,
    pub perish_tally: f64,
    pub rental: bool,
    pub couponed: bool,
    // Joker-specific fields set in set_ability / update.
    pub to_do_poker_hand: Option<H>,
    pub caino_xmult: f64,
    pub yorick_discards: f64,
    pub burnt_hand: f64,
    pub loyalty_remaining: f64,
    pub invis_rounds: f64,
    pub hands_played_at_create: f64,
    pub stone_tally: f64,
    pub steel_tally: f64,
    pub nine_tally: f64,
    /// `driver_tally` (nil until the first update).
    pub driver_tally: Option<f64>,
    pub money: f64,
    /// A negative card debuffed while added: its slot goes when it is removed.
    pub queue_negative_removal: bool,
}

/// A Joker, consumable, voucher or booster.
#[derive(Clone, Copy, Debug)]
pub struct Card {
    pub center: C,
    pub node_id: u32,
    pub sort_id: u32,
    pub edition: Edition,
    pub ability: Ability,
    pub debuff: bool,
    pub base_cost: f64,
    pub extra_cost: f64,
    pub cost: f64,
    pub sell_cost: f64,
    pub facing_back: bool,
    pub getting_sliced: bool,
    pub pinned: bool,
    pub added_to_deck: bool,
    /// A playing card sold in the shop or a Standard pack: its front and seal.
    pub front: Option<(Suit, Rank)>,
    pub seal: Option<SealKind>,
    /// `ability.booster_pos` for shop packs (0-based).
    pub booster_pos: Option<usize>,
}

impl Card {
    /// Fresh ability table from `Card:set_ability` (the parts that do not
    /// touch game state; the caller handles To Do List etc).
    pub fn ability_for(center: C, hands_played: f64) -> Ability {
        let p = center.proto();
        let cfg = &p.config;
        let extra = cfg.extra;
        let mut a = Ability {
            mult: cfg.mult.unwrap_or(0.0),
            h_mult: 0.0,
            h_x_mult: cfg.h_x_mult.unwrap_or(0.0),
            h_dollars: cfg.h_dollars.unwrap_or(0.0),
            p_dollars: cfg.p_dollars.unwrap_or(0.0),
            t_mult: cfg.t_mult.unwrap_or(0.0),
            t_chips: cfg.t_chips.unwrap_or(0.0),
            x_mult: cfg.Xmult.unwrap_or(1.0),
            h_size: cfg.h_size.unwrap_or(0.0),
            d_size: cfg.d_size.unwrap_or(0.0),
            extra,
            extra_value: 0.0,
            type_: cfg.type_.and_then(H::from_name),
            perma_bonus: 0.0,
            bonus: cfg.bonus.unwrap_or(0.0),
            forced_selection: false,
            eternal: false,
            perishable: false,
            perish_tally: 0.0,
            rental: false,
            couponed: false,
            to_do_poker_hand: None,
            caino_xmult: 0.0,
            yorick_discards: 0.0,
            burnt_hand: 0.0,
            loyalty_remaining: 0.0,
            invis_rounds: 0.0,
            hands_played_at_create: hands_played,
            stone_tally: 0.0,
            steel_tally: 0.0,
            nine_tally: 0.0,
            driver_tally: None,
            money: 0.0,
            queue_negative_removal: false,
        };
        match center {
            C::j_invisible => a.invis_rounds = 0.0,
            C::j_caino => a.caino_xmult = 1.0,
            C::j_yorick => a.yorick_discards = a.ext().discards.unwrap(),
            C::j_loyalty_card => {
                a.burnt_hand = 0.0;
                a.loyalty_remaining = a.ext().every.unwrap();
            }
            _ => {}
        }
        a
    }

    pub fn set(&self) -> Set {
        self.center.proto().set
    }
    pub fn is_joker(&self) -> bool {
        self.set() == Set::Joker
    }
}

impl Ability {
    /// `ability.extra` as a table (panics if it is not one: a Lua error).
    #[inline]
    pub fn ext(&self) -> &ExtraTable {
        match &self.extra {
            Extra::Table(t) => t,
            e => panic!("ability.extra is not a table: {e:?}"),
        }
    }
    #[inline]
    pub fn ext_mut(&mut self) -> &mut ExtraTable {
        match &mut self.extra {
            Extra::Table(t) => t,
            e => panic!("ability.extra is not a table: {e:?}"),
        }
    }
    /// `ability.extra` as a number.
    #[inline]
    pub fn extra_n(&self) -> f64 {
        match self.extra {
            Extra::Num(x) => x,
            e => panic!("ability.extra is not a number: {e:?}"),
        }
    }
    #[inline]
    pub fn set_extra_n(&mut self, x: f64) {
        self.extra = Extra::Num(x);
    }
}
