//! Scoring: `G.FUNCS.evaluate_play` (state_events.lua), `eval_card`
//! (common_events.lua) and the scoring contexts of `Card:calculate_joker`
//! (card.lua). Ported statement by statement: the order of every float
//! operation and of every RNG draw (including Stone `get_id`) follows the game.

use arrayvec::ArrayVec;

use crate::card::{Edition, SealKind, Suit};
use crate::data::{Extra, C, H};
use crate::game::{Game, PcId};
use crate::poker::{Group, PokerHands};

/// Who a calculate_joker call is about: a card in `G.jokers` or `G.consumeables`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Owner {
    Joker(usize),
    Cons(usize),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Area {
    Play,
    Hand,
    Jokers,
    None,
}

/// The flag that selects a `calculate_joker` branch.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    /// `playing_card_added` with `#context.cards`.
    PlayingCardAdded(u32),
    PreDiscard { hook: bool },
    Discard,
    DestroyingCard(PcId),
    RemovePlayingCards,
    DebuffedHand,
    Individual,
    Repetition,
    OtherJoker(Owner),
    Before,
    After,
    /// `joker_main` (the final `else` branch).
    Main,
}

/// A `context` table. `blueprint`/`blueprint_card` are written by Blueprint
/// and Brainstorm and persist for the rest of that call, as in Lua.
#[derive(Clone, Copy)]
pub struct Ctx<'a> {
    pub kind: Kind,
    pub area: Area,
    pub full_hand: &'a [PcId],
    pub scoring_hand: &'a [PcId],
    pub scoring_name: Option<H>,
    pub poker_hands: Option<&'a PokerHands>,
    pub other_card: Option<PcId>,
    /// Mime / Red Seal on held cards: `next(card_effects[1]) or #card_effects > 1`.
    pub card_effects_any: bool,
    pub removed: &'a [PcId],
    pub blueprint: u32,
    pub blueprint_card: Option<Owner>,
}

impl<'a> Ctx<'a> {
    pub fn new(kind: Kind, area: Area) -> Self {
        Ctx {
            kind,
            area,
            full_hand: &[],
            scoring_hand: &[],
            scoring_name: None,
            poker_hands: None,
            other_card: None,
            card_effects_any: false,
            removed: &[],
            blueprint: 0,
            blueprint_card: None,
        }
    }
    fn has(&self, h: H) -> bool {
        self.poker_hands.map_or(false, |p| p.has(h))
    }
}

/// Work queued as events during scoring, run after `evaluate_play` returns.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Deferred {
    /// `ease_dollars(x)` (non-instant).
    Dollars(f64),
    /// `create_card(set, G.consumeables, ..., key_append)` + emplace.
    CreateConsumable { set: crate::data::Set, key_append: &'static str },
    /// DNA: the copy is already in hand; `start_materialize` only.
    Nothing,
    /// A Joker that removes itself (Ice Cream, Seltzer): `G.jokers:remove_card` by sort_id.
    RemoveJoker(u32),
    /// Destroyed/shattered playing card dissolves (removed from play).
    DissolveCard(PcId),
    /// Caino/Glass Joker updates queued in nested events.
    GlassJoker { sort_id: u32, add: f64 },
    /// `G.GAME.dollar_buffer = 0`.
    ResetDollarBuffer,
    /// Vampire's event clears `vampired`.
    Unvampire(PcId),
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ExtraEff {
    pub mult_mod: Option<f64>,
    pub chip_mod: Option<f64>,
    pub swap: bool,
    /// 8 Ball: create a Tarot when the effect is applied.
    pub func_tarot: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EditionEff {
    pub chip_mod: Option<f64>,
    pub mult_mod: Option<f64>,
    pub x_mult_mod: Option<f64>,
}

/// A returned effect table.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Effect {
    pub chips: Option<f64>,
    pub mult: Option<f64>,
    pub x_mult: Option<f64>,
    pub h_mult: Option<f64>,
    pub p_dollars: Option<f64>,
    pub dollars: Option<f64>,
    pub mult_mod: Option<f64>,
    pub chip_mod: Option<f64>,
    pub xmult_mod: Option<f64>,
    pub repetitions: Option<f64>,
    pub level_up: bool,
    pub message: bool,
    pub extra: Option<ExtraEff>,
    pub edition: Option<EditionEff>,
    pub playing_cards_created: bool,
    /// Trading Card: destroy the discarded card.
    pub remove: bool,
    /// Non-empty table (`next(t)`); every constructor sets it.
    pub nonempty: bool,
}

impl Effect {
    fn msg() -> Self {
        Effect { message: true, nonempty: true, ..Default::default() }
    }
    fn mult_mod(x: f64) -> Self {
        Effect { mult_mod: Some(x), message: true, nonempty: true, ..Default::default() }
    }
    fn chip_mod(x: f64) -> Self {
        Effect { chip_mod: Some(x), message: true, nonempty: true, ..Default::default() }
    }
    fn xmult_mod(x: f64) -> Self {
        Effect { xmult_mod: Some(x), message: true, nonempty: true, ..Default::default() }
    }
    fn chips(x: f64) -> Self {
        Effect { chips: Some(x), nonempty: true, ..Default::default() }
    }
    fn mult(x: f64) -> Self {
        Effect { mult: Some(x), nonempty: true, ..Default::default() }
    }
    fn x_mult(x: f64) -> Self {
        Effect { x_mult: Some(x), nonempty: true, ..Default::default() }
    }
    fn dollars(x: f64) -> Self {
        Effect { dollars: Some(x), nonempty: true, ..Default::default() }
    }
    fn reps(x: f64) -> Self {
        Effect { repetitions: Some(x), message: true, nonempty: true, ..Default::default() }
    }
}

/// Result of one played hand.
#[derive(Clone, Debug, PartialEq)]
pub struct PlayOutcome {
    pub hand: Option<H>,
    pub royal: bool,
    pub debuffed: bool,
    pub scoring_hand: Group,
    pub chips: f64,
    pub mult: f64,
    /// `math.floor(hand_chips*mult)` added to `G.GAME.chips`.
    pub score: f64,
    pub destroyed: ArrayVec<PcId, 8>,
}

impl Game {
    fn owner_card(&self, o: Owner) -> &crate::card::Card {
        match o {
            Owner::Joker(i) => &self.jokers[i],
            Owner::Cons(i) => &self.consumeables[i],
        }
    }

    #[inline]
    fn mod_chips(&self, c: f64) -> f64 {
        if self.modifiers.chips_dollar_cap {
            return c.min(self.dollars.max(0.0));
        }
        c
    }
    #[inline]
    fn mod_mult(&self, m: f64) -> f64 {
        m
    }

    fn cons_room(&self) -> bool {
        (self.consumeables.len() as f64) + self.consumeable_buffer < self.consumeable_limit
    }

    /// `level_up_hand(card, hand, instant, amount)`.
    pub fn level_up_hand(&mut self, hand: H, amount: f64) {
        let p = hand.proto();
        let h = self.hand_stats_mut(hand);
        h.level = (h.level + amount).max(0.0);
        h.mult = (p.s_mult + p.l_mult * (h.level - 1.0)).max(1.0);
        h.chips = (p.s_chips + p.l_chips * (h.level - 1.0)).max(0.0);
    }

    /// `Card:get_chip_mult()` for a playing card (Lucky Card draws).
    fn get_chip_mult(&mut self, id: PcId) -> f64 {
        let c = *self.pc(id);
        if c.debuff {
            return 0.0;
        }
        if c.center == C::m_lucky {
            if self.chance(b"lucky_mult", self.probabilities_normal / 5.0) {
                self.pc_mut(id).lucky_trigger = true;
                return c.ability_mult();
            }
            return 0.0;
        }
        c.ability_mult()
    }

    /// `Card:get_p_dollars()`.
    fn get_p_dollars(&mut self, id: PcId) -> f64 {
        let c = *self.pc(id);
        if c.debuff {
            return 0.0;
        }
        let mut ret = 0.0;
        if c.seal == Some(SealKind::Gold) {
            ret += 3.0;
        }
        if c.ability_p_dollars() > 0.0 {
            if c.center == C::m_lucky {
                if self.chance(b"lucky_money", self.probabilities_normal / 15.0) {
                    self.pc_mut(id).lucky_trigger = true;
                    ret += c.ability_p_dollars();
                }
            } else {
                ret += c.ability_p_dollars();
            }
        }
        if ret > 0.0 {
            self.dollar_buffer += ret;
            self.deferred_reset_buffer();
        }
        ret
    }

    fn deferred_reset_buffer(&mut self) {
        self.defer(Deferred::ResetDollarBuffer);
    }

    fn defer(&mut self, d: Deferred) {
        self.deferred.push(d);
    }

    /// Run the work `evaluate_play` queued as events, in queue order.
    /// Consumable creation is kept for the round loop (`pending_creates`).
    pub fn run_deferred(&mut self) {
        let q = std::mem::take(&mut self.deferred);
        for d in q {
            match d {
                Deferred::Dollars(x) => self.dollars += x,
                Deferred::ResetDollarBuffer => self.dollar_buffer = 0.0,
                Deferred::Unvampire(id) => self.pc_mut(id).vampired = false,
                Deferred::GlassJoker { sort_id, add } => {
                    if let Some(j) = self.jokers.iter_mut().find(|j| j.sort_id == sort_id) {
                        j.ability.x_mult += add;
                    }
                }
                Deferred::RemoveJoker(sort_id) => {
                    // G.jokers:remove_card(self); self:remove()
                    self.destroy_joker(sort_id);
                }
                Deferred::DissolveCard(id) => {
                    let center = self.pc(id).center;
                    self.remove_playing_card(id);
                    self.unmark_used(center);
                }
                Deferred::CreateConsumable { set, key_append } => {
                    // create_card(set, G.consumeables, nil, nil, nil, nil, nil, key_append)
                    let mut c = self.create_card(set, crate::pools::Dest::Consumeables, false, None, false, None, key_append);
                    self.add_to_deck(&mut c, false);
                    self.consumeables.push(c);
                    self.consumeable_buffer = 0.0;
                }
                Deferred::Nothing => {}
            }
        }
    }

    /// `Card:remove()` for a playing card: out of every area and `G.playing_cards`.
    pub fn remove_playing_card(&mut self, id: PcId) {
        for a in [&mut self.deck, &mut self.hand, &mut self.play, &mut self.discard, &mut self.playing_cards] {
            if let Some(i) = a.iter().position(|&x| x == id) {
                a.remove(i);
            }
        }
        self.pc_mut(id).removed = true;
        // Card:remove renumbers playing_card over G.playing_cards.
        for k in 0..self.playing_cards.len() {
            let p = self.playing_cards[k];
            self.pc_mut(p).playing_card = k as u32 + 1;
        }
    }

    /// `Card:get_edition()` for a playing card.
    fn pc_edition(&self, id: PcId) -> Option<EditionEff> {
        let c = self.pc(id);
        if c.debuff || c.edition == Edition::None {
            return None;
        }
        Some(EditionEff { x_mult_mod: c.edition.x_mult(), mult_mod: c.edition.mult(), chip_mod: c.edition.chips() })
    }

    /// `Card:get_edition()` for a Joker/consumable.
    fn card_edition(&self, o: Owner) -> Option<EditionEff> {
        let c = self.owner_card(o);
        if c.debuff || c.edition == Edition::None {
            return None;
        }
        Some(EditionEff { x_mult_mod: c.edition.x_mult(), mult_mod: c.edition.mult(), chip_mod: c.edition.chips() })
    }

    /// `Card:calculate_seal(context)` for the repetition context.
    fn seal_repetition(&self, id: PcId) -> Option<f64> {
        let c = self.pc(id);
        if c.debuff {
            return None;
        }
        if c.seal == Some(SealKind::Red) {
            return Some(1.0);
        }
        None
    }

    pub fn seal_repetition_pub(&self, id: PcId) -> Option<f64> {
        self.seal_repetition(id)
    }

    fn joker_pos(&self, o: Owner) -> Option<usize> {
        match o {
            Owner::Joker(i) => Some(i),
            Owner::Cons(_) => None,
        }
    }

    /// `Card:calculate_joker(context)` for the contexts that scoring uses.
    pub fn calculate_joker(&mut self, me: Owner, ctx: &mut Ctx) -> Option<Effect> {
        let card = *self.owner_card(me);
        if card.debuff {
            return None;
        }
        let set = card.center.proto().set;
        if set == crate::data::Set::Planet && ctx.kind == Kind::Main && ctx.area == Area::Jokers {
            // context.joker_main is only set for the Main loop call.
            let ht = card.center.proto().config.hand_type.and_then(H::from_name);
            if self.used_vouchers[C::v_observatory as usize] && ht.is_some() && ht == ctx.scoring_name {
                return Some(Effect::xmult_mod(C::v_observatory.proto().config.extra_num().unwrap()));
            }
        }
        if set != crate::data::Set::Joker {
            return None;
        }
        let name = card.center;
        let njok = self.jokers.len();
        if name == C::j_blueprint || name == C::j_brainstorm {
            let other = if name == C::j_brainstorm {
                if njok > 0 { Some(0) } else { None }
            } else {
                let mut o = None;
                if let Owner::Joker(i) = me {
                    if i + 1 < njok {
                        o = Some(i + 1);
                    }
                }
                // `for i ... if G.jokers.cards[i] == self then other = cards[i+1]`:
                // a Blueprint outside G.jokers finds nothing.
                o
            };
            if let Some(oi) = other {
                if Owner::Joker(oi) != me {
                    ctx.blueprint += 1;
                    if ctx.blueprint_card.is_none() {
                        ctx.blueprint_card = Some(me);
                    }
                    if ctx.blueprint as usize > njok + 1 {
                        return None;
                    }
                    let r = self.calculate_joker(Owner::Joker(oi), ctx);
                    if let Some(mut r) = r {
                        r.nonempty = true;
                        return Some(r);
                    }
                }
            }
        }
        let bp = ctx.blueprint > 0;
        let a = card.ability;
        let mi = match me {
            Owner::Joker(i) => i,
            Owner::Cons(_) => usize::MAX,
        };
        match ctx.kind {
            Kind::DestroyingCard(_) if !bp => {
                if name == C::j_sixth_sense
                    && ctx.full_hand.len() == 1
                    && self.get_id(ctx.full_hand[0]) == 6
                    && self.current_round.hands_played == 0.0
                {
                    if self.cons_room() {
                        self.consumeable_buffer += 1.0;
                        self.defer(Deferred::CreateConsumable { set: crate::data::Set::Spectral, key_append: "sixth" });
                    }
                    return Some(Effect { nonempty: true, ..Default::default() }); // `return true`
                }
                None
            }
            Kind::RemovePlayingCards => {
                if name == C::j_caino && !bp {
                    let mut faces = 0.0;
                    for k in 0..ctx.removed.len() {
                        if self.is_face(ctx.removed[k], false) {
                            faces += 1.0;
                        }
                    }
                    if faces > 0.0 {
                        let e = self.jokers[mi].ability.extra_n();
                        self.jokers[mi].ability.caino_xmult += faces * e;
                    }
                    return None;
                }
                if name == C::j_glass && !bp {
                    let n = ctx.removed.iter().filter(|&&r| self.pc(r).shattered).count() as f64;
                    if n > 0.0 {
                        self.defer(Deferred::GlassJoker { sort_id: card.sort_id, add: a.extra_n() * n });
                    }
                    return None;
                }
                None
            }
            Kind::DebuffedHand => {
                if name == C::j_matador && self.blind.triggered {
                    let e = a.extra_n();
                    self.defer(Deferred::Dollars(e));
                    self.dollar_buffer += e;
                    self.deferred_reset_buffer();
                    return Some(Effect { dollars: Some(e), message: true, nonempty: true, ..Default::default() });
                }
                None
            }
            Kind::PlayingCardAdded(n) => {
                if card.getting_sliced {
                    return None;
                }
                if name == C::j_hologram && !bp && n > 0 {
                    self.jokers[mi].ability.x_mult += n as f64 * a.extra_n();
                }
                None
            }
            Kind::PreDiscard { hook } => {
                if name == C::j_burnt && self.current_round.discards_used <= 0.0 && !hook {
                    let (text, _, _, _) = self.get_poker_hand_info(ctx.full_hand);
                    if let Some(t) = text {
                        self.level_up_hand(t, 1.0);
                    }
                }
                None
            }
            Kind::Discard => self.joker_discard(me, &card, ctx),
            Kind::Individual => self.joker_individual(me, &card, ctx),
            Kind::Repetition => self.joker_repetition(&card, ctx),
            Kind::OtherJoker(other) => {
                if name == C::j_baseball
                    && matches!(other, Owner::Joker(_))
                    && self.owner_card(other).center.proto().rarity == Some(2.0)
                    && me != other
                {
                    return Some(Effect::xmult_mod(a.extra_n()));
                }
                None
            }
            Kind::Before | Kind::After | Kind::Main if ctx.area == Area::Jokers => match ctx.kind {
                Kind::Before => self.joker_before(me, &card, ctx),
                Kind::After => self.joker_after(me, &card, ctx),
                _ => self.joker_main(me, &card, ctx),
            },
            _ => None,
        }
    }

    fn joker_individual(&mut self, me: Owner, card: &crate::card::Card, ctx: &mut Ctx) -> Option<Effect> {
        let name = card.center;
        let a = card.ability;
        let bp = ctx.blueprint > 0;
        let p = self.probabilities_normal;
        let oc = ctx.other_card.unwrap();
        let mi = self.joker_pos(me).unwrap_or(usize::MAX);
        if ctx.area == Area::Play {
            if name == C::j_hiker {
                self.pc_mut(oc).perma_bonus += a.extra_n();
                return Some(Effect { extra: Some(ExtraEff::default()), nonempty: true, ..Default::default() });
            }
            if name == C::j_lucky_cat && self.pc(oc).lucky_trigger && !bp {
                self.jokers[mi].ability.x_mult += a.extra_n();
                return Some(Effect { extra: Some(ExtraEff::default()), nonempty: true, ..Default::default() });
            }
            if name == C::j_wee && self.get_id(oc) == 2 && !bp {
                let t = self.jokers[mi].ability.ext_mut();
                t.chips = crate::data::Of64::some(t.chips.unwrap() + t.chip_mod.unwrap());
                return Some(Effect { extra: Some(ExtraEff::default()), nonempty: true, ..Default::default() });
            }
            if name == C::j_photograph {
                let mut first_face = None;
                for k in 0..ctx.scoring_hand.len() {
                    if self.is_face(ctx.scoring_hand[k], false) {
                        first_face = Some(ctx.scoring_hand[k]);
                        break;
                    }
                }
                if Some(oc) == first_face {
                    return Some(Effect::x_mult(a.extra_n()));
                }
            }
            if name == C::j_8_ball && self.cons_room() {
                if self.get_id(oc) == 8 && self.chance(b"8ball", p / a.extra_n()) {
                    self.consumeable_buffer += 1.0;
                    return Some(Effect {
                        extra: Some(ExtraEff { func_tarot: true, ..Default::default() }),
                        nonempty: true,
                        ..Default::default()
                    });
                }
            }
            if name == C::j_idol
                && self.get_id(oc) == self.current_round.idol_card.1.id()
                && self.is_suit(self.pc(oc), self.current_round.idol_card.0, false, false)
            {
                return Some(Effect::x_mult(a.extra_n()));
            }
            if name == C::j_scary_face && self.is_face(oc, false) {
                return Some(Effect::chips(a.extra_n()));
            }
            if name == C::j_smiley && self.is_face(oc, false) {
                return Some(Effect::mult(a.extra_n()));
            }
            if name == C::j_ticket && self.pc(oc).center == C::m_gold {
                let e = a.extra_n();
                self.dollar_buffer += e;
                self.deferred_reset_buffer();
                return Some(Effect::dollars(e));
            }
            if name == C::j_scholar && self.get_id(oc) == 14 {
                let t = a.ext();
                return Some(Effect { chips: t.chips.get(), mult: t.mult.get(), nonempty: true, ..Default::default() });
            }
            if name == C::j_walkie_talkie && (self.get_id(oc) == 10 || self.get_id(oc) == 4) {
                let t = a.ext();
                return Some(Effect { chips: t.chips.get(), mult: t.mult.get(), nonempty: true, ..Default::default() });
            }
            if name == C::j_business && self.is_face(oc, false) && self.chance(b"business", p / a.extra_n()) {
                self.dollar_buffer += 2.0;
                self.deferred_reset_buffer();
                return Some(Effect::dollars(2.0));
            }
            if name == C::j_fibonacci
                && (self.get_id(oc) == 2
                    || self.get_id(oc) == 3
                    || self.get_id(oc) == 5
                    || self.get_id(oc) == 8
                    || self.get_id(oc) == 14)
            {
                return Some(Effect::mult(a.extra_n()));
            }
            if name == C::j_even_steven
                && self.get_id(oc) <= 10
                && self.get_id(oc) >= 0
                && lua_mod_i(self.get_id(oc), 2) == 0
            {
                return Some(Effect::mult(a.extra_n()));
            }
            if name == C::j_odd_todd
                && ((self.get_id(oc) <= 10 && self.get_id(oc) >= 0 && lua_mod_i(self.get_id(oc), 2) == 1)
                    || self.get_id(oc) == 14)
            {
                return Some(Effect::chips(a.extra_n()));
            }
            if name.proto().effect == Some("Suit Mult") {
                let t = a.ext();
                let suit = Suit::from_name(t.suit.unwrap()).unwrap();
                if self.is_suit(self.pc(oc), suit, false, false) {
                    return Some(Effect::mult(t.s_mult.unwrap()));
                }
            }
            if name == C::j_rough_gem && self.is_suit(self.pc(oc), Suit::Diamonds, false, false) {
                let e = a.extra_n();
                self.dollar_buffer += e;
                self.deferred_reset_buffer();
                return Some(Effect::dollars(e));
            }
            if name == C::j_onyx_agate && self.is_suit(self.pc(oc), Suit::Clubs, false, false) {
                return Some(Effect::mult(a.extra_n()));
            }
            if name == C::j_arrowhead && self.is_suit(self.pc(oc), Suit::Spades, false, false) {
                return Some(Effect::chips(a.extra_n()));
            }
            if name == C::j_bloodstone
                && self.is_suit(self.pc(oc), Suit::Hearts, false, false)
                && self.chance(b"bloodstone", p / a.ext().odds.unwrap())
            {
                return Some(Effect::x_mult(a.ext().Xmult.unwrap()));
            }
            if name == C::j_ancient && self.is_suit(self.pc(oc), self.current_round.ancient_card, false, false) {
                return Some(Effect::x_mult(a.extra_n()));
            }
            if name == C::j_triboulet && (self.get_id(oc) == 12 || self.get_id(oc) == 13) {
                return Some(Effect::x_mult(a.extra_n()));
            }
        }
        if ctx.area == Area::Hand {
            if name == C::j_shoot_the_moon && self.get_id(oc) == 12 {
                if self.pc(oc).debuff {
                    return Some(Effect::msg());
                }
                return Some(Effect { h_mult: Some(13.0), nonempty: true, ..Default::default() });
            }
            if name == C::j_baron && self.get_id(oc) == 13 {
                if self.pc(oc).debuff {
                    return Some(Effect::msg());
                }
                return Some(Effect::x_mult(a.extra_n()));
            }
            if name == C::j_reserved_parking
                && self.is_face(oc, false)
                && self.chance(b"parking", p / a.ext().odds.unwrap())
            {
                if self.pc(oc).debuff {
                    return Some(Effect::msg());
                }
                let d = a.ext().dollars.unwrap();
                self.dollar_buffer += d;
                self.deferred_reset_buffer();
                return Some(Effect::dollars(d));
            }
            if name == C::j_raised_fist {
                let (mut temp_mult, mut temp_id) = (15.0, 15);
                let mut raised = None;
                for k in 0..self.hand.len() {
                    let c = self.pc(self.hand[k]);
                    if temp_id >= c.rank.id() && !c.is_stone() {
                        temp_mult = c.rank.nominal();
                        temp_id = c.rank.id();
                        raised = Some(self.hand[k]);
                    }
                }
                if raised == Some(oc) {
                    if self.pc(oc).debuff {
                        return Some(Effect::msg());
                    }
                    return Some(Effect { h_mult: Some(2.0 * temp_mult), nonempty: true, ..Default::default() });
                }
            }
        }
        None
    }

    fn joker_repetition(&mut self, card: &crate::card::Card, ctx: &mut Ctx) -> Option<Effect> {
        let name = card.center;
        let a = card.ability;
        if ctx.area == Area::Play {
            let oc = ctx.other_card.unwrap();
            if name == C::j_sock_and_buskin && self.is_face(oc, false) {
                return Some(Effect::reps(a.extra_n()));
            }
            if name == C::j_hanging_chad && Some(&oc) == ctx.scoring_hand.first() {
                return Some(Effect::reps(a.extra_n()));
            }
            if name == C::j_dusk && self.current_round.hands_left == 0.0 {
                return Some(Effect::reps(a.extra_n()));
            }
            if name == C::j_selzer {
                return Some(Effect::reps(1.0));
            }
            if name == C::j_hack
                && (self.get_id(oc) == 2 || self.get_id(oc) == 3 || self.get_id(oc) == 4 || self.get_id(oc) == 5)
            {
                return Some(Effect::reps(a.extra_n()));
            }
        }
        if ctx.area == Area::Hand && name == C::j_mime && ctx.card_effects_any {
            return Some(Effect::reps(a.extra_n()));
        }
        None
    }

    fn joker_before(&mut self, me: Owner, card: &crate::card::Card, ctx: &mut Ctx) -> Option<Effect> {
        let name = card.center;
        let a = card.ability;
        let bp = ctx.blueprint > 0;
        let p = self.probabilities_normal;
        let mi = self.joker_pos(me).unwrap_or(usize::MAX);
        if name == C::j_trousers && (ctx.has(H::TwoPair) || ctx.has(H::FullHouse)) && !bp {
            self.jokers[mi].ability.mult += a.extra_n();
            return Some(Effect::msg());
        }
        if name == C::j_space && self.chance(b"space", p / a.extra_n()) {
            return Some(Effect { level_up: true, message: true, nonempty: true, ..Default::default() });
        }
        if name == C::j_square && ctx.full_hand.len() == 4 && !bp {
            let t = self.jokers[mi].ability.ext_mut();
            t.chips = crate::data::Of64::some(t.chips.unwrap() + t.chip_mod.unwrap());
            return Some(Effect::msg());
        }
        if name == C::j_runner && ctx.has(H::Straight) && !bp {
            let t = self.jokers[mi].ability.ext_mut();
            t.chips = crate::data::Of64::some(t.chips.unwrap() + t.chip_mod.unwrap());
            return Some(Effect::msg());
        }
        if name == C::j_midas_mask && !bp {
            let mut faces = 0;
            for k in 0..ctx.scoring_hand.len() {
                let v = ctx.scoring_hand[k];
                if self.is_face(v, false) {
                    faces += 1;
                    self.set_pc_ability(v, C::m_gold);
                }
            }
            if faces > 0 {
                return Some(Effect::msg());
            }
        }
        if name == C::j_vampire && !bp {
            let mut enhanced = 0;
            for k in 0..ctx.scoring_hand.len() {
                let v = ctx.scoring_hand[k];
                let c = self.pc(v);
                if c.center != C::c_base && !c.debuff && !c.vampired {
                    enhanced += 1;
                    self.pc_mut(v).vampired = true;
                    self.set_pc_ability(v, C::c_base);
                    self.defer(Deferred::Unvampire(v));
                }
            }
            if enhanced > 0 {
                self.jokers[mi].ability.x_mult += a.extra_n() * enhanced as f64;
                return Some(Effect::msg());
            }
        }
        if name == C::j_todo_list && ctx.scoring_name == a.to_do_poker_hand {
            let d = a.ext().dollars.unwrap();
            self.defer(Deferred::Dollars(d));
            self.dollar_buffer += d;
            self.deferred_reset_buffer();
            return Some(Effect { dollars: Some(d), message: true, nonempty: true, ..Default::default() });
        }
        if name == C::j_dna && self.current_round.hands_played == 0.0 && ctx.full_hand.len() == 1 {
            let src = ctx.full_hand[0];
            let id = self.copy_playing_card(src);
            self.hand.push(id);
            return Some(Effect { message: true, playing_cards_created: true, nonempty: true, ..Default::default() });
        }
        if name == C::j_ride_the_bus && !bp {
            let mut faces = false;
            for k in 0..ctx.scoring_hand.len() {
                if self.is_face(ctx.scoring_hand[k], false) {
                    faces = true;
                }
            }
            if faces {
                let last = self.jokers[mi].ability.mult;
                self.jokers[mi].ability.mult = 0.0;
                if last > 0.0 {
                    return Some(Effect::msg());
                }
            } else {
                self.jokers[mi].ability.mult += a.extra_n();
            }
        }
        if name == C::j_obelisk && !bp {
            let sn = ctx.scoring_name.unwrap();
            let mut reset = true;
            let play_more_than = self.hand_stats(sn).played;
            for h in crate::data::ALL_HANDS {
                let v = self.hand_stats(h);
                if h != sn && v.played >= play_more_than && v.visible {
                    reset = false;
                }
            }
            if reset {
                if self.jokers[mi].ability.x_mult > 1.0 {
                    self.jokers[mi].ability.x_mult = 1.0;
                    return Some(Effect::msg());
                }
            } else {
                self.jokers[mi].ability.x_mult += a.extra_n();
            }
        }
        if name == C::j_green_joker && !bp {
            self.jokers[mi].ability.mult += a.ext().hand_add.unwrap();
            return Some(Effect::msg());
        }
        None
    }

    fn joker_after(&mut self, me: Owner, card: &crate::card::Card, ctx: &mut Ctx) -> Option<Effect> {
        let name = card.center;
        let bp = ctx.blueprint > 0;
        let mi = self.joker_pos(me).unwrap_or(usize::MAX);
        if name == C::j_ice_cream && !bp {
            let t = *card.ability.ext();
            if t.chips.unwrap() - t.chip_mod.unwrap() <= 0.0 {
                self.defer(Deferred::RemoveJoker(card.sort_id));
                return Some(Effect::msg());
            }
            let t = self.jokers[mi].ability.ext_mut();
            t.chips = crate::data::Of64::some(t.chips.unwrap() - t.chip_mod.unwrap());
            return Some(Effect::msg());
        }
        if name == C::j_selzer && !bp {
            let e = card.ability.extra_n();
            if e - 1.0 <= 0.0 {
                self.defer(Deferred::RemoveJoker(card.sort_id));
                return Some(Effect::msg());
            }
            self.jokers[mi].ability.set_extra_n(e - 1.0);
            return Some(Effect::msg());
        }
        None
    }

    fn joker_main(&mut self, me: Owner, card: &crate::card::Card, ctx: &mut Ctx) -> Option<Effect> {
        let name = card.center;
        let bp = ctx.blueprint > 0;
        let mi = self.joker_pos(me).unwrap_or(usize::MAX);
        let a = card.ability;
        if name == C::j_loyalty_card {
            let t = a.ext();
            let every = t.every.unwrap();
            let rem = crate::rng::lua_mod(every - 1.0 - (self.hands_played - a.hands_played_at_create), every + 1.0);
            self.jokers[mi].ability.loyalty_remaining = rem;
            if bp {
                if rem == every {
                    return Some(Effect::xmult_mod(t.Xmult.unwrap()));
                }
            } else if rem == 0.0 {
                // juice_card_until: cosmetic
            } else if rem == every {
                return Some(Effect::xmult_mod(t.Xmult.unwrap()));
            }
        }
        // Re-read: Loyalty may have written its own ability above.
        let a = self.owner_card(me).ability;
        if name != C::j_seeing_double
            && a.x_mult > 1.0
            && (a.type_.is_none() || ctx.has(a.type_.unwrap()))
        {
            return Some(Effect::xmult_mod(a.x_mult));
        }
        if a.t_mult > 0.0 && ctx.has(a.type_.unwrap()) {
            return Some(Effect::mult_mod(a.t_mult));
        }
        if a.t_chips > 0.0 && ctx.has(a.type_.unwrap()) {
            return Some(Effect::chip_mod(a.t_chips));
        }
        match name {
            C::j_half if ctx.full_hand.len() as f64 <= a.ext().size.unwrap() => {
                return Some(Effect::mult_mod(a.ext().mult.unwrap()));
            }
            C::j_abstract => {
                let x = self.jokers.iter().filter(|j| j.is_joker()).count() as f64;
                return Some(Effect::mult_mod(x * a.extra_n()));
            }
            C::j_acrobat if self.current_round.hands_left == 0.0 => return Some(Effect::xmult_mod(a.extra_n())),
            C::j_mystic_summit if self.current_round.discards_left == a.ext().d_remaining.unwrap() => {
                return Some(Effect::mult_mod(a.ext().mult.unwrap()));
            }
            C::j_misprint => {
                let t = a.ext();
                let m = self.range(b"misprint", t.min.unwrap(), t.max.unwrap());
                return Some(Effect::mult_mod(m));
            }
            C::j_banner if self.current_round.discards_left > 0.0 => {
                return Some(Effect::chip_mod(self.current_round.discards_left * a.extra_n()));
            }
            C::j_stuntman => return Some(Effect::chip_mod(a.ext().chip_mod.unwrap())),
            C::j_matador if self.blind.triggered => {
                let e = a.extra_n();
                self.defer(Deferred::Dollars(e));
                self.dollar_buffer += e;
                self.deferred_reset_buffer();
                return Some(Effect { dollars: Some(e), message: true, nonempty: true, ..Default::default() });
            }
            C::j_supernova => {
                return Some(Effect::mult_mod(self.hand_stats(ctx.scoring_name.unwrap()).played));
            }
            C::j_ceremonial if a.mult > 0.0 => return Some(Effect::mult_mod(a.mult)),
            C::j_vagabond if self.cons_room() => {
                if self.dollars <= a.extra_n() {
                    self.consumeable_buffer += 1.0;
                    self.defer(Deferred::CreateConsumable { set: crate::data::Set::Tarot, key_append: "vag" });
                    return Some(Effect::msg());
                }
            }
            C::j_superposition if self.cons_room() => {
                let mut aces = 0;
                for k in 0..ctx.scoring_hand.len() {
                    if self.get_id(ctx.scoring_hand[k]) == 14 {
                        aces += 1;
                    }
                }
                if aces >= 1 && ctx.has(H::Straight) {
                    self.consumeable_buffer += 1.0;
                    self.defer(Deferred::CreateConsumable { set: crate::data::Set::Tarot, key_append: "sup" });
                    return Some(Effect::msg());
                }
            }
            C::j_seance if self.cons_room() => {
                let ph = H::from_name(a.ext().poker_hand.unwrap()).unwrap();
                if ctx.has(ph) {
                    self.consumeable_buffer += 1.0;
                    self.defer(Deferred::CreateConsumable { set: crate::data::Set::Spectral, key_append: "sea" });
                    return Some(Effect::msg());
                }
            }
            _ => {}
        }
        if name == C::j_flower_pot {
            let mut s = [0u8; 4]; // Hearts, Diamonds, Spades, Clubs
            for k in 0..ctx.scoring_hand.len() {
                let c = *self.pc(ctx.scoring_hand[k]);
                if !c.is_wild() {
                    if self.is_suit(&c, Suit::Hearts, true, false) && s[0] == 0 {
                        s[0] += 1;
                    } else if self.is_suit(&c, Suit::Diamonds, true, false) && s[1] == 0 {
                        s[1] += 1;
                    } else if self.is_suit(&c, Suit::Spades, true, false) && s[2] == 0 {
                        s[2] += 1;
                    } else if self.is_suit(&c, Suit::Clubs, true, false) && s[3] == 0 {
                        s[3] += 1;
                    }
                }
            }
            for k in 0..ctx.scoring_hand.len() {
                let c = *self.pc(ctx.scoring_hand[k]);
                if c.is_wild() {
                    if self.is_suit(&c, Suit::Hearts, false, false) && s[0] == 0 {
                        s[0] += 1;
                    } else if self.is_suit(&c, Suit::Diamonds, false, false) && s[1] == 0 {
                        s[1] += 1;
                    } else if self.is_suit(&c, Suit::Spades, false, false) && s[2] == 0 {
                        s[2] += 1;
                    } else if self.is_suit(&c, Suit::Clubs, false, false) && s[3] == 0 {
                        s[3] += 1;
                    }
                }
            }
            if s.iter().all(|&x| x > 0) {
                return Some(Effect::xmult_mod(a.extra_n()));
            }
        }
        if name == C::j_seeing_double {
            let mut s = [0u8; 4]; // Hearts, Diamonds, Spades, Clubs
            for k in 0..ctx.scoring_hand.len() {
                let c = *self.pc(ctx.scoring_hand[k]);
                if !c.is_wild() {
                    if self.is_suit(&c, Suit::Hearts, false, false) {
                        s[0] += 1;
                    }
                    if self.is_suit(&c, Suit::Diamonds, false, false) {
                        s[1] += 1;
                    }
                    if self.is_suit(&c, Suit::Spades, false, false) {
                        s[2] += 1;
                    }
                    if self.is_suit(&c, Suit::Clubs, false, false) {
                        s[3] += 1;
                    }
                }
            }
            for k in 0..ctx.scoring_hand.len() {
                let c = *self.pc(ctx.scoring_hand[k]);
                if c.is_wild() {
                    if self.is_suit(&c, Suit::Clubs, false, false) && s[3] == 0 {
                        s[3] += 1;
                    } else if self.is_suit(&c, Suit::Diamonds, false, false) && s[1] == 0 {
                        s[1] += 1;
                    } else if self.is_suit(&c, Suit::Spades, false, false) && s[2] == 0 {
                        s[2] += 1;
                    } else if self.is_suit(&c, Suit::Hearts, false, false) && s[0] == 0 {
                        s[0] += 1;
                    }
                }
            }
            if (s[0] > 0 || s[1] > 0 || s[2] > 0) && s[3] > 0 {
                return Some(Effect::xmult_mod(a.extra_n()));
            }
        }
        match name {
            C::j_wee => return Some(Effect::chip_mod(a.ext().chips.unwrap())),
            C::j_castle if a.ext().chips.unwrap() > 0.0 => return Some(Effect::chip_mod(a.ext().chips.unwrap())),
            C::j_blue_joker if !self.deck.is_empty() => {
                return Some(Effect::chip_mod(a.extra_n() * self.deck.len() as f64));
            }
            C::j_erosion if self.starting_deck_size - self.live_playing_cards() as f64 > 0.0 => {
                return Some(Effect::mult_mod(a.extra_n() * (self.starting_deck_size - self.live_playing_cards() as f64)));
            }
            C::j_square => return Some(Effect::chip_mod(a.ext().chips.unwrap())),
            C::j_runner => return Some(Effect::chip_mod(a.ext().chips.unwrap())),
            C::j_ice_cream => return Some(Effect::chip_mod(a.ext().chips.unwrap())),
            C::j_stone if a.stone_tally > 0.0 => return Some(Effect::chip_mod(a.extra_n() * a.stone_tally)),
            C::j_steel_joker if a.steel_tally > 0.0 => {
                return Some(Effect::xmult_mod(1.0 + a.extra_n() * a.steel_tally));
            }
            C::j_bull if self.dollars + self.dollar_buffer > 0.0 => {
                return Some(Effect::chip_mod(a.extra_n() * (self.dollars + self.dollar_buffer).max(0.0)));
            }
            C::j_drivers_license => {
                if a.driver_tally.unwrap_or(0.0) >= 16.0 {
                    return Some(Effect::xmult_mod(a.extra_n()));
                }
            }
            C::j_blackboard => {
                let (mut black, mut all) = (0, 0);
                for k in 0..self.hand.len() {
                    all += 1;
                    let c = self.pc(self.hand[k]);
                    if self.is_suit(c, Suit::Clubs, false, true) || self.is_suit(c, Suit::Spades, false, true) {
                        black += 1;
                    }
                }
                if black == all {
                    return Some(Effect::xmult_mod(a.extra_n()));
                }
            }
            C::j_stencil => {
                if self.joker_limit - self.jokers.len() as f64 > 0.0 {
                    return Some(Effect::xmult_mod(a.x_mult));
                }
            }
            C::j_swashbuckler if a.mult > 0.0 => return Some(Effect::mult_mod(a.mult)),
            C::j_joker => return Some(Effect::mult_mod(a.mult)),
            C::j_trousers if a.mult > 0.0 => return Some(Effect::mult_mod(a.mult)),
            C::j_ride_the_bus if a.mult > 0.0 => return Some(Effect::mult_mod(a.mult)),
            C::j_flash if a.mult > 0.0 => return Some(Effect::mult_mod(a.mult)),
            C::j_popcorn if a.mult > 0.0 => return Some(Effect::mult_mod(a.mult)),
            C::j_green_joker if a.mult > 0.0 => return Some(Effect::mult_mod(a.mult)),
            C::j_fortune_teller => {
                if let Some(t) = self.tarot_usage_total {
                    if t > 0.0 {
                        return Some(Effect::mult_mod(t));
                    }
                }
            }
            C::j_gros_michel => return Some(Effect::mult_mod(a.ext().mult.unwrap())),
            C::j_cavendish => return Some(Effect::xmult_mod(a.ext().Xmult.unwrap())),
            C::j_red_card if a.mult > 0.0 => return Some(Effect::mult_mod(a.mult)),
            C::j_card_sharp => {
                if let Some(sn) = ctx.scoring_name {
                    if self.hand_stats(sn).played_this_round > 1.0 {
                        return Some(Effect::xmult_mod(a.ext().Xmult.unwrap()));
                    }
                }
            }
            C::j_bootstraps => {
                let t = a.ext();
                let n = ((self.dollars + self.dollar_buffer) / t.dollars.unwrap()).floor();
                if n >= 1.0 {
                    return Some(Effect::mult_mod(t.mult.unwrap() * n));
                }
            }
            C::j_caino if a.caino_xmult > 1.0 => return Some(Effect::xmult_mod(a.caino_xmult)),
            _ => {}
        }
        None
    }

    /// `#G.playing_cards`.
    pub fn live_playing_cards(&self) -> usize {
        self.playing_cards.len()
    }

    /// `card:set_ability(center, nil, true)` on a playing card
    /// (Midas Mask, Vampire, Tarots): new enhancement, then `debuff_card`.
    pub fn set_pc_ability(&mut self, id: PcId, center: C) {
        let c = self.pc_mut(id);
        c.center = center;
        // `self.ability = {...}` keeps only forced_selection and perma_bonus;
        // flags stored on ability (played_this_ante, wheel_flipped, ...) reset.
        c.played_this_ante = false;
        c.wheel_flipped = false;
        c.perma_debuff = false;
        if !self.overlay_menu {
            self.mark_used(center);
        }
        self.debuff_card(id);
    }

    /// `copy_card(other, nil, nil, G.playing_card)` for a playing card, plus
    /// `add_to_deck`, deck limit and `G.playing_cards` insertion (DNA).
    pub fn copy_playing_card(&mut self, src: PcId) -> PcId {
        let s = *self.pc(src);
        // Card(..., G.P_CENTERS.c_base) then set_ability(other center): both marked.
        if !self.overlay_menu {
            self.mark_used(C::c_base);
        }
        let id = self.new_playing_card(s.suit, s.rank, s.center);
        let c = self.pc_mut(id);
        // copy_card builds from P_CARDS.empty then set_base(non-initial):
        // original_value stays nil and suit_nominal_original takes the
        // current suit's default.
        c.original_rank = s.rank;
        c.suit_nominal_original = s.suit.nominal_original();
        c.edition = s.edition;
        c.seal = s.seal;
        c.perma_bonus = s.perma_bonus;
        c.forced_selection = s.forced_selection;
        c.played_this_ante = s.played_this_ante;
        c.wheel_flipped = s.wheel_flipped;
        c.debuff = s.debuff;
        id
    }

    /// `Blind:debuff_card(card)` for a playing card.
    pub fn debuff_card(&mut self, id: PcId) {
        let b = self.blind;
        if let Some(k) = b.key {
            let bp = k.proto();
            if !b.disabled {
                if let Some(s) = bp.debuff.suit {
                    let suit = Suit::from_name(s).unwrap();
                    if self.is_suit(self.pc(id), suit, true, false) {
                        self.set_pc_debuff(id, true);
                        return;
                    }
                }
                if bp.debuff.is_face == Some("face") && self.is_face(id, true) {
                    self.set_pc_debuff(id, true);
                    return;
                }
                if k == crate::data::B::bl_pillar && self.pc(id).played_this_ante {
                    self.set_pc_debuff(id, true);
                    return;
                }
                if k == crate::data::B::bl_final_leaf {
                    self.set_pc_debuff(id, true);
                    return;
                }
            }
        }
        self.set_pc_debuff(id, false);
    }

    fn set_pc_debuff(&mut self, id: PcId, d: bool) {
        self.pc_mut(id).debuff = d;
    }

    /// Apply one effect table from the played-card loop.
    fn apply_play_effect(&mut self, e: &Effect, chips: &mut f64, mult: &mut f64) {
        if let Some(c) = e.chips {
            *chips = self.mod_chips(*chips + c);
        }
        if let Some(m) = e.mult {
            *mult = self.mod_mult(*mult + m);
        }
        if let Some(d) = e.p_dollars {
            self.defer(Deferred::Dollars(d));
        }
        if let Some(d) = e.dollars {
            self.defer(Deferred::Dollars(d));
        }
        if let Some(x) = &e.extra {
            if let Some(m) = x.mult_mod {
                *mult = self.mod_mult(*mult + m);
            }
            if let Some(c) = x.chip_mod {
                *chips = self.mod_chips(*chips + c);
            }
            if x.swap {
                let old = *mult;
                *mult = self.mod_mult(*chips);
                *chips = self.mod_chips(old);
            }
            if x.func_tarot {
                self.defer(Deferred::CreateConsumable { set: crate::data::Set::Tarot, key_append: "8ba" });
            }
        }
        if let Some(x) = e.x_mult {
            *mult = self.mod_mult(*mult * x);
        }
        if let Some(ed) = &e.edition {
            *chips = self.mod_chips(*chips + ed.chip_mod.unwrap_or(0.0));
            *mult += ed.mult_mod.unwrap_or(0.0);
            *mult = self.mod_mult(*mult * ed.x_mult_mod.unwrap_or(1.0));
        }
    }

    /// `eval_card(card, {cardarea = G.play, ...})` for a scoring card.
    fn eval_play_card(&mut self, id: PcId) -> Effect {
        let mut e = Effect::default();
        let chips = self.pc(id).get_chip_bonus();
        if chips > 0.0 {
            e.chips = Some(chips);
            e.nonempty = true;
        }
        let mult = self.get_chip_mult(id);
        if mult > 0.0 {
            e.mult = Some(mult);
            e.nonempty = true;
        }
        let x = self.pc(id).get_chip_x_mult();
        if x > 0.0 {
            e.x_mult = Some(x);
            e.nonempty = true;
        }
        let pd = self.get_p_dollars(id);
        if pd > 0.0 {
            e.p_dollars = Some(pd);
            e.nonempty = true;
        }
        if let Some(ed) = self.pc_edition(id) {
            e.edition = Some(ed);
            e.nonempty = true;
        }
        e
    }

    /// `eval_card(card, {cardarea = G.hand, ...})` for a held card.
    fn eval_hand_card(&mut self, id: PcId) -> Effect {
        let mut e = Effect::default();
        let hm = self.pc(id).get_chip_h_mult();
        if hm > 0.0 {
            e.h_mult = Some(hm);
            e.nonempty = true;
        }
        let hx = self.pc(id).get_chip_h_x_mult();
        if hx > 0.0 {
            e.x_mult = Some(hx);
            e.nonempty = true;
        }
        e
    }

    /// `G.FUNCS.evaluate_play()` on the cards in `G.play`.
    pub fn evaluate_play(&mut self) -> PlayOutcome {
        let play: Group = self.play.iter().copied().collect();
        let (text, poker_hands, mut scoring_hand, royal) = self.get_poker_hand_info(&play);
        let text = text.expect("evaluate_play with no cards");
        {
            let h = self.hand_stats_mut(text);
            h.played += 1.0;
            h.played_this_round += 1.0;
            h.visible = true;
        }
        self.last_hand_played = Some(text);

        // Pure bonus cards (Stone) join the scoring hand; Splash adds all.
        let mut pures = Group::new();
        for i in 0..play.len() {
            if self.has_joker(C::j_splash) {
                if i < scoring_hand.len() {
                    scoring_hand[i] = play[i];
                } else {
                    scoring_hand.push(play[i]);
                }
            } else if self.pc(play[i]).is_stone() && !scoring_hand.contains(&play[i]) {
                pures.push(play[i]);
            }
        }
        for &p in pures.iter() {
            scoring_hand.push(p);
        }
        // table.sort by T.x == order in G.play.
        let pos = |id: PcId| play.iter().position(|&x| x == id).unwrap();
        scoring_hand.sort_by_key(|&id| pos(id));

        let mut chips;
        let mut mult;
        let mut destroyed = ArrayVec::new();
        let debuffed = self.blind_debuff_hand(&play, &poker_hands, text);
        if !debuffed {
            // (The game reads mult/chips here too; they are re-read below.)
            for i in 0..self.jokers.len() {
                let mut ctx = Ctx::new(Kind::Before, Area::Jokers);
                ctx.full_hand = &play;
                ctx.scoring_hand = &scoring_hand;
                ctx.scoring_name = Some(text);
                ctx.poker_hands = Some(&poker_hands);
                if let Some(e) = self.calculate_joker(Owner::Joker(i), &mut ctx) {
                    // card_eval_status_text(...) runs playing_card_joker_effects.
                    if e.playing_cards_created {
                        self.playing_card_joker_effects(1);
                    }
                    if e.level_up {
                        self.level_up_hand(text, 1.0);
                    }
                }
            }

            mult = self.mod_mult(self.hand_stats(text).mult);
            chips = self.mod_chips(self.hand_stats(text).chips);

            // Blind:modify_hand (The Flint)
            if !self.blind.disabled && self.blind.key == Some(crate::data::B::bl_flint) {
                self.blind.triggered = true;
                mult = (mult * 0.5 + 0.5).floor().max(1.0);
                chips = (chips * 0.5 + 0.5).floor().max(0.0);
            }
            mult = self.mod_mult(mult);
            chips = self.mod_chips(chips);

            for i in 0..scoring_hand.len() {
                let sc = scoring_hand[i];
                let c = *self.pc(sc);
                if !c.is_stone() {
                    let r = c.rank as usize - 2;
                    self.cards_played[r].0 += 1.0;
                    self.cards_played[r].1[c.suit as usize] = true;
                }
                if self.pc(sc).debuff {
                    self.blind.triggered = true;
                    continue;
                }
                // Repetitions: Red Seal, then Jokers.
                let mut reps: ArrayVec<(), 64> = ArrayVec::new();
                reps.push(());
                if let Some(r) = self.seal_repetition(sc) {
                    for _ in 0..r as usize {
                        reps.push(());
                    }
                }
                for j in 0..self.jokers.len() {
                    let mut ctx = Ctx::new(Kind::Repetition, Area::Play);
                    ctx.full_hand = &play;
                    ctx.scoring_hand = &scoring_hand;
                    ctx.scoring_name = Some(text);
                    ctx.poker_hands = Some(&poker_hands);
                    ctx.other_card = Some(sc);
                    if let Some(e) = self.calculate_joker(Owner::Joker(j), &mut ctx) {
                        for _ in 0..e.repetitions.expect("repetition without repetitions") as usize {
                            reps.push(());
                        }
                    }
                }
                for _ in 0..reps.len() {
                    let mut effects: ArrayVec<Effect, 64> = ArrayVec::new();
                    effects.push(self.eval_play_card(sc));
                    for k in 0..self.jokers.len() {
                        let mut ctx = Ctx::new(Kind::Individual, Area::Play);
                        ctx.full_hand = &play;
                        ctx.scoring_hand = &scoring_hand;
                        ctx.scoring_name = Some(text);
                        ctx.poker_hands = Some(&poker_hands);
                        ctx.other_card = Some(sc);
                        if let Some(e) = self.calculate_joker(Owner::Joker(k), &mut ctx) {
                            effects.push(e);
                        }
                    }
                    self.pc_mut(sc).lucky_trigger = false;
                    for e in effects.iter() {
                        self.apply_play_effect(e, &mut chips, &mut mult);
                    }
                }
            }

            // Held in hand.
            let mut i = 0;
            while i < self.hand.len() {
                let hc = self.hand[i];
                let mut nreps = 1usize;
                let mut j = 0;
                while j < nreps {
                    let mut effects: ArrayVec<Effect, 64> = ArrayVec::new();
                    effects.push(self.eval_hand_card(hc));
                    for k in 0..self.jokers.len() {
                        let mut ctx = Ctx::new(Kind::Individual, Area::Hand);
                        ctx.full_hand = &play;
                        ctx.scoring_hand = &scoring_hand;
                        ctx.scoring_name = Some(text);
                        ctx.poker_hands = Some(&poker_hands);
                        ctx.other_card = Some(hc);
                        if let Some(e) = self.calculate_joker(Owner::Joker(k), &mut ctx) {
                            effects.push(e);
                        }
                    }
                    if j == 0 {
                        let any = effects[0].nonempty || effects.len() > 1;
                        if let Some(r) = self.seal_repetition(hc) {
                            if any {
                                nreps += r as usize;
                            }
                        }
                        for jj in 0..self.jokers.len() {
                            let mut ctx = Ctx::new(Kind::Repetition, Area::Hand);
                            ctx.full_hand = &play;
                            ctx.scoring_hand = &scoring_hand;
                            ctx.scoring_name = Some(text);
                            ctx.poker_hands = Some(&poker_hands);
                            ctx.other_card = Some(hc);
                            ctx.card_effects_any = any;
                            if let Some(e) = self.calculate_joker(Owner::Joker(jj), &mut ctx) {
                                nreps += e.repetitions.expect("repetition without repetitions") as usize;
                            }
                        }
                    }
                    for e in effects.iter() {
                        if let Some(d) = e.dollars {
                            self.defer(Deferred::Dollars(d));
                        }
                        if let Some(h) = e.h_mult {
                            mult = self.mod_mult(mult + h);
                        }
                        if let Some(x) = e.x_mult {
                            mult = self.mod_mult(mult * x);
                        }
                    }
                    j += 1;
                }
                i += 1;
            }

            // Joker effects, editions, Joker-on-Joker.
            let n = self.jokers.len() + self.consumeables.len();
            let nj = self.jokers.len();
            for i in 0..n {
                let o = if i < nj { Owner::Joker(i) } else { Owner::Cons(i - nj) };
                let ed = self.card_edition(o);
                if let Some(ed) = ed {
                    if let Some(c) = ed.chip_mod {
                        chips = self.mod_chips(chips + c);
                    }
                    if let Some(m) = ed.mult_mod {
                        mult = self.mod_mult(mult + m);
                    }
                }
                let mut ctx = Ctx::new(Kind::Main, Area::Jokers);
                ctx.full_hand = &play;
                ctx.scoring_hand = &scoring_hand;
                ctx.scoring_name = Some(text);
                ctx.poker_hands = Some(&poker_hands);
                if let Some(e) = self.calculate_joker(o, &mut ctx) {
                    if let Some(m) = e.mult_mod {
                        mult = self.mod_mult(mult + m);
                    }
                    if let Some(c) = e.chip_mod {
                        chips = self.mod_chips(chips + c);
                    }
                    if let Some(x) = e.xmult_mod {
                        mult = self.mod_mult(mult * x);
                    }
                }
                for v in 0..self.jokers.len() {
                    let mut ctx = Ctx::new(Kind::OtherJoker(o), Area::None);
                    ctx.full_hand = &play;
                    ctx.scoring_hand = &scoring_hand;
                    ctx.scoring_name = Some(text);
                    ctx.poker_hands = Some(&poker_hands);
                    if let Some(e) = self.calculate_joker(Owner::Joker(v), &mut ctx) {
                        if let Some(m) = e.mult_mod {
                            mult = self.mod_mult(mult + m);
                        }
                        if let Some(c) = e.chip_mod {
                            chips = self.mod_chips(chips + c);
                        }
                        if let Some(x) = e.xmult_mod {
                            mult = self.mod_mult(mult * x);
                        }
                    }
                }
                if let Some(ed) = ed {
                    if let Some(x) = ed.x_mult_mod {
                        mult = self.mod_mult(mult * x);
                    }
                }
            }

            // Back: Plasma Deck
            if self.back == C::b_plasma {
                let tot = chips + mult;
                chips = (tot / 2.0).floor();
                mult = (tot / 2.0).floor();
            }
            mult = self.mod_mult(mult);
            chips = self.mod_chips(chips);

            // Destroyed cards: Jokers (Sixth Sense) then Glass.
            for i in 0..scoring_hand.len() {
                let sc = scoring_hand[i];
                let mut is_destroyed = false;
                for j in 0..self.jokers.len() {
                    let mut ctx = Ctx::new(Kind::DestroyingCard(sc), Area::None);
                    ctx.full_hand = &play;
                    if self.calculate_joker(Owner::Joker(j), &mut ctx).is_some() {
                        is_destroyed = true;
                        break;
                    }
                }
                let c = *self.pc(sc);
                if c.center == C::m_glass
                    && !c.debuff
                    && self.chance(b"glass", self.probabilities_normal / c.ability_extra_num())
                {
                    is_destroyed = true;
                }
                if is_destroyed {
                    if self.pc(sc).center == C::m_glass {
                        self.pc_mut(sc).shattered = true;
                    } else {
                        self.pc_mut(sc).destroyed = true;
                    }
                    destroyed.push(sc);
                }
            }
            for j in 0..self.jokers.len() {
                let mut ctx = Ctx::new(Kind::RemovePlayingCards, Area::Jokers);
                ctx.removed = &destroyed;
                self.calculate_joker(Owner::Joker(j), &mut ctx);
            }
            for &d in destroyed.iter() {
                self.defer(Deferred::DissolveCard(d));
            }
        } else {
            mult = self.mod_mult(0.0);
            chips = self.mod_chips(0.0);
            for i in 0..self.jokers.len() {
                let mut ctx = Ctx::new(Kind::DebuffedHand, Area::Jokers);
                ctx.full_hand = &play;
                ctx.scoring_hand = &scoring_hand;
                ctx.scoring_name = Some(text);
                ctx.poker_hands = Some(&poker_hands);
                self.calculate_joker(Owner::Joker(i), &mut ctx);
            }
        }
        let score = (chips * mult).floor();
        self.chips += score;

        for i in 0..self.jokers.len() {
            let mut ctx = Ctx::new(Kind::After, Area::Jokers);
            ctx.full_hand = &play;
            ctx.scoring_hand = &scoring_hand;
            ctx.scoring_name = Some(text);
            ctx.poker_hands = Some(&poker_hands);
            self.calculate_joker(Owner::Joker(i), &mut ctx);
        }

        PlayOutcome { hand: Some(text), royal, debuffed, scoring_hand, chips, mult, score, destroyed }
    }

    /// `Blind:debuff_hand(cards, hand, handname, check=nil)`.
    pub fn blind_debuff_hand(&mut self, cards: &[PcId], hand: &PokerHands, handname: H) -> bool {
        if self.blind.disabled {
            return false;
        }
        let Some(key) = self.blind.key else { return false };
        use crate::data::B;
        // `if self.debuff then` -- always a table.
        self.blind.triggered = false;
        let d = key.proto().debuff;
        if let Some(n) = d.h_size_ge {
            if (cards.len() as f64) < n {
                self.blind.triggered = true;
                return true;
            }
        }
        if key == B::bl_eye {
            if self.blind.eye_hands[handname as usize] {
                self.blind.triggered = true;
                return true;
            }
            self.blind.eye_hands[handname as usize] = true;
        }
        if key == B::bl_mouth {
            if let Some(o) = self.blind.only_hand {
                if o != handname {
                    self.blind.triggered = true;
                    return true;
                }
            }
            self.blind.only_hand = Some(handname);
        }
        let _ = hand;
        if key == B::bl_arm {
            self.blind.triggered = false;
            if self.hand_stats(handname).level > 1.0 {
                self.blind.triggered = true;
                self.level_up_hand(handname, -1.0);
            }
        }
        if key == B::bl_ox {
            self.blind.triggered = false;
            if handname == self.current_round.most_played_poker_hand {
                self.blind.triggered = true;
                self.dollars = self.dollars + (-self.dollars); // ease_dollars(-G.GAME.dollars, true)
            }
        }
        false
    }
}

/// Lua `%` on integers held in doubles.
#[inline]
fn lua_mod_i(a: i32, b: i32) -> i32 {
    crate::rng::lua_mod(a as f64, b as f64) as i32
}

impl Extra {
    pub fn is_table(&self) -> bool {
        matches!(self, Extra::Table(_))
    }
}

impl Game {
    /// `G.FUNCS.play_cards_from_highlighted` through `evaluate_play` and the
    /// events it queues, for the cards at `positions` in `G.hand` (any
    /// order; they are played in hand order). Returns the outcome.
    pub fn play_hand(&mut self, positions: &[usize]) -> PlayOutcome {
        let mut pos: ArrayVec<usize, 8> = positions.iter().copied().collect();
        pos.sort_unstable();
        let ids: ArrayVec<PcId, 8> = pos.iter().map(|&p| self.hand[p]).collect();
        self.update_cards();
        self.blind.triggered = false;
        for k in 0..self.playing_cards.len() {
            let id = self.playing_cards[k];
            self.pc_mut(id).forced_selection = false;
        }
        // ease_hands_played(-1)
        self.current_round.hands_left -= 1.0;
        for &id in ids.iter() {
            let c = self.pc_mut(id);
            c.times_played += 1;
            c.played_this_ante = true;
            let i = self.hand.iter().position(|&x| x == id).unwrap();
            self.hand.remove(i);
            self.play.push(id);
        }
        self.blind_press_play();
        let out = self.evaluate_play();
        self.run_deferred();
        // draw_from_play_to_discard
        while let Some(&id) = self.play.first() {
            self.play.remove(0);
            self.discard.push(id);
        }
        self.hands_played += 1.0;
        self.current_round.hands_played += 1.0;
        out
    }

    /// Score a candidate play without changing `self`.
    pub fn score_preview(&self, positions: &[usize]) -> PlayOutcome {
        let mut g = self.clone();
        g.play_hand(positions)
    }

    /// `Blind:press_play()`.
    fn blind_press_play(&mut self) {
        use crate::data::B;
        if self.blind.disabled {
            return;
        }
        match self.blind.key {
            Some(B::bl_hook) => {
                // Its event runs before evaluate_play: discard 2 random held cards.
                let mut cands: ArrayVec<PcId, 512> = self.hand.iter().copied().collect();
                let mut picked: ArrayVec<PcId, 2> = ArrayVec::new();
                for i in 0..2 {
                    if i < self.hand.len() {
                        let mut sorted = cands.clone();
                        sorted.sort_by_key(|&c| self.pc(c).sort_id);
                        let k = self.element(b"hook", sorted.len());
                        let chosen = sorted[k];
                        let at = cands.iter().position(|&c| c == chosen).unwrap();
                        cands.remove(at);
                        picked.push(chosen);
                    }
                }
                if !picked.is_empty() {
                    let mut ids: ArrayVec<PcId, 8> = picked.into_iter().collect();
                    let pos = |g: &Game, id: PcId| g.hand.iter().position(|&x| x == id).unwrap();
                    ids.sort_by_key(|&id| pos(self, id));
                    self.discard_cards(&ids, true);
                }
                self.blind.triggered = true;
            }
            Some(B::bl_final_heart) => {
                if !self.jokers.is_empty() {
                    self.blind.triggered = true;
                    self.blind.prepped = true;
                }
            }
            Some(B::bl_fish) => self.blind.prepped = true,
            Some(B::bl_tooth) => {
                // Its ease_dollars events run before evaluate_play.
                for _ in 0..self.play.len() {
                    self.dollars += -1.0;
                }
                self.blind.triggered = true;
            }
            _ => {}
        }
    }
}

impl Game {
    /// `G.FUNCS.discard_cards_from_highlighted(e, hook)` for `ids` (in hand order).
    pub fn discard_cards(&mut self, ids: &[PcId], hook: bool) {
        for k in 0..self.playing_cards.len() {
            let id = self.playing_cards[k];
            self.pc_mut(id).forced_selection = false;
        }
        if ids.is_empty() {
            return;
        }
        for j in 0..self.jokers.len() {
            let mut ctx = Ctx::new(Kind::PreDiscard { hook }, Area::None);
            ctx.full_hand = ids;
            self.calculate_joker(Owner::Joker(j), &mut ctx);
        }
        let mut destroyed: ArrayVec<PcId, 8> = ArrayVec::new();
        for i in 0..ids.len() {
            let c = ids[i];
            // calculate_seal({discard = true}): Purple Seal makes a Tarot.
            if !self.pc(c).debuff && self.pc(c).seal == Some(SealKind::Purple) && self.cons_room() {
                self.consumeable_buffer += 1.0;
                self.defer(Deferred::CreateConsumable { set: crate::data::Set::Tarot, key_append: "8ba" });
            }
            let mut removed = false;
            for j in 0..self.jokers.len() {
                let mut ctx = Ctx::new(Kind::Discard, Area::None);
                ctx.other_card = Some(c);
                ctx.full_hand = ids;
                if let Some(e) = self.calculate_joker(Owner::Joker(j), &mut ctx) {
                    if e.remove {
                        removed = true;
                    }
                }
            }
            if removed {
                destroyed.push(c);
                if self.pc(c).center == C::m_glass {
                    self.pc_mut(c).shattered = true;
                }
                let center = self.pc(c).center;
                self.remove_playing_card(c);
                self.unmark_used(center);
            } else {
                let at = self.hand.iter().position(|&x| x == c).unwrap();
                self.hand.remove(at);
                self.discard.push(c);
            }
        }
        if !destroyed.is_empty() {
            for j in 0..self.jokers.len() {
                let mut ctx = Ctx::new(Kind::RemovePlayingCards, Area::Jokers);
                ctx.removed = &destroyed;
                self.calculate_joker(Owner::Joker(j), &mut ctx);
            }
        }
        if !hook {
            self.current_round.discards_left -= 1.0;
            self.current_round.discards_used += 1.0;
        }
    }

    fn joker_discard(&mut self, me: Owner, card: &crate::card::Card, ctx: &mut Ctx) -> Option<Effect> {
        let name = card.center;
        let a = card.ability;
        let bp = ctx.blueprint > 0;
        let mi = self.joker_pos(me).unwrap_or(usize::MAX);
        let oc = ctx.other_card.unwrap();
        let last = ctx.full_hand.last() == Some(&oc);
        if name == C::j_ramen && !bp {
            if a.x_mult - a.extra_n() <= 1.0 {
                self.defer(Deferred::RemoveJoker(card.sort_id));
                return Some(Effect::msg());
            }
            self.jokers[mi].ability.x_mult = a.x_mult - a.extra_n();
            return Some(Effect::msg());
        }
        if name == C::j_yorick && !bp {
            if a.yorick_discards <= 1.0 {
                let t = *a.ext();
                let j = &mut self.jokers[mi].ability;
                j.yorick_discards = t.discards.unwrap();
                j.x_mult += t.xmult.unwrap();
                return Some(Effect::msg());
            }
            self.jokers[mi].ability.yorick_discards -= 1.0;
            return None;
        }
        if name == C::j_trading && !bp && self.current_round.discards_used <= 0.0 && ctx.full_hand.len() == 1 {
            // ease_dollars queued now: resolves before anything queued later.
            self.dollars += a.extra_n();
            return Some(Effect { remove: true, message: true, nonempty: true, ..Default::default() });
        }
        if name == C::j_castle
            && !self.pc(oc).debuff
            && self.is_suit(self.pc(oc), self.current_round.castle_card, false, false)
            && !bp
        {
            let t = self.jokers[mi].ability.ext_mut();
            t.chips = crate::data::Of64::some(t.chips.unwrap() + t.chip_mod.unwrap());
            return Some(Effect::msg());
        }
        if name == C::j_mail && !self.pc(oc).debuff && self.get_id(oc) == self.current_round.mail_card.id() {
            self.dollars += a.extra_n();
            return Some(Effect::msg());
        }
        if name == C::j_hit_the_road && !self.pc(oc).debuff && self.get_id(oc) == 11 && !bp {
            self.jokers[mi].ability.x_mult += a.extra_n();
            return Some(Effect::msg());
        }
        if name == C::j_green_joker && !bp && last {
            let prev = self.jokers[mi].ability.mult;
            let m = (prev - a.ext().discard_sub.unwrap()).max(0.0);
            self.jokers[mi].ability.mult = m;
            if m != prev {
                return Some(Effect::msg());
            }
        }
        if name == C::j_faceless && last {
            let mut faces = 0.0;
            for k in 0..ctx.full_hand.len() {
                if self.is_face(ctx.full_hand[k], false) {
                    faces += 1.0;
                }
            }
            if faces >= a.ext().faces.unwrap() {
                // Event -> ease_dollars event: lands after anything already queued.
                self.defer(Deferred::Dollars(a.ext().dollars.unwrap()));
                return None;
            }
        }
        None
    }
}

impl Game {
    /// `playing_card_joker_effects(cards)`.
    pub fn playing_card_joker_effects(&mut self, n: u32) {
        for j in 0..self.jokers.len() {
            let mut ctx = Ctx::new(Kind::PlayingCardAdded(n), Area::None);
            self.calculate_joker(Owner::Joker(j), &mut ctx);
        }
    }
}
