//! Actions, mirroring the reference (docs/contracts/actions.md): names,
//! parameters and legality are BalatroBot's.

use crate::game::Game;
use crate::data::C;
use crate::run::GState;

#[derive(Clone, Debug, PartialEq)]
pub enum Action {
    Select,
    Skip,
    Play(Vec<usize>),
    Discard(Vec<usize>),
    CashOut,
    NextRound,
    Reroll,
    RerollBoss,
    BuyCard(usize),
    BuyVoucher(usize),
    BuyPack(usize),
    /// `pack` choosing a card, with hand targets for Tarots/Spectrals.
    PackChoose { card: usize, targets: Vec<usize> },
    PackSkip,
    /// `use` consumable with hand targets.
    Use { consumable: usize, targets: Vec<usize> },
    BuyAndUse(usize),
    SellJoker(usize),
    SellConsumable(usize),
    /// `rearrange` jokers: new order as a permutation of positions.
    RearrangeJokers(Vec<usize>),
    RearrangeHand(Vec<usize>),
    RearrangeConsumables(Vec<usize>),
    /// `sort` the hand by rank or suit.
    Sort { by_suit: bool },
}

fn check_perm(perm: &[usize], n: usize) -> Result<(), String> {
    let mut seen = vec![false; n];
    if perm.len() != n || perm.iter().any(|&p| p >= n || std::mem::replace(&mut seen[p], true)) {
        return Err("BAD_REQUEST: not a permutation".into());
    }
    Ok(())
}

pub const PACK_STATES: [GState; 5] =
    [GState::TarotPack, GState::PlanetPack, GState::SpectralPack, GState::StandardPack, GState::BuffoonPack];
pub const SELL_STATES: [GState; 9] = [
    GState::SelectingHand,
    GState::Shop,
    GState::RoundEval,
    GState::BlindSelect,
    GState::TarotPack,
    GState::PlanetPack,
    GState::SpectralPack,
    GState::StandardPack,
    GState::BuffoonPack,
];

impl Game {
    /// Apply one action. Errors mirror the reference's rejection names.
    pub fn step(&mut self, a: &Action) -> Result<(), String> {
        let mut r = self.step_inner(a);
        // update_selecting_hand: an empty hand, deck and play ends the round.
        if r.is_ok() && self.run.state == GState::SelectingHand && self.hand.is_empty() && self.deck.is_empty() && self.play.is_empty() {
            self.end_round();
            r = Ok(());
        }
        if std::mem::take(&mut self.pending_recost) {
            self.recost_all();
        }
        // Every frame runs Card:update.
        self.update_all();
        r
    }

    fn step_inner(&mut self, a: &Action) -> Result<(), String> {
        match a {
            Action::Select => {
                self.expect_state(GState::BlindSelect)?;
                self.select_blind();
                Ok(())
            }
            Action::Skip => {
                self.expect_state(GState::BlindSelect)?;
                if self.run.blind_on_deck == Some(crate::run::Slot::Boss) {
                    return Err("NOT_ALLOWED: cannot skip the Boss".into());
                }
                self.skip_blind();
                Ok(())
            }
            Action::Play(cards) => {
                self.expect_state(GState::SelectingHand)?;
                self.check_cards(cards, false)?;
                self.play_action(cards);
                Ok(())
            }
            Action::Discard(cards) => {
                self.expect_state(GState::SelectingHand)?;
                if self.current_round.discards_left <= 0.0 {
                    return Err("NOT_ALLOWED: no discards left".into());
                }
                self.check_cards(cards, true)?;
                self.discard_action(cards);
                Ok(())
            }
            Action::CashOut => {
                self.expect_state(GState::RoundEval)?;
                self.cash_out();
                Ok(())
            }
            Action::NextRound => {
                self.expect_state(GState::Shop)?;
                self.next_round();
                Ok(())
            }
            Action::Reroll => {
                self.expect_state(GState::Shop)?;
                let cost = self.current_round.reroll_cost;
                if !(cost == 0.0 || self.dollars - self.run.bankrupt_at >= cost) {
                    return Err("NOT_ALLOWED: cannot afford reroll".into());
                }
                self.reroll_shop();
                Ok(())
            }
            Action::RerollBoss => {
                self.expect_state(GState::BlindSelect)?;
                let ok = self.used_vouchers[C::v_retcon as usize]
                    || (self.used_vouchers[C::v_directors_cut as usize] && !self.run.boss_rerolled);
                if !ok || self.dollars - self.run.bankrupt_at < 10.0 {
                    return Err("NOT_ALLOWED: cannot reroll boss".into());
                }
                self.reroll_boss(false);
                Ok(())
            }
            Action::BuyCard(i) => {
                self.expect_state(GState::Shop)?;
                let c = *self.shop_jokers.get(*i).ok_or("BAD_REQUEST: no such card")?;
                if !self.can_afford(c.cost) {
                    return Err("NOT_ALLOWED: cannot afford".into());
                }
                if !self.has_buy_space(&c) {
                    return Err("NOT_ALLOWED: no space".into());
                }
                self.buy_card(*i);
                Ok(())
            }
            Action::BuyVoucher(i) => {
                self.expect_state(GState::Shop)?;
                let c = *self.shop_vouchers.get(*i).ok_or("BAD_REQUEST: no such voucher")?;
                if !self.can_afford(c.cost) {
                    return Err("NOT_ALLOWED: cannot afford".into());
                }
                self.buy_voucher(*i);
                Ok(())
            }
            Action::BuyPack(i) => {
                self.expect_state(GState::Shop)?;
                let c = *self.shop_booster.get(*i).ok_or("BAD_REQUEST: no such pack")?;
                if !self.can_afford(c.cost) {
                    return Err("NOT_ALLOWED: cannot afford".into());
                }
                self.buy_pack(*i);
                Ok(())
            }
            Action::PackChoose { card, targets } => {
                self.any_of(&PACK_STATES)?;
                let c = *self.pack_cards.get(*card).ok_or("BAD_REQUEST: no such card")?;
                if c.is_joker() && (self.jokers.len() as f64) >= self.joker_limit {
                    return Err("NOT_ALLOWED: no joker slots".into());
                }
                if c.center.proto().consumeable {
                    self.check_targets(&c, targets, false)?;
                }
                self.pack_choose(*card, targets);
                Ok(())
            }
            Action::PackSkip => {
                self.any_of(&PACK_STATES)?;
                self.pack_skip();
                Ok(())
            }
            Action::Use { consumable, targets } => {
                self.any_of(&SELL_STATES)?;
                let c = *self.consumeables.get(*consumable).ok_or("BAD_REQUEST: no such consumable")?;
                if c.center.proto().config.max_highlighted.is_some() {
                    self.any_of(&[GState::SelectingHand, GState::TarotPack, GState::PlanetPack, GState::SpectralPack, GState::StandardPack, GState::BuffoonPack])?;
                }
                self.check_targets(&c, targets, true)?;
                self.use_from_consumeables(*consumable, targets);
                Ok(())
            }
            Action::BuyAndUse(i) => {
                self.expect_state(GState::Shop)?;
                let c = *self.shop_jokers.get(*i).ok_or("BAD_REQUEST: no such card")?;
                if !self.can_afford(c.cost) {
                    return Err("NOT_ALLOWED: cannot afford".into());
                }
                if !c.center.proto().consumeable || !self.can_use_consumeable(&c, 0, false) {
                    return Err("NOT_ALLOWED: cannot be used".into());
                }
                self.buy_and_use(*i);
                Ok(())
            }
            Action::SellJoker(i) => {
                self.any_of(&SELL_STATES)?;
                if *i >= self.jokers.len() {
                    return Err("BAD_REQUEST: no such joker".into());
                }
                // Card:can_sell_card: Eternal Jokers cannot be sold (the game's
                // button rule; BalatroBot's endpoint does not check it).
                if self.jokers[*i].ability.eternal {
                    return Err("NOT_ALLOWED: eternal".into());
                }
                self.sell_joker(*i);
                Ok(())
            }
            Action::SellConsumable(i) => {
                self.any_of(&SELL_STATES)?;
                if *i >= self.consumeables.len() {
                    return Err("BAD_REQUEST: no such consumable".into());
                }
                self.sell_consumable(*i);
                Ok(())
            }
            Action::RearrangeJokers(perm) => {
                self.any_of(&SELL_STATES)?;
                let n = self.jokers.len();
                let mut seen = vec![false; n];
                if perm.len() != n || perm.iter().any(|&p| p >= n || std::mem::replace(&mut seen[p], true)) {
                    return Err("BAD_REQUEST: not a permutation".into());
                }
                let old = self.jokers.clone();
                for (k, &p) in perm.iter().enumerate() {
                    self.jokers[k] = old[p];
                }
                Ok(())
            }
            Action::RearrangeHand(perm) => {
                // SELECTING_HAND, or a pack with cards in hand.
                let ok = self.run.state == GState::SelectingHand
                    || (PACK_STATES.contains(&self.run.state) && !self.hand.is_empty());
                if !ok {
                    return Err("INVALID_STATE: hand".into());
                }
                check_perm(perm, self.hand.len())?;
                let old = self.hand.clone();
                for (k, &p) in perm.iter().enumerate() {
                    self.hand[k] = old[p];
                }
                Ok(())
            }
            Action::RearrangeConsumables(perm) => {
                self.any_of(&SELL_STATES)?;
                check_perm(perm, self.consumeables.len())?;
                let old = self.consumeables.clone();
                for (k, &p) in perm.iter().enumerate() {
                    self.consumeables[k] = old[p];
                }
                Ok(())
            }
            Action::Sort { by_suit } => {
                self.expect_state(GState::SelectingHand)?;
                self.sort_hand_by(*by_suit);
                Ok(())
            }
        }
    }

    fn any_of(&self, states: &[GState]) -> Result<(), String> {
        if states.contains(&self.run.state) {
            Ok(())
        } else {
            Err(format!("INVALID_STATE: {:?}", self.run.state))
        }
    }

    /// Card-index checks shared by play and discard.
    fn check_cards(&self, cards: &[usize], _discard: bool) -> Result<(), String> {
        if cards.is_empty() || cards.len() > 5 {
            return Err("BAD_REQUEST: 1-5 cards".into());
        }
        for &c in cards {
            if c >= self.hand.len() {
                return Err(format!("BAD_REQUEST: no card at {c}"));
            }
        }
        for (i, &id) in self.hand.iter().enumerate() {
            if self.pc(id).forced_selection && !cards.contains(&i) {
                return Err("BAD_REQUEST: forced card not included".into());
            }
        }
        Ok(())
    }

    fn expect_state(&self, s: GState) -> Result<(), String> {
        if self.run.state != s {
            return Err(format!("INVALID_STATE: {:?}", self.run.state));
        }
        Ok(())
    }
}
