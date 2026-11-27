//! Poker hand evaluation: `evaluate_poker_hand`, `get_flush`, `get_straight`,
//! `get_X_same`, `get_highest` (misc_functions.lua) and
//! `G.FUNCS.get_poker_hand_info` (state_events.lua), plus the card predicates
//! they use (`is_suit`, `is_face`).

use arrayvec::ArrayVec;

use crate::card::{PlayingCard, Suit};
use crate::data::{ALL_HANDS, C, H, NUM_HANDS};
use crate::game::{Game, PcId};

pub const MAX_HAND: usize = 8;
/// A group of cards (PcIds) in Lua table order.
pub type Group = ArrayVec<PcId, MAX_HAND>;

/// `evaluate_poker_hand` result: for each hand, its list of groups.
#[derive(Clone, Debug, Default)]
pub struct PokerHands {
    pub hands: [ArrayVec<Group, 2>; NUM_HANDS],
}

impl PokerHands {
    /// `next(poker_hands[h])`.
    #[inline]
    pub fn has(&self, h: H) -> bool {
        !self.hands[h as usize].is_empty()
    }
    #[inline]
    pub fn get(&self, h: H) -> &ArrayVec<Group, 2> {
        &self.hands[h as usize]
    }
}

impl Game {
    /// `Card:is_suit(suit, bypass_debuff, flush_calc)`.
    pub fn is_suit(&self, c: &PlayingCard, suit: Suit, bypass_debuff: bool, flush_calc: bool) -> bool {
        if flush_calc {
            if c.is_stone() {
                return false;
            }
            if c.is_wild() && !c.debuff {
                return true;
            }
            if self.has_joker(C::j_smeared) && c.suit.is_red() == suit.is_red() {
                return true;
            }
            c.suit == suit
        } else {
            if c.debuff && !bypass_debuff {
                return false;
            }
            if c.is_stone() {
                return false;
            }
            if c.is_wild() {
                return true;
            }
            if self.has_joker(C::j_smeared) && c.suit.is_red() == suit.is_red() {
                return true;
            }
            c.suit == suit
        }
    }

    /// `card:get_id()` for a card in the arena.
    #[inline]
    pub fn get_id(&mut self, id: PcId) -> i32 {
        let c = self.pcards[id as usize];
        c.get_id(&mut self.rng.math)
    }

    /// `Card:is_face(from_boss)`.
    pub fn is_face(&mut self, id: PcId, from_boss: bool) -> bool {
        if self.pc(id).debuff && !from_boss {
            return false;
        }
        let i = self.get_id(id);
        i == 11 || i == 12 || i == 13 || self.has_joker(C::j_pareidolia)
    }

    fn get_x_same(&mut self, num: usize, hand: &[PcId]) -> ArrayVec<Group, 2> {
        // vals[1..14]; written by the smallest i of each rank last.
        let mut vals: [Option<Group>; 15] = Default::default();
        let n = hand.len();
        for i in (0..n).rev() {
            let mut curr = Group::new();
            curr.push(hand[i]);
            for j in 0..n {
                let a = self.get_id(hand[i]);
                let b = self.get_id(hand[j]);
                if a == b && i != j {
                    curr.push(hand[j]);
                }
            }
            if curr.len() == num {
                let id = self.get_id(curr[0]);
                if (1..=14).contains(&id) {
                    vals[id as usize] = Some(curr);
                }
                // Negative ids (colliding Stone cards) land in the hash part
                // and are never read back.
            }
        }
        let mut ret = ArrayVec::new();
        for i in (1..=14).rev() {
            if let Some(g) = vals[i].take() {
                if !g.is_empty() {
                    // At most 2 groups of equal size fit in 5 cards; more is
                    // impossible with <= 8 cards for num >= 3 and is capped
                    // for pairs only with 6+ cards.
                    if ret.try_push(g).is_err() {
                        panic!("get_X_same: more than 2 groups");
                    }
                }
            }
        }
        ret
    }

    fn get_flush(&mut self, hand: &[PcId]) -> ArrayVec<Group, 2> {
        let mut ret = ArrayVec::new();
        let four_fingers = self.has_joker(C::j_four_fingers);
        let need = if four_fingers { 4 } else { 5 };
        if hand.len() > 5 || hand.len() < need {
            return ret;
        }
        for suit in [Suit::Spades, Suit::Hearts, Suit::Clubs, Suit::Diamonds] {
            let mut t = Group::new();
            for &c in hand {
                if self.is_suit(self.pc(c), suit, false, true) {
                    t.push(c);
                }
            }
            if t.len() >= need {
                ret.push(t);
                return ret;
            }
        }
        ret
    }

    fn get_straight(&mut self, hand: &[PcId]) -> ArrayVec<Group, 2> {
        let mut ret = ArrayVec::new();
        let four_fingers = self.has_joker(C::j_four_fingers);
        let need = if four_fingers { 4 } else { 5 };
        if hand.len() > 5 || hand.len() < need {
            return ret;
        }
        let mut ids: [Group; 15] = Default::default();
        for &c in hand {
            let id = self.get_id(c);
            if id > 1 && id < 15 {
                ids[id as usize].push(c);
            }
        }
        let mut t = Group::new();
        let mut straight_length = 0;
        let mut straight = false;
        let can_skip = self.has_joker(C::j_shortcut);
        let mut skipped_rank = false;
        for j in 1..=14usize {
            let r = if j == 1 { 14 } else { j };
            if !ids[r].is_empty() {
                straight_length += 1;
                skipped_rank = false;
                for &v in ids[r].iter() {
                    t.push(v);
                }
            } else if can_skip && !skipped_rank && j != 14 {
                skipped_rank = true;
            } else {
                straight_length = 0;
                skipped_rank = false;
                if !straight {
                    t.clear();
                }
                if straight {
                    break;
                }
            }
            if straight_length >= need {
                straight = true;
            }
        }
        if !straight {
            return ret;
        }
        ret.push(t);
        ret
    }

    fn get_highest(&self, hand: &[PcId]) -> ArrayVec<Group, 2> {
        let mut highest: Option<PcId> = None;
        for &v in hand {
            match highest {
                None => highest = Some(v),
                Some(h) => {
                    if self.pc(v).get_nominal(false) > self.pc(h).get_nominal(false) {
                        highest = Some(v);
                    }
                }
            }
        }
        let mut ret = ArrayVec::new();
        if let Some(h) = highest {
            let mut g = Group::new();
            g.push(h);
            ret.push(g);
        }
        ret
    }

    /// `evaluate_poker_hand(hand)`.
    pub fn evaluate_poker_hand(&mut self, hand: &[PcId]) -> PokerHands {
        let mut r = PokerHands::default();
        let p5 = self.get_x_same(5, hand);
        let p4 = self.get_x_same(4, hand);
        let p3 = self.get_x_same(3, hand);
        let p2 = self.get_x_same(2, hand);
        let pflush = self.get_flush(hand);
        let pstraight = self.get_straight(hand);
        let phighest = self.get_highest(hand);

        let concat = |a: &Group, b: &Group| {
            let mut g = Group::new();
            g.extend(a.iter().copied());
            g.extend(b.iter().copied());
            g
        };

        if !p5.is_empty() && !pflush.is_empty() {
            r.hands[H::FlushFive as usize] = p5.clone();
        }
        if !p3.is_empty() && !p2.is_empty() && !pflush.is_empty() {
            r.hands[H::FlushHouse as usize].push(concat(&p3[0], &p2[0]));
        }
        if !p5.is_empty() {
            r.hands[H::FiveofaKind as usize] = p5.clone();
        }
        if !pflush.is_empty() && !pstraight.is_empty() {
            let mut ret = pflush[0].clone();
            for &v in pstraight[0].iter() {
                if !pflush[0].contains(&v) {
                    ret.push(v);
                }
            }
            r.hands[H::StraightFlush as usize].push(ret);
        }
        if !p4.is_empty() {
            r.hands[H::FourofaKind as usize] = p4.clone();
        }
        if !p3.is_empty() && !p2.is_empty() {
            r.hands[H::FullHouse as usize].push(concat(&p3[0], &p2[0]));
        }
        if !pflush.is_empty() {
            r.hands[H::Flush as usize] = pflush.clone();
        }
        if !pstraight.is_empty() {
            r.hands[H::Straight as usize] = pstraight.clone();
        }
        if !p3.is_empty() {
            r.hands[H::ThreeofaKind as usize] = p3.clone();
        }
        if p2.len() == 2 || (p3.len() == 1 && p2.len() == 1) {
            let a = &p2[0];
            let b = if p2.len() == 2 { &p2[1] } else { &p3[0] };
            r.hands[H::TwoPair as usize].push(concat(a, b));
        }
        if !p2.is_empty() {
            r.hands[H::Pair as usize] = p2.clone();
        }
        if !phighest.is_empty() {
            r.hands[H::HighCard as usize] = phighest;
        }
        // {r[1], r[2], ...} copies of the group lists: with one group, the
        // same single group.
        if !r.hands[H::FiveofaKind as usize].is_empty() {
            r.hands[H::FourofaKind as usize] = first_groups(&r.hands[H::FiveofaKind as usize], 4);
        }
        if !r.hands[H::FourofaKind as usize].is_empty() {
            r.hands[H::ThreeofaKind as usize] = first_groups(&r.hands[H::FourofaKind as usize], 3);
        }
        if !r.hands[H::ThreeofaKind as usize].is_empty() {
            r.hands[H::Pair as usize] = first_groups(&r.hands[H::ThreeofaKind as usize], 2);
        }
        r
    }

    /// `G.FUNCS.get_poker_hand_info(cards)`: (hand, poker_hands, scoring_hand, disp_text is Royal Flush).
    pub fn get_poker_hand_info(&mut self, cards: &[PcId]) -> (Option<H>, PokerHands, Group, bool) {
        let ph = self.evaluate_poker_hand(cards);
        let mut text = None;
        let mut scoring = Group::new();
        for h in ALL_HANDS {
            if ph.has(h) {
                text = Some(h);
                scoring = ph.get(h)[0].clone();
                break;
            }
        }
        let mut royal = false;
        if text == Some(H::StraightFlush) {
            let mut min = 10;
            for k in 0..scoring.len() {
                let id = self.get_id(scoring[k]);
                if id < min {
                    min = self.get_id(scoring[k]);
                }
            }
            if min >= 10 {
                royal = true;
            }
        }
        (text, ph, scoring, royal)
    }
}

/// `{t[1], ..., t[n]}` on a list of groups.
fn first_groups(t: &ArrayVec<Group, 2>, n: usize) -> ArrayVec<Group, 2> {
    t.iter().take(n).cloned().collect()
}
