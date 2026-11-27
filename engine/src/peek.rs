//! Privileged peeks for the training critic (never for the policy): pure,
//! computed on a clone. Each is exact as long as nothing else draws on the
//! same RNG keys before the game reaches that point (e.g. a Boss Tag reroll
//! before the next boss, or a reroll before the shop).

use crate::card::Card;
use crate::data::B;
use crate::game::Game;
use crate::run::{BStatus, GState};

/// What the next shop will hold.
#[derive(Clone, Debug)]
pub struct ShopPeek {
    pub jokers: Vec<Card>,
    pub vouchers: Vec<Card>,
    pub boosters: Vec<Card>,
    /// Contents of each booster if bought first.
    pub booster_contents: Vec<Vec<Card>>,
}

impl Game {
    /// The boss of the next ante (rolled at cash out after this ante's boss).
    pub fn peek_next_boss(&self) -> B {
        let mut g = self.clone();
        if g.run.blind_states[2] != BStatus::Defeated {
            g.ante += 1.0;
        }
        g.get_new_boss()
    }

    /// The stock of the next shop, and each booster's contents.
    pub fn peek_next_shop(&self) -> ShopPeek {
        let mut g = self.clone();
        if g.run.state != GState::Shop {
            // The shop after this round: a boss win raises the ante first.
            if g.run.state != GState::RoundEval && g.run.rr_blind.map_or(false, |b| b != B::bl_small && b != B::bl_big) {
                g.ante += 1.0;
            }
            g.shop_jokers.clear();
            g.shop_vouchers.clear();
            g.shop_booster.clear();
            g.run.used_packs = [None, None];
            g.run.state = GState::Shop;
            g.open_shop_pub();
        }
        let mut booster_contents = vec![];
        for i in 0..g.shop_booster.len() {
            let mut h = g.clone();
            let mut c = h.shop_booster[i];
            c.cost = 0.0;
            h.open_pack(c);
            booster_contents.push(h.pack_cards.to_vec());
        }
        ShopPeek {
            jokers: g.shop_jokers.to_vec(),
            vouchers: g.shop_vouchers.to_vec(),
            boosters: g.shop_booster.to_vec(),
            booster_contents,
        }
    }
}
