//! Score previews with random effects: every random draw in scoring goes
//! through `Game::chance` / `Game::range`. Normally they consume the game's
//! RNG exactly as the game does; in a preview they can instead follow a
//! script of outcomes, so a play can be enumerated over all outcomes for its
//! expected value and range.

use arrayvec::ArrayVec;

use crate::game::Game;

pub const MAX_DECISIONS: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum OracleMode {
    /// Real RNG (the game's behaviour).
    #[default]
    Off,
    /// Follow `script`, then choose option 0; record branching.
    Script,
    /// Sample outcomes by their probabilities from an internal generator.
    Sample,
}

#[derive(Clone, Debug, Default)]
pub struct Oracle {
    pub mode: OracleMode,
    pub script: ArrayVec<u8, MAX_DECISIONS>,
    /// Branching factor of each decision taken on this path.
    pub branches: ArrayVec<u8, MAX_DECISIONS>,
    /// Probability of the path taken.
    pub prob: f64,
    pub sample_state: u64,
    pub overflow: bool,
}

impl Oracle {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.sample_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.sample_state = x;
        x
    }
    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    /// Pick one of `n` options with probabilities `p(i)`.
    fn decide(&mut self, n: usize, p: impl Fn(usize) -> f64) -> usize {
        let d = self.branches.len();
        let choice = match self.mode {
            OracleMode::Script => *self.script.get(d).unwrap_or(&0) as usize,
            _ => {
                let u = self.uniform();
                let mut acc = 0.0;
                let mut c = n - 1;
                for i in 0..n {
                    acc += p(i);
                    if u < acc {
                        c = i;
                        break;
                    }
                }
                c
            }
        };
        if self.branches.try_push(n as u8).is_err() {
            self.overflow = true;
        }
        self.prob *= p(choice);
        choice
    }
}

impl Game {
    /// `pseudorandom(key) < p`.
    #[inline]
    pub fn chance(&mut self, key: &[u8], p: f64) -> bool {
        if self.oracle.mode == OracleMode::Off {
            return self.rng.pseudorandom(key) < p;
        }
        if p >= 1.0 {
            return true;
        }
        if p <= 0.0 {
            return false;
        }
        // option 0 = true
        self.oracle.decide(2, |i| if i == 0 { p } else { 1.0 - p }) == 0
    }

    /// `pseudorandom_element(t, pseudoseed(key))` over `n` already sorted
    /// candidates: a 0-based index.
    #[inline]
    pub fn element(&mut self, key: &[u8], n: usize) -> usize {
        if self.oracle.mode == OracleMode::Off {
            let seed = self.rng.pseudoseed(key);
            return self.rng.element_index(n, seed);
        }
        if n <= 1 {
            return 0;
        }
        self.oracle.decide(n, |_| 1.0 / n as f64)
    }

    /// `pseudorandom(key, min, max)`.
    #[inline]
    pub fn range(&mut self, key: &[u8], min: f64, max: f64) -> f64 {
        if self.oracle.mode == OracleMode::Off {
            return self.rng.pseudorandom_range(key, min, max);
        }
        let n = (max - min + 1.0) as usize;
        if n <= 1 {
            return min;
        }
        min + self.oracle.decide(n, |_| 1.0 / n as f64) as f64
    }
}

/// Score distribution of a play.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScoreDist {
    pub ev: f64,
    pub min: f64,
    pub max: f64,
    /// Probability that `G.GAME.chips` reaches the blind after this hand.
    pub p_clear: f64,
    /// Outcomes enumerated (exact) or samples drawn.
    pub n: usize,
    pub exact: bool,
}

impl Game {
    /// Expected value and range of `floor(chips*mult)` for a play, over the
    /// random effects in scoring. Enumerates outcomes exactly up to
    /// `budget` paths, else samples `budget` plays.
    pub fn score_distribution(&self, positions: &[usize], budget: usize) -> ScoreDist {
        let need = self.blind.chips - self.chips;
        let mut d = ScoreDist { ev: 0.0, min: f64::INFINITY, max: f64::NEG_INFINITY, p_clear: 0.0, n: 0, exact: true };
        let mut script: ArrayVec<u8, MAX_DECISIONS> = ArrayVec::new();
        loop {
            let mut g = self.clone();
            g.oracle = Oracle { mode: OracleMode::Script, script: script.clone(), prob: 1.0, ..Default::default() };
            let o = g.play_hand(positions);
            let or = &g.oracle;
            d.ev += or.prob * o.score;
            d.min = d.min.min(o.score);
            d.max = d.max.max(o.score);
            if o.score >= need {
                d.p_clear += or.prob;
            }
            d.n += 1;
            if d.n > budget || or.overflow {
                break;
            }
            // Odometer: advance the deepest decision with options left.
            let taken: ArrayVec<u8, MAX_DECISIONS> =
                (0..or.branches.len()).map(|i| *script.get(i).unwrap_or(&0)).collect();
            let mut next = None;
            for i in (0..or.branches.len()).rev() {
                if taken[i] + 1 < or.branches[i] {
                    next = Some(i);
                    break;
                }
            }
            match next {
                None => return d,
                Some(i) => {
                    script = taken[..i].iter().copied().collect();
                    script.push(taken[i] + 1);
                }
            }
        }
        // Too many outcomes: sample instead.
        let mut s = ScoreDist { ev: 0.0, min: f64::INFINITY, max: f64::NEG_INFINITY, p_clear: 0.0, n: 0, exact: false };
        for k in 0..budget.max(1) {
            let mut g = self.clone();
            g.oracle = Oracle {
                mode: OracleMode::Sample,
                prob: 1.0,
                sample_state: 0x9E37_79B9_7F4A_7C15 ^ (k as u64 + 1).wrapping_mul(0xD1B5_4A32_D192_ED03),
                ..Default::default()
            };
            let o = g.play_hand(positions);
            s.ev += o.score;
            s.min = s.min.min(o.score);
            s.max = s.max.max(o.score);
            if o.score >= need {
                s.p_clear += 1.0;
            }
            s.n += 1;
        }
        s.ev /= s.n as f64;
        s.p_clear /= s.n as f64;
        s
    }
}
