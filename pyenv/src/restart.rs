//! Shared pool of mid-run restart points: (seed, action prefix) recorded when
//! an episode reaches the configured antes; restoring replays the prefix.

use std::sync::Mutex;

use balatro_engine::data::NUM_STAKES;

use crate::env::RestartPoint;

#[derive(Default)]
pub struct Pool {
    /// Stratified by stake (one bucket per stake) so high-stake mid-runs are
    /// never evicted by White/Red runs.
    buckets: Mutex<[Vec<RestartPoint>; NUM_STAKES]>,
    /// Sampling weights of the config's deck/stake mix (set from Python).
    weights: Mutex<Vec<f64>>,
}

fn below(rng: &mut u64, n: usize) -> usize {
    *rng = rng.wrapping_add(0x9E3779B97F4A7C15);
    let mut z = *rng;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    ((z ^ (z >> 31)) % n as u64) as usize
}

impl Pool {
    /// Adds a point into its stake bucket; when full, replaces a random one in that bucket.
    pub fn push(&self, p: RestartPoint, rng: &mut u64, cap: usize) {
        let mut b = self.buckets.lock().unwrap();
        let s = (p.stake as usize).min(NUM_STAKES - 1);
        let bcap = (cap / NUM_STAKES).max(1);
        let v = &mut b[s];
        if v.len() < bcap {
            v.push(p);
        } else if cap > 0 {
            let i = below(rng, v.len());
            v[i] = p;
        }
    }

    /// Samples uniformly across non-empty stake buckets, then uniformly within the bucket.
    pub fn sample(&self, rng: &mut u64) -> Option<RestartPoint> {
        let b = self.buckets.lock().unwrap();
        let mut nonempty = [0usize; NUM_STAKES];
        let mut n = 0;
        for (i, v) in b.iter().enumerate() {
            if !v.is_empty() {
                nonempty[n] = i;
                n += 1;
            }
        }
        if n == 0 {
            return None;
        }
        let v = &b[nonempty[below(rng, n)]];
        Some(v[below(rng, v.len())].clone())
    }

    pub fn set_weights(&self, w: Vec<f64>) {
        *self.weights.lock().unwrap() = w;
    }

    /// An index into the deck/stake mix of length `n`, by weight (uniform
    /// until weights of that length are set).
    pub fn pick(&self, rng: &mut u64, n: usize) -> usize {
        let w = self.weights.lock().unwrap();
        let total: f64 = w.iter().sum();
        if w.len() != n || !(total > 0.0) {
            return below(rng, n);
        }
        let mut x = below(rng, 1 << 30) as f64 / (1u64 << 30) as f64 * total;
        for (i, &wi) in w.iter().enumerate() {
            x -= wi;
            if x < 0.0 {
                return i;
            }
        }
        n - 1
    }

    pub fn len(&self) -> usize {
        self.buckets.lock().unwrap().iter().map(|v| v.len()).sum()
    }

    pub fn snapshot(&self) -> Vec<RestartPoint> {
        self.buckets.lock().unwrap().iter().flat_map(|v| v.iter().cloned()).collect()
    }

    pub fn load(&self, points: Vec<RestartPoint>) {
        let mut b = self.buckets.lock().unwrap();
        for v in b.iter_mut() {
            v.clear();
        }
        for p in points {
            let s = (p.stake as usize).min(NUM_STAKES - 1);
            b[s].push(p);
        }
    }
}
