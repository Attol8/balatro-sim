//! Bit-exact port of the game's randomness.
//!
//! - `LuaRandom`: LuaJIT 2.0.5 `math.random` / `math.randomseed`
//!   (src/lib_math.c, Tausworthe LFSR223, non-DUALNUM build).
//! - `fmt13_roundtrip`: `tonumber(string.format("%.13f", x))`.
//! - `pseudohash`, `PseudoRandom::pseudoseed`, `pseudorandom*`,
//!   `pseudoshuffle`: functions/misc_functions.lua.
//!
//! Every float expression keeps the Lua evaluation order; do not "simplify".

use std::f64::consts::PI;

/// LuaJIT 2.0.5 math.random state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LuaRandom {
    pub gen: [u64; 4],
    pub valid: bool,
}

impl Default for LuaRandom {
    fn default() -> Self {
        LuaRandom { gen: [0; 4], valid: false }
    }
}

#[inline(always)]
fn tw223(z: u64, k: u32, q: u32, s: u32) -> u64 {
    (((z << q) ^ z) >> (k - s)) ^ ((z & (u64::MAX << (64 - k))) << s)
}

impl LuaRandom {
    pub fn new_seeded(d: f64) -> Self {
        let mut r = LuaRandom::default();
        r.randomseed(d);
        r
    }

    /// `lj_math_random_step`: returns the bits of a double in [1, 2).
    #[inline]
    pub fn step(&mut self) -> u64 {
        let mut r = 0u64;
        let z = tw223(self.gen[0], 63, 31, 18);
        r ^= z;
        self.gen[0] = z;
        let z = tw223(self.gen[1], 58, 19, 28);
        r ^= z;
        self.gen[1] = z;
        let z = tw223(self.gen[2], 55, 24, 7);
        r ^= z;
        self.gen[2] = z;
        let z = tw223(self.gen[3], 47, 21, 8);
        r ^= z;
        self.gen[3] = z;
        (r & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000
    }

    /// `math.randomseed(d)` (`random_init`).
    pub fn randomseed(&mut self, mut d: f64) {
        let mut r: u32 = 0x1109_0601;
        for i in 0..4 {
            let m: u64 = 1u64 << (r & 255);
            r >>= 8;
            d = d * 3.14159265358979323846 + 2.7182818284590452354;
            let mut u = d.to_bits();
            if u < m {
                u = u.wrapping_add(m);
            }
            self.gen[i] = u;
        }
        self.valid = true;
        for _ in 0..10 {
            self.step();
        }
    }

    #[inline]
    fn next_d(&mut self) -> f64 {
        if !self.valid {
            self.randomseed(0.0);
        }
        f64::from_bits(self.step()) - 1.0
    }

    /// `math.random()`: a double in [0, 1).
    #[inline]
    pub fn random(&mut self) -> f64 {
        self.next_d()
    }

    /// `math.random(m)`: `floor(d*m) + 1`.
    #[inline]
    pub fn random1(&mut self, m: f64) -> f64 {
        let d = self.next_d();
        (d * m).floor() + 1.0
    }

    /// `math.random(m, n)`: `floor(d*(n-m+1)) + m`.
    #[inline]
    pub fn random2(&mut self, m: f64, n: f64) -> f64 {
        let d = self.next_d();
        (d * (n - m + 1.0)).floor() + m
    }

    /// `math.random(n)` for an integer count, returned as a 1-based index.
    #[inline]
    pub fn random_int(&mut self, n: usize) -> usize {
        self.random1(n as f64) as usize
    }
}

/// `random_string(length, seed)` (misc_functions.lua).
pub fn random_string(r: &mut LuaRandom, length: usize, seed: Option<f64>) -> String {
    if let Some(s) = seed {
        r.randomseed(s);
    }
    let mut out = String::with_capacity(length);
    for _ in 0..length {
        let c = if r.random() > 0.7 {
            r.random2(b'1' as f64, b'9' as f64)
        } else if r.random() > 0.45 {
            r.random2(b'A' as f64, b'N' as f64)
        } else {
            r.random2(b'P' as f64, b'Z' as f64)
        };
        out.push(c as u8 as char);
    }
    out
}

/// Lua number modulo: `a - floor(a/b)*b`.
#[inline(always)]
pub fn lua_mod(a: f64, b: f64) -> f64 {
    a - (a / b).floor() * b
}

/// `tonumber(string.format("%.13f", x))`.
///
/// glibc printf rounds the exact binary value to 13 decimals (ties to even in
/// the default rounding mode); LuaJIT's strscan parses correctly rounded.
/// n / 1e13 with both operands exact is a single correctly rounded division,
/// which equals the correctly rounded parse of the decimal string.
pub fn fmt13_roundtrip(x: f64) -> f64 {
    if !x.is_finite() {
        return x;
    }
    let neg = x.is_sign_negative();
    let a = x.abs();
    if a == 0.0 {
        return if neg { -0.0 } else { 0.0 };
    }
    // Values below 0.5e-13 print as 0.0000000000000 (ties impossible there:
    // 5e-14 is not dyadic).
    if a < 4e-14 {
        return if neg { -0.0 } else { 0.0 };
    }
    let r = if a < 2f64.powi(20) {
        let n = round_scaled_1e13(a);
        if n < (1u128 << 53) {
            n as f64 / 1e13
        } else {
            // n not exact as a double: parse the decimal (correctly rounded).
            format!("{}.{:013}", n / 10_000_000_000_000, n % 10_000_000_000_000).parse().unwrap()
        }
    } else {
        // Integer part dominates; 13 decimals keep every bit of a double
        // >= 2^20 only if its ulp is a multiple of 1e-13, which it is not in
        // general. Fall back to the slow exact path.
        slow_fmt13(a)
    };
    if neg {
        -r
    } else {
        r
    }
}

/// round_half_even(a * 10^13) exactly, for 4e-14 <= a < 2^20.
fn round_scaled_1e13(a: f64) -> u128 {
    let bits = a.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let (mant, e2) = if exp == 0 {
        (bits & 0x000f_ffff_ffff_ffff, -1074)
    } else {
        ((bits & 0x000f_ffff_ffff_ffff) | (1 << 52), exp - 1075)
    };
    // a = mant * 2^e2, mant < 2^53, e2 in [-1074, -32].
    let p = mant as u128 * 10_000_000_000_000u128; // < 2^97
    if e2 >= 0 {
        return p << e2;
    }
    let s = (-e2) as u32;
    if s >= 127 {
        // a * 1e13 < 2^97 * 2^-127 < 1/2: rounds to 0.
        return 0;
    }
    let q = p >> s;
    let rem = p - (q << s);
    let half = 1u128 << (s - 1);
    if rem > half || (rem == half && (q & 1) == 1) {
        q + 1
    } else {
        q
    }
}

fn slow_fmt13(a: f64) -> f64 {
    let s = format!("{:.13}", a);
    s.parse().unwrap()
}

/// Lua `tostring(x)` / concatenation for numbers: `%.14g`.
pub fn lua_number_to_string(x: f64) -> String {
    let mut s = String::new();
    push_lua_number(&mut s, x);
    s
}

pub fn push_lua_number(out: &mut String, x: f64) {
    use std::fmt::Write;
    if x.is_nan() {
        out.push_str(if x.is_sign_negative() { "-nan" } else { "nan" });
        return;
    }
    if x.is_infinite() {
        out.push_str(if x > 0.0 { "inf" } else { "-inf" });
        return;
    }
    if x == x.trunc() && x.abs() < 1e14 {
        if x == 0.0 && x.is_sign_negative() {
            out.push_str("-0");
        } else {
            write!(out, "{}", x as i64).unwrap();
        }
        return;
    }
    // %.14g: 14 significant digits, strip trailing zeros.
    let e = format!("{:.13e}", x);
    let (mant, exp) = e.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let (sign, mant) = if let Some(m) = mant.strip_prefix('-') { ("-", m) } else { ("", mant) };
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    out.push_str(sign);
    if exp < -4 || exp >= 14 {
        let d = digits.trim_end_matches('0');
        out.push_str(&d[..1]);
        if d.len() > 1 {
            out.push('.');
            out.push_str(&d[1..]);
        }
        write!(out, "e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs()).unwrap();
    } else if exp >= 0 {
        let ip = (exp + 1) as usize;
        out.push_str(&digits[..ip]);
        let frac = digits[ip..].trim_end_matches('0');
        if !frac.is_empty() {
            out.push('.');
            out.push_str(frac);
        }
    } else {
        out.push_str("0.");
        for _ in 0..(-exp - 1) {
            out.push('0');
        }
        out.push_str(digits.trim_end_matches('0'));
    }
}

/// `pseudohash(str)`.
pub fn pseudohash(s: &[u8]) -> f64 {
    let mut num = 1.0f64;
    let mut i = s.len();
    while i >= 1 {
        let b = s[i - 1] as f64;
        num = lua_mod((1.1239285023 / num) * b * PI + PI * (i as f64), 1.0);
        i -= 1;
    }
    num
}

/// One pseudoseed advance: `abs(tonumber(fmt("%.13f", (2.134453429141 + v*1.72431234) % 1)))`.
#[inline]
pub fn pseudoseed_advance(v: f64) -> f64 {
    fmt13_roundtrip(lua_mod(2.134453429141 + v * 1.72431234, 1.0)).abs()
}

/// `pseudoseed(key, predict_seed)` (pure, no state).
pub fn pseudoseed_predict(key: &[u8], predict_seed: &[u8]) -> f64 {
    let mut buf = Vec::with_capacity(key.len() + predict_seed.len());
    buf.extend_from_slice(key);
    buf.extend_from_slice(predict_seed);
    let p = pseudoseed_advance(pseudohash(&buf));
    (p + pseudohash(predict_seed)) / 2.0
}

/// Maximum seed length we store inline (game seeds are 8 chars; custom seeds
/// typed in the UI are limited to 8 as well).
pub const SEED_CAP: usize = 32;
/// Capacity of the `G.GAME.pseudorandom` table (power of two).
pub const PR_CAP: usize = 2048;

#[derive(Clone, Copy)]
struct PrEntry {
    /// 128-bit fingerprint of the key bytes, as two u64 halves.
    h: [u64; 2],
    v: f64,
}

/// `G.GAME.pseudorandom` plus the global `math.random` state.
///
/// Keys are stored by 128-bit fingerprint: entries in insertion order in an
/// `ArrayVec` (a clone copies only the keys in use) and a fixed open-addressing
/// index of `u16` (2 KB). No heap.
#[derive(Clone)]
pub struct PseudoRandom {
    pub seed: [u8; SEED_CAP],
    pub seed_len: u8,
    pub hashed_seed: f64,
    /// 0 = empty, else entry index + 1.
    index: [u16; PR_CAP],
    entries: arrayvec::ArrayVec<PrEntry, { PR_CAP * 3 / 4 }>,
    pub len: u16,
    pub math: LuaRandom,
}

#[inline]
pub fn fingerprint(key: &[u8]) -> u128 {
    // Two independent FNV-1a style 64-bit hashes; never 0.
    let mut a: u64 = 0xcbf2_9ce4_8422_2325;
    let mut b: u64 = 0x84222325_cbf29ce4 ^ (key.len() as u64);
    for &c in key {
        a ^= c as u64;
        a = a.wrapping_mul(0x0000_0100_0000_01b3);
        b = (b ^ (c as u64)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        b ^= b >> 29;
    }
    let h = ((a as u128) << 64) | (b as u128);
    if h == 0 {
        1
    } else {
        h
    }
}

impl PseudoRandom {
    pub fn new(seed: &[u8]) -> Self {
        assert!(seed.len() <= SEED_CAP, "seed too long");
        let mut s = [0u8; SEED_CAP];
        s[..seed.len()].copy_from_slice(seed);
        PseudoRandom {
            seed: s,
            seed_len: seed.len() as u8,
            hashed_seed: pseudohash(seed),
            index: [0; PR_CAP],
            entries: arrayvec::ArrayVec::new(),
            len: 0,
            math: LuaRandom::default(),
        }
    }

    pub fn seed(&self) -> &[u8] {
        &self.seed[..self.seed_len as usize]
    }

    /// (index slot, entry index if present).
    #[inline]
    fn find(&self, h: u128) -> (usize, Option<usize>) {
        let h = [(h >> 64) as u64, h as u64];
        let mut i = (h[1] as usize) & (PR_CAP - 1);
        loop {
            let e = self.index[i];
            if e == 0 {
                return (i, None);
            }
            if self.entries[e as usize - 1].h == h {
                return (i, Some(e as usize - 1));
            }
            i = (i + 1) & (PR_CAP - 1);
        }
    }

    fn insert(&mut self, slot: usize, h: u128, v: f64) -> usize {
        assert!(self.entries.len() < PR_CAP * 3 / 4, "pseudorandom table full");
        self.entries.push(PrEntry { h: [(h >> 64) as u64, h as u64], v });
        self.index[slot] = self.entries.len() as u16;
        self.len += 1;
        self.entries.len() - 1
    }

    pub fn get(&self, key: &[u8]) -> Option<f64> {
        self.find(fingerprint(key)).1.map(|e| self.entries[e].v)
    }

    /// Set a key directly (used when loading state from the reference).
    pub fn set(&mut self, key: &[u8], v: f64) {
        let h = fingerprint(key);
        match self.find(h) {
            (_, Some(e)) => self.entries[e].v = v,
            (slot, None) => {
                self.insert(slot, h, v);
            }
        }
    }

    /// `pseudoseed(key)`.
    pub fn pseudoseed(&mut self, key: &[u8]) -> f64 {
        if key == b"seed" {
            return self.math.random();
        }
        let h = fingerprint(key);
        let e = match self.find(h) {
            (_, Some(e)) => e,
            (slot, None) => {
                let mut buf = [0u8; 256];
                let n = key.len() + self.seed_len as usize;
                buf[..key.len()].copy_from_slice(key);
                buf[key.len()..n].copy_from_slice(self.seed());
                let init = pseudohash(&buf[..n]);
                self.insert(slot, h, init)
            }
        };
        let v = pseudoseed_advance(self.entries[e].v);
        self.entries[e].v = v;
        (v + self.hashed_seed) / 2.0
    }

    /// `pseudorandom(key)`: float in [0, 1).
    pub fn pseudorandom(&mut self, key: &[u8]) -> f64 {
        let s = self.pseudoseed(key);
        self.math.randomseed(s);
        self.math.random()
    }

    /// `pseudorandom(key, min, max)`.
    pub fn pseudorandom_range(&mut self, key: &[u8], min: f64, max: f64) -> f64 {
        let s = self.pseudoseed(key);
        self.math.randomseed(s);
        self.math.random2(min, max)
    }

    /// `pseudorandom(seed_number)`.
    pub fn pseudorandom_seeded(&mut self, seed: f64) -> f64 {
        self.math.randomseed(seed);
        self.math.random()
    }

    /// `pseudorandom_element(t, seed)` once the caller has sorted the
    /// candidates the way the game does: returns a 0-based index.
    pub fn element_index(&mut self, n: usize, seed: f64) -> usize {
        self.math.randomseed(seed);
        self.math.random_int(n) - 1
    }

    /// `pseudoshuffle(list, seed)` on an already sort_id-sorted slice.
    pub fn shuffle<T>(&mut self, list: &mut [T], seed: f64) {
        self.math.randomseed(seed);
        let mut i = list.len();
        while i >= 2 {
            let j = self.math.random_int(i);
            list.swap(i - 1, j - 1);
            i -= 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fmt13_basic() {
        assert_eq!(fmt13_roundtrip(0.5), 0.5);
        assert_eq!(fmt13_roundtrip(0.123456789012345), 0.1234567890123);
        assert_eq!(fmt13_roundtrip(0.99999999999999), 1.0);
        // exact tie m/2^14 cases are rounded half-even
        assert_eq!(fmt13_roundtrip(1.0 / 16384.0), 0.0000610351562);
    }

    #[test]
    fn lua_numbers() {
        assert_eq!(lua_number_to_string(3.0), "3");
        assert_eq!(lua_number_to_string(0.1), "0.1");
        assert_eq!(lua_number_to_string(1e15), "1e+15");
        assert_eq!(lua_number_to_string(1.0 / 3.0), "0.33333333333333");
        assert_eq!(lua_number_to_string(1e-5), "1e-05");
    }
}
