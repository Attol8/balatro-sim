//! Game prototype tables, generated from the game's own `init_item_prototypes`
//! by `codegen/gen_data.lua`.

mod generated;
pub use generated::*;

/// An optional f64 in 8 bytes (NaN = absent), for per-card `ability.extra`
/// tables. Reads like `Option<f64>`.
#[derive(Clone, Copy, Debug)]
pub struct Of64(f64);

impl Of64 {
    pub const NONE: Of64 = Of64(f64::NAN);
    pub const fn some(x: f64) -> Of64 {
        Of64(x)
    }
    #[inline]
    pub fn get(self) -> Option<f64> {
        if self.0.is_nan() {
            None
        } else {
            Some(self.0)
        }
    }
    #[inline]
    pub fn unwrap(self) -> f64 {
        self.get().expect("Of64::unwrap on a missing field")
    }
    #[inline]
    pub fn is_some(self) -> bool {
        !self.0.is_nan()
    }
}

impl From<Option<f64>> for Of64 {
    fn from(o: Option<f64>) -> Of64 {
        o.map_or(Of64::NONE, Of64::some)
    }
}

impl PartialEq for Of64 {
    fn eq(&self, o: &Of64) -> bool {
        self.0.to_bits() == o.0.to_bits()
    }
}

impl CenterConfig {
    /// `config.extra` when it is a number.
    pub fn extra_num(&self) -> Option<f64> {
        match self.extra {
            Extra::Num(x) => Some(x),
            _ => None,
        }
    }
}
