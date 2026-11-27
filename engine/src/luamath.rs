//! LuaJIT 2.0.5 (x64) arithmetic that does not go through libm:
//! - `x ^ y`: `vm_pow_sse` (vm_x86.dasc). An exponent that converts exactly
//!   to int32 uses `vm_powi_sse` (repeated squaring); otherwise the x87
//!   sequence `fyl2x; frndint; f2xm1; fscale` in 80-bit precision, rounded on
//!   the final store.
//! - `math.log10`: x87 `fldlg2; fyl2x`.
//!
//! The x87 paths run the same instructions as the game, so results match the
//! reference on the same CPU and x87 control word (Linux default: 64-bit
//! precision). Only blind amounts past Ante 8 use them.

/// `lj_vm_powui`: unsigned integer power by repeated squaring.
fn powui(mut x: f64, mut k: u32) -> f64 {
    debug_assert!(k != 0);
    while k & 1 == 0 {
        x *= x;
        k >>= 1;
    }
    let mut y = x;
    k >>= 1;
    if k != 0 {
        loop {
            x *= x;
            if k == 1 {
                break;
            }
            if k & 1 != 0 {
                y *= x;
            }
            k >>= 1;
        }
        y *= x;
    }
    y
}

/// `lj_vm_powi`.
pub fn powi(x: f64, k: i32) -> f64 {
    if k > 1 {
        powui(x, k as u32)
    } else if k == 1 {
        x
    } else if k == 0 {
        1.0
    } else {
        1.0 / powui(x, k.unsigned_abs())
    }
}

#[cfg(target_arch = "x86_64")]
fn x87_pow(x: f64, y: f64) -> f64 {
    let mut out: f64 = 0.0;
    // SAFETY: pure x87 stack arithmetic on local memory; all x87 registers clobbered.
    unsafe {
        core::arch::asm!(
            "fld qword ptr [{py}]",
            "fld qword ptr [{px}]",
            "fyl2x",                // y*log2(x)
            "fld st(0)",            // fdup
            "frndint",
            "fsub st(1), st(0)",
            "fxch st(1)",           // frac, int
            "f2xm1",
            "fld1",
            "faddp st(1), st(0)",
            "fscale",
            "fstp st(1)",           // fpop1
            "fstp qword ptr [{po}]",
            px = in(reg) &x,
            py = in(reg) &y,
            po = in(reg) &mut out,
            out("st(0)") _, out("st(1)") _, out("st(2)") _, out("st(3)") _,
            out("st(4)") _, out("st(5)") _, out("st(6)") _, out("st(7)") _,
            options(nostack),
        );
    }
    out
}

/// Lua `x ^ y` (LuaJIT 2.0.5, x64 SSE build).
pub fn lua_pow(x: f64, y: f64) -> f64 {
    // cvtsd2si (round to nearest) and back: an exact int32 takes the powi path.
    if y.is_nan() {
        return if x == 1.0 { 1.0 } else { y };
    }
    let k = y.round_ties_even();
    if k >= i32::MIN as f64 && k <= i32::MAX as f64 && k == y {
        return powi(x, k as i32);
    }
    if y.is_infinite() {
        let ax = x.abs();
        if ax == 1.0 {
            return 1.0;
        }
        return if (ax > 1.0) == (y > 0.0) { f64::INFINITY } else { 0.0 };
    }
    if x == 0.0 {
        return if y.is_sign_negative() { f64::INFINITY } else { 0.0 };
    }
    if x.is_infinite() {
        return if y.is_sign_negative() { 0.0 } else { f64::INFINITY };
    }
    #[cfg(target_arch = "x86_64")]
    {
        x87_pow(x, y)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        compile_error!("lua_pow needs the x87 path")
    }
}

/// `math.log10(x)` (LuaJIT 2.0.5: `fldlg2; fyl2x`).
pub fn lua_log10(x: f64) -> f64 {
    let mut out: f64 = 0.0;
    // SAFETY: as in x87_pow.
    unsafe {
        core::arch::asm!(
            "fldlg2",
            "fld qword ptr [{px}]",
            "fyl2x",
            "fstp qword ptr [{po}]",
            px = in(reg) &x,
            po = in(reg) &mut out,
            out("st(0)") _, out("st(1)") _, out("st(2)") _, out("st(3)") _,
            out("st(4)") _, out("st(5)") _, out("st(6)") _, out("st(7)") _,
            options(nostack),
        );
    }
    out
}
