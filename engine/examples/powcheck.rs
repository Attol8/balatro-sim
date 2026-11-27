//! Check luamath against a file of LuaJIT 2.0.5 outputs (A ante amount / P x y x^y / L x log10).
use balatro_engine::luamath::{lua_log10, lua_pow};
fn main() {
    let path = std::env::args().nth(1).unwrap();
    let (mut ok, mut bad) = (0, 0);
    for line in std::fs::read_to_string(path).unwrap().lines() {
        let p: Vec<&str> = line.split('\t').collect();
        let n = |s: &str| s.parse::<f64>().unwrap();
        let (got, want) = match p[0] {
            "A" => (balatro_engine::round::get_blind_amount(n(p[1])), n(p[2])),
            "P" => (lua_pow(n(p[1]), n(p[2])), n(p[3])),
            _ => (lua_log10(n(p[1])), n(p[2])),
        };
        if got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()) {
            ok += 1;
        } else {
            bad += 1;
            if bad < 6 {
                println!("MISMATCH {line}: got {got:e}");
            }
        }
    }
    println!("ok {ok} bad {bad}");
}
