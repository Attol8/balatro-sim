//! Check rng.rs against a JSONL file of locally generated LuaJIT 2.0.5 outputs.
use balatro_engine::rng::*;
use serde_json::Value;
use std::io::BufRead;

fn main() {
    let path = std::env::args().nth(1).expect("path");
    let f = std::io::BufReader::new(std::fs::File::open(path).unwrap());
    let (mut ok, mut bad) = (0, 0);
    for line in f.lines() {
        let v: Value = serde_json::from_str(&line.unwrap()).unwrap();
        let good = match v["t"].as_str().unwrap() {
            "rand" => {
                let mut r = LuaRandom::new_seeded(v["seed"].as_f64().unwrap());
                let got = [r.random(), r.random1(7.0), r.random2(3.0, 17.0), r.random()];
                got.iter().zip(v["out"].as_array().unwrap()).all(|(g, e)| g.to_bits() == e.as_f64().unwrap().to_bits())
            }
            "fmt13" => fmt13_roundtrip(v["x"].as_f64().unwrap()).to_bits() == v["out"].as_f64().unwrap().to_bits(),
            "tostr" => lua_number_to_string(v["x"].as_f64().unwrap()) == v["out"].as_str().unwrap(),
            "chain" => {
                let seed = v["seed"].as_str().unwrap().as_bytes();
                let mut pr = PseudoRandom::new(seed);
                let mut g = pr.hashed_seed.to_bits() == v["hashed"].as_f64().unwrap().to_bits();
                let mut first = None;
                for c in v["calls"].as_array().unwrap() {
                    let k = c[0].as_str().unwrap();
                    first.get_or_insert(k.to_string());
                    g &= pr.pseudoseed(k.as_bytes()).to_bits() == c[1].as_f64().unwrap().to_bits();
                }
                g
            }
            _ => true,
        };
        if good { ok += 1 } else { bad += 1; if bad < 10 { println!("MISMATCH {}", v) } }
    }
    println!("ok {ok} bad {bad}");
}
