//! Gate: every vector in docs/contracts/rng-vectors.jsonl matches bit for bit.
use balatro_engine::rng::*;
use serde_json::Value;

fn f(v: &Value) -> f64 {
    v.as_f64().unwrap()
}

fn same(a: f64, b: &Value) -> bool {
    a.to_bits() == f(b).to_bits()
}

#[test]
fn rng_vectors() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../docs/contracts/rng-vectors.jsonl");
    let text = std::fs::read_to_string(path).expect("rng-vectors.jsonl");
    // math.random's global state carries over through the whole file.
    let mut math = LuaRandom::default();
    let (mut total, mut bad) = (0usize, Vec::new());
    for (ln, line) in text.lines().enumerate() {
        let v: Value = serde_json::from_str(line).unwrap();
        total += 1;
        let ok = match v["t"].as_str().unwrap() {
            "pseudohash" => same(pseudohash(v["s"].as_str().unwrap().as_bytes()), &v["out"]),
            "fmt13" => same(fmt13_roundtrip(f(&v["x"])), &v["out"]),
            "random" => {
                math.randomseed(f(&v["seed"]));
                v["calls"].as_array().unwrap().iter().zip(v["out"].as_array().unwrap()).all(|(c, o)| {
                    let c = c.as_array().unwrap();
                    let got = match c.len() {
                        0 => math.random(),
                        1 => math.random1(f(&c[0])),
                        _ => math.random2(f(&c[0]), f(&c[1])),
                    };
                    same(got, o)
                })
            }
            "pseudoseed_predict" => same(
                pseudoseed_predict(v["key"].as_str().unwrap().as_bytes(), v["predict_seed"].as_str().unwrap().as_bytes()),
                &v["out"],
            ),
            "random_string" => {
                let len = f(&v["len"]) as usize;
                random_string(&mut math, len, Some(f(&v["seed"]))) == v["out"].as_str().unwrap()
            }
            "run" => check_run(&v, &mut math),
            t => panic!("unknown kind {t}"),
        };
        if !ok {
            bad.push(ln + 1);
        }
    }
    assert!(bad.is_empty(), "{} of {} vectors mismatch, lines {:?}", bad.len(), total, &bad[..bad.len().min(20)]);
    eprintln!("{total} RNG vectors match");
}

fn check_run(v: &Value, math: &mut LuaRandom) -> bool {
    let mut pr = PseudoRandom::new(v["seed"].as_str().unwrap().as_bytes());
    pr.math = *math;
    let mut ok = true;
    for op in v["ops"].as_array().unwrap() {
        let key = op["key"].as_str().map(|s| s.as_bytes());
        ok &= match op["op"].as_str().unwrap() {
            "pseudoseed" => same(pr.pseudoseed(key.unwrap()), &op["out"]),
            "pseudorandom" => {
                let got = if op.get("min").is_some() {
                    pr.pseudorandom_range(key.unwrap(), f(&op["min"]), f(&op["max"]))
                } else {
                    pr.pseudorandom(key.unwrap())
                };
                same(got, &op["out"])
            }
            "pseudorandom_num" => {
                let got = if op.get("min").is_some() {
                    pr.math.randomseed(f(&op["seed"]));
                    pr.math.random2(f(&op["min"]), f(&op["max"]))
                } else {
                    pr.pseudorandom_seeded(f(&op["seed"]))
                };
                same(got, &op["out"])
            }
            "random" => {
                let a = op["args"].as_array().unwrap();
                let got = match a.len() {
                    0 => pr.math.random(),
                    1 => pr.math.random1(f(&a[0])),
                    _ => pr.math.random2(f(&a[0]), f(&a[1])),
                };
                same(got, &op["out"])
            }
            "element" => {
                let t = &op["table"];
                let seed = pr.pseudoseed(key.unwrap());
                // Candidates sorted the way pseudorandom_element sorts them.
                let keys: Vec<Value> = match t["kind"].as_str().unwrap() {
                    "strings" => {
                        let mut k: Vec<&str> = t["keys"].as_array().unwrap().iter().map(|x| x.as_str().unwrap()).collect();
                        k.sort_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
                        k.into_iter().map(|s| Value::from(s)).collect()
                    }
                    "array" => (1..=t["n"].as_u64().unwrap()).map(Value::from).collect(),
                    _ => {
                        let mut it: Vec<&Value> = t["items"].as_array().unwrap().iter().collect();
                        it.sort_by(|a, b| f(&a["sort_id"]).partial_cmp(&f(&b["sort_id"])).unwrap());
                        it.into_iter().map(|x| x["key"].clone()).collect()
                    }
                };
                let i = pr.element_index(keys.len(), seed);
                keys[i] == op["out_key"]
            }
            "shuffle" => {
                let seed = pr.pseudoseed(key.unwrap());
                let items = op["items"].as_array().unwrap();
                let mut list: Vec<(u64, f64)> =
                    items.iter().map(|x| (x["id"].as_u64().unwrap(), x.get("sort_id").map(f).unwrap_or(f64::NAN))).collect();
                if items.first().map_or(false, |x| x.get("sort_id").is_some()) {
                    list.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
                }
                pr.shuffle(&mut list, seed);
                let got: Vec<u64> = list.iter().map(|x| x.0).collect();
                let want: Vec<u64> = op["out"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
                got == want
            }
            o => panic!("unknown op {o}"),
        };
    }
    let fin = v["final"].as_object().unwrap();
    for (k, val) in fin {
        ok &= match k.as_str() {
            "seed" => val.as_str().unwrap().as_bytes() == pr.seed(),
            "hashed_seed" => same(pr.hashed_seed, val),
            _ => pr.get(k.as_bytes()).map_or(false, |x| same(x, val)),
        };
    }
    ok &= fin.len() == pr.len as usize + 2;
    *math = pr.math;
    ok
}
