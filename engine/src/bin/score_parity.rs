//! Scoring parity: random scenarios built in the reference with `setup`,
//! scored by the reference's `score_preview` and by the engine.
//!
//!   cargo run --release --bin score_parity -- [cases] [procs] [seed]
//!
//! Mismatches are written to target/score_parity_failures.jsonl.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use balatro_engine::data::{pools, ALL_BLINDS, ALL_HANDS, B, C, H};
use balatro_engine::game::Game;
use serde_json::{json, Value};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
    fn chance(&mut self, p: f64) -> bool {
        (self.next() % 1_000_000) as f64 / 1e6 < p
    }
    fn pick<'a, T>(&mut self, xs: &'a [T]) -> &'a T {
        &xs[self.below(xs.len())]
    }
}

struct Reference {
    _child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
}

impl Reference {
    fn spawn(root: &str) -> Reference {
        let server = std::env::var("REFERENCE_SERVER").unwrap_or_else(|_| {
            ["reference/harness/headless/server.lua", "reference/harness/server.lua"]
                .iter()
                .map(|p| format!("{root}/{p}"))
                .find(|p| std::path::Path::new(p).exists())
                .expect("reference server.lua not found")
        });
        let mut child = Command::new(format!("{root}/tools/luajit-2.0.5/bin/luajit"))
            .arg(server)
            .current_dir(root)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("spawn reference");
        let stdin = child.stdin.take().unwrap();
        let mut stdout = BufReader::new(child.stdout.take().unwrap());
        let mut line = String::new();
        stdout.read_line(&mut line).unwrap();
        let v: Value = serde_json::from_str(&line).unwrap();
        assert!(v["ready"].as_bool() == Some(true), "reference not ready: {line}");
        Reference { _child: child, stdin, stdout }
    }
    fn call(&mut self, req: &Value) -> Value {
        writeln!(self.stdin, "{}", req).unwrap();
        self.stdin.flush().unwrap();
        let mut line = String::new();
        self.stdout.read_line(&mut line).unwrap();
        serde_json::from_str(&line).unwrap_or_else(|e| panic!("bad reply {e}: {line}"))
    }
}

const EDITIONS: [&str; 4] = ["foil", "holo", "polychrome", "negative"];
const SEALS: [&str; 4] = ["Red", "Blue", "Gold", "Purple"];
const ENH: [&str; 8] = ["m_bonus", "m_mult", "m_wild", "m_glass", "m_steel", "m_stone", "m_gold", "m_lucky"];

fn random_card(r: &mut Rng) -> String {
    let s = ["H", "C", "D", "S"][r.below(4)];
    let k = ["2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"][r.below(13)];
    format!("{s}_{k}")
}

/// Random ability overrides for Jokers whose scoring depends on accumulated state.
fn ability_override(r: &mut Rng, c: C) -> Option<Value> {
    let xm = |r: &mut Rng| 1.0 + r.below(13) as f64 * 0.25;
    Some(match c {
        C::j_ride_the_bus | C::j_green_joker | C::j_flash | C::j_red_card | C::j_trousers | C::j_ceremonial => {
            json!({"mult": r.below(31)})
        }
        C::j_popcorn => json!({"mult": 4 * (1 + r.below(5))}),
        C::j_hologram | C::j_constellation | C::j_madness | C::j_vampire | C::j_obelisk | C::j_lucky_cat
        | C::j_glass | C::j_hit_the_road | C::j_campfire | C::j_yorick => json!({"x_mult": xm(r)}),
        C::j_ramen => json!({"x_mult": 1.0 + r.below(100) as f64 * 0.01}),
        C::j_square | C::j_runner | C::j_wee | C::j_castle => json!({"extra": {"chips": r.below(80)}}),
        C::j_ice_cream => json!({"extra": {"chips": 5 * r.below(21)}}),
        C::j_caino => json!({"caino_xmult": xm(r)}),
        C::j_selzer => json!({"extra": 1 + r.below(10)}),
        _ => return None,
    })
}

/// What a case is built around, so every category is covered evenly.
#[derive(Clone, Copy, Debug)]
enum Focus {
    Joker(C),
    Enh(&'static str),
    CardEd(&'static str),
    JokerEd(&'static str),
    Seal(&'static str),
    Blind(B),
    Hand(H),
    Combo(&'static str),
}

const COMBOS: [&str; 5] = ["blueprint", "brainstorm", "retrigger", "scaling", "probability"];

fn foci() -> Vec<Focus> {
    let mut f: Vec<Focus> = pools::JOKER.iter().map(|&c| Focus::Joker(c)).collect();
    f.extend(ENH.iter().map(|&e| Focus::Enh(e)));
    f.extend(EDITIONS[..3].iter().map(|&e| Focus::CardEd(e)));
    f.extend(EDITIONS.iter().map(|&e| Focus::JokerEd(e)));
    f.extend(SEALS.iter().map(|&e| Focus::Seal(e)));
    f.extend(ALL_BLINDS.iter().map(|&b| Focus::Blind(b)));
    f.extend(ALL_HANDS.iter().map(|&h| Focus::Hand(h)));
    // Interactions are the riskiest paths: four times the weight.
    for _ in 0..4 {
        f.extend(COMBOS.iter().map(|&c| Focus::Combo(c)));
    }
    f
}

const SUITS: [&str; 4] = ["H", "C", "D", "S"];
const RANKS: [&str; 13] = ["2", "3", "4", "5", "6", "7", "8", "9", "T", "J", "Q", "K", "A"];

/// Played cards (keys) that form `h` with plain cards.
fn hand_cards(r: &mut Rng, h: H) -> Vec<String> {
    let s = |r: &mut Rng| SUITS[r.below(4)];
    let distinct = |r: &mut Rng, n: usize, avoid: &[usize]| {
        let mut out: Vec<usize> = vec![];
        while out.len() < n {
            let k = r.below(13);
            if !out.contains(&k) && !avoid.contains(&k) {
                out.push(k);
            }
        }
        out
    };
    let mut cards = vec![];
    let fs = s(r);
    let push = |cards: &mut Vec<String>, suit: &str, rank: usize| cards.push(format!("{suit}_{}", RANKS[rank]));
    match h {
        H::FlushFive => {
            let k = r.below(13);
            for _ in 0..5 { push(&mut cards, fs, k) }
        }
        H::FlushHouse => {
            let ks = distinct(r, 2, &[]);
            for _ in 0..3 { push(&mut cards, fs, ks[0]) }
            for _ in 0..2 { push(&mut cards, fs, ks[1]) }
        }
        H::FiveofaKind => {
            let k = r.below(13);
            for i in 0..5 { push(&mut cards, SUITS[i % 4], k) }
        }
        H::StraightFlush | H::Straight => {
            let lo = r.below(10); // 0 = A-low
            for i in 0..5 {
                let rank = if lo + i == 0 { 12 } else { lo + i - 1 };
                let suit = if h == H::StraightFlush { fs } else { SUITS[(i + r.below(2)) % 4] };
                push(&mut cards, suit, rank);
            }
        }
        H::FourofaKind => {
            let ks = distinct(r, 2, &[]);
            for i in 0..4 { push(&mut cards, SUITS[i], ks[0]) }
            if r.chance(0.5) { let x = s(r); push(&mut cards, x, ks[1]) }
        }
        H::FullHouse => {
            let ks = distinct(r, 2, &[]);
            for i in 0..3 { push(&mut cards, SUITS[i], ks[0]) }
            for i in 0..2 { push(&mut cards, SUITS[(i + 1) % 4], ks[1]) }
        }
        H::Flush => {
            for k in distinct(r, 5, &[]) { push(&mut cards, fs, k) }
        }
        H::ThreeofaKind => {
            let ks = distinct(r, 3, &[]);
            for i in 0..3 { push(&mut cards, SUITS[i], ks[0]) }
            for &k in &ks[1..1 + r.below(3)] { push(&mut cards, SUITS[3], k) }
        }
        H::TwoPair => {
            let ks = distinct(r, 3, &[]);
            for i in 0..2 { push(&mut cards, SUITS[i], ks[0]) }
            for i in 0..2 { push(&mut cards, SUITS[i + 2], ks[1]) }
            if r.chance(0.5) { let x = s(r); push(&mut cards, x, ks[2]) }
        }
        H::Pair => {
            let ks = distinct(r, 4, &[]);
            for i in 0..2 { push(&mut cards, SUITS[i], ks[0]) }
            for &k in &ks[1..1 + r.below(4)] { push(&mut cards, SUITS[r.below(4)], k) }
        }
        H::HighCard => {
            let n = 1 + r.below(5);
            for (i, k) in distinct(r, n, &[]).into_iter().enumerate() { push(&mut cards, SUITS[i % 4], k) }
        }
    }
    cards
}

fn joker_json(r: &mut Rng, c: C, edition: Option<&str>) -> Value {
    let mut j = json!({"key": c.key()});
    if let Some(e) = edition {
        j["edition"] = json!(e);
    } else if r.chance(0.3) {
        j["edition"] = json!(r.pick(&EDITIONS));
    }
    if r.chance(0.6) {
        if let Some(a) = ability_override(r, c) {
            j["ability"] = a;
        }
    }
    j
}

const RETRIGGER: [C; 6] = [C::j_mime, C::j_hanging_chad, C::j_dusk, C::j_selzer, C::j_sock_and_buskin, C::j_hack];
const SCALING: [C; 14] = [
    C::j_ride_the_bus, C::j_green_joker, C::j_trousers, C::j_square, C::j_runner, C::j_obelisk, C::j_vampire,
    C::j_hologram, C::j_lucky_cat, C::j_wee, C::j_castle, C::j_ice_cream, C::j_selzer, C::j_hiker,
];
const PROBABILITY: [C; 7] = [C::j_bloodstone, C::j_business, C::j_space, C::j_8_ball, C::j_reserved_parking, C::j_misprint, C::j_lucky_cat];

fn scenario(r: &mut Rng, focus: Focus) -> (Value, Vec<usize>) {
    let blind = match focus {
        Focus::Blind(b) => b,
        _ => *r.pick(&ALL_BLINDS),
    };
    let mut jokers = vec![];
    for _ in 0..r.below(6) {
        let c = *r.pick(&pools::JOKER);
        jokers.push(joker_json(r, c, None));
    }
    let insert_at = |r: &mut Rng, jokers: &mut Vec<Value>, j: Value| {
        let at = r.below(jokers.len() + 1);
        jokers.insert(at, j);
    };
    match focus {
        Focus::Joker(c) => { let j = joker_json(r, c, None); insert_at(r, &mut jokers, j) }
        Focus::JokerEd(e) => { let c = *r.pick(&pools::JOKER); let j = joker_json(r, c, Some(e)); insert_at(r, &mut jokers, j) }
        Focus::Combo("blueprint") => {
            let c = *r.pick(&pools::JOKER);
            let at = r.below(jokers.len() + 1);
            jokers.insert(at, joker_json(r, c, None));
            jokers.insert(at, joker_json(r, C::j_blueprint, None));
        }
        Focus::Combo("brainstorm") => {
            let c = *r.pick(&pools::JOKER);
            jokers.insert(0, joker_json(r, c, None));
            let j = joker_json(r, C::j_brainstorm, None);
            insert_at(r, &mut jokers, j);
        }
        Focus::Combo("retrigger") => {
            for _ in 0..1 + r.below(3) {
                let c = *r.pick(&RETRIGGER);
                let j = joker_json(r, c, None);
                insert_at(r, &mut jokers, j);
            }
        }
        Focus::Combo("scaling") => {
            for _ in 0..2 + r.below(3) {
                let c = *r.pick(&SCALING);
                let mut j = joker_json(r, c, None);
                if let Some(a) = ability_override(r, c) {
                    j["ability"] = a;
                }
                insert_at(r, &mut jokers, j);
            }
        }
        Focus::Combo("probability") => {
            for _ in 0..r.below(3) {
                let j = joker_json(r, C::j_oops, None);
                insert_at(r, &mut jokers, j);
            }
            for _ in 0..1 + r.below(3) {
                let c = *r.pick(&PROBABILITY);
                let j = joker_json(r, c, None);
                insert_at(r, &mut jokers, j);
            }
        }
        _ => {}
    }
    jokers.truncate(8);
    let mut cons = vec![];
    for _ in 0..r.below(3) {
        let c = if r.chance(0.6) { *r.pick(&pools::PLANET) } else { *r.pick(&pools::TAROT) };
        cons.push(json!({"key": c.key()}));
    }
    let mut vouchers = vec![];
    if r.chance(0.3) {
        vouchers.push("v_observatory");
    }
    let mut levels = serde_json::Map::new();
    for _ in 0..r.below(4) {
        levels.insert(r.pick(&ALL_HANDS).name().to_string(), json!(1 + r.below(6)));
    }
    // Played cards first (a hand type when focused, else random), then held cards.
    let played: Vec<String> = match focus {
        Focus::Hand(h) => hand_cards(r, h),
        _ if r.chance(0.5) => { let h = *r.pick(&ALL_HANDS); hand_cards(r, h) }
        _ => (0..1 + r.below(5)).map(|_| random_card(r)).collect(),
    };
    let nheld = r.below(4).min(8 - played.len().min(8));
    let mut hand: Vec<Value> = played.iter().chain((0..nheld).map(|_| random_card(r)).collect::<Vec<_>>().iter())
        .map(|c| json!({"card": c})).collect();
    let nh = hand.len();
    let plain_hand = matches!(focus, Focus::Hand(_));
    for h in hand.iter_mut() {
        if r.chance(if plain_hand { 0.15 } else { 0.35 }) {
            h["enhancement"] = json!(r.pick(&ENH));
        }
        if r.chance(0.15) {
            h["edition"] = json!(r.pick(&EDITIONS[..3]));
        }
        if r.chance(0.15) {
            h["seal"] = json!(r.pick(&SEALS));
        }
    }
    let target = r.below(played.len());
    match focus {
        Focus::Enh(e) => hand[target]["enhancement"] = json!(e),
        Focus::CardEd(e) => hand[target]["edition"] = json!(e),
        Focus::Seal(e) => hand[target]["seal"] = json!(e),
        Focus::Combo("retrigger") => hand[target]["seal"] = json!("Red"),
        Focus::Combo("probability") => {
            for h in hand.iter_mut() {
                if r.chance(0.5) {
                    h["enhancement"] = json!(if r.chance(0.5) { "m_lucky" } else { "m_glass" });
                }
            }
        }
        _ => {}
    }
    // Shuffle hand positions; the played ones are where the played cards land.
    let mut perm: Vec<usize> = (0..nh).collect();
    for i in (1..nh).rev() {
        let j = r.below(i + 1);
        perm.swap(i, j);
    }
    let shuffled: Vec<Value> = perm.iter().map(|&i| hand[i].clone()).collect();
    let cards: Vec<usize> = (0..nh).filter(|&pos| perm[pos] < played.len()).collect();
    let req = json!({
        "cmd": "setup", "blind": blind.key(), "vouchers": vouchers, "jokers": jokers, "consumables": cons,
        "levels": levels, "hand": shuffled, "money": r.below(60) as i64 - 5,
        "hands_left": 1 + r.below(4), "discards_left": r.below(4), "public": false,
    });
    (req, cards)
}

/// Coverage keys of a checked case.
fn coverage(setup: &Value, cards: &[usize], hand: Option<&str>, focus: Focus) -> Vec<String> {
    let mut out = vec![];
    for j in setup["jokers"].as_array().unwrap() {
        out.push(format!("joker:{}", j["key"].as_str().unwrap()));
        if let Some(e) = j["edition"].as_str() {
            out.push(format!("joker_edition:{e}"));
        }
    }
    let hand_cards = setup["hand"].as_array().unwrap();
    for &i in cards {
        let c = &hand_cards[i];
        if let Some(e) = c["enhancement"].as_str() {
            out.push(format!("played_enhancement:{e}"));
        }
        if let Some(e) = c["edition"].as_str() {
            out.push(format!("played_edition:{e}"));
        }
        if let Some(e) = c["seal"].as_str() {
            out.push(format!("played_seal:{e}"));
        }
    }
    out.push(format!("blind:{}", setup["blind"].as_str().unwrap()));
    if let Some(h) = hand {
        out.push(format!("hand:{h}"));
    }
    if let Focus::Combo(c) = focus {
        out.push(format!("combo:{c}"));
    }
    out.sort();
    out.dedup();
    out
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cases: usize = args.get(1).map_or(200, |s| s.parse().unwrap());
    let procs: usize = args.get(2).map_or(8, |s| s.parse().unwrap());
    let seed: u64 = args.get(3).map_or(1, |s| s.parse().unwrap());
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let fail_path = concat!(env!("CARGO_MANIFEST_DIR"), "/target/score_parity_failures.jsonl");
    let failures = Arc::new(Mutex::new(std::fs::File::create(fail_path).unwrap()));
    let done = Arc::new(AtomicUsize::new(0));
    let bad = Arc::new(AtomicUsize::new(0));
    let skipped = Arc::new(AtomicUsize::new(0));
    let engine_ns = Arc::new(AtomicUsize::new(0));
    let cov: Arc<Mutex<std::collections::BTreeMap<String, (usize, usize)>>> = Default::default();
    let foci = Arc::new(foci());
    let t0 = Instant::now();
    let mut hs = vec![];
    for p in 0..procs {
        let (failures, done, bad, skipped, engine_ns, cov, foci) =
            (failures.clone(), done.clone(), bad.clone(), skipped.clone(), engine_ns.clone(), cov.clone(), foci.clone());
        hs.push(std::thread::spawn(move || {
            let mut r = Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) ^ (p as u64 + 1) * 0x2545F4914F6CDD1D);
            let mut refp = Reference::spawn(root);
            let quiet = json!({"run": false, "public": false, "hidden": false});
            let mut req = json!({"cmd": "new_run", "seed": format!("PAR{p:05}"), "deck": "b_red", "stake": 1});
            req.as_object_mut().unwrap().extend(quiet.as_object().unwrap().clone());
            assert!(refp.call(&req)["ok"].as_bool().unwrap());
            let mut req = json!({"cmd": "step", "action": "select", "params": {}});
            req.as_object_mut().unwrap().extend(quiet.as_object().unwrap().clone());
            assert!(refp.call(&req)["ok"].as_bool().unwrap());
            let snap = refp.call(&json!({"cmd": "snapshot"}))["snapshot"].as_i64().unwrap();
            loop {
                let i = done.fetch_add(1, Ordering::SeqCst);
                if i >= cases {
                    break;
                }
                let focus = foci[i % foci.len()];
                let (setup, cards) = scenario(&mut r, focus);
                refp.call(&json!({"cmd": "restore", "snapshot": snap}));
                let st = refp.call(&setup);
                if st["ok"].as_bool() != Some(true) {
                    skipped.fetch_add(1, Ordering::SeqCst);
                    continue;
                }
                let st = &st["state"];
                if st["state"].as_str() != Some("SELECTING_HAND") {
                    skipped.fetch_add(1, Ordering::SeqCst);
                    continue;
                }
                let nhand = st["run"]["cardAreas"]["hand"]["cards"].as_array().map_or(0, |a| a.len());
                let cards: Vec<usize> = cards.into_iter().filter(|&c| c < nhand).collect();
                if cards.is_empty() {
                    skipped.fetch_add(1, Ordering::SeqCst);
                    continue;
                }
                let pv = refp.call(&json!({"cmd": "score_preview", "cards": cards}));
                if pv["ok"].as_bool() != Some(true) {
                    skipped.fetch_add(1, Ordering::SeqCst);
                    continue;
                }
                let te = Instant::now();
                let res = std::panic::catch_unwind(|| {
                    let g = Game::from_reference_state(st);
                    g.score_preview(&cards)
                });
                engine_ns.fetch_add(te.elapsed().as_nanos() as usize, Ordering::Relaxed);
                let (ok, got) = match res {
                    Ok(o) => {
                        let same = o.hand.map(|h| h.name()) == pv["hand"].as_str()
                            && o.chips.to_bits() == pv["chips"].as_f64().unwrap().to_bits()
                            && o.mult.to_bits() == pv["mult"].as_f64().unwrap().to_bits()
                            && o.score.to_bits() == pv["score"].as_f64().unwrap().to_bits();
                        (same, json!({"hand": o.hand.map(|h| h.name()), "chips": o.chips, "mult": o.mult, "score": o.score}))
                    }
                    Err(e) => {
                        let msg = e.downcast_ref::<String>().cloned().or(e.downcast_ref::<&str>().map(|s| s.to_string()));
                        (false, json!({"panic": msg}))
                    }
                };
                {
                    let mut cov = cov.lock().unwrap();
                    for k in coverage(&setup, &cards, pv["hand"].as_str(), focus) {
                        let e = cov.entry(k).or_insert((0usize, 0usize));
                        e.0 += 1;
                        if !ok {
                            e.1 += 1;
                        }
                    }
                }
                if !ok {
                    bad.fetch_add(1, Ordering::SeqCst);
                    let rec = json!({"setup": setup, "cards": cards, "reference": pv, "engine": got});
                    writeln!(failures.lock().unwrap(), "{rec}").unwrap();
                }
            }
        }));
    }
    for h in hs {
        h.join().unwrap();
    }
    let n = cases;
    let b = bad.load(Ordering::SeqCst);
    let s = skipped.load(Ordering::SeqCst);
    let checked = n - s;
    let ens = engine_ns.load(Ordering::SeqCst) as f64;
    println!(
        "{checked} checked, {} match, {b} mismatch, {s} skipped, {:.1}s; engine load+preview {:.1} us/case",
        checked - b,
        t0.elapsed().as_secs_f64(),
        ens / 1e3 / checked.max(1) as f64
    );
    let cov = cov.lock().unwrap();
    let cov_path = concat!(env!("CARGO_MANIFEST_DIR"), "/target/score_parity_coverage.tsv");
    let mut f = std::fs::File::create(cov_path).unwrap();
    writeln!(f, "key\tcases\tmismatches").unwrap();
    for (k, (n, m)) in cov.iter() {
        writeln!(f, "{k}\t{n}\t{m}").unwrap();
    }
    let mut cats: std::collections::BTreeMap<&str, (usize, usize, usize)> = Default::default();
    for (k, (n, _)) in cov.iter() {
        let cat = k.split(':').next().unwrap();
        let e = cats.entry(cat).or_insert((0, usize::MAX, 0));
        e.0 += 1;
        e.1 = e.1.min(*n);
        e.2 = e.2.max(*n);
    }
    for (c, (k, mn, mx)) in cats {
        println!("  {c}: {k} keys, cases per key {mn}..{mx}");
    }
    println!("coverage: {cov_path}");
    if b > 0 {
        println!("failures: {fail_path}");
        std::process::exit(1);
    }
}
