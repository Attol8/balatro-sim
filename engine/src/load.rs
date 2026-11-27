//! Build a `Game` from the reference's `state` JSON (`run` = the game's own
//! save table, `hidden.pseudorandom`). See docs/contracts/state.md.

use serde_json::Value;

use crate::card::{Card, Edition, PlayingCard, Rank, SealKind, Suit};
use crate::data::{Extra, ExtraTable, B, C, H, NUM_HANDS};
use crate::game::{Area, Game, PcId};

fn num(v: &Value) -> Option<f64> {
    v.as_f64()
}
fn numd(v: &Value, d: f64) -> f64 {
    v.as_f64().unwrap_or(d)
}
fn boolv(v: &Value) -> bool {
    v.as_bool().unwrap_or(false)
}

fn edition(v: &Value) -> Edition {
    if let Some(t) = v.get("type").and_then(|t| t.as_str()) {
        return Edition::from_key(t).unwrap_or_else(|| panic!("edition {t}"));
    }
    Edition::None
}

/// Leak a string for `&'static str` fields read from JSON (only a handful of
/// distinct values ever occur: suits and hand names).
fn static_str(s: &str) -> &'static str {
    for k in ["Spades", "Hearts", "Clubs", "Diamonds"] {
        if s == k {
            return k;
        }
    }
    for h in crate::data::ALL_HANDS {
        if s == h.name() {
            return h.name();
        }
    }
    Box::leak(s.to_string().into_boxed_str())
}

fn extra_table(v: &Value) -> ExtraTable {
    let mut t = ExtraTable::DEFAULT;
    let o = v.as_object().expect("extra table");
    for (k, x) in o {
        let n = x.as_f64();
        match k.as_str() {
            "Xmult" => t.Xmult = n.into(),
            "chip_mod" => t.chip_mod = n.into(),
            "chips" => t.chips = n.into(),
            "d_remaining" => t.d_remaining = n.into(),
            "destroy" => t.destroy = n.into(),
            "discard_sub" => t.discard_sub = n.into(),
            "discards" => t.discards = n.into(),
            "dollars" => t.dollars = n.into(),
            "every" => t.every = n.into(),
            "faces" => t.faces = n.into(),
            "h_mod" => t.h_mod = n.into(),
            "h_plays" => t.h_plays = n.into(),
            "h_size" => t.h_size = n.into(),
            "hand_add" => t.hand_add = n.into(),
            "increase" => t.increase = n.into(),
            "max" => t.max = n.into(),
            "min" => t.min = n.into(),
            "mult" => t.mult = n.into(),
            "odds" => t.odds = n.into(),
            "poker_hand" => t.poker_hand = x.as_str().map(static_str),
            "remaining" => t.remaining = x.as_str().map(static_str),
            "s_mult" => t.s_mult = n.into(),
            "size" => t.size = n.into(),
            "suit" => t.suit = x.as_str().map(static_str),
            "xmult" => t.xmult = n.into(),
            other => panic!("unknown ability.extra field {other}"),
        }
    }
    t
}

fn extra(v: Option<&Value>) -> Extra {
    match v {
        None | Some(Value::Null) => Extra::None,
        Some(Value::Number(n)) => Extra::Num(n.as_f64().unwrap()),
        Some(Value::String(s)) => Extra::Str(static_str(s)),
        Some(o @ Value::Object(_)) => Extra::Table(extra_table(o)),
        // An empty Lua table serialises as [].
        Some(Value::Array(a)) if a.is_empty() => Extra::Table(ExtraTable::DEFAULT),
        Some(x) => panic!("ability.extra {x}"),
    }
}

fn hand_name(v: &Value) -> Option<H> {
    v.as_str().filter(|s| !s.is_empty()).map(|s| H::from_name(s).unwrap_or_else(|| panic!("hand {s}")))
}

fn center_of(card: &Value) -> C {
    let k = card["save_fields"]["center"].as_str().expect("save_fields.center");
    C::from_key(k).unwrap_or_else(|| panic!("center {k}"))
}

fn playing_card(v: &Value) -> PlayingCard {
    let b = &v["base"];
    let suit = Suit::from_name(b["suit"].as_str().unwrap()).unwrap();
    let rank = Rank::from_value(b["value"].as_str().unwrap()).unwrap();
    let sort_id = v["sort_id"].as_u64().unwrap() as u32;
    let mut c = PlayingCard::new(suit, rank, center_of(v), sort_id, sort_id, numd(&v["playing_card"], 0.0) as u32);
    // unique_val is not saved; sort_id preserves creation order.
    if let Some(uv) = v.get("unique_val").and_then(num) {
        c.node_id = ((1.0 - uv) * 1603301.0).round() as u32;
    }
    c.original_rank = b["original_value"].as_str().and_then(Rank::from_value).unwrap_or(rank);
    c.suit_nominal_original = numd(&b["suit_nominal_original"], suit.nominal_original());
    c.times_played = numd(&b["times_played"], 0.0) as u32;
    c.edition = edition(&v["edition"]);
    c.seal = v["seal"].as_str().map(|s| SealKind::from_name(s).unwrap());
    c.debuff = boolv(&v["debuff"]);
    let a = &v["ability"];
    c.perma_bonus = numd(&a["perma_bonus"], 0.0);
    c.perma_debuff = boolv(&a["perma_debuff"]);
    c.forced_selection = boolv(&a["forced_selection"]);
    c.played_this_ante = boolv(&a["played_this_ante"]);
    c.wheel_flipped = boolv(&a["wheel_flipped"]);
    c.facing_back = v["facing"].as_str() == Some("back");
    c.vampired = boolv(&v["vampired"]);
    c
}

fn other_card(v: &Value) -> Card {
    let center = center_of(v);
    let a = &v["ability"];
    let mut ab = Card::ability_for(center, 0.0);
    ab.mult = numd(&a["mult"], 0.0);
    ab.h_mult = numd(&a["h_mult"], 0.0);
    ab.h_x_mult = numd(&a["h_x_mult"], 0.0);
    ab.h_dollars = numd(&a["h_dollars"], 0.0);
    ab.p_dollars = numd(&a["p_dollars"], 0.0);
    ab.t_mult = numd(&a["t_mult"], 0.0);
    ab.t_chips = numd(&a["t_chips"], 0.0);
    ab.x_mult = numd(&a["x_mult"], 1.0);
    ab.h_size = numd(&a["h_size"], 0.0);
    ab.d_size = numd(&a["d_size"], 0.0);
    ab.extra = extra(a.get("extra"));
    ab.extra_value = numd(&a["extra_value"], 0.0);
    ab.type_ = hand_name(&a["type"]);
    ab.perma_bonus = numd(&a["perma_bonus"], 0.0);
    ab.bonus = numd(&a["bonus"], 0.0);
    ab.forced_selection = boolv(&a["forced_selection"]);
    ab.eternal = boolv(&a["eternal"]);
    ab.perishable = boolv(&a["perishable"]);
    ab.perish_tally = numd(&a["perish_tally"], 0.0);
    ab.rental = boolv(&a["rental"]);
    ab.couponed = boolv(&a["couponed"]);
    ab.to_do_poker_hand = hand_name(&a["to_do_poker_hand"]);
    ab.caino_xmult = numd(&a["caino_xmult"], 0.0);
    ab.yorick_discards = numd(&a["yorick_discards"], 0.0);
    ab.burnt_hand = numd(&a["burnt_hand"], 0.0);
    ab.loyalty_remaining = numd(&a["loyalty_remaining"], 0.0);
    ab.invis_rounds = numd(&a["invis_rounds"], 0.0);
    ab.hands_played_at_create = numd(&a["hands_played_at_create"], 0.0);
    ab.stone_tally = numd(&a["stone_tally"], 0.0);
    ab.steel_tally = numd(&a["steel_tally"], 0.0);
    ab.nine_tally = numd(&a["nine_tally"], 0.0);
    ab.driver_tally = num(&a["driver_tally"]);
    ab.money = numd(&a["money"], 0.0);
    ab.queue_negative_removal = boolv(&a["queue_negative_removal"]);
    let sort_id = v["sort_id"].as_u64().unwrap() as u32;
    Card {
        center,
        node_id: sort_id,
        sort_id,
        edition: edition(&v["edition"]),
        ability: ab,
        debuff: boolv(&v["debuff"]),
        base_cost: numd(&v["base_cost"], 0.0),
        extra_cost: numd(&v["extra_cost"], 0.0),
        cost: numd(&v["cost"], 0.0),
        sell_cost: numd(&v["sell_cost"], 0.0),
        facing_back: v["facing"].as_str() == Some("back"),
        getting_sliced: boolv(&v["getting_sliced"]),
        pinned: boolv(&v["pinned"]),
        added_to_deck: boolv(&v["added_to_deck"]),
        front: None,
        seal: None,
        booster_pos: None,
    }
}

impl Game {
    /// Build from a reference `state` object (needs `run`; uses
    /// `hidden.pseudorandom` when present, else `run.GAME.pseudorandom`).
    pub fn from_reference_state(st: &Value) -> Game {
        let run = &st["run"];
        let g = &run["GAME"];
        let pr = st.get("hidden").and_then(|h| h.get("pseudorandom")).unwrap_or(&g["pseudorandom"]);
        let seed = pr["seed"].as_str().expect("pseudorandom.seed");
        let mut game = Game::empty(seed.as_bytes());
        game.rng.hashed_seed = pr["hashed_seed"].as_f64().unwrap();
        for (k, v) in pr.as_object().unwrap() {
            if k != "seed" && k != "hashed_seed" {
                game.rng.set(k.as_bytes(), v.as_f64().unwrap());
            }
        }

        let areas = &run["cardAreas"];
        let mut max_sort = 0u32;
        let load_area = |game: &mut Game, name: &str| -> Area {
            let mut a = Area::new();
            if let Some(cards) = areas.get(name).and_then(|x| x["cards"].as_array()) {
                for c in cards {
                    let id = game.pcards.len() as PcId;
                    game.pcards.push(playing_card(c));
                    game.playing_cards.push(id);
                    a.push(id);
                }
            }
            a
        };
        game.deck = load_area(&mut game, "deck");
        game.hand = load_area(&mut game, "hand");
        game.play = load_area(&mut game, "play");
        game.discard = load_area(&mut game, "discard");
        for name in ["jokers", "consumeables"] {
            if let Some(cards) = areas.get(name).and_then(|x| x["cards"].as_array()) {
                for c in cards {
                    let card = other_card(c);
                    max_sort = max_sort.max(card.sort_id);
                    if name == "jokers" {
                        game.jokers.push(card);
                    } else {
                        game.consumeables.push(card);
                    }
                }
            }
        }
        for c in game.pcards.iter() {
            max_sort = max_sort.max(c.sort_id);
        }
        game.next_sort_id = max_sort;
        game.next_node_id = max_sort + 1;
        game.next_playing_card = game.pcards.iter().map(|c| c.playing_card).max().unwrap_or(0);
        game.joker_limit = numd(&areas["jokers"]["config"]["card_limit"], 5.0);
        game.consumeable_limit = numd(&areas["consumeables"]["config"]["card_limit"], 2.0);
        game.hand_limit = numd(&areas["hand"]["config"]["card_limit"], 8.0);

        // G.GAME
        for (name, h) in g["hands"].as_object().unwrap() {
            let hid = H::from_name(name).unwrap();
            let s = game.hand_stats_mut(hid);
            s.visible = boolv(&h["visible"]);
            s.level = numd(&h["level"], 1.0);
            s.mult = numd(&h["mult"], 0.0);
            s.chips = numd(&h["chips"], 0.0);
            s.played = numd(&h["played"], 0.0);
            s.played_this_round = numd(&h["played_this_round"], 0.0);
        }
        debug_assert_eq!(g["hands"].as_object().unwrap().len(), NUM_HANDS);
        game.last_hand_played = hand_name(&g["last_hand_played"]);
        game.dollars = numd(&g["dollars"], 0.0);
        game.dollar_buffer = numd(&g["dollar_buffer"], 0.0);
        game.probabilities_normal = numd(&g["probabilities"]["normal"], 1.0);
        if let Some(uv) = g["used_vouchers"].as_object() {
            for (k, v) in uv {
                if boolv(v) {
                    game.used_vouchers[C::from_key(k).unwrap() as usize] = true;
                }
            }
        }
        let cr = &g["current_round"];
        game.current_round.hands_left = numd(&cr["hands_left"], 0.0);
        game.current_round.hands_played = numd(&cr["hands_played"], 0.0);
        game.current_round.discards_left = numd(&cr["discards_left"], 0.0);
        game.current_round.discards_used = numd(&cr["discards_used"], 0.0);
        game.current_round.reroll_cost = numd(&cr["reroll_cost"], 5.0);
        game.current_round.free_rerolls = numd(&cr["free_rerolls"], 0.0);
        game.current_round.dollars = numd(&cr["dollars"], 0.0);
        let suit = |v: &Value| Suit::from_name(v.as_str().unwrap()).unwrap();
        let rank = |v: &Value| Rank::from_value(v.as_str().unwrap()).unwrap();
        game.current_round.idol_card = (suit(&cr["idol_card"]["suit"]), rank(&cr["idol_card"]["rank"]));
        game.current_round.mail_card = rank(&cr["mail_card"]["rank"]);
        game.current_round.ancient_card = suit(&cr["ancient_card"]["suit"]);
        game.current_round.castle_card = suit(&cr["castle_card"]["suit"]);
        game.current_round.most_played_poker_hand = hand_name(&cr["most_played_poker_hand"]).unwrap_or(H::HighCard);
        game.hands_played = numd(&g["hands_played"], 0.0);
        game.skips = numd(&g["skips"], 0.0);
        game.starting_deck_size = numd(&g["starting_deck_size"], 52.0);
        game.consumeable_buffer = numd(&g["consumeable_buffer"], 0.0);
        game.joker_buffer = numd(&g["joker_buffer"], 0.0);
        game.tarot_usage_total = g.get("consumeable_usage_total").and_then(|t| num(&t["tarot"]));
        let m = &g["modifiers"];
        game.modifiers.chips_dollar_cap = boolv(&m["chips_dollar_cap"]);
        game.modifiers.no_blind_reward_small = boolv(&m["no_blind_reward"]["Small"]);
        game.modifiers.scaling = numd(&m["scaling"], 1.0) as u8;
        game.modifiers.enable_eternals_in_shop = boolv(&m["enable_eternals_in_shop"]);
        game.modifiers.enable_perishables_in_shop = boolv(&m["enable_perishables_in_shop"]);
        game.modifiers.enable_rentals_in_shop = boolv(&m["enable_rentals_in_shop"]);
        game.modifiers.no_interest = boolv(&m["no_interest"]);
        game.modifiers.money_per_hand = num(&m["money_per_hand"]);
        game.modifiers.money_per_discard = num(&m["money_per_discard"]);
        game.run.ante_scaling = numd(&g["starting_params"]["ante_scaling"], 1.0);
        game.back = C::from_key(run["BACK"]["key"].as_str().unwrap_or("b_red")).unwrap();
        game.chips = numd(&g["chips"], 0.0);
        game.round_resets_hands = numd(&g["round_resets"]["hands"], 4.0);
        game.ante = numd(&g["round_resets"]["ante"], 1.0);
        if let Some(cp) = g["cards_played"].as_object() {
            for (val, e) in cp {
                let r = Rank::from_value(val).unwrap() as usize - 2;
                game.cards_played[r].0 = numd(&e["total"], 0.0);
                if let Some(s) = e["suits"].as_object() {
                    for (sn, b) in s {
                        if boolv(b) {
                            game.cards_played[r].1[Suit::from_name(sn).unwrap() as usize] = true;
                        }
                    }
                }
            }
        }

        // G.GAME.blind
        let b = &run["BLIND"];
        let key = b["config_blind"].as_str().filter(|s| !s.is_empty()).map(|k| B::from_key(k).unwrap());
        game.blind.key = key;
        game.blind.chips = numd(&b["chips"], 0.0);
        game.blind.mult = numd(&b["mult"], 0.0);
        game.blind.dollars = numd(&b["dollars"], 0.0);
        game.blind.disabled = boolv(&b["disabled"]);
        game.blind.triggered = boolv(&b["triggered"]);
        game.blind.boss = boolv(&b["boss"]);
        game.blind.discards_sub = numd(&b["discards_sub"], 0.0);
        game.blind.hands_sub = numd(&b["hands_sub"], 0.0);
        if let Some(hs) = b["hands"].as_object() {
            for (n, v) in hs {
                game.blind.eye_hands[H::from_name(n).unwrap() as usize] = boolv(v);
            }
        }
        game.blind.only_hand = hand_name(&b["only_hand"]);
        game
    }
}
