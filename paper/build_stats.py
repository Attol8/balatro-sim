"""Reproducible paper statistics, paired McNemar/Wilcoxon tests, case-study discovery,
and data-driven SVG figure generation from paper/data/ and runs/.
"""

import json
import math
import os
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "paper", "data")
FIGS = os.path.join(ROOT, "paper", "figs")
os.makedirs(FIGS, exist_ok=True)


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def mcnemar_exact(a_wins: list[bool], b_wins: list[bool]):
    """Exact two-sided binomial McNemar p-value comparing baseline a vs treatment b."""
    assert len(a_wins) == len(b_wins)
    b_only = sum(1 for a, b in zip(a_wins, b_wins) if (not a) and b)
    a_only = sum(1 for a, b in zip(a_wins, b_wins) if a and (not b))
    n_disc = b_only + a_only
    if n_disc == 0:
        return dict(b_only=0, a_only=0, p_two=1.0, p_one=1.0)
    # Exact binomial tail
    def binom_p(k, n):
        return math.comb(n, k) * (0.5 ** n)
    p_one = sum(binom_p(k, n_disc) for k in range(b_only, n_disc + 1))
    k_lo = min(b_only, a_only)
    p_two = min(1.0, 2.0 * sum(binom_p(k, n_disc) for k in range(0, k_lo + 1)))
    return dict(b_only=b_only, a_only=a_only, n_disc=n_disc, p_two=round(p_two, 5), p_one=round(p_one, 5))


def load_eps(filename: str, pair_key: str | None = None):
    p = os.path.join(DATA, filename)
    if not os.path.exists(p):
        return None
    raw = json.load(open(p))
    if isinstance(raw, list):
        return raw
    if pair_key and pair_key in raw:
        return raw[pair_key]
    return next(iter(raw.values()))


def summarize_eps(eps):
    n = len(eps)
    wins = sum(1 for e in eps if e["won"])
    lo, hi = wilson(wins, n)
    antes = [e["ante"] for e in eps]
    logs = sorted(e.get("max_log10_score", 0.0) for e in eps)
    jokers = Counter(j for e in eps if e["won"] for j in set(e.get("jokers", [])))
    a12 = sum(1 for e in eps if e["ante"] >= 12)
    a11 = sum(1 for e in eps if e["ante"] >= 11)
    return dict(
        n=n, wins=wins, wr=round(100 * wins / n, 2),
        ci95=[round(100 * lo, 1), round(100 * hi, 1)],
        mean_ante=round(sum(antes) / n, 2),
        med_log10=round(logs[n // 2], 2),
        max_log10=round(logs[-1], 2),
        ante11_plus=a11, ante12_plus=a12,
        distinct_win_jokers=len(jokers),
        won_ante_hist=dict(sorted(Counter(int(e["ante"]) for e in eps if e["won"]).items())),
    )


def main():
    out = {}
    # 1. Track A Gold Stake paired stats
    pairs_spec = [
        ("blue_gold", "b_blue/stake_gold", "blue_gold_greedy64_eps.json", [
            ("fast_rg", "blue_gold_fast_eps.json"),
            ("med_rg", "blue_gold_med_eps.json"),
            ("full_t1", "blue_gold_full_t1_eps.json"),
            ("full_t2", "blue_gold_full_t2_eps.json"),
            ("full_t3", "blue_gold_full_t3_eps.json"),
        ]),
        ("red_gold", "b_red/stake_gold", "red_gold_greedy64_eps.json", [
            ("fast_rg", "red_gold_fast_eps.json"),
            ("med_rg", "red_gold_med_eps.json"),
            ("deep_rg", "red_gold_deep_eps.json"),
            ("full_t1", "red_gold_full_t1_eps.json"),
            ("full_t2", "red_gold_full_t2_eps.json"),
            ("full_t3", "red_gold_full_t3_eps.json"),
        ]),
    ]
    pooled_g, pooled_med_rg, pooled_full_t3 = [], [], []
    for name, pk, g_file, variants in pairs_spec:
        g_eps = load_eps(g_file, pk)
        if not g_eps:
            continue
        out[name] = {"greedy": summarize_eps(g_eps), "variants": {}, "rescues": []}
        g_wins = [bool(e["won"]) for e in g_eps]
        pooled_g.extend(g_wins)
        for vname, vfile in variants:
            v_eps = load_eps(vfile, pk)
            if not v_eps:
                continue
            v_wins = [bool(e["won"]) for e in v_eps]
            mc = mcnemar_exact(g_wins, v_wins)
            ante_diff = round(sum(b["ante"] - a["ante"] for a, b in zip(g_eps, v_eps)) / len(g_eps), 2)
            out[name]["variants"][vname] = dict(summary=summarize_eps(v_eps), mcnemar=mc, delta_ante=ante_diff)
            if vname == "med_rg":
                pooled_med_rg.extend(v_wins)
            if vname == "full_t3":
                pooled_full_t3.extend(v_wins)
            # Capture top search-rescued seeds (greedy lost early <= Ante 4, search won Ante 8!)
            for ge, ve in zip(g_eps, v_eps):
                if (not ge["won"]) and ve["won"] and ge["ante"] <= 5:
                    out[name]["rescues"].append(dict(
                        variant=vname, seed=ge["seed"],
                        greedy_ante=ge["ante"], greedy_jokers=ge.get("jokers", []),
                        search_ante=ve["ante"], search_dec=ve["decisions"],
                        search_max_log10=ve.get("max_log10_score", 0.0),
                        search_jokers=ve.get("jokers", []),
                    ))
        out[name]["rescues"].sort(key=lambda r: (r["greedy_ante"], -len(r["search_jokers"])))
        out[name]["rescues"] = out[name]["rescues"][:5]

    if len(pooled_g) == len(pooled_med_rg) and pooled_g:
        out["pooled_gold_med_rg"] = dict(
            n=len(pooled_g),
            greedy_wins=sum(pooled_g), search_wins=sum(pooled_med_rg),
            greedy_wr=round(100 * sum(pooled_g) / len(pooled_g), 2),
            search_wr=round(100 * sum(pooled_med_rg) / len(pooled_med_rg), 2),
            greedy_ci=[round(100 * x, 1) for x in wilson(sum(pooled_g), len(pooled_g))],
            search_ci=[round(100 * x, 1) for x in wilson(sum(pooled_med_rg), len(pooled_med_rg))],
            mcnemar=mcnemar_exact(pooled_g, pooled_med_rg),
        )
    if len(pooled_g) == len(pooled_full_t3) and pooled_g:
        out["pooled_gold_full_t3"] = dict(
            n=len(pooled_g),
            greedy_wins=sum(pooled_g), search_wins=sum(pooled_full_t3),
            greedy_wr=round(100 * sum(pooled_g) / len(pooled_g), 2),
            search_wr=round(100 * sum(pooled_full_t3) / len(pooled_full_t3), 2),
            greedy_ci=[round(100 * x, 1) for x in wilson(sum(pooled_g), len(pooled_g))],
            search_ci=[round(100 * x, 1) for x in wilson(sum(pooled_full_t3), len(pooled_full_t3))],
            mcnemar=mcnemar_exact(pooled_g, pooled_full_t3),
        )

    # 2. Track B Plasma Endless untouched test stats
    eg128 = load_eps("plasma_endless_greedy128_eps.json")
    eg64 = load_eps("plasma_endless_greedy64_eps.json")
    es64 = load_eps("plasma_endless_full_search_eps.json", "b_plasma/stake_white")
    out["plasma_endless"] = {}
    if eg128:
        out["plasma_endless"]["greedy128"] = summarize_eps(eg128)
        top_g = sorted(eg128, key=lambda e: (e.get("max_log10_score", 0.0), e["ante"]), reverse=True)[:5]
        out["plasma_endless"]["top_greedy128"] = top_g
    if eg64:
        out["plasma_endless"]["greedy64"] = summarize_eps(eg64)
    if es64:
        out["plasma_endless"]["search64"] = summarize_eps(es64)
        top_s = sorted(es64, key=lambda e: (e.get("max_log10_score", 0.0), e["ante"]), reverse=True)[:5]
        out["plasma_endless"]["top_search64"] = top_s
        if eg64:
            out["plasma_endless"]["paired_win_mcnemar"] = mcnemar_exact([bool(e["won"]) for e in eg64], [bool(e["won"]) for e in es64])
            out["plasma_endless"]["paired_ante12_mcnemar"] = mcnemar_exact([e["ante"] >= 12 for e in eg64], [e["ante"] >= 12 for e in es64])
            out["plasma_endless"]["delta_ante"] = round(sum(b["ante"] - a["ante"] for a, b in zip(eg64, es64)) / len(eg64), 2)
            out["plasma_endless"]["delta_log10"] = round(sum(b.get("max_log10_score", 0) - a.get("max_log10_score", 0) for a, b in zip(eg64, es64)) / len(eg64), 2)
            # Paired comparison on the #1 search seed
            s_top = top_s[0]
            g_match = next((e for e in eg64 if e["seed"] == s_top["seed"]), None)
            out["plasma_endless"]["top_seed_paired"] = dict(search=s_top, greedy=g_match)

    stats_path = os.path.join(DATA, "paper_stats_summary.json")
    with open(stats_path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
