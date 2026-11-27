#!/usr/bin/env python3
"""Generate self-contained academic HTML preview matching paper/main.tex and embedding vector SVGs."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIGS = ROOT / "figs"

def load_svg(name: str) -> str:
    txt = (FIGS / name).read_text(encoding="utf-8").strip()
    # Strip XML declaration if present for clean HTML5 inline SVG
    if txt.startswith("<?xml"):
        txt = txt.split("?>", 1)[1].strip()
    return txt

fig1 = load_svg("fig1_arch.svg")
fig2 = load_svg("fig2_diagnosis.svg")
fig3 = load_svg("fig3_scaling.svg")
fig4 = load_svg("fig4_endless.svg")

HTML = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Balatro-Sim: Breaking the Shop Bottleneck with Asymmetric RL, Test-Time Search, and Endless Scaling</title>
<style>
  :root {{
    --ink: #141414;
    --muted: #525252;
    --rule: #222;
    --light-rule: #d4d4d8;
    --bg: #eef0f3;
    --page: #ffffff;
    --accent: #1e40af;
    --accent2: #0f766e;
    --ok: #16a34a;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 24px 16px 64px;
    background: var(--bg);
    color: var(--ink);
    font-family: "Computer Modern Serif", "Latin Modern Roman", "STIX Two Text", Georgia, "Times New Roman", serif;
    font-size: 10.5pt;
    line-height: 1.52;
    -webkit-font-smoothing: antialiased;
  }}
  /* Floating Status Banner (hidden when printing to PDF) */
  .tracker {{
    max-width: 830px;
    margin: 0 auto 18px;
    background: #0f172a;
    color: #f8fafc;
    border-radius: 10px;
    padding: 14px 18px;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    font-size: 13px;
    line-height: 1.45;
    box-shadow: 0 6px 20px rgba(0,0,0,0.14);
    border: 1px solid #1e293b;
  }}
  .tracker-head {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 10px;
  }}
  .tracker-title {{
    font-weight: 700;
    font-size: 14px;
    color: #86efac;
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .badge-ready {{
    background: #15803d;
    color: #fff;
    font-size: 11px;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
    letter-spacing: 0.03em;
  }}
  .tracker-actions {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  .tracker-btn {{
    background: #2563eb;
    color: #fff;
    border: none;
    border-radius: 6px;
    padding: 6px 12px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
  }}
  .tracker-btn:hover {{ background: #1d4ed8; }}
  .tracker-btn.secondary {{ background: #334155; }}
  .tracker-btn.secondary:hover {{ background: #475569; }}
  .tracker-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(215px, 1fr));
    gap: 8px;
  }}
  .tracker-item {{
    background: rgba(255,255,255,0.06);
    border-radius: 6px;
    padding: 7px 10px;
    border-left: 3px solid #22c55e;
  }}
  .tracker-item strong {{ display: block; font-size: 12px; margin-bottom: 2px; color: #f1f5f9; }}
  .tracker-item span {{ color: #cbd5e1; font-size: 11.5px; }}

  /* Academic Paper Sheet (TMLR 1-column proportions) */
  .paper {{
    max-width: 830px;
    margin: 0 auto;
    background: var(--page);
    padding: 64px 72px 72px;
    box-shadow: 0 4px 28px rgba(0,0,0,0.09);
    border-radius: 3px;
  }}
  .tmlr-header {{
    border-top: 2px solid var(--rule);
    border-bottom: 1px solid var(--light-rule);
    padding: 6px 0;
    margin-bottom: 26px;
    display: flex;
    justify-content: space-between;
    font-size: 9pt;
    color: var(--muted);
    letter-spacing: 0.02em;
  }}
  h1.title {{
    font-size: 18pt;
    line-height: 1.25;
    font-weight: 700;
    text-align: left;
    margin: 0 0 14px;
    letter-spacing: -0.01em;
  }}
  .authors {{
    font-size: 10.5pt;
    margin-bottom: 24px;
    color: #27272a;
  }}
  .authors .email {{
    font-family: "JetBrains Mono", "Fira Code", Consolas, monospace;
    font-size: 9.2pt;
    color: var(--muted);
  }}
  .authors .affil {{ color: var(--muted); font-style: italic; font-size: 9.5pt; }}

  .abstract-box {{
    margin: 0 26px 28px;
    font-size: 9.7pt;
    line-height: 1.48;
  }}
  .abstract-box h2 {{
    text-align: center;
    font-size: 11pt;
    margin: 0 0 8px;
    font-variant: small-caps;
    letter-spacing: 0.06em;
  }}

  h2 {{
    font-size: 12.5pt;
    margin: 26px 0 9px;
    font-weight: 700;
    letter-spacing: 0.01em;
  }}
  h3 {{
    font-size: 10.8pt;
    margin: 16px 0 6px;
    font-weight: 700;
  }}
  p {{
    margin: 0 0 10px;
    text-align: justify;
    hyphens: auto;
  }}
  ol, ul {{
    margin: 6px 0 12px;
    padding-left: 22px;
  }}
  li {{ margin-bottom: 5px; text-align: justify; }}

  code {{
    font-family: "JetBrains Mono", "Fira Code", Consolas, monospace;
    font-size: 8.7pt;
    background: #f4f4f5;
    padding: 1px 4px;
    border-radius: 3px;
  }}
  .eq {{
    margin: 12px 0;
    text-align: center;
    font-size: 10.2pt;
    font-style: italic;
  }}

  /* Booktabs Academic Tables */
  figure, .table-wrap {{
    margin: 22px 0;
    break-inside: avoid;
  }}
  .table-caption {{
    font-size: 9.4pt;
    margin-bottom: 8px;
    text-align: justify;
    line-height: 1.4;
  }}
  figcaption {{
    font-size: 9.3pt;
    margin-top: 8px;
    color: #27272a;
    text-align: justify;
    line-height: 1.4;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 8.6pt;
    line-height: 1.35;
    border-top: 1.6px solid var(--rule);
    border-bottom: 1.6px solid var(--rule);
  }}
  thead th {{
    border-bottom: 1px solid var(--rule);
    padding: 6px 5px;
    text-align: center;
    font-weight: 700;
  }}
  thead th:first-child, tbody td:first-child {{ text-align: left; }}
  tbody td {{
    padding: 4.5px 5px;
    text-align: center;
    vertical-align: middle;
  }}
  tbody tr.midrule td {{ border-top: 1px solid var(--light-rule); padding-top: 6px; }}
  tbody tr.subhead td {{
    text-align: left;
    font-style: italic;
    color: #3f3f46;
    background: #fafafa;
    border-top: 1px solid var(--light-rule);
    padding-top: 5px;
    padding-bottom: 3px;
  }}
  tbody tr.highlight td {{ background: #f0f9ff; font-weight: 600; }}
  .table-note {{
    font-size: 8.4pt;
    color: var(--muted);
    margin-top: 5px;
    line-height: 1.38;
  }}

  /* Vector Figures */
  .fig-box {{
    border: 1px solid #e4e4e7;
    border-radius: 4px;
    background: #fcfcfd;
    padding: 12px 10px 8px;
    text-align: center;
  }}
  .fig-box svg {{ max-width: 100%; height: auto; display: block; margin: 0 auto; }}

  .refs {{
    font-size: 8.9pt;
    line-height: 1.42;
  }}
  .refs p {{
    padding-left: 22px;
    text-indent: -22px;
    margin-bottom: 6px;
    text-align: left;
  }}

  @media print {{
    body {{ background: #fff; padding: 0; font-size: 9.8pt; line-height: 1.44; }}
    .tracker {{ display: none !important; }}
    .paper {{ box-shadow: none; padding: 0; max-width: none; }}
    h2 {{ margin: 18px 0 7px; break-after: avoid; }}
    h3 {{ margin: 13px 0 5px; break-after: avoid; }}
    figure, .table-wrap {{ margin: 13px 0; }}
    table {{ font-size: 8.1pt; line-height: 1.3; }}
    tbody td {{ padding: 3.3px 4px; }}
    @page {{
      size: letter;
      margin: 0.72in 0.78in 0.78in;
      @bottom-center {{
        content: counter(page);
        font-family: "Computer Modern Serif", "Latin Modern Roman", Georgia, serif;
        font-size: 9pt;
        color: #525252;
      }}
    }}
  }}
</style>
</head>
<body>

<div class="tracker">
  <div class="tracker-head">
    <div class="tracker-title">
      <span>Balatro-Sim Manuscript Preview</span>
      <span class="badge-ready">READY FOR ARXIV / TMLR &bull; 0 UNFILLED SLOTS</span>
    </div>
    <div class="tracker-actions">
      <button class="tracker-btn secondary" id="anonBtn" onclick="toggleAnon()">Switch to Double-Blind TMLR</button>
      <button class="tracker-btn" onclick="window.print()">Print / Save PDF</button>
    </div>
  </div>
  <div class="tracker-grid">
    <div class="tracker-item">
      <strong>Track A Gold Stake (Untouched test)</strong>
      <span>Pooled n=128: 9.38% &rarr; 17.19% (p=0.0213) &bull; RG 2.13&times; faster &amp; +2.35 pp vs Full</span>
    </div>
    <div class="tracker-item">
      <strong>Track B Endless (Untouched test)</strong>
      <span>n=64 paired: 71.9% &rarr; 89.1% (p=0.0127) &bull; Ante 12+ 3.6&times; (p=4e-5) &bull; 15.5&times; med score</span>
    </div>
    <div class="tracker-item">
      <strong>Live Steam Parity Verified</strong>
      <span>R972MZ7Y: 367/367 actions &bull; Ante 12 (355M) &bull; 0 divergences &bull; 24/24 unit tests</span>
    </div>
    <div class="tracker-item">
      <strong>4 Vector Figures + LaTeX PDFs</strong>
      <span>main.tex + references.bib + figs/fig{{1..4}}.{{svg,pdf}} synced &bull; 0 CU active</span>
    </div>
  </div>
</div>

<article class="paper">
  <div class="tmlr-header">
    <span id="headerLeft">Preprint &bull; Formatted for Transactions on Machine Learning Research (TMLR)</span>
    <span id="headerRight">Balatro-Sim &bull; Complete Final Results</span>
  </div>

  <h1 class="title">Balatro-Sim: Breaking the Shop Bottleneck with Asymmetric RL, Test-Time Search, and Endless Scaling</h1>

  <div class="authors" id="authorNamed">
    <strong>Jacopo Attolini</strong><br>
    <span class="email">jacopoattolini@gmail.com</span>
  </div>
  <div class="authors" id="authorAnon" style="display:none;">
    <strong>Anonymous Authors</strong><br>
    <span class="affil">Under double-blind review at Transactions on Machine Learning Research (TMLR)</span>
  </div>

  <div class="abstract-box">
    <h2>Abstract</h2>
    <p>Roguelike deckbuilders combine partial observability, compounding economies, and long decision horizons under sparse rewards. In <em>Balatro</em>, prior peer-reviewed reinforcement learning (RL) stalls near Ante 3 of 8 due to shop planning failure. We present <strong>Balatro-Sim</strong>, a bit-exact Rust simulator of Balatro v1.0.1o verified at zero divergence on the live Steam client through Ante 12 Endless mode (367/367 actions), paired with a compact asymmetric entity-transformer actor-critic (0.54M parameters) and risk-gated 2-ply information-set search. Our generalist reaches 90.8% White Stake win rate across all 15 decks, while a forensic audit traces Gold Stake collapse to a 4.5&times; Rental-economy cliff and passive cash hoarding. Controlled ablations isolate five reproducible RL and search pitfalls, including a survival-shaping trap and curriculum win dilution. On untouched <code>test</code> panels, risk-gated 2-ply search nearly doubles pooled Gold Stake wins (9.38% &rarr; 17.19%, <em>n</em>=128, <em>p</em>=0.0213) at 2.13&times; lower compute than un-gated search. On Plasma Deck Endless mode with an 89-bin HL-Gauss critic, search lifts Ante-8 wins (71.9% &rarr; 89.1%, <em>p</em>=0.0127), boosts Ante 12+ runs 3.6&times; (<em>p</em>=4&times;10<sup>&minus;5</sup>), and raises median hand scores 15.5&times; (peaking at 1.34&times;10<sup>9</sup> on <code>test</code> and 6.03&times;10<sup>10</sup> greedy on <code>dev</code>).</p>
  </div>

  <h2>1 &nbsp;Introduction</h2>
  <p>Perfect-information board games such as Chess and Go (Silver et al., 2018) and imperfect-information poker (Brown &amp; Sandholm, 2019) have long served as benchmarks for reinforcement learning (RL) and search. Modern roguelike deckbuilders&mdash;exemplified by <em>Slay the Spire</em> and <em>Balatro</em>&mdash;pose a structurally different challenge: a single run spans 200&ndash;1,400 coupled decisions alternating between tactical hand execution and strategic economy management (purchasing, selling, swapping, and reordering synergistic multipliers called <em>Jokers</em>, opening randomized booster packs, compounding interest, and deciding when to skip rounds). Early shop mistakes compound silently and cause defeat several Antes later, creating a severe credit-assignment bottleneck under sparse win/loss outcomes.</p>

  <p>In <em>Balatro</em>, difficulty scales across eight <em>Stakes</em> culminating in <em>Gold Stake</em>, which combines 3&times; late-game blind targets, reduced discards, un-sellable <em>Eternal</em> Jokers, 5-round <em>Perishable</em> Jokers, and <em>Rental</em> Jokers draining $3 every round. Beyond clearing Ante 8, <em>Endless Mode</em> scales blind targets super-exponentially through Ante 38 (where Ante 39 overflows IEEE-754 double precision to <code>NaN</code>), rewarding players who assemble multiplicative retrigger engines capable of single-hand scores beyond 10<sup>9</sup>&ndash;10<sup>308</sup> (<code>naneinf</code>).</p>

  <p>To date, the only peer-reviewed RL study on Balatro (Periasami et al., 2026) trained a decoupled two-policy PPO agent on a fast Rust simulator; while clearing Blind 1 at &gt;99%, it plateaued near mean Ante 3 out of 8 on standard White Stake due to shop planning failure. Meanwhile, zero-learning heuristic baselines that always play the highest expected-value (EV) hand without shop planning score 0.0% wins and die at mean Ante 1.05&ndash;1.54. What actually causes RL policies to stall in the shop, which training interventions help versus silently backfire, how much test-time search compute can repair shop myopia under strict public information, and how agents behave when tasked with open-ended Endless scaling remain largely unexplored in the peer-reviewed literature.</p>

  <p>We investigate these questions systematically across two complementary tracks&mdash;<strong>Track A: High-Difficulty Gold Stake Mastery and Test-Time Compute Scaling</strong> and <strong>Track B: Endless High-Score Scaling</strong>&mdash;grounded in a clean-room bit-exact simulator and strict untouched <code>test</code> evaluation. Our contributions are:</p>

  <ol>
    <li><strong>Bit-exact simulator with live-client parity (&sect;3):</strong> <em>Balatro-Sim</em>, a vectorized Rust implementation of Balatro v1.0.1o (~8,500&ndash;10,300 decisions/s end-to-end including policy inference and PPO updates) reproducing LuaJIT arithmetic quirks through Ante 39, verified by 24/24 automated parity and zero-leakage tests plus lockstep execution against the unmodified Steam client through Ante 12 Endless (367/367 actions, 0 divergences).</li>
    <li><strong>Forensic diagnosis of the Shop Bottleneck and controlled failure-mode science (&sect;6.1&ndash;&sect;6.2):</strong> Across 1,920 generalist games and a 480-game Gold Stake autopsy, we pinpoint a 4.5&times; Orange-to-Gold Rental cliff where greedy policies die in Antes 1&ndash;5 hoarding $20.3 with 0.00% full-slot <code>SWAP</code> usage. Controlled ablations isolate five reproducible RL and search pitfalls: the <em>survival-shaping trap</em>, <em>synthetic curriculum win dilution</em>, <em>unwarmed critic-shock collapse</em>, <em>search reward/discount misalignment</em>, and <em>un-gated in-blind search noise</em>.</li>
    <li><strong>Asymmetric RL + risk-gated 2-ply information-set search (&sect;4, &sect;6.3):</strong> Combining a compact unified entity transformer (0.54M&ndash;3.61M parameters), a privileged training critic, and common-random-number (CRN) 2-ply shop search with lethal-blind risk gating yields a statistically significant Gold Stake jump on untouched <code>test</code> seeds (9.38% &rarr; 17.19% pooled across Red and Blue decks, <em>n</em>=128, exact McNemar <em>p</em>=0.0213), outperforming un-gated deep search (14.84%) at 2.13&times; speedup using only 16M&ndash;96M training steps.</li>
    <li><strong>First systematic Endless Mode RL + search benchmark (&sect;6.4):</strong> Using an 89-bin HL-Gauss distributional critic over [&minus;0.1, 22.0] on Plasma Deck, paired 2-ply search on untouched <code>test</code> seeds (<em>n</em>=64) lifts Ante-8 win rate from 71.9% to 89.1% (<em>p</em>=0.0127), boosts Ante 12+ frequency 3.6&times; (10.9% &rarr; 39.1%, <em>p</em>=4&times;10<sup>&minus;5</sup>), multiplies median hand score 15.5&times;, and consistently assembles <code>Blueprint</code> copier engines (4/4 Ante-13 runs), while quantifying the Win-Rate versus Score Pareto frontier.</li>
    <li><strong>Seed-level replay anatomy and open-source benchmark release (&sect;6.5, &sect;7):</strong> We dissect exact paired trajectories (including a 113&times; score leap on identical Plasma seed <code>IQWWCEXF</code>) and release our clean-room Rust engine, RL/search stack, parity suite, checkpoints, and SHA-256 seed panels without redistributing any proprietary game assets<span class="repo-named"> at <a href="https://github.com/Attol8/balatro-sim" target="_blank"><code>https://github.com/Attol8/balatro-sim</code></a> (Attolini, 2026)</span><span class="repo-anon" style="display:none;"> (repository anonymized during double-blind review)</span>.</li>
  </ol>

  <h2>2 &nbsp;Related Work</h2>
  <p><strong>AI for Balatro.</strong> Periasami et al. (2026) introduced a fast Rust Balatro simulator and a decoupled two-policy PPO architecture separating tactical blind play from strategic shop management, achieving &gt;99% Blind 1 clear rate yet plateauing near mean Ante 3/8 on standard White Stake. <code>BalatroBench</code> (Coder, 2025) benchmarks tool-assisted frontier LLMs on progression and token cost over small run counts, whereas our sub-millisecond neural policies enable paired 64&ndash;128-seed statistical evaluation with exact Wilson confidence intervals and McNemar tests across White through Gold Stake and Endless Mode.</p>

  <p><strong>Roguelike Deckbuilders and Imperfect-Information Search.</strong> Chen et al. (2026) (<em>AlphaDefect</em>) achieved expert-level 62&ndash;80% Ascension-10 win rates in <em>Slay the Spire 2</em> using a single unified PPO network over structured entity records, pre-computed public-information consequences (+8.3 percentage points in ablation), and information-set test-time search&mdash;requiring 1.3&ndash;6.7 billion decisions per character. Our unified entity-transformer design adopts the same single-network and public-consequence principles at ~50&times;&ndash;100&times; lower training compute (16M&ndash;96M steps per specialist), and extends test-time search with lethal-blind risk gating and unbiased public-value 2-ply shop expansion. Related deckbuilder studies include set-action SAC for <em>Dominion</em> (Gerigk &amp; Engels, 2023) and long-horizon LLM evaluation in <em>SpireBench</em> (Lowe &amp; Keemink, 2026).</p>

  <p><strong>RL Foundations.</strong> Our training and search pipeline builds on PPO (Schulman et al., 2017), asymmetric privileged actor-critic learning (Pinto et al., 2018), Expert Iteration (Anthony et al., 2017), group-relative policy optimization (Shao et al., 2024; Liu et al., 2025), and HL-Gauss categorical value learning (Farebrother et al., 2024), which proves essential for stabilizing value targets across multi-order-of-magnitude Endless returns.</p>

  <h2>3 &nbsp;Environment, Parity Verification, and Public-Information Contract</h2>
  <p><strong>Bit-Exact Vectorized Rust Simulator (Balatro-Sim).</strong> Our clean-room Rust engine reimplements Balatro v1.0.1o (Steam build 17459173) and exposes a zero-copy vectorized PyO3 interface (<code>balatro_env.VecEnv</code>) achieving 8,500&ndash;10,300 decisions/s end-to-end (including policy inference and PPO optimization across 2,048 parallel environments) on a single workstation APU (AMD Ryzen AI Max+ 395 / Radeon 8060S). Parity is verified against the unmodified game&rsquo;s LuaJIT reference across all 15 decks, 8 stakes, 150 Jokers, vouchers, blinds, consumables, and booster packs. Notably, past Ante 20 standard IEEE-754 <code>powf</code> diverges from LuaJIT&rsquo;s integer-exponentiation loop (<code>powi</code>) in <code>get_blind_amount</code>; our engine reproduces all 12 LuaJIT scaling and rounding steps verbatim through Ante 38 and Ante 39 <code>NaN</code> termination.</p>

  <p><strong>Strict Public-Information Contract.</strong> To enforce fair play without hidden-state leakage, the policy observes only player-visible entities encoded as <em>T</em> &isin; {{40, 44}} variable-length tokens in &#8477;<sup>64</sup> (global economy/ante state, blind choices and tags, dealt hand cards, owned Jokers, consumables, shop/pack offers, vouchers, and top-24 EV-ranked legal play candidates), plus two pre-computed public-information readiness ratios in Shop and Buffoon Pack states: log<sub>10</sub>(EV<sub>round</sub> / target<sub>next</sub>) / 2 and log<sub>10</sub>(EV<sub>round</sub> / target<sub>boss</sub>) / 2. Hidden information (draw-pile order, face-down card identities, future shop/pack RNG streams) is strictly isolated inside 20 privileged tokens observed <em>only</em> by the training critic <em>V</em><sub>&phi;</sub>. Our automated test suite (24/24 passing, including <code>policy_view_has_no_hidden_information</code>) verifies that resampling hidden state leaves the policy observation tensor byte-identical.</p>

  <p><strong>Factored Masked Action Space.</strong> Each decision is factored into: (1) an action type <em>a</em><sub>type</sub> &isin; {{0,&hellip;,14}} (<code>play</code>, <code>discard</code>, <code>select</code>, <code>skip</code>, <code>reroll_boss</code>, <code>buy</code>, <code>reroll</code>, <code>next_round</code>, <code>sell</code>, <code>pack_pick</code>, <code>pack_skip</code>, <code>use</code>, <code>buy_and_use</code>, <code>move_joker</code>, and an atomic <code>swap</code> action that sells a chosen Joker and immediately purchases a shop Joker when slots are full), (2) a legal token pointer <em>a</em><sub>ptr</sub> &isin; {{0,&hellip;,<em>T</em>&minus;1}}, and (3) a constrained variable-cardinality subset <em>a</em><sub>sel</sub> &isin; {{0,1}}<sup><em>T</em></sup> (for discards, multi-card Tarots, and Joker swaps) sampled autoregressively with exact feasibility masking.</p>

  <figure>
    <div class="fig-box">{fig1}</div>
    <figcaption><strong>Figure 1:</strong> Overview of the <em>Balatro-Sim</em> method. <strong>(a) Training:</strong> The Rust <code>VecEnv</code> splits state into public tokens (blue, visible to &pi;<sub>&theta;</sub>) and 20 privileged tokens (amber dashed, visible only to critic <em>V</em><sub>&phi;</sub>, which uses scalar targets for Gold Stake or 89-bin HL-Gauss for Endless). <strong>(b) Test Time:</strong> <em>V</em><sub>&phi;</sub> is discarded; a lethal-blind risk gate routes safe hands (~33%) straight to greedy play (<em>c</em><sub>0</sub>), while high-leverage Shop/Pack and lethal states expand <em>K</em> canonicalized candidates across <em>M</em> resampled CRN worlds with deterministic 2-ply shop follow-ups (<em>r</em><sub>2</sub> + &gamma; <em>V</em><sup>pub</sup><sub>&theta;</sub>) and lower-confidence selection.</figcaption>
  </figure>

  <h2>4 &nbsp;Method</h2>
  <h3>4.1 &nbsp;Unified Entity Transformer, Asymmetric Critic, and Stabilization</h3>
  <p>Both policy &pi;<sub>&theta;</sub> and critic <em>V</em><sub>&phi;</sub> employ pre-LN Transformer encoders over entity tokens (<em>d</em>=128, <em>L</em>=2, 539k policy parameters for fast specialists and generalists; <em>d</em>=256, <em>L</em>=4, 3.61M parameters for scaled generalists). The policy jointly trains an auxiliary public-state value head <em>V</em><sup>pub</sup><sub>&theta;</sub> (loss weight 0.25) used during test-time search, while the separate asymmetric critic <em>V</em><sub>&phi;</sub> attends jointly over all public tokens and the 20 privileged tokens. For Ante-8 Gold Stake training we use round-level discounting (&gamma;=0.995 per blind, GAE &lambda;=0.96), rollout horizon <em>H</em>=128, minimal symmetric blind shaping (<em>r</em><sub>blind</sub>=0.002 awarded on both blind clears and strategic skips to avoid anti-skip bias, terminal win <em>r</em><sub>win</sub>=1.0), and exclude <code>move_joker</code> from the entropy bonus to eliminate zero-cost rearrangement farming.</p>

  <p><strong>Policy-Freeze Critic Warmup.</strong> When fine-tuning warm-started or distilled networks on a harder stake or new reward scale, uncalibrated critic residuals corrupt early policy gradients and trigger irreversible KL collapse. Splitting Adam into separate policy and critic parameter groups&mdash;freezing policy learning rate at 0 for the first min(5, max(1, <em>W</em>/2)) iterations while boosting critic LR up to 4&times;, then linearly ramping policy LR to &eta;&mdash;completely eliminates early critic-shock spikes.</p>

  <p><strong>89-Bin HL-Gauss Distributional Critic for Endless Mode.</strong> In Endless Mode (max Ante 39), returns span [0, 22] across Ante-8 victory (+1.0), Endless boss clears (+0.25/ante up to Ante 39), and a logarithmic high-score bonus (+0.05 per +1.0 increment in max log<sub>10</sub>(hand_score) above 6.0, reaching +15.1 at <code>naneinf</code>). Standard scalar MSE regression destabilizes under rare high-score outliers; replacing scalar value regression with 89-bin HL-Gauss categorical cross-entropy (Farebrother et al., 2024) over [&minus;0.1, 22.0] on both <em>V</em><sub>&phi;</sub> and <em>V</em><sup>pub</sup><sub>&theta;</sub> enables stable credit assignment across 10+ orders of magnitude.</p>

  <h3>4.2 &nbsp;Risk-Gated Adaptive 2-Ply Information-Set Search</h3>
  <p>At test time, we improve any trained policy strictly under public information using determinized rollouts with Common Random Numbers (CRN):</p>
  <ol>
    <li><strong>Pointerless Canonicalized Candidate Proposal:</strong> At each searched state, we propose up to <em>K</em> distinct legal actions: the greedy pick <em>c</em><sub>0</sub>, policy samples, and optional forced strategic shop candidates (<code>SKIP</code>, <code>REROLL</code>, <code>BUY</code>, <code>BUY_AND_USE</code>, <code>SWAP</code>). Crucially, pointerless actions (<code>SELECT</code>, <code>REROLL</code>, <code>NEXT_ROUND</code>, <code>SKIP</code>) and <code>DISCARD</code> canonicalize unused dummy pointers to 0 prior to deduplication, preventing masked pointer noise from crowding out genuine strategic alternatives.</li>
    <li><strong>Paired CRN Lower-Confidence Selection:</strong> Each candidate <em>c<sub>i</sub></em> is evaluated across <em>M</em> determinized worlds sharing identical resamples of hidden deck order and future RNG streams, rolled out for <em>D</em> greedy policy steps plus leaf value <em>V</em><sup>pub</sup><sub>&theta;</sub> (exact training reward and discount &gamma;). Candidate <em>i</em> overrides greedy action <em>c</em><sub>0</sub> only when its paired CRN advantage clears <em>z</em>=1.0 standard errors:
    <div class="eq">i* = arg max<sub>i</sub> (&Delta;&#772;<sub>i</sub> &minus; z &middot; SE(&Delta;<sub>i</sub>)), &nbsp;&nbsp; &Delta;<sub>i,m</sub> = R<sub>i,m</sub> &minus; R<sub>0,m</sub>, &nbsp;&nbsp; &Delta;<sub>0,m</sub> &equiv; 0.</div></li>
    <li><strong>Risk-Gated Lethal-Blind Filtering:</strong> In tactical <code>SelectingHand</code> states, greedy candidate <em>c</em><sub>0</sub> is first screened across <em>M<sub>g</sub></em>=4 determinized worlds for up to min(8, <em>D<sub>h</sub></em>) steps. Whenever <em>c</em><sub>0</sub> clears the active blind in <em>all</em> <em>M<sub>g</sub></em> worlds, full in-blind candidate search is skipped. This both accelerates evaluation by &gt;2&times; and prevents finite-<em>M</em> sampling variance from overriding safe greedy hand plays, concentrating compute on lethal blinds and high-leverage Shop/Pack/BlindSelect states.</li>
    <li><strong>Unbiased Public-Value 2-Ply Shop Expansion:</strong> Single-ply shop search systematically undervalues <code>REROLL</code> and multi-purchase turns because greedy rollouts frequently exit the shop immediately via <code>NEXT_ROUND</code>. Whenever a root candidate <em>c<sub>i</sub></em> leaves the agent inside a Shop or Booster Pack, we expand up to <em>K</em><sub>2</sub>=3 deterministic 2nd-ply follow-ups (<code>greedy</code>, <code>BUY</code>, <code>SWAP</code>, <code>BUY_AND_USE</code>, <code>NEXT_ROUND</code>) one step and select the best follow-up strictly by immediate reward plus public value <em>r</em><sub>2</sub> + &gamma;<sub>2</sub> <em>V</em><sup>pub</sup><sub>&theta;</sub>(<em>s</em><sub>2</sub>) before resuming the shared-CRN rollout. Scoring ply 2 with deterministic <em>V</em><sup>pub</sup><sub>&theta;</sub> avoids optimizer&rsquo;s-curse bias toward staying in the shop.</li>
  </ol>

  <h2>5 &nbsp;Experimental Setup</h2>
  <p><strong>Strict <code>dev</code> vs. Untouched <code>test</code> Protocol.</strong> All evaluation seeds are deterministically generated via SHA-256 of <code>(panel, deck, stake, index)</code>, disjoint from training RNG seeds. Every reported evaluation starts strictly from Ante 1 with zero restarts or curriculum states. All architecture, reward-shaping, curriculum, and search-flag iterations used <code>dev</code> panels; all headline Gold Stake and Endless Mode numbers are evaluated once on untouched <code>test</code> panels (<em>n</em>=128 greedy; <em>n</em>=64 paired per deck for test-time search).</p>

  <p><strong>Statistical Rigor and Compute Budget.</strong> We report exact 95% Wilson confidence intervals for proportions, exact two-sided McNemar binomial <em>p</em>-values on paired identical seeds (reporting rescued vs. lost counts <em>b/a</em>), mean Ante reached, distinct Jokers present in winning runs, and Endless log<sub>10</sub>(hand_score) quantiles. Generalist sweeps evaluate 32 seeds per pair across 15 decks &times; 4 stakes = 1,920 games. Track A specialists train locally on a single AMD Radeon 8060S APU (0 cloud cost: 16.0M steps / 30m for <code>ppo-blue-gold</code>; 95.9M steps / 3h for <code>ppo-red-gold-v2</code>). Track B Endless (<code>ppo-plasma-endless</code>) trains for 3h (52.4M steps, 7.37 Colab Compute Units) on a single NVIDIA L4 GPU.</p>

  <h2>6 &nbsp;Results</h2>

  <h3>6.1 &nbsp;Generalist White-Stake Mastery and Forensic Diagnosis of the Shop Bottleneck</h3>
  <p>Table 1 situates our models against zero-learning baselines and prior peer-reviewed RL (Periasami et al., 2026). On untouched <code>test</code> panels (<em>n</em>=128), uniform <code>random</code> play and a strong tactical <code>greedy-EV</code> baseline (which always plays the highest-EV legal hand from the 24-candidate set but skips shop purchases) both win 0.0% across all decks and stakes, dying at mean Ante 1.00&ndash;1.54. Prior two-policy RL (Periasami et al., 2026) clears Blind 1 but stalls near Ante 3/8. In contrast, our compact 0.54M unified entity-transformer generalist (<code>m9-exit-g1</code>) reaches 90.8% White Stake win rate across all 15 decks (41.72% overall across 1,920 games) without search, while our 3.61M generalist (<code>m11-d256-ppo2</code>) reaches 41.56% overall and 7.71% across all 15 decks on Gold Stake.</p>

  <div class="table-wrap">
    <div class="table-caption"><strong>Table 1:</strong> Win rates (%) across zero-learning baselines, prior work, 15-deck generalists (<code>dev</code>, 1,920 games), and single-deck specialists on untouched <code>test</code> panels (<em>n</em>=128 greedy; <em>n</em>=64 paired search). Mean Ante shown in parentheses where win rate is 0%.</div>
    <table>
      <thead>
        <tr>
          <th>Model / System</th>
          <th>Scope (Panel)</th>
          <th>Search</th>
          <th>White</th>
          <th>Black</th>
          <th>Purple</th>
          <th>Gold</th>
        </tr>
      </thead>
      <tbody>
        <tr><td><code>random</code> Baseline</td><td><code>b_red</code> / <code>b_blue</code> (<code>test</code>, <em>n</em>=128)</td><td>No</td><td>0.0 (1.02)</td><td>&mdash;</td><td>&mdash;</td><td>0.0 (1.01)</td></tr>
        <tr><td><code>greedy-EV</code> (Top-EV hand, no shop)</td><td><code>b_red</code> / <code>b_blue</code> (<code>test</code>, <em>n</em>=128)</td><td>No</td><td>0.0 (1.11)</td><td>&mdash;</td><td>&mdash;</td><td>0.0 (1.11)</td></tr>
        <tr><td>Periasami et al. (EXAG &rsquo;26)</td><td>Standard White</td><td>No</td><td>&approx;Ante 3</td><td>&mdash;</td><td>&mdash;</td><td>&mdash;</td></tr>
        <tr class="midrule"><td><code>m9-exit-g1</code> (Ours, 0.54M)</td><td>15 decks (<code>dev</code>, 1,920)</td><td>No</td><td>90.8</td><td>47.7</td><td>20.8</td><td>7.5</td></tr>
        <tr><td><code>m11-d256-distill</code> (Ours, 3.61M)</td><td>15 decks (<code>dev</code>, 1,920)</td><td>No</td><td>89.6</td><td>48.8</td><td>22.9</td><td>5.8</td></tr>
        <tr><td><code>m11-d256-ppo2</code> (Ours, 3.61M)</td><td>15 decks (<code>dev</code>, 1,920)</td><td>No</td><td>89.4</td><td>48.8</td><td>20.4</td><td>7.7</td></tr>
        <tr class="midrule"><td><code>ppo-red-gold-v2</code> (95.9M, 3h)</td><td><code>b_red</code> (<code>test</code>, <em>n</em>=128)</td><td>No</td><td>90.6</td><td>42.2</td><td>24.2</td><td>6.25</td></tr>
        <tr class="highlight"><td><code>ppo-red-gold-v2</code> + Med 2-Ply RG</td><td><code>b_red</code> (<code>test</code>, <em>n</em>=64)</td><td>Yes</td><td>&mdash;</td><td>&mdash;</td><td>&mdash;</td><td>12.50</td></tr>
        <tr class="midrule"><td><code>ppo-blue-gold</code> (16.0M, 30m)</td><td><code>b_blue</code> (<code>test</code>, <em>n</em>=128)</td><td>No</td><td>93.0</td><td>67.2</td><td>33.6</td><td>14.06</td></tr>
        <tr class="highlight"><td><code>ppo-blue-gold</code> + Med 2-Ply RG</td><td><code>b_blue</code> (<code>test</code>, <em>n</em>=64)</td><td>Yes</td><td>&mdash;</td><td>&mdash;</td><td>&mdash;</td><td>21.88</td></tr>
      </tbody>
    </table>
    <div class="table-note">Orange Stake greedy win rates on untouched <code>test</code> (<em>n</em>=128): 18.0% (<code>ppo-red-gold-v2</code>, 85 distinct winning Jokers across 5 stakes) and 21.1% (<code>ppo-blue-gold</code>, 102 distinct winning Jokers). On <code>dev</code> (<em>n</em>=64), <code>ppo-red-gold-v2</code> improved Red Gold greedy from 3.12% to 10.94% (3.5&times;) over 3h.</div>
  </div>

  <p><strong>Why Does Gold Stake Collapse?</strong> Despite &gt;90% White Stake mastery, Gold Stake win rates drop sharply. Profiling the generalist across all six stakes on Red Deck (<code>dev</code>, <em>n</em>=64; Figure 2, left) reveals that the bottleneck is not gradual difficulty scaling: win rate falls 4.5&times; in a single step between Orange Stake (14.1%, Perishable) and Gold Stake (3.1%, Rental)&mdash;triggered solely by Rental Jokers draining $3/round. Blue Deck&rsquo;s single extra hand per blind grants +$1/round (+$24 over 8 Antes) and immediately doubles Gold Stake win rates (14.1% vs. 6.25% greedy on <code>test</code>).</p>

  <p>A forensic autopsy of 480 greedy Gold Stake episodes identifies the behavioral mechanism behind this collapse: <strong>77% of greedy losses occur in Antes 1&ndash;5 while the policy hoards an average of $20.3 unspent cash, holds only 2.79 Jokers, and executes 0/7,940 (0.00%) atomic <code>SWAP</code> actions.</strong> Under sparse terminal rewards, RL learns conservative interest-hoarding and skips high-variance shop rerolls and Joker replacements needed to survive the Ante 3&ndash;6 scaling ramp.</p>

  <figure>
    <div class="fig-box">{fig2}</div>
    <figcaption><strong>Figure 2:</strong> Forensic diagnosis of the Gold Stake shop bottleneck. <strong>Left:</strong> Red Deck generalist win rate across stakes (<code>dev</code>, <em>n</em>=64) exhibits a sharp 4.5&times; Rental economy cliff between Orange (14.1%) and Gold (3.1%). <strong>Right:</strong> On Red Gold (<code>dev</code>, <em>n</em>=128), synthetic Ante-4 combo starts (<code>combo=0.15</code>) dilute sparse real-run wins and stall flat at 4.69%, whereas a pure real-run stake ladder (<code>combo=0.0</code>) climbs monotonically to 8.59% (10.94% on <em>n</em>=64).</figcaption>
  </figure>

  <h3>6.2 &nbsp;Controlled Failure-Mode Science</h3>
  <p>Attempting to fix the shop bottleneck with standard RL heuristics frequently makes performance <em>worse</em>. Table 2 collects six controlled ablations isolating failure modes across reward shaping, curricula, optimization, and test-time search.</p>

  <div class="table-wrap">
    <div class="table-caption"><strong>Table 2:</strong> Controlled ablations isolating reproducible RL training and test-time search failure modes.</div>
    <table>
      <thead>
        <tr>
          <th>Ablation / Mechanism</th>
          <th>Evaluation Panel</th>
          <th>Baseline</th>
          <th>Variant</th>
          <th>Delta</th>
        </tr>
      </thead>
      <tbody>
        <tr class="subhead"><td colspan="5">Reward Shaping &amp; Curriculum (Negative Controls)</td></tr>
        <tr><td>Dense blind shaping (<em>r</em><sub>blind</sub>: 0.002 &rarr; 0.015)</td><td>15-deck &times; 4-stake (<code>dev</code>, 1,920)</td><td>41.56% (Gold 7.71%)</td><td>40.36% (Gold 6.04%)</td><td>&minus;1.20 / &minus;1.67</td></tr>
        <tr><td>GRPO Ante tiebreak (&alpha;<sub>ante</sub>: 0 &rarr; 0.15)</td><td><code>b_blue/Gold</code> (<code>dev</code>, <em>n</em>=64)</td><td>14.06%</td><td>6.25%</td><td>&minus;7.81</td></tr>
        <tr><td>Real-run ladder vs. synthetic combo starts</td><td><code>b_red/Gold</code> (<code>dev</code>, <em>n</em>=128)</td><td>4.69% (flat @ 60m)</td><td>8.59% (@ 180m)</td><td>+3.90</td></tr>
        <tr class="subhead"><td colspan="5">Optimization &amp; Offline Policy Improvement</td></tr>
        <tr><td>Policy-freeze critic warmup (<em>d</em>=256, <em>L</em>=4)</td><td>15-deck &times; 4-stake (<code>dev</code>, 1,920)</td><td>37.24% (Gold 3.12%)</td><td>41.56% (Gold 7.71%)</td><td>+4.32 / +4.59</td></tr>
        <tr><td>Tight-KL Expert Iteration (KL &approx; 0.015)</td><td>15-deck &times; 4-stake (<code>dev</code>, 1,920)</td><td>41.04% (White 89.0%)</td><td>41.72% (White 90.8%)</td><td>+0.68 / +1.88</td></tr>
        <tr class="subhead"><td colspan="5">Test-Time Search Engineering</td></tr>
        <tr><td>Search reward/&gamma; alignment (0.02 &rarr; 0.002, &gamma;=.995)</td><td><code>b_blue/Gold</code> (<code>dev</code>, <em>n</em>=16)</td><td>18.75% (Ante 4.94)</td><td>43.75% (Ante 5.69)</td><td>+25.00</td></tr>
        <tr><td>Pointerless action dedup + <code>--try_reroll</code></td><td>3-deck Gold (<code>dev</code>, <em>n</em>=96)</td><td>22.92% (1152s)</td><td>23.96% (1082s)</td><td>+1.04 (faster)</td></tr>
        <tr class="highlight"><td>Risk-Gated vs. Full Deep 2-Ply Search</td><td>Pooled Gold (<code>test</code>, <em>n</em>=128)</td><td>14.84% (16.4s/g)</td><td>17.19% (7.7s/g)</td><td>+2.35 (2.13&times; faster)</td></tr>
      </tbody>
    </table>
  </div>

  <ul>
    <li><strong>The Survival-Shaping Trap:</strong> Raising per-blind shaping from 0.002 to 0.015 or adding an Ante-reached tiebreak (&alpha;<sub>ante</sub>=0.15) in Same-Seed Dr. GRPO consistently increased mid-run survival while <em>degrading</em> Ante-8 Gold Stake win rates (7.71% &rarr; 6.04% and 14.06% &rarr; 6.25%). Agents exploited dense survival rewards by buying flat Rental/Perishable crutches that clear Antes 2&ndash;5 yet collapse against Ante 8&rsquo;s 400k&ndash;1.2M Boss thresholds.</li>
    <li><strong>Synthetic Curriculum Win Dilution:</strong> When the real Gold Stake baseline win rate is only 4.7%, injecting 15% pre-built Ante-4 combo starts (<code>combo_start_frac=0.15</code>) caused synthetic starts to supply &gt;55% of all positive win signals in PPO minibatches, freezing real-run learning completely at 4.69% for 60 minutes (Figure 2, right). Setting <code>combo_start_frac=0.0</code> and staging a pure real-run difficulty ladder (<code>Purple/Orange/Gold</code> &rarr; <code>Orange/Gold</code> &rarr; <code>Gold</code>) restored monotonic improvement (4.69% &rarr; 5.47% &rarr; 7.81% &rarr; 8.59% on <em>n</em>=128, reaching 31 distinct winning Jokers led by <code>Hologram</code> with zero monoculture).</li>
    <li><strong>Search Reward/Discount Alignment and Lethal-Blind Risk Gating:</strong> Evaluating search rollouts with misaligned rewards (<em>r</em><sub>blind</sub>=0.02 instead of 0.002) caused search to prioritize short-term blind survival over shop scaling; aligning search rewards and &gamma;=0.995 verbatim with training immediately lifted win rate by +25.0 percentage points (18.75% &rarr; 43.75% on <code>dev</code> <em>n</em>=16). Crucially, on untouched <code>test</code> Gold Stake (<em>n</em>=128 pooled), enabling lethal-blind risk gating (<code>--risk_gate</code>) not only ran <strong>2.13&times; faster</strong> (7.72s vs. 16.44s/game, skipping 31&ndash;36% of searchable states), it also achieved a <strong>higher win rate</strong> (17.19% vs. 14.84%) because skipping guaranteed-clear hands eliminated noisy finite-<em>M</em> search overrides on tactical plays.</li>
  </ul>

  <h3>6.3 &nbsp;Breaking Through on Untouched <code>test</code> Gold Stake with Test-Time Search</h3>
  <p>Figure 3 and Table 3 present our full paired test-time compute scaling sweep on untouched <code>test</code> Gold Stake seeds (<em>n</em>=64 per deck, <em>n</em>=128 pooled). Across both Red and Blue decks, 2-ply information-set search consistently lifts win rate, mean Ante, median hand score, and Joker diversity.</p>

  <figure>
    <div class="fig-box">{fig3}</div>
    <figcaption><strong>Figure 3:</strong> Test-time compute scaling on untouched <code>test</code> Gold Stake panels (<em>n</em>=64 paired seeds per deck; <em>n</em>=128 pooled). <strong>Left:</strong> Risk-Gated Med 2-Ply (6.9&ndash;8.5s/game) achieves the highest win rates (21.9% Blue, 12.5% Red; pooled 9.38% &rarr; 17.19%, exact McNemar <em>p</em>=0.0213), outperforming un-gated Deep T3 (16.4s/game) at less than half the compute. Error bars show 95% Wilson CIs. <strong>Right:</strong> Mean Ante rises steadily with search budget, reaching +1.05 Antes on Blue Gold (4.89 &rarr; 5.94).</figcaption>
  </figure>

  <div class="table-wrap">
    <div class="table-caption"><strong>Table 3:</strong> Paired test-time compute scaling on untouched <code>test</code> Gold Stake (<em>n</em>=64 per deck; pooled <em>n</em>=128). Exact two-sided McNemar <em>p</em>-values compare each search configuration against Greedy on identical seeds.</div>
    <table>
      <thead>
        <tr>
          <th>Deck / Policy</th>
          <th>Search Budget</th>
          <th>Sec/Game</th>
          <th>Win % [95% CI]</th>
          <th>Mean Ante</th>
          <th>Med log<sub>10</sub></th>
          <th>Win Jokers</th>
          <th>McNemar <em>p</em></th>
        </tr>
      </thead>
      <tbody>
        <tr><td><code>b_red</code> (<code>ppo-red-gold-v2</code>)</td><td>Greedy (0s)</td><td>0.03</td><td>6.25 [2.5, 15.0]</td><td>4.70</td><td>3.98</td><td>17</td><td>&mdash;</td></tr>
        <tr><td><code>b_red</code> (<code>ppo-red-gold-v2</code>)</td><td>Fast RG (<em>K</em>=4, <em>M</em>=4, 1-ply)</td><td>2.52</td><td>10.94 [5.4, 20.9]</td><td><strong>5.27</strong></td><td>4.15</td><td>24</td><td>0.375</td></tr>
        <tr class="highlight"><td><code>b_red</code> (<code>ppo-red-gold-v2</code>)</td><td>Med 2-Ply RG (<em>K</em>=6, <em>M</em>=8)</td><td>6.94</td><td>12.50 [6.5, 22.8]</td><td>5.09</td><td>4.13</td><td>28</td><td>0.219</td></tr>
        <tr><td><code>b_red</code> (<code>ppo-red-gold-v2</code>)</td><td>Deep 2-Ply RG (<em>K</em>=8, <em>M</em>=12)</td><td>15.91</td><td>10.94 [5.4, 20.9]</td><td>5.22</td><td>4.24</td><td>25</td><td>0.375</td></tr>
        <tr><td><code>b_red</code> (<code>ppo-red-gold-v2</code>)</td><td>Full T1 / T2 / T3 (No RG)</td><td>1.7 / 5.3 / 16.1</td><td>6.25 / 9.38 / 10.94</td><td>4.48 / 4.81 / 5.20</td><td>3.88 / 4.13 / <strong>4.28</strong></td><td>19 / 22 / 21</td><td>0.453 (T3)</td></tr>
        <tr class="midrule"><td><code>b_blue</code> (<code>ppo-blue-gold</code>)</td><td>Greedy (0s)</td><td>0.04</td><td>12.50 [6.5, 22.8]</td><td>4.89</td><td>3.97</td><td>26</td><td>&mdash;</td></tr>
        <tr><td><code>b_blue</code> (<code>ppo-blue-gold</code>)</td><td>Fast RG (<em>K</em>=4, <em>M</em>=4, 1-ply)</td><td>2.23</td><td>14.06 [7.6, 24.6]</td><td>5.23</td><td>4.14</td><td>24</td><td>1.000</td></tr>
        <tr class="highlight"><td><code>b_blue</code> (<code>ppo-blue-gold</code>)</td><td>Med 2-Ply RG (<em>K</em>=6, <em>M</em>=8)</td><td>8.50</td><td>21.88 [13.5, 33.4]</td><td>5.47</td><td>4.21</td><td>39</td><td>0.109</td></tr>
        <tr><td><code>b_blue</code> (<code>ppo-blue-gold</code>)</td><td>Full T1 / T2 (No RG)</td><td>1.9 / 6.6</td><td>12.50 / 17.19</td><td>5.58 / 5.45</td><td>4.18 / 4.17</td><td>25 / 34</td><td>0.549 (T2)</td></tr>
        <tr><td><code>b_blue</code> (<code>ppo-blue-gold</code>)</td><td>Full T3 Deep 2-Ply (No RG)</td><td>16.80</td><td>18.75 [11.1, 30.0]</td><td><strong>5.94</strong></td><td><strong>4.31</strong></td><td>38</td><td>0.289</td></tr>
        <tr class="midrule"><td><strong>Pooled Gold (<em>n</em>=128)</strong></td><td>Greedy (0s)</td><td>0.04</td><td>9.38 [5.4, 15.7]</td><td>4.80</td><td>&mdash;</td><td>&mdash;</td><td>&mdash;</td></tr>
        <tr class="highlight"><td>Pooled Gold (<em>n</em>=128)</td><td>Med 2-Ply RG (13 vs. 3)</td><td>7.72</td><td>17.19 [11.6, 24.7]</td><td>5.28</td><td>&mdash;</td><td>&mdash;</td><td>0.0213</td></tr>
        <tr><td><strong>Pooled Gold (<em>n</em>=128)</strong></td><td>Full T3 Deep 2-Ply (11 vs. 4)</td><td>16.44</td><td>14.84 [9.7, 22.0]</td><td><strong>5.57</strong></td><td>&mdash;</td><td>&mdash;</td><td>0.1185</td></tr>
      </tbody>
    </table>
  </div>

  <p>Three clear trends emerge from Table 3: (1) <strong>Statistically significant Gold Stake rescue:</strong> On pooled untouched <code>test</code> seeds (<em>n</em>=128), Med 2-Ply RG nearly doubles win rate (9.38% &rarr; 17.19%, 13 seeds rescued vs. 3 lost, exact two-sided McNemar <em>p</em>=0.0213, one-sided <em>p</em>=0.0106), lifting Red Gold 2.0&times; (6.25% &rarr; 12.50%) and Blue Gold 1.75&times; (12.50% &rarr; 21.88%, 8 vs. 2 rescues). (2) <strong>Broadening build diversity:</strong> Distinct Jokers appearing in winning runs expand substantially under Med 2-Ply RG (17 &rarr; 28 on Red; 26 &rarr; 39 on Blue), confirming that search explores synergistic economy lines rather than overfitting to one archetype. (3) <strong>Compute-accuracy trade-off:</strong> Un-gated Full T3 pushes mean Ante highest (+1.05 Antes on Blue Gold, 4.89 &rarr; 5.94), yet Risk-Gated Med 2-Ply converts more runs into Ante-8 victories in under half the wall-clock time because gating suppresses noisy in-blind overrides while focusing 2-ply branching on shop turns.</p>

  <h3>6.4 &nbsp;Track B: Endless Mode Scaling and the Win-Rate vs. Score Pareto Frontier</h3>
  <p>Table 4 and Figure 4 report our Endless Mode study on <code>b_plasma / stake_white</code> (max Ante 39), trained for 3 hours (52.4M steps) from <code>m9-exit-g1</code> using our 89-bin HL-Gauss distributional critic.</p>

  <div class="table-wrap">
    <div class="table-caption"><strong>Table 4:</strong> Track B Endless Mode scaling on <code>b_plasma / stake_white</code> across fresh unseen seeds (zero curriculum starts). Bottom block reports paired untouched <code>test</code> seeds (<em>n</em>=64) comparing Greedy vs. 2-Ply Search.</div>
    <table>
      <thead>
        <tr>
          <th>Checkpoint / Mode (Panel)</th>
          <th>Seeds</th>
          <th>Ante-8 Win</th>
          <th>Mean Ante</th>
          <th>Ante 12+</th>
          <th>Med log<sub>10</sub></th>
          <th>Peak log<sub>10</sub></th>
          <th>Peak Hand</th>
        </tr>
      </thead>
      <tbody>
        <tr><td><code>greedy-EV</code> Baseline (<code>test</code>)</td><td>128</td><td>0.0%</td><td>1.54</td><td>0 (0.0%)</td><td>3.11</td><td>3.38</td><td>2.40&times;10<sup>3</sup></td></tr>
        <tr><td><code>m9-exit-g1</code> Baseline (<code>dev</code>, Greedy)</td><td>64</td><td>78.1%</td><td>9.36</td><td>&mdash;</td><td>&mdash;</td><td>&mdash;</td><td>&mdash;</td></tr>
        <tr><td><code>ppo-plasma-endless</code> @ 60m (<code>dev</code>, Greedy)</td><td>128</td><td>80.5%</td><td>9.52</td><td>8 (6.3%)</td><td>5.58</td><td>9.04</td><td>1.10&times;10<sup>9</sup></td></tr>
        <tr><td><code>ppo-plasma-endless</code> @ 120m (<code>dev</code>, Greedy)</td><td>128</td><td>71.1%</td><td>9.02</td><td>11 (8.6%)</td><td>5.39</td><td><strong>10.78</strong></td><td><strong>6.03&times;10<sup>10</sup></strong></td></tr>
        <tr><td><code>ppo-plasma-endless</code> @ 180m (<code>dev</code>, Greedy)</td><td>128</td><td>78.1%</td><td>9.60</td><td>19 (14.8%)</td><td>5.83</td><td>9.78</td><td>6.03&times;10<sup>9</sup></td></tr>
        <tr class="midrule"><td><code>ppo-plasma-endless</code> @ 180m (<code>test</code>, Greedy)</td><td>128</td><td>74.2%</td><td>9.61</td><td>16 (12.5%)</td><td>5.85</td><td>9.03</td><td>1.07&times;10<sup>9</sup></td></tr>
        <tr><td><code>ppo-plasma-endless</code> @ 180m (<code>test</code>, Greedy)</td><td>64</td><td>71.9%</td><td>9.38</td><td>7 (10.9%)</td><td>5.65</td><td>8.48</td><td>3.02&times;10<sup>8</sup></td></tr>
        <tr class="highlight"><td><code>ppo-plasma-endless</code> + 2-Ply Search (<code>test</code>)</td><td>64</td><td>89.1%<sup>&dagger;</sup></td><td>10.72</td><td>25 (39.1%)<sup>&ddagger;</sup></td><td>6.84</td><td>9.13</td><td>1.34&times;10<sup>9</sup></td></tr>
      </tbody>
    </table>
    <div class="table-note"><sup>&dagger;</sup>Exact paired McNemar vs. Greedy (<em>n</em>=64): 14 vs. 3 (<em>p</em>=0.0127). <sup>&ddagger;</sup>Ante 12+ paired McNemar: 19 vs. 1 (<em>p</em>=4&times;10<sup>&minus;5</sup>); Ante 11+ jumps 26 &rarr; 45/64 (70.3%); Ante 13 jumps 0 &rarr; 4/64 (4/4 contain <code>Blueprint</code>). Search uses <em>K</em>=6, <em>M</em>=8, <em>D</em>=25, hand 4/6/14, 2-ply (45.7s/game). Separate training-curriculum rollouts reached log<sub>10</sub>=29.58 (3.80&times;10<sup>29</sup>).</div>
  </div>

  <figure>
    <div class="fig-box">{fig4}</div>
    <figcaption><strong>Figure 4:</strong> Paired Track B Plasma Endless scaling on untouched <code>test</code> seeds (<em>n</em>=64). <strong>Left:</strong> 2-ply search dramatically shifts the winning Ante distribution rightward, lifting Ante 12+ frequency 3.6&times; (7 &rarr; 25/64, exact McNemar <em>p</em>=4&times;10<sup>&minus;5</sup>) and unlocking 4 Ante-13 runs (all assembling <code>Blueprint</code>). <strong>Right:</strong> Single-hand score jumps 15.5&times; at the median (log<sub>10</sub>: 5.65 &rarr; 6.84) and +0.86 log<sub>10</sub> on average across identical seeds.</figcaption>
  </figure>

  <p><strong>Massive Test-Time Endless Gains and Emergent Copier Engines.</strong> On paired untouched <code>test</code> seeds (<em>n</em>=64), 2-ply search produces our largest gains across the entire benchmark: Ante-8 win rate climbs from 71.9% (46/64, CI [59.9, 81.4]) to <strong>89.1%</strong> (57/64, CI [79.1, 94.6], exact McNemar <em>p</em>=0.0127), mean Ante rises +1.34 (9.38 &rarr; 10.72), Ante 11+ runs jump from 26/64 (40.6%) to 45/64 (70.3%), and <strong>Ante 12+ runs increase 3.6&times; from 7/64 (10.9%) to 25/64 (39.1%, 19 vs. 1, exact McNemar <em>p</em>=4&times;10<sup>&minus;5</sup>)</strong>. Median single-hand score leaps <strong>15.5&times;</strong> (4.47&times;10<sup>5</sup> &rarr; 6.92&times;10<sup>6</sup>, +1.19 log<sub>10</sub>), with distinct winning Jokers rising from 23 to 34. Strikingly, <strong>all 4/4 Ante-13 runs</strong> (<code>IQWWCEXF</code>, <code>56V345PZ</code>, <code>RQ5XHJIB</code>, <code>W22M2P7Y</code>) organically assembled <code>Blueprint</code> paired with compounding <code>xMult</code> scalers (<code>Hologram</code>, <code>Constellation</code>, <code>Vampire</code>, <code>Card Sharp</code>, <code>Baseball Card</code>).</p>

  <p><strong>Win-Rate vs. Score Pareto Frontier.</strong> Tracking the greedy policy across training checkpoints on <code>dev</code> (<em>n</em>=128) quantifies a structural trade-off well known to human Balatro players: between 60m and 120m, Ante-8 win rate dipped (80.5% &rarr; 71.1%) as the policy took greedier early economic lines in pursuit of HL-Gauss high-score tail rewards&mdash;simultaneously lifting peak single-hand score 55&times; to <strong>6.03&times;10<sup>10</sup> (log<sub>10</sub>=10.78)</strong> on unseen seed <code>G3AK5GNS</code> (a 7-Joker engine combining <code>Constellation</code>, <code>Hologram</code>, <code>Blueprint</code>, <code>Baseball Card</code>, <code>Card Sharp</code>, <code>Cavendish</code>, and <code>Blue Joker</code>). By 180m, Ante-8 consistency recovered (78.1%) while Ante 12+ rate reached 2.4&times; the 60m mark (8 &rarr; 19/128). We strictly distinguish fresh-seed evaluations from curriculum training rollouts, which reached log<sub>10</sub>=29.58 (3.80&times;10<sup>29</sup>).</p>

  <h3>6.5 &nbsp;Seed-Level Replay Anatomy (Qualitative Case Studies)</h3>
  <p>Inspecting paired untouched <code>test</code> trajectories clarifies <em>how</em> 2-ply shop search repairs greedy policy failures:</p>
  <ol>
    <li><strong>Blue Gold Rescue (<code>VGINT5JB</code>):</strong> Greedy died in Ante 2 holding three low-tempo economy/utility Jokers (<code>Rocket</code>, <code>Space Joker</code>, <code>Chaos the Clown</code>). On the exact same seed, Med 2-Ply RG overrode early shop exits to transition into a multiplicative 5-Joker build (<code>Green Joker</code>, <code>Baseball Card</code>, <code>Blackboard</code>, <code>Card Sharp</code>, <code>Vampire</code>), clearing Ante 8 in 272 decisions with a 221k peak hand (log<sub>10</sub>=5.34); Full T2 similarly rescued the seed with a 7-Joker build (<code>Rocket</code>, <code>Raised Fist</code>, <code>Green Joker</code>, <code>Burglar</code>, <code>Baseball Card</code>, <code>Odd Todd</code>, <code>Card Sharp</code>).</li>
    <li><strong>Red Gold Rescues (<code>UIYH4311</code> and <code>PLUR848E</code>):</strong> On <code>UIYH4311</code>, Greedy perished in Ante 1 holding only <code>Marble Joker</code>; Deep 2-Ply Search survived the opening blinds and constructed <code>Spare Trousers</code> + <code>Constellation</code> + <code>Hanging Chad</code> + <code>Castle</code> + <code>Card Sharp</code> (327 decisions, 323k peak hand, log<sub>10</sub>=5.51) to win Ante 8. On <code>PLUR848E</code>, Greedy died in Ante 1 with <code>Business Card</code>, whereas Med 2-Ply RG pivoted into <code>Spare Trousers</code>, <code>Burglar</code>, <code>Card Sharp</code>, <code>Glass Joker</code>, and <code>Gift Card</code> (215 decisions, log<sub>10</sub>=5.20) for an Ante-8 victory.</li>
    <li><strong>Plasma Endless 113&times; Score Leap on Identical Seed (<code>IQWWCEXF</code>):</strong> Greedy executed 1,053 decisions on <code>IQWWCEXF</code>, assembling <code>Ramen</code>, <code>Blackboard</code>, <code>Blueprint</code>, <code>Green Joker</code>, <code>Hologram</code>, and <code>Runner</code> to reach Ante 11 and a 1.18&times;10<sup>7</sup> (log<sub>10</sub>=7.07) hand. On the <em>exact same seed</em>, 2-ply search (1,013 decisions) replaced lower-ceiling pieces with <code>Hanging Chad</code>, <code>The Duo</code>, and <code>Mr. Bones</code> alongside <code>Blueprint</code>, <code>Blackboard</code>, <code>Green Joker</code>, and <code>Hologram</code>, reaching <strong>Ante 13 and 1.34&times;10<sup>9</sup> (log<sub>10</sub>=9.13)&mdash;a 113&times; single-hand score gain on an identical RNG seed.</strong></li>
  </ol>

  <h3>6.6 &nbsp;Bit-Exact Live Steam Client Verification</h3>
  <p>To rule out simulator discrepancies inflating any reported win rate or Endless score, we execute trained policies in lockstep against an unmodified Steam copy of Balatro v1.0.1o via a lightweight Lovely TCP bridge that diffs game state, ante, money, chips, hands/discards, hand cards, and Jokers after every single decision. On fresh Plasma Endless seed <code>R972MZ7Y</code>, our generalist <code>m9-exit-g1</code> executed <strong>332 decisions (367 live game actions</strong> spanning all 12 action types: 56 plays, 21 discards, 68 buys, 48 pack actions, 21 rerolls, 17 consumables, 15 sells, 13 buy-and-uses, and 8 Joker rearrangements), cleared Ante 8, automatically dismissed the victory overlay into Endless Mode, and reached <strong>Ante 12 (3.55&times;10<sup>8</sup> single hand) with zero divergences</strong> (<code>ok: true</code>, <code>in_lockstep: 1</code>).</p>

  <h2>7 &nbsp;Limitations, Broader Impact, Open-Source Release, and Reproducibility</h2>
  <p><strong>Limitations.</strong> (1) <em>Compact model capacity and compute scale:</em> Our specialists use only 0.54M policy parameters trained in <code>bf16</code> for 16M&ndash;96M steps (~50&times;&ndash;100&times; less compute than billion-step roguelike agents; Chen et al., 2026) with minimal hand-crafted features. Scaling network capacity, training in <code>fp32</code>/TF32, adding structured Joker-synergy embeddings, or coupling search targets back into iterative self-play (AlphaZero/ExIt at specialist scale) are natural paths to push greedy Gold Stake win rates higher. (2) <em>Red Gold Rental gap:</em> Red Deck Gold Stake exhibits a steeper Rental economy cliff than Blue Deck, remaining harder for short-horizon greedy policies (6.25% greedy vs. 12.50% with search). (3) <em>Unseeded <code>naneinf</code> rarity:</em> Reaching IEEE-754 overflow (&gt;1.8&times;10<sup>308</sup>) on unseeded fresh runs requires assembling rare Baron/Mime or Perkeo retrigger lines; our benchmark cleanly separates fresh-seed scores (60.3B <code>dev</code> / 1.34B <code>test</code>) from curriculum rollout ceilings (3.80&times;10<sup>29</sup>).</p>

  <p><strong>Broader Impact.</strong> This research investigates sequential decision-making, credit assignment, and risk-gated test-time search in a single-player video game and poses minimal societal risk. Live-client verification runs strictly in an isolated bot save directory without modifying user profiles or redistributing proprietary assets. Our negative-control findings&mdash;the survival-shaping trap, curriculum win dilution, and lethal-state risk gating&mdash;transfer directly to broader long-horizon resource-allocation domains.</p>

  <p><strong>Open-Source Release and Reproducibility.</strong> <span class="repo-named"><em>Balatro-Sim</em> is publicly available at <a href="https://github.com/Attol8/balatro-sim" target="_blank"><code>https://github.com/Attol8/balatro-sim</code></a> (Attolini, 2026)</span><span class="repo-anon" style="display:none;">We release <em>Balatro-Sim</em> as a clean-room open-source repository (URL withheld for double-blind review)</span>, containing the vectorized Rust simulator, PyO3 bindings, PyTorch RL and 2-ply CRN search code, 24 automated parity and zero-leakage unit tests, versioned TOML experiment configs, SHA-256 <code>dev</code>/<code>test</code> seed definitions, pretrained specialist checkpoints (<code>v1.0-paper</code> release), full JSONL evaluation logs, and a one-command <code>reproduce.sh</code> script regenerating every statistical test and vector figure&mdash;containing zero proprietary art, audio, text, or game binaries.</p>

  <h2>Acknowledgments and AI Assistance Disclosure</h2>
  <p>This project made substantial use of AI coding and writing assistants (large language models and agentic coding tools) across Rust simulator engineering, RL training and test-time search implementation, experiment orchestration, statistical analysis, and manuscript drafting. All research objectives, experimental designs, ablations, and claims were directed and overseen by the human author, who verified simulator parity tests, live Steam client lockstep replays, and every reported empirical metric directly against execution logs and takes sole responsibility for the contents of this paper.</p>

  <h2>8 &nbsp;Conclusion</h2>
  <p>We introduced <em>Balatro-Sim</em>, a bit-exact vectorized Rust environment verified at zero divergence on the live Steam client through Ante 12 Endless mode, and used it to diagnose and overcome the long-horizon shop bottleneck in <em>Balatro</em>. Through controlled ablations, we documented reproducible failure modes&mdash;including the survival-shaping trap, synthetic curriculum win dilution, and un-gated in-blind search noise&mdash;and showed that combining compact asymmetric actor-critic policies with risk-gated 2-ply information-set search yields statistically significant Gold Stake wins on untouched <code>test</code> seeds (<em>p</em>=0.0213) at 2.13&times; lower test-time compute than un-gated search. Finally, our 89-bin HL-Gauss distributional critic and 2-ply search establish the first peer-reviewed Endless Mode benchmark, raising Ante-8 win rate to 89.1% (<em>p</em>=0.0127), boosting Ante 12+ frequency 3.6&times; (<em>p</em>=4&times;10<sup>&minus;5</sup>), and unlocking 15.5&times; higher median hands with emergent <code>Blueprint</code> copier engines.</p>

  <h2>References</h2>
  <div class="refs">
    <p>Anthony, T., Tian, Z., &amp; Barber, D. (2017). Thinking fast and slow with deep learning and tree search. <em>Advances in Neural Information Processing Systems (NeurIPS)</em>.</p>
    <p class="repo-named">Attolini, J. (2026). Balatro-Sim: Bit-exact vectorized simulator, asymmetric RL, test-time search, and reproducible benchmark suite. <a href="https://github.com/Attol8/balatro-sim" target="_blank"><code>https://github.com/Attol8/balatro-sim</code></a>.</p>
    <p>Brown, N., &amp; Sandholm, T. (2019). Superhuman AI for multiplayer poker. <em>Science</em>, 365(6456), 885&ndash;890.</p>
    <p>Chen, Q., Yu, T., Komiyama, J., &amp; Huang, H. (2026). AlphaDefect: Expert-level AI for Slay the Spire 2. <em>arXiv preprint arXiv:2611.31076</em>.</p>
    <p>Coder. (2025). BalatroBench: Benchmarking large language models on Balatro. <code>https://github.com/coder/balatrobench</code>.</p>
    <p>Farebrother, J., Orbay, J., Vuong, Q., Ta&iuml;ga, A. A., Chebotar, Y., Xiao, T., Irpan, A., Levine, S., Castro, P. S., Faust, A., Kumar, A., &amp; Agarwal, R. (2024). Stop regressing: Training value functions via classification for scalable deep RL. <em>International Conference on Machine Learning (ICML)</em>.</p>
    <p>Gerigk, J., &amp; Engels, S. (2023). Playing various strategies in Dominion with deep reinforcement learning. <em>Proceedings of the 19th AAAI Conference on Artificial Intelligence and Interactive Digital Entertainment (AIIDE)</em>.</p>
    <p>Liu, Z., Chen, C., Li, W., Qi, P., Pang, T., Du, C., Lee, W. S., &amp; Lin, M. (2025). Understanding R1-Zero-like training: A critical perspective. <em>arXiv preprint arXiv:2503.20783</em>.</p>
    <p>Lowe, S. C., &amp; Keemink, S. W. (2026). SpireBench: Evaluating long-horizon strategic play of agentic models with Slay the Spire. <em>arXiv preprint arXiv:2610.12596</em>.</p>
    <p>Periasami, A. V., Gupta, A., Cheng, E., &amp; Rosales, I. (2026). Reinforcement learning for the game of Balatro: A fast simulator and two-policy training approach. <em>Proceedings of the AIIDE Workshop on Experimental AI in Games (EXAG)</em>, arXiv:2610.39049.</p>
    <p>Pinto, L., Andrychowicz, M., Welinder, P., Zaremba, W., &amp; Abbeel, P. (2018). Asymmetric actor critic for image-based robot learning. <em>Robotics: Science and Systems (RSS)</em>.</p>
    <p>Schulman, J., Wolski, F., Dhariwal, P., Radford, A., &amp; Klimov, O. (2017). Proximal policy optimization algorithms. <em>arXiv preprint arXiv:1707.06347</em>.</p>
    <p>Shao, Z., Wang, P., Zhu, Q., Xu, R., Song, J., Bi, X., Zhang, H., Zhang, M., Li, Y. K., Wu, Y., &amp; Guo, D. (2024). DeepSeekMath: Pushing the limits of mathematical reasoning in open language models. <em>arXiv preprint arXiv:2402.03300</em>.</p>
    <p>Silver, D., Hubert, T., Schrittwieser, J., Antonoglou, I., Lai, M., Guez, A., Lanctot, M., Sifre, L., Kumaran, D., Graepel, T., Lillicrap, T., Simonyan, K., &amp; Hassabis, D. (2018). A general reinforcement learning algorithm that masters Chess, Shogi, and Go through self-play. <em>Science</em>, 362(6419), 1140&ndash;1144.</p>
  </div>
</article>

<script>
let isAnon = false;
function toggleAnon() {{
  isAnon = !isAnon;
  document.getElementById("authorNamed").style.display = isAnon ? "none" : "block";
  document.getElementById("authorAnon").style.display = isAnon ? "block" : "none";
  document.querySelectorAll(".repo-named").forEach(el => el.style.display = isAnon ? "none" : "");
  document.querySelectorAll(".repo-anon").forEach(el => el.style.display = isAnon ? "" : "none");
  document.getElementById("headerLeft").textContent = isAnon
    ? "Under double-blind review at Transactions on Machine Learning Research (TMLR)"
    : "Preprint \u2022 Formatted for Transactions on Machine Learning Research (TMLR)";
  document.getElementById("anonBtn").textContent = isAnon
    ? "Switch to arXiv Preprint (Named)"
    : "Switch to Double-Blind TMLR";
}}
</script>
</body>
</html>
"""

out = ROOT / "preview.html"
out.write_text(HTML, encoding="utf-8")
print(f"Wrote {out} ({len(HTML):,} bytes)")
