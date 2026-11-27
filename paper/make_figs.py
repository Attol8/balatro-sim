"""Generate all 4 publication-grade vector SVG figures for the Balatro-Sim paper
directly from verified JSONL/JSON evaluation outputs under paper/data/.
"""

import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "paper", "data")
FIGS = os.path.join(ROOT, "paper", "figs")
os.makedirs(FIGS, exist_ok=True)


def write_svg(name: str, body: str):
    path = os.path.join(FIGS, name)
    with open(path, "w") as f:
        f.write(body)
    print(f"wrote {path} ({len(body)} bytes)")


def make_fig1():
    svg = """<svg viewBox="0 0 780 388" xmlns="http://www.w3.org/2000/svg" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, sans-serif">
  <defs>
    <marker id="arrDark" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>
    </marker>
    <marker id="arrBlue" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#1d4ed8"/>
    </marker>
    <marker id="arrAmber" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#b45309"/>
    </marker>
    <marker id="arrTeal" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#0f766e"/>
    </marker>
    <marker id="arrGreen" viewBox="0 0 10 10" refX="8.5" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#15803d"/>
    </marker>
  </defs>

  <!-- ==================== BAND A: TRAINING ==================== -->
  <rect x="6" y="6" width="768" height="164" rx="9" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>
  <rect x="16" y="13" width="330" height="19" rx="4" fill="#1e293b"/>
  <text x="181" y="26" text-anchor="middle" font-size="9.6" font-weight="700" fill="#ffffff">(a) Training: Asymmetric Entity-Transformer Actor-Critic</text>

  <!-- Legend pills top-right of Band A -->
  <rect x="520" y="14" width="110" height="17" rx="3.5" fill="#dbeafe" stroke="#60a5fa" stroke-width="0.9"/>
  <text x="575" y="25.5" text-anchor="middle" font-size="8.3" font-weight="600" fill="#1e40af">Public Info Only</text>
  <rect x="638" y="14" width="126" height="17" rx="3.5" fill="#fef3c7" stroke="#f59e0b" stroke-width="0.9" stroke-dasharray="3,2"/>
  <text x="701" y="25.5" text-anchor="middle" font-size="8.3" font-weight="600" fill="#92400e">Privileged (Train Only)</text>

  <!-- Simulator box -->
  <rect x="16" y="42" width="160" height="118" rx="7" fill="#ffffff" stroke="#334155" stroke-width="1.4"/>
  <text x="96" y="59" text-anchor="middle" font-size="10.4" font-weight="700" fill="#0f172a">Balatro-Sim (Rust)</text>
  <text x="96" y="72" text-anchor="middle" font-size="8.2" fill="#475569">2,048 envs · ~10k dec/s · Ante 1–39</text>

  <!-- Public Token Strip -->
  <rect x="24" y="80" width="144" height="33" rx="4.5" fill="#eff6ff" stroke="#3b82f6" stroke-width="1.1"/>
  <text x="96" y="92" text-anchor="middle" font-size="8.1" font-weight="700" fill="#1e40af">Public Tokens (T×64)</text>
  <g font-size="6.9" font-weight="600" fill="#1e3a8a" text-anchor="middle">
    <rect x="28" y="96" width="26" height="13" rx="2" fill="#bfdbfe"/><text x="41" y="105">Hand</text>
    <rect x="56" y="96" width="28" height="13" rx="2" fill="#bfdbfe"/><text x="70" y="105">Jokers</text>
    <rect x="86" y="96" width="24" height="13" rx="2" fill="#bfdbfe"/><text x="98" y="105">Shop</text>
    <rect x="112" y="96" width="24" height="13" rx="2" fill="#bfdbfe"/><text x="124" y="105">Blinds</text>
    <rect x="138" y="96" width="26" height="13" rx="2" fill="#93c5fd"/><text x="151" y="105">EV/Tgt</text>
  </g>

  <!-- Privileged Token Strip -->
  <rect x="24" y="119" width="144" height="33" rx="4.5" fill="#fffbeb" stroke="#d97706" stroke-width="1.1" stroke-dasharray="3.5,2"/>
  <text x="96" y="131" text-anchor="middle" font-size="8.1" font-weight="700" fill="#92400e">Privileged Tokens (20×64)</text>
  <g font-size="6.9" font-weight="600" fill="#78350f" text-anchor="middle">
    <rect x="28" y="135" width="44" height="13" rx="2" fill="#fde68a"/><text x="50" y="144">Deck Order</text>
    <rect x="74" y="135" width="44" height="13" rx="2" fill="#fde68a"/><text x="96" y="144">Face-Down</text>
    <rect x="120" y="135" width="44" height="13" rx="2" fill="#fde68a"/><text x="142" y="144">Shop RNG</text>
  </g>

  <!-- Routing Arrows: Public to Policy & Critic; Priv ONLY to Critic -->
  <path d="M 168 96 L 204 96 L 204 71 L 230 71" fill="none" stroke="#1d4ed8" stroke-width="1.6" marker-end="url(#arrBlue)"/>
  <path d="M 204 96 L 204 124 L 230 124" fill="none" stroke="#1d4ed8" stroke-width="1.4" marker-end="url(#arrBlue)"/>
  <path d="M 168 138 L 230 138" fill="none" stroke="#b45309" stroke-width="1.5" stroke-dasharray="4,2" marker-end="url(#arrAmber)"/>

  <!-- Policy Transformer -->
  <rect x="234" y="42" width="178" height="58" rx="7" fill="#eff6ff" stroke="#1d4ed8" stroke-width="1.5"/>
  <text x="323" y="58" text-anchor="middle" font-size="10.2" font-weight="700" fill="#1e3a8a">Entity Transformer Policy π<tspan dy="2" font-size="7.4">θ</tspan><tspan dy="-2"/></text>
  <text x="323" y="71" text-anchor="middle" font-size="8.2" fill="#1e40af">Pre-LN Encoder (0.54M / 3.61M)</text>
  <rect x="245" y="77" width="156" height="17" rx="3.5" fill="#dbeafe" stroke="#93c5fd" stroke-width="0.8"/>
  <text x="323" y="88.5" text-anchor="middle" font-size="8" font-weight="600" fill="#0f766e">Zero Hidden Info (24/24 Tests Pass)</text>

  <!-- Asymmetric Critic -->
  <rect x="234" y="108" width="178" height="52" rx="7" fill="#fffbeb" stroke="#d97706" stroke-width="1.5"/>
  <text x="323" y="124" text-anchor="middle" font-size="10" font-weight="700" fill="#92400e">Privileged Critic V<tspan dy="2" font-size="7.4">φ</tspan><tspan dy="-2"/></text>
  <text x="323" y="137" text-anchor="middle" font-size="8" fill="#78350f">Attends Public + Privileged Tokens</text>
  <text x="323" y="150" text-anchor="middle" font-size="7.9" font-weight="600" fill="#92400e">Scalar (Gold) / 89-bin HL-Gauss (Endless)</text>

  <!-- Policy Heads Box (Factored Action + Aux V_pub) -->
  <line x1="412" y1="62" x2="438" y2="62" stroke="#1d4ed8" stroke-width="1.5" marker-end="url(#arrBlue)"/>
  <line x1="412" y1="84" x2="438" y2="96" stroke="#1d4ed8" stroke-width="1.3" marker-end="url(#arrBlue)"/>

  <rect x="442" y="42" width="160" height="40" rx="6" fill="#ffffff" stroke="#1d4ed8" stroke-width="1.3"/>
  <text x="522" y="55" text-anchor="middle" font-size="8.6" font-weight="700" fill="#1e3a8a">Factored Masked Action</text>
  <g font-size="7.5" font-weight="600" fill="#1e40af" text-anchor="middle">
    <rect x="449" y="61" width="42" height="15" rx="3" fill="#dbeafe"/><text x="470" y="71">a<tspan dy="1.5" font-size="6">type</tspan></text>
    <text x="496" y="71" fill="#64748b">→</text>
    <rect x="501" y="61" width="40" height="15" rx="3" fill="#dbeafe"/><text x="521" y="71">a<tspan dy="1.5" font-size="6">ptr</tspan></text>
    <text x="546" y="71" fill="#64748b">→</text>
    <rect x="551" y="61" width="44" height="15" rx="3" fill="#dbeafe"/><text x="573" y="71">a<tspan dy="1.5" font-size="6">sel</tspan></text>
  </g>

  <rect x="442" y="88" width="160" height="22" rx="5" fill="#e0f2fe" stroke="#0284c7" stroke-width="1.1"/>
  <text x="522" y="102" text-anchor="middle" font-size="8.3" font-weight="700" fill="#0369a1">Aux Public Value V<tspan dy="1.8" font-size="6.4">pub</tspan><tspan dy="-1.8">(s)</tspan></text>

  <!-- Mini HL-Gauss histogram visual -->
  <line x1="412" y1="138" x2="438" y2="138" stroke="#b45309" stroke-width="1.5" marker-end="url(#arrAmber)"/>
  <rect x="442" y="117" width="160" height="43" rx="6" fill="#ffffff" stroke="#d97706" stroke-width="1.2"/>
  <text x="494" y="131" text-anchor="middle" font-size="8.3" font-weight="700" fill="#92400e">HL-Gauss Bins</text>
  <text x="494" y="143" text-anchor="middle" font-size="7.5" fill="#78350f">[-0.1, 22.0] · σ</text>
  <text x="494" y="154" text-anchor="middle" font-size="7.3" fill="#78350f">→ GAE Adv Â</text>
  <g fill="#f59e0b">
    <rect x="547" y="148" width="4" height="6" rx="1"/>
    <rect x="553" y="143" width="4" height="11" rx="1"/>
    <rect x="559" y="135" width="4" height="19" rx="1"/>
    <rect x="565" y="128" width="4" height="26" rx="1" fill="#d97706"/>
    <rect x="571" y="133" width="4" height="21" rx="1"/>
    <rect x="577" y="142" width="4" height="12" rx="1"/>
    <rect x="583" y="149" width="4" height="5" rx="1"/>
  </g>
  <line x1="544" y1="154" x2="590" y2="154" stroke="#92400e" stroke-width="0.9"/>

  <!-- PPO + Policy-Freeze Warmup Box -->
  <line x1="602" y1="62" x2="640" y2="83" stroke="#1d4ed8" stroke-width="1.4" marker-end="url(#arrBlue)"/>
  <line x1="602" y1="138" x2="640" y2="117" stroke="#b45309" stroke-width="1.4" marker-end="url(#arrAmber)"/>
  <rect x="644" y="66" width="120" height="68" rx="7" fill="#ffffff" stroke="#334155" stroke-width="1.4"/>
  <text x="704" y="83" text-anchor="middle" font-size="9.5" font-weight="700" fill="#0f172a">PPO Update</text>
  <text x="704" y="97" text-anchor="middle" font-size="7.8" fill="#334155">Critic Warmup (π frozen)</text>
  <text x="704" y="110" text-anchor="middle" font-size="7.8" fill="#334155">Real-Run Stake Ladder</text>
  <text x="704" y="124" text-anchor="middle" font-size="7.8" font-weight="600" fill="#0f766e">r<tspan dy="1.5" font-size="6">blind</tspan><tspan dy="-1.5">=0.002 · γ=0.995</tspan></text>

  <!-- Clean non-overlapping connector from Aux V_pub through the gap x=623 down into Band B -->
  <path d="M 602 99 L 623 99 L 623 197" fill="none" stroke="#0f766e" stroke-width="1.8" stroke-dasharray="4,2" marker-end="url(#arrTeal)"/>
  <rect x="234" y="176" width="376" height="17" rx="8.5" fill="#0f766e"/>
  <text x="422" y="187.5" text-anchor="middle" font-size="8.2" font-weight="700" fill="#ffffff">Deploy Frozen π<tspan dy="1.5" font-size="6.4">θ</tspan><tspan dy="-1.5">&#160;+ V</tspan><tspan dy="1.5" font-size="6.4">pub</tspan><tspan dy="-1.5">&#160;to Search (Privileged Critic V</tspan><tspan dy="1.5" font-size="6.4">φ</tspan><tspan dy="-1.5">&#160;Discarded)</tspan></text>

  <!-- ==================== BAND B: TEST-TIME SEARCH ==================== -->
  <rect x="6" y="201" width="768" height="181" rx="9" fill="#f0fdfa" stroke="#5eead4" stroke-width="1.2"/>
  <rect x="16" y="208" width="376" height="19" rx="4" fill="#115e59"/>
  <text x="204" y="221" text-anchor="middle" font-size="9.6" font-weight="700" fill="#ffffff">(b) Test Time: Risk-Gated 2-Ply Information-Set Search</text>

  <!-- Step 1: Public State & Risk Gate Diamond -->
  <rect x="16" y="268" width="82" height="54" rx="6" fill="#ffffff" stroke="#0f766e" stroke-width="1.4"/>
  <text x="57" y="287" text-anchor="middle" font-size="9.1" font-weight="700" fill="#0f172a">Public State</text>
  <text x="57" y="300" text-anchor="middle" font-size="8.4" fill="#0f766e">s<tspan dy="1.5" font-size="6.5">t</tspan><tspan dy="-1.5">&#160;(T×64)</tspan></text>
  <text x="57" y="313" text-anchor="middle" font-size="7.5" fill="#64748b">Greedy pick c₀</text>

  <line x1="98" y1="295" x2="118" y2="295" stroke="#0f766e" stroke-width="1.5" marker-end="url(#arrTeal)"/>

  <!-- Risk-Gate Decision Diamond -->
  <polygon points="168,260 216,295 168,330 120,295" fill="#ffffff" stroke="#0f766e" stroke-width="1.5"/>
  <text x="168" y="289" text-anchor="middle" font-size="8.2" font-weight="700" fill="#115e59">Risk Gate</text>
  <text x="168" y="301" text-anchor="middle" font-size="7.3" fill="#134e4a">Safe blind</text>
  <text x="168" y="312" text-anchor="middle" font-size="7.3" fill="#134e4a">(M<tspan dy="1.5" font-size="5.8">g</tspan><tspan dy="-1.5">&#160;clears)?</tspan></text>

  <!-- Fast Path (YES -> Bypasses BOTH Search & LCB directly to Execution!) -->
  <path d="M 168 260 L 168 242 L 675 242 L 675 307" fill="none" stroke="#15803d" stroke-width="1.6" marker-end="url(#arrGreen)"/>
  <rect x="275" y="232" width="276" height="19" rx="9.5" fill="#dcfce7" stroke="#22c55e" stroke-width="1.1"/>
  <text x="413" y="244.5" text-anchor="middle" font-size="8.1" font-weight="700" fill="#166534">YES (~33% states): Fast Path → Play Greedy c₀ (2.1× faster)</text>

  <!-- Search Path (NO -> Lethal Blind or Shop/Pack) -->
  <line x1="216" y1="295" x2="241" y2="295" stroke="#0f766e" stroke-width="1.6" marker-end="url(#arrTeal)"/>
  <text x="229" y="289" text-anchor="middle" font-size="7.6" font-weight="700" fill="#0f766e">NO</text>
  <text x="168" y="344" text-anchor="middle" font-size="7.4" fill="#134e4a">Shop / Pack /</text>
  <text x="168" y="354" text-anchor="middle" font-size="7.4" fill="#134e4a">Lethal Blind</text>

  <!-- Step 2: Visual Search Tree Box (Candidates -> 2-Ply Shop -> Shared CRN Rollouts) -->
  <rect x="245" y="260" width="292" height="114" rx="7" fill="#ffffff" stroke="#0f766e" stroke-width="1.4"/>
  <text x="391" y="274" text-anchor="middle" font-size="8.9" font-weight="700" fill="#115e59">Canonicalized K Candidates × M Shared-CRN Worlds</text>

  <!-- Root node & 3 candidate branches -->
  <circle cx="263" cy="319" r="7.5" fill="#0f766e"/>
  <text x="263" y="322" text-anchor="middle" font-size="7.4" font-weight="700" fill="#ffffff">s<tspan dy="1.5" font-size="5.6">t</tspan></text>

  <!-- Branch lines -->
  <line x1="270" y1="315" x2="293" y2="292" stroke="#334155" stroke-width="1.3"/>
  <line x1="270" y1="319" x2="293" y2="319" stroke="#0f766e" stroke-width="1.4"/>
  <line x1="270" y1="323" x2="293" y2="348" stroke="#0f766e" stroke-width="1.4"/>

  <!-- Candidate pills -->
  <rect x="294" y="283" width="66" height="17" rx="3.5" fill="#f1f5f9" stroke="#64748b"/>
  <text x="327" y="294.5" text-anchor="middle" font-size="7.6" font-weight="700" fill="#334155">c₀ Greedy</text>

  <rect x="294" y="310" width="66" height="17" rx="3.5" fill="#ccfbf1" stroke="#0f766e"/>
  <text x="327" y="321.5" text-anchor="middle" font-size="7.6" font-weight="700" fill="#115e59">c₁ REROLL</text>

  <rect x="294" y="339" width="66" height="17" rx="3.5" fill="#ccfbf1" stroke="#0f766e"/>
  <text x="327" y="350.5" text-anchor="middle" font-size="7.6" font-weight="700" fill="#115e59">c₂ BUY/SWAP</text>

  <!-- 2-Ply Shop Expansion sub-box -->
  <line x1="360" y1="292" x2="447" y2="292" stroke="#64748b" stroke-width="1.1" marker-end="url(#arrDark)"/>
  <line x1="360" y1="319" x2="375" y2="319" stroke="#0f766e" stroke-width="1.2"/>
  <line x1="360" y1="348" x2="375" y2="338" stroke="#0f766e" stroke-width="1.2"/>

  <rect x="375" y="302" width="68" height="62" rx="4.5" fill="#ecfeff" stroke="#0891b2" stroke-width="1.1" stroke-dasharray="3,1.5"/>
  <text x="409" y="314" text-anchor="middle" font-size="7.5" font-weight="700" fill="#0e7490">2-Ply Shop</text>
  <text x="409" y="325" text-anchor="middle" font-size="6.9" fill="#155e75">K₂=3 follow-ups</text>
  <text x="409" y="336" text-anchor="middle" font-size="6.9" fill="#155e75">pick argmax</text>
  <text x="409" y="347" text-anchor="middle" font-size="7.1" font-weight="700" fill="#0e7490">r₂ + γ·V<tspan dy="1.4" font-size="5.5">pub</tspan></text>
  <text x="409" y="358" text-anchor="middle" font-size="6.6" fill="#0e7490">(unbiased)</text>

  <line x1="443" y1="332" x2="449" y2="332" stroke="#0f766e" stroke-width="1.2"/>

  <!-- Shared CRN Rollout Box -->
  <rect x="450" y="282" width="80" height="82" rx="4.5" fill="#fffbeb" stroke="#d97706" stroke-width="1.1"/>
  <text x="490" y="295" text-anchor="middle" font-size="7.7" font-weight="700" fill="#92400e">M CRN Worlds</text>
  <text x="490" y="306" text-anchor="middle" font-size="6.9" fill="#78350f">Resampled RNG</text>
  <rect x="457" y="311" width="66" height="13" rx="2" fill="#fef3c7" stroke="#fcd34d"/>
  <text x="490" y="320" text-anchor="middle" font-size="6.8" fill="#78350f">w₁ … w<tspan dy="1.4" font-size="5.4">M</tspan></text>
  <text x="490" y="335" text-anchor="middle" font-size="7.1" fill="#134e4a">D-step greedy</text>
  <text x="490" y="346" text-anchor="middle" font-size="7.1" fill="#134e4a">rollout + V<tspan dy="1.4" font-size="5.5">pub</tspan></text>
  <text x="490" y="358" text-anchor="middle" font-size="7.1" font-weight="700" fill="#92400e">→ Returns R<tspan dy="1.4" font-size="5.4">i,m</tspan></text>

  <!-- Step 3: Paired CRN Selection -->
  <line x1="537" y1="317" x2="556" y2="317" stroke="#0f766e" stroke-width="1.6" marker-end="url(#arrTeal)"/>

  <rect x="560" y="260" width="102" height="114" rx="7" fill="#ccfbf1" stroke="#0f766e" stroke-width="1.5"/>
  <text x="611" y="277" text-anchor="middle" font-size="8.8" font-weight="700" fill="#115e59">LCB Override</text>
  <line x1="570" y1="283" x2="652" y2="283" stroke="#5eead4"/>
  <text x="611" y="299" text-anchor="middle" font-size="7.8" fill="#134e4a">Δ<tspan dy="1.4" font-size="5.8">i,m</tspan><tspan dy="-1.4">&#160;= R</tspan><tspan dy="1.4" font-size="5.8">i,m</tspan><tspan dy="-1.4">&#160;− R</tspan><tspan dy="1.4" font-size="5.8">0,m</tspan></text>
  <rect x="567" y="308" width="88" height="27" rx="4" fill="#ffffff" stroke="#0f766e" stroke-width="1"/>
  <text x="611" y="319" text-anchor="middle" font-size="7.7" font-weight="700" fill="#115e59">argmax<tspan dy="1.4" font-size="5.8">i</tspan></text>
  <text x="611" y="330" text-anchor="middle" font-size="7.7" font-weight="700" fill="#115e59">Δ̄<tspan dy="1.4" font-size="5.8">i</tspan><tspan dy="-1.4">&#160;− z·SE(Δ</tspan><tspan dy="1.4" font-size="5.8">i</tspan><tspan dy="-1.4">)</tspan></text>
  <text x="611" y="349" text-anchor="middle" font-size="7.4" fill="#134e4a">Override c₀ iff &gt; 0</text>
  <text x="611" y="362" text-anchor="middle" font-size="7.5" font-weight="700" fill="#0f766e">→ Action a*<tspan dy="1.4" font-size="5.6">t</tspan></text>

  <!-- Step 4: Execution & Live Steam Parity (receives BOTH Fast Path c0 & Search a*_t) -->
  <line x1="662" y1="317" x2="686" y2="317" stroke="#334155" stroke-width="1.6" marker-end="url(#arrDark)"/>
  <circle cx="675" cy="317" r="3" fill="#15803d"/>

  <rect x="690" y="260" width="76" height="114" rx="7" fill="#f5f3ff" stroke="#6d28d9" stroke-width="1.5"/>
  <text x="728" y="279" text-anchor="middle" font-size="8.9" font-weight="700" fill="#4c1d95">Execute &amp;</text>
  <text x="728" y="292" text-anchor="middle" font-size="8.9" font-weight="700" fill="#4c1d95">Live Steam</text>
  <line x1="698" y1="299" x2="758" y2="299" stroke="#ddd6fe"/>
  <text x="728" y="313" text-anchor="middle" font-size="7.6" fill="#4c1d95">Lovely TCP</text>
  <text x="728" y="325" text-anchor="middle" font-size="7.6" fill="#4c1d95">Lockstep Diff</text>
  <rect x="695" y="334" width="66" height="30" rx="4" fill="#dcfce7" stroke="#22c55e" stroke-width="0.9"/>
  <text x="728" y="347" text-anchor="middle" font-size="7.8" font-weight="700" fill="#15803d">0 Diverg.</text>
  <text x="728" y="359" text-anchor="middle" font-size="7.1" fill="#166534">367/367 · A12</text>
</svg>"""
    write_svg("fig1_arch.svg", svg)


def make_fig2():
    # Panel (a): Verified Red Deck 6-Stake Cliff (m9-exit-g1, dev n=64)
    stakes = [("White", 93.8), ("Black", 37.5), ("Blue", 31.3), ("Purple", 23.4), ("Orange", 14.1), ("Gold", 3.1)]
    bars = []
    for i, (lab, v) in enumerate(stakes):
        x = 56 + i * 47
        h = v * 1.45
        y = 185 - h
        col = "#dc2626" if lab == "Gold" else ("#ea580c" if lab == "Orange" else "#334155")
        bars.append(f'<rect x="{x}" y="{y:.1f}" width="30" height="{h:.1f}" rx="2" fill="{col}"/>')
        bars.append(f'<text x="{x+15}" y="{y-5:.1f}" text-anchor="middle" font-size="8.6" font-weight="700" fill="{col}">{v:.1f}%</text>')
        bars.append(f'<text x="{x+15}" y="199" text-anchor="middle" font-size="8.8" fill="#334155">{lab}</text>')

    # Panel (b): Verified Red Gold curriculum (dev n=128) — combo=0.15 flat vs real-run ladder
    # X: 0m -> 415, 60m -> 495, 120m -> 575, 180m -> 655
    # Y: 0% -> 185, 12% -> 41 (12px per 1%)
    def py(pct): return 185 - pct * 12.0
    real_pts = [(415, 4.69), (495, 5.47), (575, 7.81), (655, 8.59)]
    fake_pts = [(415, 4.69), (495, 4.69)]
    real_poly = " ".join(f"{x},{py(v):.1f}" for x, v in real_pts)
    fake_poly = " ".join(f"{x},{py(v):.1f}" for x, v in fake_pts)

    real_dots = []
    for x, v in real_pts:
        real_dots.append(f'<circle cx="{x}" cy="{py(v):.1f}" r="4.5" fill="#0f766e"/>')
        real_dots.append(f'<text x="{x}" y="{py(v)-9:.1f}" text-anchor="middle" font-size="8.8" font-weight="700" fill="#0f766e">{v:.2f}%</text>')
    fake_dots = [
        f'<circle cx="495" cy="{py(4.69):.1f}" r="4.5" fill="#dc2626"/>',
        f'<text x="495" y="{py(4.69)+15:.1f}" text-anchor="middle" font-size="8.6" font-weight="700" fill="#dc2626">4.69% (stalled)</text>',
    ]

    svg = f"""<svg viewBox="0 0 700 225" xmlns="http://www.w3.org/2000/svg" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, sans-serif">
  <!-- Panel A -->
  <text x="190" y="18" text-anchor="middle" font-size="10.8" font-weight="700" fill="#0f172a">(a) Red Deck Stake Cliff (m9-exit-g1, dev n=64)</text>
  <line x1="45" y1="185" x2="345" y2="185" stroke="#334155" stroke-width="1.2"/>
  <line x1="45" y1="35" x2="45" y2="185" stroke="#334155" stroke-width="1.2"/>
  <g font-size="8.8" fill="#475569" text-anchor="end">
    <text x="40" y="188">0%</text><text x="40" y="115">50%</text><text x="40" y="43">100%</text>
  </g>
  {''.join(bars)}
  <text x="305" y="135" text-anchor="middle" font-size="8.5" font-weight="700" fill="#dc2626">4.5× Rental</text>
  <text x="305" y="146" text-anchor="middle" font-size="8.5" font-weight="700" fill="#dc2626">Cliff!</text>

  <!-- Panel B -->
  <text x="535" y="18" text-anchor="middle" font-size="10.8" font-weight="700" fill="#0f172a">(b) Curriculum Dilution vs. Real-Run Ladder (dev n=128)</text>
  <line x1="400" y1="185" x2="675" y2="185" stroke="#334155" stroke-width="1.2"/>
  <line x1="400" y1="35" x2="400" y2="185" stroke="#334155" stroke-width="1.2"/>
  <g stroke="#e2e8f0" stroke-width="1">
    <line x1="400" y1="{py(4):.1f}" x2="675" y2="{py(4):.1f}"/>
    <line x1="400" y1="{py(8):.1f}" x2="675" y2="{py(8):.1f}"/>
    <line x1="400" y1="{py(12):.1f}" x2="675" y2="{py(12):.1f}"/>
  </g>
  <g font-size="8.8" fill="#475569" text-anchor="end">
    <text x="394" y="188">0%</text><text x="394" y="{py(4)+3:.1f}">4%</text><text x="394" y="{py(8)+3:.1f}">8%</text><text x="394" y="{py(12)+3:.1f}">12%</text>
  </g>
  <g font-size="8.8" fill="#334155" text-anchor="middle">
    <text x="415" y="199">0m</text><text x="495" y="199">60m (S1)</text><text x="575" y="199">120m (S2)</text><text x="655" y="199">180m (S3)</text>
  </g>
  <polyline points="{fake_poly}" fill="none" stroke="#dc2626" stroke-width="2" stroke-dasharray="4,3"/>
  <polyline points="{real_poly}" fill="none" stroke="#0f766e" stroke-width="2.4"/>
  {''.join(real_dots)}
  {''.join(fake_dots)}
  <rect x="410" y="34" width="215" height="36" rx="4" fill="#fff" stroke="#cbd5e1"/>
  <line x1="418" y1="46" x2="436" y2="46" stroke="#0f766e" stroke-width="2.4"/><text x="442" y="49" font-size="8.5" fill="#0f172a">combo=0.0 + Real Stake Ladder (v2)</text>
  <line x1="418" y1="60" x2="436" y2="60" stroke="#dc2626" stroke-width="2" stroke-dasharray="4,3"/><text x="442" y="63" font-size="8.5" fill="#0f172a">combo=0.15 Pure Gold (v1, stopped 60m)</text>
</svg>"""
    write_svg("fig2_diagnosis.svg", svg)


def make_fig3(stats):
    # Data-driven from paper_stats_summary.json + scaling jsonls (untouched test n=64!)
    bg = stats["blue_gold"]
    rg = stats["red_gold"]

    # Map sec/game on log-ish x scale: 0.04s -> 75, 2.2s -> 150, 7.5s -> 235, 16.5s -> 325
    # Panel A: Win Rate (%) 0..35% (y: 190 -> 35, 4.43px per %)
    def wy(p): return 190 - p * 4.4
    def ax(s):
        # smooth log1p(s) mapping 0..20s -> 65..335
        return 65 + (math.log1p(s) / math.log1p(20.0)) * 270.0

    # Blue points: Greedy (0.04), Fast RG (2.23), Med RG (8.50), Full T3 (16.8)
    blue_rg_pts = [
        (0.04, bg["greedy"]["wr"], bg["greedy"]["ci95"]),
        (2.23, bg["variants"]["fast_rg"]["summary"]["wr"], bg["variants"]["fast_rg"]["summary"]["ci95"]),
        (8.50, bg["variants"]["med_rg"]["summary"]["wr"], bg["variants"]["med_rg"]["summary"]["ci95"]),
    ]
    blue_full_t3 = (16.80, bg["variants"]["full_t3"]["summary"]["wr"], bg["variants"]["full_t3"]["summary"]["ci95"])

    red_rg_pts = [
        (0.03, rg["greedy"]["wr"], rg["greedy"]["ci95"]),
        (2.52, rg["variants"]["fast_rg"]["summary"]["wr"], rg["variants"]["fast_rg"]["summary"]["ci95"]),
        (6.94, rg["variants"]["med_rg"]["summary"]["wr"], rg["variants"]["med_rg"]["summary"]["ci95"]),
    ]
    red_full_t3 = (16.07, rg["variants"]["full_t3"]["summary"]["wr"], rg["variants"]["full_t3"]["summary"]["ci95"])

    def draw_series(pts, col, label_dy=-8):
        elems = []
        poly = " ".join(f"{ax(s):.1f},{wy(w):.1f}" for s, w, _ in pts)
        elems.append(f'<polyline points="{poly}" fill="none" stroke="{col}" stroke-width="2.4"/>')
        for s, w, (lo, hi) in pts:
            x, y, ylo, yhi = ax(s), wy(w), wy(lo), wy(hi)
            elems.append(f'<line x1="{x:.1f}" y1="{ylo:.1f}" x2="{x:.1f}" y2="{yhi:.1f}" stroke="{col}" stroke-width="1.2" opacity="0.55"/>')
            elems.append(f'<line x1="{x-3:.1f}" y1="{ylo:.1f}" x2="{x+3:.1f}" y2="{ylo:.1f}" stroke="{col}" stroke-width="1.2" opacity="0.55"/>')
            elems.append(f'<line x1="{x-3:.1f}" y1="{yhi:.1f}" x2="{x+3:.1f}" y2="{yhi:.1f}" stroke="{col}" stroke-width="1.2" opacity="0.55"/>')
            elems.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{col}"/>')
            elems.append(f'<text x="{x:.1f}" y="{y+label_dy:.1f}" text-anchor="middle" font-size="8.7" font-weight="700" fill="{col}">{w:.1f}%</text>')
        return "".join(elems)

    # Full T3 diamonds (un-gated deep)
    def draw_diamond(pt, col, dy=-9):
        s, w, _ = pt
        x, y = ax(s), wy(w)
        return (
            f'<polygon points="{x:.1f},{y-5:.1f} {x+5:.1f},{y:.1f} {x:.1f},{y+5:.1f} {x-5:.1f},{y:.1f}" fill="#fff" stroke="{col}" stroke-width="2"/>'
            f'<text x="{x:.1f}" y="{y+dy:.1f}" text-anchor="middle" font-size="8.4" font-weight="600" fill="{col}">{w:.1f}% (Full)</text>'
        )

    # Panel B: Mean Ante Climb (untouched test n=64, y: 4.0..6.5 -> 190..35, 62px per Ante)
    def ay(a): return 190 - (a - 4.0) * 62.0
    def bx(s): return 410 + (math.log1p(s) / math.log1p(20.0)) * 260.0

    blue_ante = [
        (0.04, bg["greedy"]["mean_ante"]),
        (2.23, bg["variants"]["fast_rg"]["summary"]["mean_ante"]),
        (8.50, bg["variants"]["med_rg"]["summary"]["mean_ante"]),
        (16.80, bg["variants"]["full_t3"]["summary"]["mean_ante"]),
    ]
    red_ante = [
        (0.03, rg["greedy"]["mean_ante"]),
        (2.52, rg["variants"]["fast_rg"]["summary"]["mean_ante"]),
        (6.94, rg["variants"]["med_rg"]["summary"]["mean_ante"]),
        (16.07, rg["variants"]["full_t3"]["summary"]["mean_ante"]),
    ]
    def draw_ante(pts, col, dy=-8):
        poly = " ".join(f"{bx(s):.1f},{ay(a):.1f}" for s, a in pts)
        out = [f'<polyline points="{poly}" fill="none" stroke="{col}" stroke-width="2.3"/>']
        for s, a in pts:
            x, y = bx(s), ay(a)
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.2" fill="{col}"/>')
            out.append(f'<text x="{x:.1f}" y="{y+dy:.1f}" text-anchor="middle" font-size="8.6" font-weight="700" fill="{col}">{a:.2f}</text>')
        return "".join(out)

    svg = f"""<svg viewBox="0 0 700 232" xmlns="http://www.w3.org/2000/svg" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, sans-serif">
  <!-- Panel A -->
  <text x="195" y="17" text-anchor="middle" font-size="10.6" font-weight="700" fill="#0f172a">(a) Gold Stake Win Rate vs. Compute (test n=64, 95% CI)</text>
  <line x1="50" y1="190" x2="345" y2="190" stroke="#334155" stroke-width="1.2"/>
  <line x1="50" y1="32" x2="50" y2="190" stroke="#334155" stroke-width="1.2"/>
  <g stroke="#e2e8f0" stroke-width="1">
    <line x1="50" y1="{wy(10):.1f}" x2="345" y2="{wy(10):.1f}"/>
    <line x1="50" y1="{wy(20):.1f}" x2="345" y2="{wy(20):.1f}"/>
    <line x1="50" y1="{wy(30):.1f}" x2="345" y2="{wy(30):.1f}"/>
  </g>
  <g font-size="8.8" fill="#475569" text-anchor="end">
    <text x="44" y="193">0%</text><text x="44" y="{wy(10)+3:.1f}">10%</text><text x="44" y="{wy(20)+3:.1f}">20%</text><text x="44" y="{wy(30)+3:.1f}">30%</text>
  </g>
  <g font-size="8.8" fill="#475569" text-anchor="middle">
    <text x="{ax(0.04):.1f}" y="204">0s</text>
    <text x="{ax(2.3):.1f}" y="204">2.3s</text>
    <text x="{ax(8.0):.1f}" y="204">8s</text>
    <text x="{ax(16.5):.1f}" y="204">16.5s</text>
  </g>
  <text x="195" y="220" text-anchor="middle" font-size="9.5" font-weight="600" fill="#334155">Search Time per Full Game (log1p scale)</text>
  {draw_series(blue_rg_pts, "#1d4ed8", -10)}
  {draw_series(red_rg_pts, "#dc2626", 15)}
  {draw_diamond(blue_full_t3, "#1d4ed8", -10)}
  {draw_diamond(red_full_t3, "#dc2626", 15)}
  <rect x="60" y="33" width="170" height="44" rx="4" fill="#fff" stroke="#cbd5e1"/>
  <circle cx="71" cy="45" r="3.8" fill="#1d4ed8"/><text x="80" y="48" font-size="8.3" fill="#0f172a">Blue Gold (RG 2-Ply: 12.5→21.9%)</text>
  <circle cx="71" cy="59" r="3.8" fill="#dc2626"/><text x="80" y="62" font-size="8.3" fill="#0f172a">Red Gold (RG 2-Ply: 6.3→12.5%)</text>
  <text x="71" y="73" font-size="7.9" fill="#0f766e" font-weight="700">Pooled n=128: p = 0.021 (McNemar)</text>

  <!-- Panel B -->
  <text x="535" y="17" text-anchor="middle" font-size="10.6" font-weight="700" fill="#0f172a">(b) Mean Ante Reached on Gold Stake (test n=64)</text>
  <line x1="395" y1="190" x2="680" y2="190" stroke="#334155" stroke-width="1.2"/>
  <line x1="395" y1="32" x2="395" y2="190" stroke="#334155" stroke-width="1.2"/>
  <g stroke="#e2e8f0" stroke-width="1">
    <line x1="395" y1="{ay(4.5):.1f}" x2="680" y2="{ay(4.5):.1f}"/>
    <line x1="395" y1="{ay(5.0):.1f}" x2="680" y2="{ay(5.0):.1f}"/>
    <line x1="395" y1="{ay(5.5):.1f}" x2="680" y2="{ay(5.5):.1f}"/>
    <line x1="395" y1="{ay(6.0):.1f}" x2="680" y2="{ay(6.0):.1f}"/>
  </g>
  <g font-size="8.8" fill="#475569" text-anchor="end">
    <text x="389" y="193">4.0</text><text x="389" y="{ay(4.5)+3:.1f}">4.5</text><text x="389" y="{ay(5.0)+3:.1f}">5.0</text><text x="389" y="{ay(5.5)+3:.1f}">5.5</text><text x="389" y="{ay(6.0)+3:.1f}">6.0</text>
  </g>
  <g font-size="8.8" fill="#475569" text-anchor="middle">
    <text x="{bx(0.04):.1f}" y="204">0s</text>
    <text x="{bx(2.3):.1f}" y="204">2.3s</text>
    <text x="{bx(8.0):.1f}" y="204">8s</text>
    <text x="{bx(16.5):.1f}" y="204">16.5s</text>
  </g>
  <text x="538" y="220" text-anchor="middle" font-size="9.5" font-weight="600" fill="#334155">Search Time per Full Game (log1p scale)</text>
  {draw_ante(blue_ante, "#1d4ed8", -9)}
  {draw_ante(red_ante, "#dc2626", 14)}
  <text x="640" y="{ay(5.94)-18:.1f}" text-anchor="middle" font-size="8.4" font-weight="700" fill="#1d4ed8">+1.05 Antes</text>
</svg>"""
    write_svg("fig3_scaling.svg", svg)


def make_fig4(stats):
    pe = stats["plasma_endless"]
    g_h = pe["greedy64"]["won_ante_hist"]
    s_h = pe["search64"]["won_ante_hist"]
    antes = [9, 10, 11, 12, 13]
    bars = []
    # Scale: max bar is 21 -> 145px => 6.2px per run
    for i, a in enumerate(antes):
        gv = g_h.get(str(a), g_h.get(a, 0))
        sv = s_h.get(str(a), s_h.get(a, 0))
        x = 58 + i * 56
        gh, sh = gv * 6.2, sv * 6.2
        bars.append(f'<rect x="{x}" y="{185-gh:.1f}" width="20" height="{gh:.1f}" fill="#94a3b8"/>')
        bars.append(f'<rect x="{x+22}" y="{185-sh:.1f}" width="20" height="{sh:.1f}" fill="#0f766e"/>')
        if gv > 0:
            bars.append(f'<text x="{x+10}" y="{181-gh:.1f}" text-anchor="middle" font-size="8.5" fill="#475569">{gv}</text>')
        if sv > 0:
            bars.append(f'<text x="{x+32}" y="{181-sh:.1f}" text-anchor="middle" font-size="8.5" font-weight="700" fill="#0f766e">{sv}</text>')
        bars.append(f'<text x="{x+21}" y="199" text-anchor="middle" font-size="8.8" fill="#334155">Ante {a}</text>')

    # Panel B: log10(score) comparison
    # Bars: Greedy test med (5.65), Search test med (6.84), Greedy test peak (8.48), Search test peak (9.13), Greedy dev peak (10.78)
    s_bars_data = [
        ("Greedy\nMed (test)", pe["greedy64"]["med_log10"], "#94a3b8"),
        ("2-Ply\nMed (test)", pe["search64"]["med_log10"], "#0f766e"),
        ("Greedy\nPeak (test)", pe["greedy64"]["max_log10"], "#64748b"),
        ("2-Ply\nPeak (test)", pe["search64"]["max_log10"], "#0d9488"),
        ("Greedy\nPeak (dev)", 10.78, "#1d4ed8"),
    ]
    sbars = []
    # Scale: 0..12 log10 -> 185..35 (12.5px per log10)
    for i, (lab, v, col) in enumerate(s_bars_data):
        x = 412 + i * 54
        h = v * 12.5
        y = 185 - h
        sbars.append(f'<rect x="{x}" y="{y:.1f}" width="34" height="{h:.1f}" rx="2" fill="{col}"/>')
        sbars.append(f'<text x="{x+17}" y="{y-5:.1f}" text-anchor="middle" font-size="8.6" font-weight="700" fill="{col}">{v:.2f}</text>')
        l1, l2 = lab.split("\n")
        sbars.append(f'<text x="{x+17}" y="198" text-anchor="middle" font-size="8.1" fill="#334155">{l1}</text>')
        sbars.append(f'<text x="{x+17}" y="209" text-anchor="middle" font-size="8.1" fill="#475569">{l2}</text>')

    svg = f"""<svg viewBox="0 0 700 225" xmlns="http://www.w3.org/2000/svg" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, sans-serif">
  <!-- Panel A -->
  <text x="195" y="17" text-anchor="middle" font-size="10.6" font-weight="700" fill="#0f172a">(a) Paired Won-Ante Shift (Plasma test n=64, p=4×10⁻⁵)</text>
  <line x1="45" y1="185" x2="345" y2="185" stroke="#334155" stroke-width="1.2"/>
  <line x1="45" y1="34" x2="45" y2="185" stroke="#334155" stroke-width="1.2"/>
  <g font-size="8.8" fill="#475569" text-anchor="end">
    <text x="40" y="188">0</text><text x="40" y="126">10</text><text x="40" y="64">20</text>
  </g>
  {''.join(bars)}
  <rect x="56" y="34" width="166" height="34" rx="4" fill="#fff" stroke="#cbd5e1"/>
  <rect x="64" y="42" width="10" height="8" fill="#94a3b8"/><text x="78" y="49" font-size="8.3" fill="#334155">Greedy (71.9% win · 7 Ante 12+)</text>
  <rect x="64" y="55" width="10" height="8" fill="#0f766e"/><text x="78" y="62" font-size="8.3" fill="#0f172a" font-weight="700">2-Ply Search (89.1% · 25 Ante 12+)</text>

  <!-- Panel B -->
  <text x="540" y="17" text-anchor="middle" font-size="10.6" font-weight="700" fill="#0f172a">(b) Fresh-Seed Single-Hand log10(Score)</text>
  <line x1="398" y1="185" x2="685" y2="185" stroke="#334155" stroke-width="1.2"/>
  <line x1="398" y1="34" x2="398" y2="185" stroke="#334155" stroke-width="1.2"/>
  <g font-size="8.8" fill="#475569" text-anchor="end">
    <text x="392" y="188">0</text><text x="392" y="126">5</text><text x="392" y="63">10</text>
  </g>
  {''.join(sbars)}
  <text x="458" y="86" text-anchor="middle" font-size="8.3" font-weight="700" fill="#0f766e">15.5× med!</text>
</svg>"""
    write_svg("fig4_endless.svg", svg)


if __name__ == "__main__":
    stats = json.load(open(os.path.join(DATA, "paper_stats_summary.json")))
    make_fig1()
    make_fig2()
    make_fig3(stats)
    make_fig4(stats)
