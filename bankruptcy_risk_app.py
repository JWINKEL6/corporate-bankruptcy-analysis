"""
Bankruptcy Risk Screener - DATA-500 Interactive Stakeholder Application
=======================================================================

What this script does
---------------------
1. Loads the cleaned dataset produced by the project notebook (bankruptcy_clean.csv).
2. Rebuilds the final model from the notebook exactly: the same 11 financial ratios
   plus industry division, the same company-grouped train/test split
   (StratifiedGroupKFold, random_state=42), training-only winsorization caps,
   median imputation + standard scaling, and a class-weighted logistic regression.
3. Checks the held-out test performance (should match the notebook: ROC-AUC ~0.651).
4. Writes a single self-contained HTML file (bankruptcy_risk_app.html). The fitted
   coefficients are embedded in the page, so the page scores a company instantly in
   the browser as the user moves the sliders, with no server needed.

How to run
----------
    python bankruptcy_risk_app.py
Requires: pandas, numpy, scikit-learn. Put bankruptcy_clean.csv in the same folder.
Then open bankruptcy_risk_app.html in any web browser.

Data
----
Lombardo et al. (2022), American bankruptcy dataset (US companies, 1999-2018),
cleaned in the project notebook. Dollar amounts are in USD millions.

AI use (citation)
-----------------
This is an individual project. Claude (Anthropic, Claude Opus 5.5) generated the code
for this application: the script that exports the model and the HTML/CSS/JavaScript
interface (sliders, live scoring, explanation chart and text summary). The model
itself (features, cleaning, split, and choice of logistic regression) comes from my
own project notebook; the app only reproduces and deploys it.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "bankruptcy_clean.csv"
OUT_PATH = HERE / "bankruptcy_risk_app.html"

DIVISIONS = {"A": "Agriculture, Forestry & Fishing", "B": "Mining", "C": "Construction",
             "D": "Manufacturing", "E": "Transportation, Comms & Utilities", "F": "Wholesale Trade",
             "G": "Retail Trade", "H": "Finance, Insurance & Real Estate", "I": "Services",
             "J": "Public Administration"}

# Plain-language labels shown to stakeholders
LABELS = {
    "wc_to_assets": ("Working capital / total assets", "Short-term cushion: current assets minus current liabilities, per dollar of assets."),
    "re_to_assets": ("Retained earnings / total assets", "Profits kept over the company's life. Negative means accumulated losses."),
    "ebit_to_assets": ("EBIT / total assets", "Operating profit earned on the asset base."),
    "mv_to_liabilities": ("Market value / total liabilities", "How much the market values the company relative to what it owes."),
    "sales_to_assets": ("Revenue / total assets", "Asset turnover: sales generated per dollar of assets."),
    "roa": ("Return on assets (net income / assets)", "Bottom-line profit per dollar of assets."),
    "debt_ratio": ("Total liabilities / total assets", "Share of assets financed by liabilities."),
    "ltd_to_assets": ("Long-term debt / total assets", "Share of assets financed by long-term borrowing."),
    "current_ratio": ("Current ratio", "Current assets divided by current liabilities."),
    "gross_margin": ("Gross margin", "Gross profit as a share of revenue."),
    "log_assets": ("Company size (total assets)", "Total assets in USD millions; the model uses the log."),
}


# ---------------------------------------------------------------------------
# Web page template (the model data is inserted where /*__DATA__*/null appears)
# ---------------------------------------------------------------------------
HTML_TEMPLATE = r'''<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Bankruptcy Risk Screener</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Spectral:wght@500;600&display=swap" rel="stylesheet">
<style>
/* VOICE work: a credit analyst's screening sheet, calm and exact
   IDEA a journal-style risk worksheet: inputs on the left, the model's verdict and its reasons on the right
   PICTURE the live score meter plus a diverging bar chart of what pushed the score up or down
   COLOUR white ground, ink, ultramarine for "lowers risk", coral for "raises risk"
   TYPE Spectral 500 titles + Inter text
   LAYOUT laptop: controls left, sticky result right; phone: title, result, controls, with a slim sticky score bar */
:root{color-scheme:light dark;--bg:light-dark(#ffffff,#0d0e18);--ink:light-dark(#14110f,#ecebf3);--mut:light-dark(#5d6170,#a3a7b8);--line:light-dark(#e3e4ea,#262a3d);--panel:light-dark(#f6f7fb,#141729);--acc:light-dark(#1d2bd8,#8f99ff);--up:light-dark(#c8371f,#ff7a63);--ok:light-dark(#1d2bd8,#8f99ff)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box;min-width:0}
html,body{margin:0}
body{background:var(--bg);color:var(--ink);font:16px/1.55 Inter,system-ui,-apple-system,"Segoe UI",sans-serif;overflow-x:clip}
h1,h2{font-family:Spectral,Georgia,serif;font-weight:500;letter-spacing:-.02em;line-height:1.08;text-wrap:balance;margin:0}
h1{font-size:clamp(32px,4.4vw,48px)}h2{font-size:26px}
.band{padding:clamp(24px,3.5vw,52px) max(5vw,16px)}
.wrap{max-width:1240px;margin:0 auto}
.mut{color:var(--mut)}.small{font-size:14px}
select,input[type=number],button{font:inherit;font-size:16px;color:var(--ink);background:var(--bg);border:1px solid color-mix(in srgb,var(--ink) 28%,transparent);border-radius:8px;min-height:44px;padding:8px 12px}
button{cursor:pointer;font-weight:600}button:hover{border-color:var(--acc)}
:focus-visible{outline:3px solid var(--acc);outline-offset:2px}
@media (prefers-reduced-motion:reduce){*,*::before,*::after{animation:none!important;transition:none!important}}
</style>
</head>
<body>

<style>
.hd{border-bottom:1px solid var(--line)}
.hd .wrap{display:grid;grid-template-columns:minmax(0,1.4fr) minmax(0,1fr);gap:24px 40px;align-items:end}
.hd p{margin:12px 0 0;max-width:62ch}
.pick{display:grid;gap:8px}.pick label{font-weight:600;font-size:14px}
.pick .row{display:flex;gap:8px;flex-wrap:wrap}.pick select{flex:1 1 240px}
#exDesc{font-size:14px;min-height:1.5em}
@media(max-width:760px){.hd .wrap{grid-template-columns:minmax(0,1fr)}}
</style>
<header class="band hd"><div class="wrap">
  <div>
    <h1>Bankruptcy risk screener</h1>
    <p class="mut">Set a company's financial ratios and industry. The logistic regression from my DATA-500 project scores it instantly and shows which ratios drove the score. Trained on US public companies, 1999 to 2018.</p>
  </div>
  <div class="pick">
    <label for="ex">Load a real company from the test set</label>
    <div class="row"><select id="ex"></select><button id="reset" type="button">Reset</button></div>
    <div id="exDesc" class="mut"></div>
  </div>
</div></header>

<style>
.mini{display:none}
@media(max-width:899px){.mini{display:flex;position:sticky;top:0;z-index:5;gap:12px;align-items:center;justify-content:space-between;padding:10px max(5vw,16px);background:var(--bg);border-bottom:1px solid var(--line);font-weight:600}}
.main{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);grid-template-areas:"ctl res";gap:40px;align-items:start}
.res{grid-area:res;position:sticky;top:16px}.ctl{grid-area:ctl}
@media(max-width:899px){.main{grid-template-columns:minmax(0,1fr);grid-template-areas:"res" "ctl";gap:28px}.res{position:static}}
.card{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:clamp(18px,2.4vw,28px)}
.big{display:flex;align-items:baseline;gap:16px;flex-wrap:wrap}
#score{font-family:Spectral,Georgia,serif;font-size:clamp(56px,8vw,84px);line-height:1;font-weight:600;font-variant-numeric:tabular-nums}
.chip{display:inline-block;padding:4px 12px;border-radius:99px;font-weight:600;font-size:15px;white-space:nowrap}
.chip.hi{background:color-mix(in srgb,var(--up) 16%,transparent);color:var(--up)}
.chip.lo{background:color-mix(in srgb,var(--ok) 14%,transparent);color:var(--ok)}
.meter{position:relative;height:16px;border-radius:8px;background:linear-gradient(90deg,color-mix(in srgb,var(--ok) 35%,var(--bg)),color-mix(in srgb,var(--up) 45%,var(--bg)));margin:22px 0 6px}
.meter i{position:absolute;top:-6px;bottom:-6px;width:2px;background:var(--ink)}
.meter b{position:absolute;top:50%;width:22px;height:22px;margin:-11px 0 0 -11px;border-radius:50%;background:var(--ink);border:3px solid var(--bg);transition:left .25s ease}
.scale{display:flex;justify-content:space-between;font-size:13px;color:var(--mut)}
.facts{margin:16px 0 0;padding:0;list-style:none;display:grid;gap:6px;font-size:15px}
.why{margin-top:24px}
.why h2{font-size:22px;margin-bottom:4px}
.bars{display:grid;gap:7px;margin:14px 0}
.br{display:grid;grid-template-columns:minmax(0,15.5em) minmax(0,1fr) 4.2em;gap:10px;align-items:center;font-size:14px}
.br .nm{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.br .tr{position:relative;height:14px}
.br .tr::before{content:"";position:absolute;left:50%;top:-3px;bottom:-3px;width:1px;background:color-mix(in srgb,var(--ink) 40%,transparent)}
.br .tr span{position:absolute;top:0;bottom:0;border-radius:3px;transition:all .25s ease}
.br .v{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
.key{display:flex;gap:16px;flex-wrap:wrap;font-size:13px;color:var(--mut)}
.key span::before{content:"";display:inline-block;width:10px;height:10px;border-radius:2px;margin-right:6px;vertical-align:-1px;background:var(--c)}
#summary{margin:14px 0 0;font-size:15px}
@media(max-width:520px){.br{grid-template-columns:minmax(0,8.5em) minmax(0,1fr) 3.8em;font-size:13px}}
</style>
<div class="mini" aria-hidden="true"><span>Risk score <span id="miniScore"></span></span><span id="miniChip" class="chip"></span></div>
<main class="band"><div class="wrap main">
  <section class="res" aria-live="polite">
    <div class="card">
      <div class="mut small">Model risk score</div>
      <div class="big"><span id="score">0%</span><span id="chip" class="chip"></span></div>
      <div class="meter" id="meter"><i id="thMark"></i><b id="dot"></b></div>
      <div class="scale"><span>0%</span><span id="thLabel"></span><span>100%</span></div>
      <ul class="facts">
        <li id="pctl"></li>
        <li id="altman"></li>
      </ul>
      <div class="why">
        <h2>Why the model gave this score</h2>
        <div class="key"><span style="--c:var(--up)">Raises risk</span><span style="--c:var(--ok)">Lowers risk</span></div><div class="mut small" style="margin-top:4px">Each value is how much that input multiplies the odds of failure compared with an average company.</div>
        <div class="bars" id="bars"></div>
        <p id="summary"></p>
      </div>
    </div>
  </section>

  <style>
  .ctl h2{margin-bottom:6px}
  .sl{padding:16px 0;border-bottom:1px solid var(--line)}
  .sl .top{display:flex;justify-content:space-between;gap:12px;align-items:center}
  .sl label{font-weight:600;font-size:15px}
  .sl input[type=number]{width:8.5em;text-align:right;font-variant-numeric:tabular-nums;padding:6px 10px;min-height:40px}
  .sl .hp{font-size:13px;color:var(--mut);margin:2px 0 6px}
  .rg{position:relative;padding-bottom:14px}
  .rg input{width:100%;margin:0;height:32px;background:transparent;-webkit-appearance:none;appearance:none}
  .rg input::-webkit-slider-runnable-track{height:6px;border-radius:3px;background:var(--line)}
  .rg input::-moz-range-track{height:6px;border-radius:3px;background:var(--line)}
  .rg input::-webkit-slider-thumb{-webkit-appearance:none;width:22px;height:22px;margin-top:-8px;border-radius:50%;background:var(--acc);border:3px solid var(--bg);box-shadow:0 0 0 1px var(--acc)}
  .rg input::-moz-range-thumb{width:18px;height:18px;border-radius:50%;background:var(--acc);border:3px solid var(--bg)}
  .tk{position:absolute;bottom:0;width:0;height:0;border-left:5px solid transparent;border-right:5px solid transparent;border-bottom:8px solid var(--c);transform:translateX(-5px)}
  .legend{display:flex;gap:16px;flex-wrap:wrap;font-size:13px;color:var(--mut);margin:4px 0 4px}
  .legend span::before{content:"";display:inline-block;margin-right:6px;border-left:5px solid transparent;border-right:5px solid transparent;border-bottom:8px solid var(--c)}
  .dv{display:grid;gap:6px;padding:12px 0 16px;border-bottom:1px solid var(--line)}
  .dv label{font-weight:600;font-size:15px}
  </style>
  <section class="ctl">
    <h2>Company profile</h2>
    <p class="mut small" style="margin:0">Drag a slider or type an exact value. Slider positions follow the spread of real companies, so the middle is a typical value.</p>
    <div class="legend"><span style="--c:var(--ok)">Median of survivors</span><span style="--c:var(--up)">Median of companies that later failed</span></div>
    <div class="dv"><label for="div">Industry division</label><select id="div"></select><div class="mut small" id="divNote"></div></div>
    <div id="sliders"></div>
  </section>
</div></main>

<style>
.th{background:var(--panel);border-block:1px solid var(--line)}
.th .wrap{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.2fr);gap:32px;align-items:center}
.th p{margin:8px 0 0}
.thc input{width:100%}
.nums{display:grid;grid-template-columns:repeat(auto-fit,minmax(9em,1fr));gap:12px;margin-top:14px}
.nums div{border-top:2px solid var(--ink);padding-top:6px}
.nums strong{display:block;font-family:Spectral,Georgia,serif;font-size:34px;font-weight:600;line-height:1.1;font-variant-numeric:tabular-nums}
.nums span{font-size:14px;color:var(--mut)}
.rg2{display:flex;gap:12px;align-items:center}
.rg2 label{font-weight:600;white-space:nowrap}
.rg2 output{font-variant-numeric:tabular-nums;font-weight:600;width:3.5em;text-align:right}
@media(max-width:760px){.th .wrap{grid-template-columns:minmax(0,1fr)}}
</style>
<section class="band th"><div class="wrap">
  <div>
    <h2>How strict should the screen be?</h2>
    <p class="mut">The flag line decides which scores count as "flag for review". Lower it to catch more failures at the cost of more false alarms. Figures are from held-out companies the model never saw.</p>
  </div>
  <div class="thc">
    <div class="rg2"><label for="th">Flag line</label><input id="th" type="range" min="0.2" max="0.8" step="0.01" value="0.5"><output id="thOut">0.50</output></div>
    <div class="nums">
      <div><strong id="mRecall"></strong><span>of failing company-years caught</span></div>
      <div><strong id="mPrec"></strong><span>of flags are real failures</span></div>
      <div><strong id="mFlag"></strong><span>of all company-years flagged</span></div>
    </div>
  </div>
</div></section>

<style>
.ab .wrap{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:40px}
.ab h2{margin-bottom:10px}
.ab p,.ab li{font-size:15px}
.ab ul{padding-left:20px;margin:0}
.scroll{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:15px}
th,td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:left}
th{font-weight:600;font-size:14px;color:var(--mut)}
td.n,th.n{text-align:right;font-variant-numeric:tabular-nums;white-space:nowrap}
tr.me td{font-weight:600}
.cite{grid-column:1/-1;border-top:1px solid var(--line);padding-top:18px;font-size:14px;color:var(--mut)}
@media(max-width:760px){.ab .wrap{grid-template-columns:minmax(0,1fr)}table{font-size:13px}th,td{padding:6px 4px}}
</style>
<section class="band ab"><div class="wrap">
  <div>
    <h2>How good is the model?</h2>
    <div class="scroll"><table>
      <thead><tr><th>Model</th><th class="n">ROC-AUC</th><th class="n">PR-AUC</th><th class="n">Recall</th></tr></thead>
      <tbody id="mt"></tbody>
    </table></div>
    <p class="mut" id="mtNote"></p>
  </div>
  <div>
    <h2>Reading the score responsibly</h2>
    <ul>
      <li>The score ranks risk; it is not a calibrated probability. Class weighting pushes all scores upward, so 60% does not mean a 60% chance of failure.</li>
      <li>Use it as a screening tool to prioritise reviews, not as a verdict. At the default line it catches about half of failing company-years and most flags are false alarms.</li>
      <li>Bars show this model's arithmetic, not cause and effect. Ratios overlap, so a single effect can look backwards (a higher debt ratio slightly lowers the score once long-term debt and market value are accounted for).</li>
      <li>Inputs outside the 1st to 99th percentile of training data are capped, exactly as in training.</li>
    </ul>
  </div>
  <p class="cite">Data: Lombardo et al. (2022), American bankruptcy dataset, cleaned in my DATA-500 project notebook; amounts in USD millions. Model: class-weighted logistic regression on 11 ratios plus industry division, trained on <span id="nTr"></span> company-years with whole companies held out for testing. AI use: Claude (Anthropic) generated the code for this application (the model export script and this HTML/JavaScript interface). The model, features and analysis come from my own project notebook. Individual project.</p>
</div></section>

<script>
{
const D = /*__DATA__*/null;
const $ = id => document.getElementById(id);
const F = D.features, byKey = Object.fromEntries(F.map(f => [f.key, f]));
const pct = v => (v * 100).toFixed(0) + "%";
const esc = s => String(s).replace(/[&<>"']/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[c]));

// Slider position (0-1000) <-> value, following training-set percentiles
const posToVal = (q, p) => { const x = p / 10, i = Math.min(99, Math.floor(x)); return q[i] + (q[i + 1] - q[i]) * (x - i); };
const valToPos = (q, v) => {
  if (v <= q[0]) return 0; if (v >= q[100]) return 1000;
  let lo = 0, hi = 100;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (q[m] <= v) lo = m; else hi = m; }
  const span = q[hi] - q[lo];
  return Math.round((lo + (span > 0 ? (v - q[lo]) / span : 0)) * 10);
};
const assets = lv => Math.expm1(lv);
const money = m => m >= 1000 ? "$" + (m / 1000).toFixed(1) + "B" : "$" + (m >= 10 ? m.toFixed(0) : m.toFixed(1)) + "M";
const show = (k, v) => k === "log_assets" ? money(assets(v)) : v.toFixed(2);
const toBox = (k, v) => k === "log_assets" ? assets(v).toFixed(1) : v.toFixed(3);
const fromBox = (k, x) => k === "log_assets" ? Math.log1p(Math.max(0, x)) : x;

const state = { vals: {}, div: "D", th: 0.5 };

// Build controls
$("div").innerHTML = D.divisions.map(d => `<option value="${esc(d.code)}">${esc(d.name)}</option>`).join("");
$("sliders").innerHTML = F.map(f => `
  <div class="sl">
    <div class="top"><label for="r_${f.key}">${esc(f.label)}</label>
      <input type="number" id="n_${f.key}" step="any" aria-label="${esc(f.label)} exact value${f.key === "log_assets" ? " in USD millions" : ""}"></div>
    <div class="hp">${esc(f.help)}</div>
    <div class="rg"><input type="range" id="r_${f.key}" min="0" max="1000" step="1">
      <span class="tk" style="--c:var(--ok);left:calc(11px + (100% - 22px) * ${valToPos(f.q, f.aliveMed) / 1000})"></span>
      <span class="tk" style="--c:var(--up);left:calc(11px + (100% - 22px) * ${valToPos(f.q, f.failedMed) / 1000})"></span></div>
  </div>`).join("");
$("ex").innerHTML = `<option value="-1">Choose an example…</option>` +
  D.examples.map((e, i) => `<option value="${i}">${esc(e.label)}</option>`).join("");

function setVal(k, v, from) {
  const f = byKey[k];
  v = Math.min(f.q[100], Math.max(f.q[0], v));   // same caps as training
  state.vals[k] = v;
  if (from !== "range") $("r_" + k).value = valToPos(f.q, v);
  if (from !== "box") $("n_" + k).value = toBox(k, v);
}
for (const f of F) {
  $("r_" + f.key).addEventListener("input", e => { setVal(f.key, posToVal(f.q, +e.target.value), "range"); $("ex").value = "-1"; $("exDesc").textContent = ""; update(); });
  $("n_" + f.key).addEventListener("change", e => { const x = parseFloat(e.target.value); if (isFinite(x)) { setVal(f.key, fromBox(f.key, x), "box"); setVal(f.key, state.vals[f.key]); update(); } });
}
$("div").addEventListener("change", e => { state.div = e.target.value; update(); });
$("th").addEventListener("input", e => { state.th = +e.target.value; update(); });

function loadDefault() {
  for (const f of F) setVal(f.key, f.q[50]);
  state.div = "D"; $("div").value = "D"; $("ex").value = "-1"; $("exDesc").textContent = "Starting point: the median company on every ratio, in manufacturing.";
  update();
}
$("reset").addEventListener("click", loadDefault);
$("ex").addEventListener("change", e => {
  const ex = D.examples[+e.target.value]; if (!ex) return;
  for (const f of F) setVal(f.key, ex.vals[f.key]);
  state.div = ex.div; $("div").value = ex.div; $("exDesc").textContent = ex.desc; update();
});

const pctile = p => { const q = D.scoreQ; let i = 0; while (i < q.length && q[i] <= p) i++; return Math.min(99, Math.round(i / (q.length - 1) * 100)); };

function update() {
  // Live scoring: same arithmetic as sklearn's scaled logistic regression
  const parts = F.map(f => ({ key: f.key, label: f.label, c: f.coef * (state.vals[f.key] - f.mean) / f.scale }));
  const dv = D.divisions.find(d => d.code === state.div);
  parts.push({ key: "division", label: "Industry: " + dv.name, c: dv.eff });
  const logit = D.base + parts.reduce((s, p) => s + p.c, 0);
  const p = 1 / (1 + Math.exp(-logit));
  const flag = p >= state.th;

  $("score").textContent = pct(p); $("miniScore").textContent = pct(p);
  for (const el of [$("chip"), $("miniChip")]) { el.textContent = flag ? "Flag for review" : "Below flag line"; el.className = "chip " + (flag ? "hi" : "lo"); }
  $("dot").style.left = (p * 100) + "%";
  $("thMark").style.left = (state.th * 100) + "%";
  $("thLabel").textContent = "flag line " + state.th.toFixed(2);
  $("pctl").textContent = `Higher than ${pctile(p)}% of company-years in the test set.`;
  const v = state.vals, z = 1.2 * v.wc_to_assets + 1.4 * v.re_to_assets + 3.3 * v.ebit_to_assets + 0.6 * v.mv_to_liabilities + 1.0 * v.sales_to_assets;
  $("altman").textContent = `Altman Z-score for comparison: ${z.toFixed(2)} (${z < 1.81 ? "distress zone" : z < 2.99 ? "grey zone" : "safe zone"}).`;
  $("divNote").textContent = `${(dv.rate * 100).toFixed(1)}% of companies in this division eventually failed.`;

  // Explanation bars
  parts.sort((a, b) => Math.abs(b.c) - Math.abs(a.c));
  const mx = Math.max(0.5, ...parts.map(q => Math.abs(q.c)));
  $("bars").innerHTML = parts.map(q => {
    const w = Math.abs(q.c) / mx * 50, up = q.c > 0;
    return `<div class="br"><span class="nm" title="${esc(q.label)}">${esc(q.label)}</span>
      <span class="tr"><span style="${up ? "left:50%" : "left:" + (50 - w) + "%"};width:${w}%;background:var(${up ? "--up" : "--ok"})"></span></span>
      <span class="v">×${Math.exp(q.c).toFixed(2)}</span></div>`;
  }).join("");

  // Text summary
  const desc = q => q.key === "division" ? `being in ${dv.name}` :
    `${byKey[q.key].label.toLowerCase()} of ${show(q.key, v[q.key])} (survivors' median ${show(q.key, byKey[q.key].aliveMed)})`;
  const ups = parts.filter(q => q.c > 0.05).slice(0, 3), dns = parts.filter(q => q.c < -0.05).slice(0, 2);
  const list = a => a.map(desc).join(a.length > 2 ? "; " : " and ");
  $("summary").textContent = `The model ${flag ? "flags this company for review" : "does not flag this company"}: its score of ${pct(p)} is ${flag ? "at or above" : "below"} the ${state.th.toFixed(2)} flag line. ` +
    (ups.length ? `Pushing risk up: ${list(ups)}. ` : "No ratio pushes risk up noticeably. ") +
    (dns.length ? `Holding risk down: ${list(dns)}.` : "Nothing is holding risk down noticeably.");

  // Threshold trade-off on the test set
  const t = D.thresholds.reduce((b, r) => Math.abs(r.t - state.th) < Math.abs(b.t - state.th) ? r : b);
  $("thOut").textContent = state.th.toFixed(2);
  $("mRecall").textContent = pct(t.recall); $("mPrec").textContent = pct(t.precision); $("mFlag").textContent = pct(t.flagged);
}

$("mt").innerHTML = D.metrics.map(m => `<tr class="${m.model.includes("this app") ? "me" : ""}"><td>${esc(m.model)}</td><td class="n">${m.auc.toFixed(3)}</td><td class="n">${m.pr.toFixed(3)}</td><td class="n">${pct(m.recall)}</td></tr>`).join("");
$("mtNote").textContent = `Measured on ${D.nTest.toLocaleString()} company-years from ${D.nTestCompanies.toLocaleString()} companies held out of training; ${(D.testRate * 100).toFixed(1)}% of them belong to companies that failed. Recall uses Z < 1.81 for Altman and the 0.50 line for the model.`;
$("nTr").textContent = D.nTrain.toLocaleString();

loadDefault();
const ex0 = D.examples.findIndex(e => e.label.startsWith("Failed company, final"));
if (ex0 >= 0) { $("ex").value = String(ex0); $("ex").dispatchEvent(new Event("change")); }
}
</script>
</body>
</html>
'''


# ---------------------------------------------------------------------------
# 1. Data and features (same as the notebook)
# ---------------------------------------------------------------------------
def safe_div(a, b):
    return a / b.replace(0, np.nan)


def add_ratios(df):
    f = pd.DataFrame(index=df.index)
    f["wc_to_assets"] = safe_div(df.current_assets - df.current_liabilities, df.total_assets)
    f["re_to_assets"] = safe_div(df.retained_earnings, df.total_assets)
    f["ebit_to_assets"] = safe_div(df.ebit, df.total_assets)
    f["mv_to_liabilities"] = safe_div(df.market_value, df.total_liabilities)
    f["sales_to_assets"] = safe_div(df.total_revenue, df.total_assets)
    f["roa"] = safe_div(df.net_income, df.total_assets)
    f["debt_ratio"] = safe_div(df.total_liabilities, df.total_assets)
    f["ltd_to_assets"] = safe_div(df.long_term_debt, df.total_assets)
    f["current_ratio"] = safe_div(df.current_assets, df.current_liabilities)
    f["gross_margin"] = safe_div(df.gross_profit, df.total_revenue)
    f["log_assets"] = np.log1p(df.total_assets)
    f = f.replace([np.inf, -np.inf], np.nan)
    return pd.concat([df, f], axis=1)


def winsor_bounds(frame, cols, lo=0.01, hi=0.99):
    return {c: (float(frame[c].quantile(lo)), float(frame[c].quantile(hi))) for c in cols}


def apply_winsor(frame, bounds):
    out = frame.copy()
    for c, (lo, hi) in bounds.items():
        out[c] = out[c].clip(lo, hi)
    return out


NUM_FEATURES = ["wc_to_assets", "re_to_assets", "ebit_to_assets", "mv_to_liabilities",
                "sales_to_assets", "roa", "debt_ratio", "ltd_to_assets", "current_ratio",
                "gross_margin", "log_assets"]
CAT_FEATURES = ["division"]
FEATURES = NUM_FEATURES + CAT_FEATURES

df = add_ratios(pd.read_csv(DATA_PATH))
df["altman_z"] = (1.2 * df.wc_to_assets + 1.4 * df.re_to_assets + 3.3 * df.ebit_to_assets
                  + 0.6 * df.mv_to_liabilities + 1.0 * df.sales_to_assets)

# ---------------------------------------------------------------------------
# 2. Same company-grouped split and model as the notebook
# ---------------------------------------------------------------------------
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
train_idx, test_idx = next(sgkf.split(df, df.failed, groups=df.company))
train, test = df.iloc[train_idx].copy(), df.iloc[test_idx].copy()
assert set(train.company).isdisjoint(test.company)

BOUNDS = winsor_bounds(train, [c for c in NUM_FEATURES if c != "log_assets"])
X_train, X_test = apply_winsor(train[FEATURES], BOUNDS), apply_winsor(test[FEATURES], BOUNDS)
y_train, y_test = train.failed.values, test.failed.values

prep = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), NUM_FEATURES),
    ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_FEATURES)])
model = Pipeline([("prep", prep),
                  ("model", LogisticRegression(class_weight="balanced", max_iter=2000))])
model.fit(X_train, y_train)

test_prob = model.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_test, test_prob)
print(f"Test ROC-AUC: {auc:.3f} | PR-AUC: {average_precision_score(y_test, test_prob):.3f} "
      f"| recall@0.5: {recall_score(y_test, test_prob >= 0.5):.3f}")

# ---------------------------------------------------------------------------
# 3. Export everything the web page needs
# ---------------------------------------------------------------------------
scaler = model.named_steps["prep"].named_transformers_["num"].named_steps["scale"]
lr = model.named_steps["model"]
names = model.named_steps["prep"].get_feature_names_out()
coef = pd.Series(lr.coef_[0], index=names)

# Division effects, centred on the training-set average so 0 = "average industry"
div_codes = list(model.named_steps["prep"].named_transformers_["cat"].categories_[0])
div_coef = {d: float(coef[f"cat__division_{d}"]) for d in div_codes}
div_share = train.division.value_counts(normalize=True)
div_avg = sum(div_coef[d] * div_share.get(d, 0) for d in div_codes)
base_logit = float(lr.intercept_[0]) + div_avg

Xw_train = X_train[NUM_FEATURES]
features = []
for i, c in enumerate(NUM_FEATURES):
    q = np.quantile(Xw_train[c], np.linspace(0, 1, 101))
    features.append({
        "key": c, "label": LABELS[c][0], "help": LABELS[c][1],
        "q": [round(float(v), 5) for v in q],
        "mean": float(scaler.mean_[i]), "scale": float(scaler.scale_[i]),
        "coef": float(coef[f"num__{c}"]),
        "aliveMed": float(Xw_train.loc[y_train == 0, c].median()),
        "failedMed": float(Xw_train.loc[y_train == 1, c].median()),
    })

divisions = [{"code": d, "name": DIVISIONS[d], "eff": div_coef[d] - div_avg,
              "rate": float(df[df.division == d].groupby("company").failed.first().mean())}
             for d in div_codes]


def js_score(vals, div):
    """Same arithmetic the page uses - checked against sklearn below."""
    z = sum(f["coef"] * (vals[f["key"]] - f["mean"]) / f["scale"] for f in features)
    z += base_logit + next(d["eff"] for d in divisions if d["code"] == div)
    return 1 / (1 + np.exp(-z))


# Worked examples: real test-set records (companies the model never trained on),
# each chosen as the record closest to the median profile of its group.
Xs_test = (X_test[NUM_FEATURES] - scaler.mean_) / scaler.scale_
groups = {
    "Typical survivor": (y_test == 0) & (test_prob < 0.5),
    "Failed company, 5 years before its last report": (y_test == 1) & (test.years_to_last.values == 5),
    "Failed company, final reported year": (y_test == 1) & (test.years_to_last.values == 0) & (test_prob >= 0.5),
    "False alarm: survivor the model flags": (y_test == 0) & (test_prob >= 0.5),
    "Missed: failed company the model passes": (y_test == 1) & (test.years_to_last.values == 0) & (test_prob < 0.5),
}
examples = []
for label, mask in groups.items():
    sub = Xs_test[mask]
    pos = (sub - sub.median()).pow(2).sum(axis=1).idxmin()
    row = test.loc[pos]
    vals = {c: float(X_test.loc[pos, c]) for c in NUM_FEATURES}
    p = js_score(vals, row.division)
    assert abs(p - model.predict_proba(X_test.loc[[pos]])[0, 1]) < 1e-9   # page math == sklearn
    outcome = "failed" if row.failed else "alive"
    examples.append({"label": label, "vals": vals, "div": row.division,
                     "desc": f"{row.company}, {DIVISIONS[row.division]}, fiscal {int(row.fyear)}; "
                             f"eventual status: {outcome}"})

# Test-set score distribution and how the flag threshold trades recall for precision
score_q = [round(float(v), 5) for v in np.quantile(test_prob, np.linspace(0, 1, 201))]
thresholds = []
for t in np.round(np.arange(0.20, 0.81, 0.01), 2):
    pred = test_prob >= t
    thresholds.append({"t": float(t), "recall": float(recall_score(y_test, pred)),
                       "precision": float(precision_score(y_test, pred, zero_division=0)),
                       "flagged": float(pred.mean())})

z_test = test.altman_z.clip(-50, 50)
metrics = [
    {"model": "Baseline (always alive)", "auc": 0.5, "pr": float(y_test.mean()), "recall": 0.0},
    {"model": "Altman Z-score (Z < 1.81)", "auc": float(roc_auc_score(y_test, -z_test)),
     "pr": float(average_precision_score(y_test, -z_test)),
     "recall": float(recall_score(y_test, test.altman_z < 1.81))},
    {"model": "Logistic regression (this app)", "auc": float(auc),
     "pr": float(average_precision_score(y_test, test_prob)),
     "recall": float(recall_score(y_test, test_prob >= 0.5))},
]

DATA = {"features": features, "divisions": divisions, "base": base_logit,
        "examples": examples, "scoreQ": score_q, "thresholds": thresholds, "metrics": metrics,
        "nTrain": int(len(train)), "nTest": int(len(test)),
        "nTestCompanies": int(test.company.nunique()), "testRate": float(y_test.mean())}

html = HTML_TEMPLATE.replace("/*__DATA__*/null", json.dumps(DATA, separators=(",", ":")))
OUT_PATH.write_text(html, encoding="utf-8")
print(f"Wrote {OUT_PATH.name} ({OUT_PATH.stat().st_size / 1024:.0f} KB)")
