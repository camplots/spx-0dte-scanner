#!/usr/bin/env python3
"""
SPX 0DTE Scanner – refined visual design.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict
from scipy.optimize import minimize
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, HTMLResponse
import io
import json
import sqlite3
from pathlib import Path

app = FastAPI(title="SPX 0DTE Opportunity Scanner")

DB_PATH = Path("/tmp/scanner.db")

DEFAULT_WEIGHTS = {
    "gamma_per_dollar": 35.0,
    "residual": 10.0,
    "expected_return": 25.0,
    "direction": 10.0,
    "min_expected_return": 0.05,
}

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""CREATE TABLE IF NOT EXISTS opportunities (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts TEXT, symbol TEXT, side TEXT, strike REAL, mid REAL,
        score REAL, take_profit REAL, est_prob REAL, expected_return REAL,
        features TEXT, status TEXT DEFAULT 'open',
        realized_return REAL DEFAULT NULL, outcome TEXT DEFAULT NULL
    )""")
    c.execute("""CREATE TABLE IF NOT EXISTS weights (key TEXT PRIMARY KEY, value REAL)""")
    conn.commit()
    conn.close()
    conn = sqlite3.connect(DB_PATH)
    if conn.execute("SELECT COUNT(*) FROM weights").fetchone()[0] == 0:
        for k, v in DEFAULT_WEIGHTS.items():
            conn.execute("INSERT INTO weights (key, value) VALUES (?, ?)", (k, float(v)))
        conn.commit()
    conn.close()

init_db()

def get_weights():
    conn = sqlite3.connect(DB_PATH)
    w = dict(conn.execute("SELECT key, value FROM weights").fetchall())
    conn.close()
    return {**DEFAULT_WEIGHTS, **w}

def log_opportunity(opp, features):
    try:
        conn = sqlite3.connect(DB_PATH)
        conn.execute("""INSERT INTO opportunities
            (ts, symbol, side, strike, mid, score, take_profit, est_prob, expected_return, features, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open')""",
            (opp.get("ts"), opp.get("symbol"), opp.get("side"), opp.get("strike"),
             opp.get("mid"), opp.get("score"), opp.get("take_profit"),
             opp.get("est_prob"), opp.get("expected_return"), json.dumps(features)))
        conn.commit()
        conn.close()
    except Exception:
        pass

def evaluate_open_recommendations(current_spot):
    try:
        conn = sqlite3.connect(DB_PATH)
        open_opps = pd.read_sql("SELECT * FROM opportunities WHERE status='open' AND outcome IS NULL", conn)
        evaluated = 0
        for _, opp in open_opps.iterrows():
            entry = float(opp["mid"])
            strike = float(opp["strike"])
            side = opp["side"]
            move_frac = (current_spot - strike) / max(current_spot, 1)
            if side == "call":
                approx = entry * (1 + max(-0.5, min(2.5, move_frac * 15)))
            else:
                approx = entry * (1 + max(-0.5, min(2.5, -move_frac * 15)))
            realized = (approx - entry) / entry if entry > 0 else 0
            outcome = "positive" if realized > 0.15 else ("negative" if realized < -0.25 else "neutral")
            conn.execute("""UPDATE opportunities
                SET status='closed', realized_return=?, outcome=?
                WHERE id=? AND status='open' AND outcome IS NULL""",
                         (round(realized, 3), outcome, int(opp["id"])))
            evaluated += 1
        conn.commit()
        conn.close()
        return evaluated
    except Exception:
        return 0

def update_weights_from_outcomes():
    try:
        conn = sqlite3.connect(DB_PATH)
        df = pd.read_sql("SELECT * FROM opportunities WHERE status='closed' AND outcome IS NOT NULL AND realized_return IS NOT NULL", conn)
        conn.close()
        if len(df) < 5:
            return {"status": "not_enough_data", "n": len(df)}
        pos = df[df["realized_return"] > 0.1]
        neg = df[df["realized_return"] < -0.1]
        weights = get_weights()
        if len(pos) > len(neg):
            weights["min_expected_return"] = min(weights.get("min_expected_return", 0.05) + 0.008, 0.15)
            weights["expected_return"] = min(weights["expected_return"] * 1.06, 40)
        else:
            weights["min_expected_return"] = min(weights.get("min_expected_return", 0.05) + 0.01, 0.18)
        conn = sqlite3.connect(DB_PATH)
        for k, v in weights.items():
            conn.execute("INSERT OR REPLACE INTO weights (key, value) VALUES (?, ?)", (k, float(v)))
        conn.commit()
        conn.close()
        return {"status": "updated", "positive": len(pos), "negative": len(neg), "weights": weights}
    except Exception as e:
        return {"status": "error", "detail": str(e)}

def get_tracker_data():
    try:
        conn = sqlite3.connect(DB_PATH)
        open_df = pd.read_sql("SELECT * FROM opportunities WHERE status='open' ORDER BY id DESC LIMIT 20", conn)
        closed_df = pd.read_sql("SELECT * FROM opportunities WHERE status='closed' ORDER BY id DESC LIMIT 30", conn)
        conn.close()
        weights = get_weights()
        closed_realized = closed_df["realized_return"].dropna() if not closed_df.empty else pd.Series()
        summary = {
            "open_count": len(open_df),
            "closed_count": len(closed_df),
            "positive": int((closed_df["outcome"] == "positive").sum()) if not closed_df.empty else 0,
            "negative": int((closed_df["outcome"] == "negative").sum()) if not closed_df.empty else 0,
            "avg_realized": round(float(closed_realized.mean()), 3) if len(closed_realized) else None,
            "min_expected_return": weights.get("min_expected_return", 0.05),
        }
        return {
            "summary": summary,
            "weights": weights,
            "open": open_df[["symbol", "side", "strike", "mid", "take_profit", "expected_return", "ts"]].to_dict(orient="records") if not open_df.empty else [],
            "closed": closed_df[["symbol", "side", "mid", "realized_return", "outcome", "ts"]].to_dict(orient="records") if not closed_df.empty else [],
        }
    except Exception:
        return {"summary": {}, "open": [], "closed": [], "weights": get_weights()}

def get_atm_iv(chain, spot):
    if chain.empty or "iv" not in chain.columns:
        return 0.16
    chain = chain.copy()
    chain["dist"] = abs(chain["strike"] - spot)
    nearest = chain.nsmallest(4, "dist")
    ivs = nearest["iv"].dropna()
    return float(ivs.median()) if len(ivs) else 0.16

def compute_features(bars, chain, spot):
    feats = {
        "expected_move_30m": 0.007, "atm_iv": 0.16,
        "ret_5m": 0.0, "ret_15m": 0.0, "ret_30m": 0.0,
        "range_30m": 0.0, "momentum_slope": 0.0,
        "iv_skew": 0.0, "put_call_mid_ratio": 1.0,
        "cheap_otm_count": 0, "near_atm_count": 0
    }
    if bars is not None and len(bars) >= 5:
        closes = bars["close"].astype(float)
        last = closes.iloc[-1]
        for h in [5, 15, 30]:
            if len(closes) > h:
                feats[f"ret_{h}m"] = float(last / closes.iloc[-h-1] - 1)
        if len(closes) >= 30:
            recent = closes.iloc[-30:]
            feats["range_30m"] = float((recent.max() - recent.min()) / last)
            if len(closes) >= 15:
                y = closes.iloc[-15:].values
                x = np.arange(len(y))
                feats["momentum_slope"] = float(np.polyfit(x, y, 1)[0] / last)
    atm_iv = get_atm_iv(chain, spot)
    feats["atm_iv"] = atm_iv
    T = 90 / (365.25 * 24 * 60)
    em = max(atm_iv * np.sqrt(T), 0.007)
    feats["expected_move_30m"] = float(em)
    if not chain.empty and "right" in chain.columns and "mid" in chain.columns:
        calls = chain[chain["right"] == "call"]
        puts = chain[chain["right"] == "put"]
        if len(calls) and len(puts):
            call_mid = calls["mid"].median()
            put_mid = puts["mid"].median()
            if put_mid > 0:
                feats["put_call_mid_ratio"] = float(call_mid / put_mid)
        cheap = chain[(chain["mid"] < 0.5) & (abs(chain["strike"] - spot) / spot > 0.005)]
        feats["cheap_otm_count"] = int(len(cheap))
        near = chain[abs(chain["strike"] - spot) / spot < 0.008]
        feats["near_atm_count"] = int(len(near))
        if "iv" in chain.columns:
            otm_calls = calls[calls["strike"] > spot * 1.005]
            otm_puts = puts[puts["strike"] < spot * 0.995]
            if len(otm_calls) and len(otm_puts):
                feats["iv_skew"] = float(otm_puts["iv"].median() - otm_calls["iv"].median())
    return feats

def estimate_ev(row, spot, expected_move, direction_score, recent_range=0.005):
    mid = max(float(row["mid"]), 0.05)
    strike = float(row["strike"])
    dist = abs(strike - spot) / max(spot, 1)
    residual = float(row.get("iv_residual", 0) or 0)
    em = max(expected_move, 0.007)
    moneyness = dist / em
    if moneyness < 1.2:
        base = 0.38
    elif moneyness < 2.2:
        base = 0.28
    elif moneyness < 3.2:
        base = 0.18
    else:
        base = 0.10
    if residual < -0.01:
        base *= 1.12
    if (row["right"] == "call" and direction_score > 0.3) or (row["right"] == "put" and direction_score < -0.3):
        base *= 1.08
    prob = float(np.clip(base, 0.08, 0.55))
    if mid < 0.35:
        base_mult = 2.4
    elif mid < 0.7:
        base_mult = 1.9
    elif mid < 1.3:
        base_mult = 1.55
    else:
        base_mult = 1.35
    recent_range = float(recent_range)
    if recent_range < 0.004:
        base_mult *= 0.75
    elif recent_range < 0.008:
        base_mult *= 0.88
    if mid < 0.4:
        base_mult = min(base_mult, 2.1)
    tp = round(mid * base_mult, 2)
    residual_val = mid * 0.40
    exp_payoff = prob * tp + (1 - prob) * residual_val
    exp_ret = (exp_payoff - mid) / mid
    if moneyness < 1.0:
        duration = 15
    elif moneyness < 1.8:
        duration = 25
    elif moneyness < 2.5:
        duration = 40
    else:
        duration = 60
    if mid < 0.3:
        duration = min(duration, 20)
    return {"take_profit": tp, "est_prob": round(prob, 3), "expected_return": round(exp_ret, 3), "duration_min": duration}

def generate_delta_neutral_combos(chain, spot, recent_range, max_combos=4):
    """Long-only unbalanced straddles/strangles with near-zero net delta.
    Profits from small moves or temporary vol spikes. No short legs."""
    if chain.empty or "delta" not in chain.columns:
        return []
    calls = chain[(chain["right"] == "call") & (chain["mid"].between(0.08, 2.5)) & (chain["delta"].abs().between(0.08, 0.50))].copy()
    puts = chain[(chain["right"] == "put") & (chain["mid"].between(0.08, 2.5)) & (chain["delta"].abs().between(0.08, 0.50))].copy()
    if calls.empty or puts.empty:
        return []
    combos = []
    for _, c in calls.iterrows():
        for _, p in puts.iterrows():
            strike_diff = abs(c["strike"] - p["strike"])
            if strike_diff > spot * 0.025:
                continue
            for call_qty in [1, 2]:
                for put_qty in [1, 2]:
                    net_delta = call_qty * float(c["delta"]) + put_qty * float(p["delta"])
                    if abs(net_delta) > 0.15:
                        continue
                    total_mid = call_qty * float(c["mid"]) + put_qty * float(p["mid"])
                    if total_mid > 4.0 or total_mid < 0.3:
                        continue
                    tp_mult = 1.22 if recent_range < 0.005 else 1.32
                    target = total_mid * tp_mult
                    structure = "straddle" if strike_diff < spot * 0.004 else "strangle"
                    value_score = (1.2 / max(float(c["mid"]), 0.08) + 1.2 / max(float(p["mid"]), 0.08)) - abs(net_delta) * 1.5
                    combos.append({
                        "type": structure,
                        "call_strike": float(c["strike"]),
                        "put_strike": float(p["strike"]),
                        "call_qty": call_qty,
                        "put_qty": put_qty,
                        "total_mid": round(total_mid, 2),
                        "take_profit": round(target, 2),
                        "net_delta": round(net_delta, 3),
                        "score": round(value_score, 2),
                        "label": f"{int(c['strike'])}C x{call_qty} / {int(p['strike'])}P x{put_qty}"
                    })
    combos.sort(key=lambda x: -x["score"])
    return combos[:max_combos]

def score_and_filter(chain, direction_score, spot, expected_move, weights, recent_range=0.005):
    required = ["mid", "delta", "gamma", "right", "strike"]
    for col in required:
        if col not in chain.columns:
            return pd.DataFrame(), pd.DataFrame()
    df = chain[
        (chain["mid"].between(0.08, 3.0)) &
        (chain["delta"].abs().between(0.08, 0.55))
    ].copy()
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()
    extras = df.apply(lambda r: estimate_ev(r, spot, expected_move, direction_score, recent_range), axis=1, result_type="expand")
    df = pd.concat([df, extras], axis=1)
    min_er = weights.get("min_expected_return", 0.05)
    df = df[df["expected_return"] >= min_er]
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()
    df["g_per_d"] = df["gamma"] / (df["mid"] + 1e-8)
    df["res_boost"] = -df["iv_residual"].fillna(0) * weights["residual"] if "iv_residual" in df.columns else 0
    df["score"] = df["g_per_d"] * weights["gamma_per_dollar"] + df["res_boost"] + df["expected_return"] * weights["expected_return"]
    calls = df[df["right"] == "call"].copy()
    puts = df[df["right"] == "put"].copy()
    if not calls.empty:
        calls["score"] += max(direction_score, 0) * weights["direction"]
        calls = calls.sort_values("score", ascending=False).head(6)
    if not puts.empty:
        puts["score"] += max(-direction_score, 0) * weights["direction"]
        puts = puts.sort_values("score", ascending=False).head(6)
    return calls, puts

def run_pipeline(chain, bars, spot, timestamp):
    weights = get_weights()
    feats = compute_features(bars, chain, spot)
    dir_score = feats.get("ret_5m", 0)*40 + feats.get("ret_15m", 0)*70 + feats.get("ret_30m", 0)*40
    feats["direction_score"] = float(np.clip(dir_score, -3, 3))
    em = feats["expected_move_30m"]
    if "iv" in chain.columns:
        chain = chain.copy()
        chain["iv_residual"] = chain["iv"] - feats["atm_iv"]
    n_eval = evaluate_open_recommendations(spot)
    calls, puts = score_and_filter(chain, feats["direction_score"], spot, em, weights, feats.get("range_30m", 0.005))
    for _, r in pd.concat([calls, puts]).iterrows():
        log_opportunity({
            "ts": str(timestamp), "symbol": str(r.get("symbol", "")), "side": r["right"],
            "strike": float(r["strike"]), "mid": float(r["mid"]), "score": float(r["score"]),
            "take_profit": float(r["take_profit"]), "est_prob": float(r["est_prob"]),
            "expected_return": float(r["expected_return"]),
            "duration_min": int(r.get("duration_min", 30))
        }, feats)
    cols = ["symbol", "strike", "right", "mid", "delta", "score", "take_profit", "est_prob", "expected_return", "duration_min"]
    combos = generate_delta_neutral_combos(chain, spot, feats.get("range_30m", 0.005))
    return {
        "spot": float(spot),
        "features": feats,
        "weights": weights,
        "evaluated_previous": n_eval,
        "long_calls": calls[cols].to_dict(orient="records") if not calls.empty else [],
        "long_puts": puts[cols].to_dict(orient="records") if not puts.empty else [],
        "delta_neutral": combos,
    }

HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1">
    <title>0DTE Scanner</title>
    <style>
        :root {
            --bg: #05070d;
            --card: #0f1420;
            --border: #1e2636;
            --green: #22c55e;
            --red: #f43f5e;
            --blue: #60a5fa;
            --purple: #a78bfa;
            --muted: #8b95a8;
        }
        body { font-family: system-ui, -apple-system, BlinkMacSystemFont, sans-serif; background: var(--bg); color: #f1f5f9; margin: 0; padding: 18px; }
        h1 { font-size: 1.6rem; font-weight: 700; letter-spacing: -0.02em; margin: 0 0 4px; }
        .sub { color: var(--muted); font-size: 0.82rem; margin-bottom: 18px; }
        .upload { background: var(--card); border: 1px dashed var(--border); border-radius: 18px; padding: 16px; margin-bottom: 14px; }
        input[type=file] { width: 100%; margin: 6px 0; color: var(--muted); font-size: 0.85rem; }
        button { width: 100%; padding: 15px; background: linear-gradient(180deg, #22c55e, #16a34a); color: white; border: none; border-radius: 14px; font-weight: 600; font-size: 1rem; box-shadow: 0 2px 8px rgba(34,197,94,0.25); }
        button:active { transform: translateY(1px); }
        .scale { background: var(--card); border-radius: 18px; padding: 18px; margin: 14px 0; position: relative; height: 100px; border: 1px solid var(--border); }
        .spot { position: absolute; left: 50%; top: 0; bottom: 0; width: 2px; background: var(--blue); }
        .spot-label { position: absolute; left: 50%; top: 8px; transform: translateX(-50%); font-size: 0.72rem; color: var(--blue); font-weight: 600; }
        .em-band { position: absolute; top: 32px; height: 42px; background: rgba(96,165,250,0.12); border-radius: 8px; }
        .dot { position: absolute; top: 46px; width: 11px; height: 11px; border-radius: 50%; transform: translateX(-50%); box-shadow: 0 0 10px currentColor; }
        .dot.call { background: var(--green); color: var(--green); }
        .dot.put { background: var(--red); color: var(--red); }
        .card { background: var(--card); border-radius: 16px; padding: 15px; margin: 10px 0; border: 1px solid var(--border); }
        .card.call { border-left: 5px solid var(--green); }
        .card.put { border-left: 5px solid var(--red); }
        .label { font-weight: 700; font-size: 1.08rem; }
        .tp { color: var(--green); font-weight: 700; }
        .er { color: var(--blue); font-weight: 500; }
        .bar { height: 7px; background: #1e2636; border-radius: 4px; margin-top: 8px; overflow: hidden; }
        .fill { height: 100%; background: linear-gradient(90deg, #3b82f6, #60a5fa); border-radius: 4px; }
        .feat { background: var(--card); border-radius: 16px; padding: 14px; margin: 10px 0; border: 1px solid var(--border); }
        .row { display: flex; justify-content: space-between; font-size: 0.84rem; color: var(--muted); margin: 5px 0; }
        .val { color: #f1f5f9; font-weight: 500; }
        .bias { height: 9px; background: #1e2636; border-radius: 5px; margin: 8px 0; overflow: hidden; }
        .bias-up { background: linear-gradient(90deg, #22c55e, #4ade80); height: 100%; border-radius: 5px; }
        .bias-down { background: linear-gradient(90deg, #f43f5e, #fb7185); height: 100%; border-radius: 5px; }
        #status { text-align: center; color: var(--muted); margin: 10px 0; font-size: 0.85rem; }
        .summary { background: var(--card); border-radius: 16px; padding: 14px; font-size: 0.86rem; border: 1px solid var(--border); }
        h2 { font-size: 1.1rem; margin: 22px 0 10px; color: #93c5fd; font-weight: 600; }
    </style>
</head>
<body>
    <h1>0DTE Scanner</h1>
    <div class="sub">Long-only · range-aware targets</div>
    <div class="upload">
        <form id="scanForm">
            <input type="file" name="chain_file" accept=".csv" required>
            <input type="file" name="bars_file" accept=".csv" required>
            <button type="submit">Scan Chain</button>
        </form>
    </div>
    <div id="status">Upload chain + bars</div>
    <div class="scale" id="scale">
        <div class="spot-label" id="spotLabel">—</div>
        <div class="spot"></div>
        <div class="em-band" id="emBand"></div>
    </div>
    <div id="features"></div>
    <div id="results"></div>
    <h2>Tracker</h2>
    <div id="summary" class="summary"></div>
    <div id="openList"></div>
    <div id="closedList"></div>
    <button onclick="doLearn()" style="margin-top:12px;">Update Learning</button>
    <div id="learn" style="font-size:0.75rem;color:#8b95a8;margin-top:6px;"></div>
    <script>
        function renderScale(spot, em, recs) {
            document.getElementById("spotLabel").textContent = spot.toFixed(1);
            const band = document.getElementById("emBand");
            const w = Math.min(70, Math.max(18, em * 9000));
            band.style.left = `calc(50% - ${w/2}%)`;
            band.style.width = w + "%";
            document.querySelectorAll(".dot").forEach(d => d.remove());
            const scale = document.getElementById("scale");
            recs.forEach(item => {
                if (!item.strike) return;
                const off = ((item.strike - spot) / spot) * 1600;
                const clamped = Math.max(-40, Math.min(40, off));
                const dot = document.createElement("div");
                dot.className = "dot " + (item.right || "");
                dot.style.left = `calc(50% + ${clamped}%)`;
                scale.appendChild(dot);
            });
        }
        async function loadTracker() {
            try {
                const r = await fetch("/tracker");
                const d = await r.json();
                const s = d.summary || {};
                document.getElementById("summary").innerHTML = `Open ${s.open_count||0} · Closed ${s.closed_count||0}<br>Positive ${s.positive||0} · Negative ${s.negative||0}<br>Avg realized ${s.avg_realized != null ? (s.avg_realized*100).toFixed(1)+"%" : "—"}`;
                const openEl = document.getElementById("openList");
                openEl.innerHTML = "";
                (d.open || []).forEach(o => {
                    const div = document.createElement("div");
                    div.className = "card " + (o.side || "");
                    const lab = (o.strike || "") + " " + (o.side ? o.side.charAt(0).toUpperCase()+o.side.slice(1) : "");
                    div.innerHTML = `<div class="label">${lab}</div>$${o.mid} → <span class="tp">$${o.take_profit}</span>`;
                    openEl.appendChild(div);
                });
                if (!(d.open||[]).length) openEl.innerHTML = '<div class="card">No open recommendations</div>';
                const closedEl = document.getElementById("closedList");
                closedEl.innerHTML = "";
                (d.closed || []).slice(0,8).forEach(c => {
                    const div = document.createElement("div");
                    div.className = "card";
                    div.innerHTML = `${c.symbol || ""} · ${c.outcome || "—"} · ${(c.realized_return*100||0).toFixed(0)}%`;
                    closedEl.appendChild(div);
                });
            } catch(e) {}
        }
        document.getElementById("scanForm").onsubmit = async e => {
            e.preventDefault();
            document.getElementById("status").textContent = "Scanning...";
            const res = await fetch("/scan", {method:"POST", body:new FormData(e.target)});
            const data = await res.json();
            const spot = data.spot || 0;
            const em = data.features?.expected_move_30m || 0.007;
            document.getElementById("status").textContent = "Spot " + spot.toFixed(1);
            const all = [...(data.long_calls||[]), ...(data.long_puts||[])];
            renderScale(spot, em, all);
            const f = data.features || {};
            const dir = f.direction_score || 0;
            const biasW = Math.min(100, Math.abs(dir)*35);
            const biasCls = dir >= 0 ? "bias-up" : "bias-down";
            document.getElementById("features").innerHTML = `<div class="feat"><div class="row"><span>Directional lean</span><span class="val">${dir>=0?"↑":"↓"} ${Math.abs(dir).toFixed(2)}</span></div><div class="bias"><div class="${biasCls}" style="width:${biasW}%"></div></div><div class="row"><span>ATM IV</span><span class="val">${((f.atm_iv||0)*100).toFixed(1)}%</span></div><div class="row"><span>Expected move</span><span class="val">${((f.expected_move_30m||0)*100).toFixed(2)}%</span></div><div class="row"><span>30m range</span><span class="val">${((f.range_30m||0)*100).toFixed(2)}%</span></div></div>`;
            const resEl = document.getElementById("results");
            resEl.innerHTML = "";
            if (!all.length) resEl.innerHTML = '<div class="card">No positive-expectancy setups</div>';
            else all.forEach(item => {
                const div = document.createElement("div");
                div.className = "card " + (item.right || "");
                const label = (item.strike||"") + " " + ((item.right||"").charAt(0).toUpperCase() + (item.right||"").slice(1));
                const erPct = Math.min(100, (item.expected_return||0)*180);
                div.innerHTML = `<div class="label">${label}</div>$${item.mid} → <span class="tp">$${item.take_profit}</span><br><span class="er">Exp ${(item.expected_return*100).toFixed(0)}%</span> · ${item.duration_min||30} min<div class="bar"><div class="fill" style="width:${erPct}%"></div></div>`;
                resEl.appendChild(div);
            });
            const combos = data.delta_neutral || [];
            if (combos.length) {
                let comboHtml = '<h2 style="color:#a78bfa;">Delta-Neutral (long only)</h2>';
                combos.forEach(c => {
                    comboHtml += `<div class="card" style="border-left:5px solid #a78bfa;"><div class="label">${c.label}</div>$${c.total_mid} → <span class="tp">$${c.take_profit}</span><div class="row"><span>Net Δ</span><span class="val">${c.net_delta}</span></div><div class="row"><span>Type</span><span class="val">${c.type}</span></div></div>`;
                });
                resEl.insertAdjacentHTML("afterend", comboHtml);
            }
            loadTracker();
        };
        async function doLearn() {
            const r = await fetch("/learn", {method:"POST"});
            document.getElementById("learn").textContent = JSON.stringify(await r.json());
            loadTracker();
        }
        loadTracker();
    </script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
def root():
    return HTML_PAGE

@app.get("/tracker")
def tracker():
    return get_tracker_data()

@app.post("/scan")
async def scan(chain_file: UploadFile = File(...), bars_file: UploadFile = File(...)):
    try:
        chain = pd.read_csv(io.BytesIO(await chain_file.read()))
        bars = pd.read_csv(io.BytesIO(await bars_file.read()))
        if "datetime" in bars.columns:
            bars["datetime"] = pd.to_datetime(bars["datetime"])
            bars = bars.set_index("datetime")
        spot = float(bars["close"].iloc[-1])
        result = run_pipeline(chain, bars, spot, datetime.now())
        return JSONResponse(content=result)
    except Exception as e:
        raise HTTPException(400, str(e))

@app.post("/learn")
def learn():
    return update_weights_from_outcomes()

@app.get("/health")
def health():
    return {"status": "ok", "weights": get_weights()}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
