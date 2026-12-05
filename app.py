#!/usr/bin/env python3
"""
SPX 0DTE Scanner – more visual representations of the data.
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

def estimate_ev(row, spot, expected_move, direction_score):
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
        tp_mult = 3.2
    elif mid < 0.7:
        tp_mult = 2.6
    elif mid < 1.3:
        tp_mult = 2.0
    else:
        tp_mult = 1.55
    tp = round(mid * tp_mult, 2)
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

def score_and_filter(chain, direction_score, spot, expected_move, weights):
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
    extras = df.apply(lambda r: estimate_ev(r, spot, expected_move, direction_score), axis=1, result_type="expand")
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
    calls, puts = score_and_filter(chain, feats["direction_score"], spot, em, weights)
    for _, r in pd.concat([calls, puts]).iterrows():
        log_opportunity({
            "ts": str(timestamp), "symbol": str(r.get("symbol", "")), "side": r["right"],
            "strike": float(r["strike"]), "mid": float(r["mid"]), "score": float(r["score"]),
            "take_profit": float(r["take_profit"]), "est_prob": float(r["est_prob"]),
            "expected_return": float(r["expected_return"]),
            "duration_min": int(r.get("duration_min", 30))
        }, feats)
    cols = ["symbol", "strike", "right", "mid", "delta", "score", "take_profit", "est_prob", "expected_return", "duration_min"]
    return {
        "spot": float(spot),
        "features": feats,
        "weights": weights,
        "evaluated_previous": n_eval,
        "long_calls": calls[cols].to_dict(orient="records") if not calls.empty else [],
        "long_puts": puts[cols].to_dict(orient="records") if not puts.empty else [],
    }

HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1">
    <title>0DTE Scanner</title>
    <style>
        body { font-family: -apple-system, sans-serif; background: #0d1117; color: #e6edf3; margin: 0; padding: 14px; }
        h1 { font-size: 1.35rem; margin: 0 0 2px; }
        h2 { font-size: 1.05rem; margin: 16px 0 6px; color: #58a6ff; }
        .sub { color: #8b949e; font-size: 0.8rem; margin-bottom: 10px; }
        .upload { background: #161b22; border: 1px dashed #30363d; border-radius: 12px; padding: 12px; margin-bottom: 8px; }
        input[type=file] { width: 100%; margin: 4px 0; }
        button { width: 100%; padding: 13px; background: #238636; color: white; border: none; border-radius: 10px; font-weight: 600; margin: 4px 0; }
        .card { background: #161b22; border-radius: 10px; padding: 10px; margin: 5px 0; border-left: 4px solid #238636; font-size: 0.88rem; }
        .card.put { border-left-color: #da3633; }
        .tp { color: #3fb950; font-weight: 600; }
        .er { color: #58a6ff; }
        #status { text-align: center; color: #8b949e; margin: 4px 0; font-size: 0.8rem; }
        .price-scale { background: #161b22; border-radius: 12px; padding: 12px; margin: 8px 0; position: relative; height: 70px; }
        .spot-line { position: absolute; left: 50%; top: 0; bottom: 0; width: 2px; background: #58a6ff; }
        .spot-label { position: absolute; left: 50%; top: -2px; transform: translateX(-50%); font-size: 0.7rem; color: #58a6ff; }
        .strike-mark { position: absolute; top: 22px; width: 8px; height: 8px; border-radius: 50%; transform: translateX(-50%); }
        .strike-mark.call { background: #3fb950; }
        .strike-mark.put { background: #da3633; }
        .em-band { position: absolute; top: 18px; height: 34px; background: rgba(88,166,255,0.12); border-radius: 4px; }
        .bias-bar { height: 8px; background: #21262d; border-radius: 4px; margin: 6px 0; overflow: hidden; }
        .bias-fill { height: 100%; border-radius: 4px; }
        .bias-fill.up { background: #3fb950; }
        .bias-fill.down { background: #da3633; }
        .feat-row { display: flex; justify-content: space-between; font-size: 0.78rem; color: #8b949e; margin: 2px 0; }
        .feat-val { color: #e6edf3; }
        .mini-bar { height: 4px; background: #21262d; border-radius: 2px; margin-top: 3px; }
        .mini-fill { height: 100%; background: #58a6ff; border-radius: 2px; }
        .summary { background: #161b22; border-radius: 10px; padding: 10px; font-size: 0.82rem; }
    </style>
</head>
<body>
    <h1>0DTE Scanner</h1>
    <div class="sub">Visual data · simplified labels</div>
    <div class="upload">
        <form id="scanForm">
            <input type="file" name="chain_file" accept=".csv" required>
            <input type="file" name="bars_file" accept=".csv" required>
            <button type="submit">Scan</button>
        </form>
    </div>
    <div id="status">Upload chain + bars</div>
    <div class="price-scale" id="priceScale">
        <div class="spot-label" id="spotLabel">—</div>
        <div class="spot-line"></div>
        <div class="em-band" id="emBand"></div>
    </div>
    <div id="cards"></div>
    <h2>Tracker</h2>
    <div id="summary" class="summary"></div>
    <div id="openList"></div>
    <div id="closedList"></div>
    <button onclick="doLearn()">Update Learning</button>
    <div id="learn"></div>
    <script>
        function renderScale(spot, em, recommendations) {
            const scale = document.getElementById("priceScale");
            const label = document.getElementById("spotLabel");
            const band = document.getElementById("emBand");
            label.textContent = spot.toFixed(1);
            scale.querySelectorAll(".strike-mark").forEach(el => el.remove());
            const bandWidth = Math.min(60, Math.max(20, em * 8000));
            band.style.left = `calc(50% - ${bandWidth/2}%)`;
            band.style.width = bandWidth + "%";
            recommendations.forEach(item => {
                if (!item.strike) return;
                const offset = ((item.strike - spot) / spot) * 1800;
                const clamped = Math.max(-42, Math.min(42, offset));
                const mark = document.createElement("div");
                mark.className = "strike-mark " + (item.right || "");
                mark.style.left = `calc(50% + ${clamped}%)`;
                mark.title = item.strike + " " + item.right;
                scale.appendChild(mark);
            });
        }
        async function loadTracker() {
            try {
                const res = await fetch("/tracker");
                const data = await res.json();
                const s = data.summary || {};
                document.getElementById("summary").innerHTML =
                    `Open: ${s.open_count||0} · Closed: ${s.closed_count||0}<br>` +
                    `Positive: ${s.positive||0} · Negative: ${s.negative||0}<br>` +
                    `Avg realized: ${s.avg_realized != null ? (s.avg_realized*100).toFixed(1)+'%' : '—'}`;
                const openEl = document.getElementById("openList");
                openEl.innerHTML = "<h2>Open</h2>";
                (data.open || []).forEach(o => {
                    const d = document.createElement("div");
                    d.className = "card " + (o.side || "");
                    const lab = (o.strike || "") + " " + (o.side ? o.side.charAt(0).toUpperCase() + o.side.slice(1) : "");
                    d.innerHTML = `${lab} $${o.mid} → <span class="tp">$${o.take_profit}</span>`;
                    openEl.appendChild(d);
                });
                if (!(data.open||[]).length) openEl.innerHTML += '<div class="card">None open</div>';
                const closedEl = document.getElementById("closedList");
                closedEl.innerHTML = "<h2>Recent Closed</h2>";
                (data.closed || []).slice(0,10).forEach(c => {
                    const d = document.createElement("div");
                    d.className = "card " + (c.outcome || "");
                    d.innerHTML = `${c.symbol || ""} · ${c.outcome || "—"} · ${(c.realized_return*100||0).toFixed(0)}%`;
                    closedEl.appendChild(d);
                });
                if (!(data.closed||[]).length) closedEl.innerHTML += '<div class="card">No closed yet</div>';
            } catch (e) {}
        }
        document.getElementById("scanForm").onsubmit = async (e) => {
            e.preventDefault();
            document.getElementById("status").textContent = "Scanning...";
            const res = await fetch("/scan", { method: "POST", body: new FormData(e.target) });
            const data = await res.json();
            const spot = data.spot || 0;
            const em = data.features?.expected_move_30m || 0.007;
            document.getElementById("status").textContent = "Spot " + spot.toFixed(1);
            const all = [...(data.long_calls || []), ...(data.long_puts || [])];
            renderScale(spot, em, all);
            const feats = data.features || {};
            let featHtml = '<div class="card">';
            const dir = feats.direction_score || 0;
            const biasPct = Math.min(100, Math.abs(dir) * 30);
            const biasClass = dir >= 0 ? "up" : "down";
            featHtml += `<div class="feat-row"><span>Directional lean</span><span class="feat-val">${dir >= 0 ? "↑" : "↓"} ${Math.abs(dir).toFixed(2)}</span></div>`;
            featHtml += `<div class="bias-bar"><div class="bias-fill ${biasClass}" style="width:${biasPct}%"></div></div>`;
            featHtml += `<div class="feat-row"><span>ATM IV</span><span class="feat-val">${((feats.atm_iv||0)*100).toFixed(1)}%</span></div>`;
            featHtml += `<div class="feat-row"><span>Expected move</span><span class="feat-val">${((feats.expected_move_30m||0)*100).toFixed(2)}%</span></div>`;
            featHtml += `<div class="mini-bar"><div class="mini-fill" style="width:${Math.min(100, (feats.expected_move_30m||0)*2000)}%"></div></div>`;
            featHtml += `<div class="feat-row"><span>30m range</span><span class="feat-val">${((feats.range_30m||0)*100).toFixed(2)}%</span></div>`;
            featHtml += '</div>';
            const el = document.getElementById("cards");
            el.innerHTML = featHtml;
            if (!all.length) {
                el.innerHTML += '<div class="card">No positive-expectancy setups</div>';
            } else {
                all.forEach(item => {
                    const d = document.createElement("div");
                    d.className = "card " + (item.right || "");
                    const label = (item.strike || "") + " " + ((item.right || "").charAt(0).toUpperCase() + (item.right || "").slice(1));
                    const erPct = Math.min(100, (item.expected_return || 0) * 200);
                    d.innerHTML = '<b>' + label + '</b><br>$' + item.mid + ' → <span class="tp">$' + item.take_profit + '</span><br><span class="er">Exp ' + (item.expected_return*100).toFixed(0) + '%</span> · ' + (item.duration_min || 30) + ' min' +
                        '<div class="mini-bar"><div class="mini-fill" style="width:' + erPct + '%"></div></div>';
                    el.appendChild(d);
                });
            }
            loadTracker();
        };
        async function doLearn() {
            const r = await fetch("/learn", { method: "POST" });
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
