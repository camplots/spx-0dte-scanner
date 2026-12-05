#!/usr/bin/env python3
"""
SPX 0DTE Scanner – complete working version with vol-based expected move.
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
    "min_expected_return": 0.06,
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

def get_weights() -> Dict[str, float]:
    conn = sqlite3.connect(DB_PATH)
    w = dict(conn.execute("SELECT key, value FROM weights").fetchall())
    conn.close()
    return {**DEFAULT_WEIGHTS, **w}

def log_opportunity(opp: dict, features: dict):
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

def evaluate_open_recommendations(current_spot: float):
    try:
        conn = sqlite3.connect(DB_PATH)
        open_opps = pd.read_sql("SELECT * FROM opportunities WHERE status='open'", conn)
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
            conn.execute("UPDATE opportunities SET status='closed', realized_return=?, outcome=? WHERE id=?",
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
        df = pd.read_sql("SELECT * FROM opportunities WHERE status='closed' AND realized_return IS NOT NULL", conn)
        conn.close()
        if len(df) < 5:
            return {"status": "not_enough_data", "n": len(df)}
        pos = df[df["realized_return"] > 0.1]
        neg = df[df["realized_return"] < -0.1]
        weights = get_weights()
        if len(pos) > len(neg):
            weights["min_expected_return"] = min(weights.get("min_expected_return", 0.06) + 0.008, 0.18)
            weights["expected_return"] = min(weights["expected_return"] * 1.06, 40)
            weights["residual"] = min(weights["residual"] * 1.04, 16)
        else:
            weights["min_expected_return"] = min(weights.get("min_expected_return", 0.06) + 0.012, 0.22)
            weights["gamma_per_dollar"] = max(weights["gamma_per_dollar"] * 0.94, 18)
        conn = sqlite3.connect(DB_PATH)
        for k, v in weights.items():
            conn.execute("INSERT OR REPLACE INTO weights (key, value) VALUES (?, ?)", (k, float(v)))
        conn.commit()
        conn.close()
        return {"status": "updated", "positive": len(pos), "negative": len(neg), "weights": weights}
    except Exception as e:
        return {"status": "error", "detail": str(e)}

def svi_w(k, a, b, rho, m, sigma):
    return a + b * (rho * (k - m) + np.sqrt((k - m)**2 + sigma**2))

def calibrate_svi(strikes, ivs, spot, T):
    valid = np.isfinite(ivs) & (ivs > 0.03) & (ivs < 2.0)
    if valid.sum() < 5:
        return None, lambda K: 0.18
    k = np.log(strikes[valid] / spot)
    w_mkt = (ivs[valid]**2) * T
    def obj(x):
        return np.mean((svi_w(k, *x) - w_mkt)**2)
    x0 = [np.median(w_mkt)*0.6, 0.12, -0.35, 0.0, 0.12]
    bounds = [(1e-5,1.5),(1e-4,1.5),(-0.9,0.9),(-0.8,0.8),(0.01,1.0)]
    try:
        res = minimize(obj, x0, bounds=bounds, method="L-BFGS-B")
        params = res.x
        def iv_fn(K):
            kk = np.log(np.asarray(K)/spot)
            w = svi_w(kk, *params)
            return float(np.sqrt(max(w/max(T,1e-8), 1e-8)))
        return params, iv_fn
    except Exception:
        return None, lambda K: 0.18

def add_residuals(chain, iv_fn):
    df = chain.copy()
    residuals = []
    for _, r in df.iterrows():
        try:
            residuals.append(float(r["iv"]) - iv_fn(r["strike"]))
        except Exception:
            residuals.append(0.0)
    df["iv_residual"] = residuals
    return df

def get_atm_iv(chain, spot):
    if chain.empty or "iv" not in chain.columns:
        return 0.18
    chain = chain.copy()
    chain["dist"] = abs(chain["strike"] - spot)
    nearest = chain.nsmallest(4, "dist")
    ivs = nearest["iv"].dropna()
    if len(ivs) == 0:
        return 0.18
    return float(ivs.median())

def compute_features(bars, chain, spot, minutes_to_close=300.0):
    feats = {"expected_move_30m": 0.005, "ret_5m": 0.0, "ret_15m": 0.0, "ret_30m": 0.0, "atm_iv": 0.18}
    if bars is not None and len(bars) >= 5:
        closes = bars["close"].astype(float)
        last = closes.iloc[-1]
        for h in [5, 15, 30]:
            if len(closes) > h:
                feats[f"ret_{h}m"] = float(last / closes.iloc[-h-1] - 1)
    atm_iv = get_atm_iv(chain, spot)
    feats["atm_iv"] = atm_iv
    T_30m = 30 / (365.25 * 24 * 60)
    em = spot * atm_iv * np.sqrt(T_30m)
    feats["expected_move_30m"] = max(float(em / spot), 0.002)
    return feats

def estimate_ev(row, spot, expected_move, direction_score):
    mid = max(float(row["mid"]), 0.05)
    dist = abs(float(row["strike"]) - spot) / max(spot, 1)
    residual = float(row.get("iv_residual", 0) or 0)
    delta = abs(float(row.get("delta", 0.25)))
    inside = dist < expected_move * 1.4
    prob = delta * (0.75 if inside else 0.35)
    if residual < -0.005:
        prob *= 1.12
    if (row["right"] == "call" and direction_score > 0.2) or (row["right"] == "put" and direction_score < -0.2):
        prob *= 1.1
    prob = float(np.clip(prob, 0.05, 0.55))
    tp = round(mid * (1.4 + max(0, -residual) * 1.5), 2)
    exp_ret = (prob * tp + (1 - prob) * mid * 0.25 - mid) / mid
    return {"take_profit": tp, "est_prob": round(prob, 3), "expected_return": round(exp_ret, 3)}

def score_and_filter(chain, direction_score, spot, expected_move, weights):
    required = ["mid", "delta", "gamma", "right", "strike"]
    for col in required:
        if col not in chain.columns:
            return pd.DataFrame(), pd.DataFrame()
    df = chain[
        (chain["mid"].between(0.08, 3.5)) &
        (chain["delta"].abs().between(0.10, 0.52))
    ].copy()
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()
    extras = df.apply(lambda r: estimate_ev(r, spot, expected_move, direction_score), axis=1, result_type="expand")
    df = pd.concat([df, extras], axis=1)
    min_er = weights.get("min_expected_return", 0.06)
    df = df[df["expected_return"] >= min_er]
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()
    df["g_per_d"] = df["gamma"] / (df["mid"] + 1e-8)
    df["res_boost"] = -df["iv_residual"].fillna(0) * weights["residual"]
    df["score"] = (df["g_per_d"] * weights["gamma_per_dollar"] +
                   df["res_boost"] +
                   df["expected_return"] * weights["expected_return"])
    calls = df[df["right"] == "call"].copy()
    puts = df[df["right"] == "put"].copy()
    if not calls.empty:
        calls["score"] = calls["score"] + max(direction_score, 0) * weights["direction"]
        calls = calls.sort_values("score", ascending=False).head(6)
    if not puts.empty:
        puts["score"] = puts["score"] + max(-direction_score, 0) * weights["direction"]
        puts = puts.sort_values("score", ascending=False).head(6)
    return calls, puts

def run_pipeline(chain, bars, spot, timestamp):
    weights = get_weights()
    feats = compute_features(bars, chain, spot)
    dir_score = feats.get("ret_5m", 0)*40 + feats.get("ret_15m", 0)*70 + feats.get("ret_30m", 0)*40
    feats["direction_score"] = float(np.clip(dir_score, -3, 3))
    em = feats["expected_move_30m"]
    T = max(300 / (365.25 * 24 * 60), 1e-6)
    _, iv_fn = calibrate_svi(chain["strike"].values, chain["iv"].values, spot, T)
    chain = add_residuals(chain, iv_fn)
    n_eval = evaluate_open_recommendations(spot)
    calls, puts = score_and_filter(chain, feats["direction_score"], spot, em, weights)
    for _, r in pd.concat([calls, puts]).iterrows():
        log_opportunity({
            "ts": str(timestamp), "symbol": str(r.get("symbol", "")), "side": r["right"],
            "strike": float(r["strike"]), "mid": float(r["mid"]), "score": float(r["score"]),
            "take_profit": float(r["take_profit"]), "est_prob": float(r["est_prob"]),
            "expected_return": float(r["expected_return"])
        }, feats)
    cols = ["symbol", "strike", "right", "mid", "delta", "score", "take_profit", "est_prob", "expected_return"]
    for c in cols:
        if c not in calls.columns and not calls.empty:
            calls[c] = None
        if c not in puts.columns and not puts.empty:
            puts[c] = None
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
        * { box-sizing: border-box; }
        body { font-family: -apple-system, BlinkMacSystemFont, sans-serif; background: #0d1117; color: #e6edf3; margin: 0; padding: 14px; }
        h1 { font-size: 1.4rem; margin: 0 0 2px; }
        .sub { color: #8b949e; font-size: 0.82rem; margin-bottom: 14px; }
        .upload { background: #161b22; border: 1px dashed #30363d; border-radius: 12px; padding: 14px; margin-bottom: 10px; }
        input[type=file] { width: 100%; margin: 5px 0; font-size: 15px; }
        button { width: 100%; padding: 14px; background: #238636; color: white; border: none; border-radius: 10px; font-size: 1rem; font-weight: 600; margin: 6px 0; }
        button:active { background: #2ea043; }
        .card { background: #161b22; border-radius: 12px; padding: 13px; margin: 8px 0; border-left: 4px solid #238636; }
        .card.put { border-left-color: #da3633; }
        .symbol { font-weight: 600; }
        .tp { color: #3fb950; font-weight: 600; }
        .er { color: #58a6ff; }
        #status { text-align: center; color: #8b949e; margin: 8px 0; font-size: 0.85rem; }
        #learn { font-size: 0.78rem; color: #8b949e; margin-top: 6px; word-break: break-all; }
    </style>
</head>
<body>
    <h1>0DTE Scanner</h1>
    <div class="sub">Vol-based expected move · positive expectancy</div>
    <div class="upload">
        <form id="scanForm">
            <input type="file" name="chain_file" accept=".csv,.parquet" required>
            <input type="file" name="bars_file" accept=".csv,.parquet" required>
            <button type="submit">Scan</button>
        </form>
    </div>
    <div id="status">Upload chain + bars files</div>
    <div id="cards"></div>
    <button onclick="doLearn()">Update Learning</button>
    <div id="learn"></div>
    <script>
        document.getElementById("scanForm").onsubmit = async (e) => {
            e.preventDefault();
            const status = document.getElementById("status");
            const cards = document.getElementById("cards");
            status.textContent = "Scanning...";
            cards.innerHTML = "";
            try {
                const res = await fetch("/scan", { method: "POST", body: new FormData(e.target) });
                const data = await res.json();
                if (data.detail) {
                    status.textContent = "Error: " + data.detail;
                    return;
                }
                const em = ((data.features?.expected_move_30m || 0) * 100).toFixed(2);
                const iv = ((data.features?.atm_iv || 0) * 100).toFixed(1);
                status.textContent = "Spot " + (data.spot || 0).toFixed(1) + " · ATM IV " + iv + "% · 30m EM " + em + "%";
                const all = [...(data.long_calls || []), ...(data.long_puts || [])];
                if (all.length === 0) {
                    cards.innerHTML = '<div class="card">No positive-expectancy setups right now</div>';
                    return;
                }
                all.forEach(item => {
                    const d = document.createElement("div");
                    d.className = "card " + (item.right || "");
                    d.innerHTML = '<div class="symbol">' + (item.symbol || "") + '</div>' +
                        '<div>$' + item.mid + ' → <span class="tp">$' + item.take_profit + '</span></div>' +
                        '<div><span class="er">Exp ' + (item.expected_return * 100).toFixed(0) + '%</span> · Prob ' + (item.est_prob * 100).toFixed(0) + '%</div>';
                    cards.appendChild(d);
                });
            } catch (err) {
                status.textContent = "Error: " + err.message;
            }
        };
        async function doLearn() {
            const r = await fetch("/learn", { method: "POST" });
            document.getElementById("learn").textContent = JSON.stringify(await r.json());
        }
    </script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
def root():
    return HTML_PAGE

@app.post("/scan")
async def scan(chain_file: UploadFile = File(...), bars_file: UploadFile = File(...)):
    try:
        chain_bytes = await chain_file.read()
        bars_bytes = await bars_file.read()
        if chain_file.filename and chain_file.filename.endswith(".parquet"):
            chain = pd.read_parquet(io.BytesIO(chain_bytes))
        else:
            chain = pd.read_csv(io.BytesIO(chain_bytes))
        if bars_file.filename and bars_file.filename.endswith(".parquet"):
            bars = pd.read_parquet(io.BytesIO(bars_bytes))
        else:
            bars = pd.read_csv(io.BytesIO(bars_bytes))
        if "datetime" in bars.columns:
            bars["datetime"] = pd.to_datetime(bars["datetime"])
            bars = bars.set_index("datetime")
        if "close" not in bars.columns:
            raise ValueError("bars file must contain a 'close' column")
        spot = float(bars["close"].iloc[-1])
        result = run_pipeline(chain, bars, spot, datetime.now())
        return JSONResponse(content=result)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/learn")
def learn():
    return update_weights_from_outcomes()

@app.get("/health")
def health():
    return {"status": "ok", "weights": get_weights()}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
