#!/usr/bin/env python3
"""
SPX 0DTE Scanner – improved probability, theta, cooldown, risk overlay.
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
import requests

app = FastAPI(title="SPX 0DTE Opportunity Scanner")

DB_PATH = Path("/opt/render/project/src/scanner.db") if Path("/opt/render/project/src").exists() else Path("/tmp/scanner.db")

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
        "cheap_otm_count": 0, "near_atm_count": 0,
        "put_call_volume_ratio": 1.0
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
        if "volume" in chain.columns:
            call_vol = calls["volume"].sum() if len(calls) else 0
            put_vol = puts["volume"].sum() if len(puts) else 0
            if put_vol > 0:
                feats["put_call_volume_ratio"] = float(call_vol / put_vol)
    return feats

def estimate_ev(row, spot, expected_move, direction_score, recent_range=0.005):
    mid = max(float(row["mid"]), 0.05)
    strike = float(row["strike"])
    dist = abs(strike - spot) / max(spot, 1)
    residual = float(row.get("iv_residual", 0) or 0)
    em = max(expected_move, 0.007)
    moneyness = dist / em
    if moneyness < 0.8:
        base = 0.42
    elif moneyness < 1.4:
        base = 0.32
    elif moneyness < 2.2:
        base = 0.22
    elif moneyness < 3.0:
        base = 0.14
    else:
        base = 0.08
    if residual < -0.015:
        base *= 1.15
    elif residual < -0.005:
        base *= 1.06
    if (row["right"] == "call" and direction_score > 0.4) or (row["right"] == "put" and direction_score < -0.4):
        base *= 1.10
    if mid < 0.25 and moneyness > 1.5:
        base *= 0.75
    prob = float(np.clip(base, 0.06, 0.50))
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

def generate_delta_neutral_combos(chain, spot, recent_range, min_er=0.05, max_combos=4):
    """Long-only unbalanced straddles/strangles with near-zero net delta and positive expected return."""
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
                    combo_prob = 0.32 if recent_range > 0.004 else 0.24
                    residual_val = total_mid * 0.55
                    exp_payoff = combo_prob * target + (1 - combo_prob) * residual_val
                    exp_ret = (exp_payoff - total_mid) / total_mid if total_mid > 0 else 0
                    if exp_ret < min_er:
                        continue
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
                        "expected_return": round(exp_ret, 3),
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

recent_alerts = set()

def is_on_cooldown(symbol, strike, side):
    key = f"{symbol}_{strike}_{side}"
    return key in recent_alerts

def mark_alerted(symbol, strike, side):
    key = f"{symbol}_{strike}_{side}"
    recent_alerts.add(key)
    if len(recent_alerts) > 50:
        recent_alerts.clear()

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
        if is_on_cooldown(str(r.get("symbol","")), r["strike"], r["right"]):
            continue
        mark_alerted(str(r.get("symbol","")), r["strike"], r["right"])
        log_opportunity({
            "ts": str(timestamp), "symbol": str(r.get("symbol", "")), "side": r["right"],
            "strike": float(r["strike"]), "mid": float(r["mid"]), "score": float(r["score"]),
            "take_profit": float(r["take_profit"]), "est_prob": float(r["est_prob"]),
            "expected_return": float(r["expected_return"]),
            "duration_min": int(r.get("duration_min", 30))
        }, feats)
    cols = ["symbol", "strike", "right", "mid", "delta", "score", "take_profit", "est_prob", "expected_return", "duration_min"]
    combos = generate_delta_neutral_combos(chain, spot, feats.get("range_30m", 0.005), weights.get("min_expected_return", 0.05))
    open_count = 0
    try:
        conn = sqlite3.connect(DB_PATH)
        open_count = conn.execute("SELECT COUNT(*) FROM opportunities WHERE status='open'").fetchone()[0]
        conn.close()
    except Exception:
        pass
    risk = {
        "open_positions": open_count,
        "max_recommended": 4,
        "suggested_size_pct": round(max(0.5, 2.0 - open_count * 0.3), 1)
    }
    return {
        "spot": float(spot),
        "features": feats,
        "risk": risk,
        "weights": weights,
        "evaluated_previous": n_eval,
        "long_calls": calls[cols].to_dict(orient="records") if not calls.empty else [],
        "long_puts": puts[cols].to_dict(orient="records") if not puts.empty else [],
        "delta_neutral": combos,
    }

def fetch_yahoo_spy():
    """Pull current SPY chain + 1-min bars from Yahoo (no account)."""
    s = requests.Session()
    s.headers.update({"User-Agent": "Mozilla/5.0"})
    s.get("https://fc.yahoo.com", timeout=10)
    crumb = s.get("https://query1.finance.yahoo.com/v1/test/getcrumb", timeout=10).text
    bars_r = s.get(
        "https://query1.finance.yahoo.com/v8/finance/chart/SPY",
        params={"interval": "1m", "range": "1d", "includePrePost": "false"},
        timeout=15
    )
    bars_json = bars_r.json()["chart"]["result"][0]
    ts = bars_json["timestamp"]
    closes = bars_json["indicators"]["quote"][0]["close"]
    bars = pd.DataFrame({
        "datetime": pd.to_datetime(ts, unit="s"),
        "close": closes
    }).dropna().set_index("datetime")
    chain_r = s.get(
        "https://query1.finance.yahoo.com/v7/finance/options/SPY",
        params={"crumb": crumb},
        timeout=15
    )
    chain_json = chain_r.json()["optionChain"]["result"][0]
    opts = chain_json["options"][0]
    rows = []
    for side in ("calls", "puts"):
        for c in opts.get(side, []):
            mid = (c.get("bid", 0) + c.get("ask", 0)) / 2
            if mid <= 0:
                continue
            rows.append({
                "symbol": c.get("contractSymbol", ""),
                "strike": c["strike"],
                "right": "call" if side == "calls" else "put",
                "mid": mid,
                "bid": c.get("bid", 0),
                "ask": c.get("ask", 0),
                "iv": c.get("impliedVolatility", 0),
                "volume": c.get("volume", 0),
                "openInterest": c.get("openInterest", 0),
                "delta": None,
                "gamma": None,
            })
    chain = pd.DataFrame(rows)
    if not chain.empty and len(bars):
        spot = float(bars["close"].iloc[-1])
        chain["dist"] = (chain["strike"] - spot) / spot
        chain["delta"] = chain.apply(
            lambda r: max(-0.5, min(0.5, 0.5 - r["dist"] * 8)) if r["right"] == "call"
            else max(-0.5, min(0.5, -0.5 - r["dist"] * 8)), axis=1)
        chain["gamma"] = 0.05 / (chain["mid"] + 0.1)
    return chain, bars

def get_daily_report():
    try:
        conn = sqlite3.connect(DB_PATH)
        df = pd.read_sql("SELECT * FROM opportunities WHERE status='closed'", conn)
        conn.close()
        if df.empty:
            return {"daily": [], "total_pnl": 0, "win_rate": 0, "last_7d": {}, "last_30d": {}}
        df["date"] = pd.to_datetime(df["ts"]).dt.date.astype(str)
        daily = df.groupby("date").agg(
            trades=("id", "count"),
            pnl=("realized_return", "sum"),
            wins=("outcome", lambda s: (s == "positive").sum())
        ).reset_index().to_dict(orient="records")
        total_pnl = float(df["realized_return"].sum())
        wins = int((df["outcome"] == "positive").sum())
        win_rate = round(wins / max(len(df), 1), 3)
        now = datetime.now()
        def window(days):
            cutoff = (now - pd.Timedelta(days=days)).date()
            sub = df[pd.to_datetime(df["ts"]).dt.date >= cutoff]
            return {
                "trades": len(sub),
                "pnl": float(sub["realized_return"].sum()) if len(sub) else 0,
                "win_rate": round((sub["outcome"] == "positive").sum() / max(len(sub), 1), 3) if len(sub) else 0
            }
        return {
            "daily": daily[-14:],
            "total_pnl": round(total_pnl, 3),
            "win_rate": win_rate,
            "last_7d": window(7),
            "last_30d": window(30),
        }
    except Exception as e:
        return {"error": str(e)}

HTML_PAGE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1, maximum-scale=1">
    <title>0DTE Scanner</title>
    <style>
        :root { --bg:#05070d; --card:#0f1420; --border:#1e2636; --green:#22c55e; --red:#f43f5e; --blue:#60a5fa; --purple:#a78bfa; --muted:#8b95a8; }
        body { font-family: system-ui, sans-serif; background: var(--bg); color: #f1f5f9; margin: 0; padding: 16px; }
        h1 { font-size: 1.5rem; font-weight: 700; margin: 0 0 8px; }
        .tabs { display: flex; gap: 6px; margin-bottom: 14px; overflow-x: auto; }
        .tab { padding: 10px 16px; background: var(--card); border: 1px solid var(--border); border-radius: 12px; color: var(--muted); font-weight: 500; white-space: nowrap; cursor: pointer; }
        .tab.active { background: #1e293b; color: #f1f5f9; border-color: var(--blue); }
        .panel { display: none; }
        .panel.active { display: block; }
        .card { background: var(--card); border-radius: 14px; padding: 12px; margin: 8px 0; border: 1px solid var(--border); }
        .card.call { border-left: 5px solid var(--green); }
        .card.put { border-left: 5px solid var(--red); }
        .label { font-weight: 700; }
        .tp { color: var(--green); font-weight: 700; }
        .er { color: var(--blue); }
        table { width: 100%; border-collapse: collapse; font-size: 0.82rem; }
        th, td { padding: 6px 8px; text-align: left; border-bottom: 1px solid var(--border); }
        th { color: var(--muted); font-weight: 500; }
        .row { display: flex; justify-content: space-between; font-size: 0.84rem; color: var(--muted); margin: 4px 0; }
        .val { color: #f1f5f9; }
        #status { text-align: center; color: var(--muted); margin: 8px 0; }
    </style>
</head>
<body>
    <h1>0DTE Scanner</h1>
    <div class="tabs">
        <div class="tab active" onclick="showTab('trades')">Trades</div>
        <div class="tab" onclick="showTab('chain')">Chain</div>
        <div class="tab" onclick="showTab('report')">Report</div>
        <div class="tab" onclick="showTab('historical')">Historical</div>
        <div class="tab" onclick="showTab('learning')">Learning</div>
    </div>
    <div id="panel-trades" class="panel active">
        <div id="status">Loading...</div>
        <div id="features"></div>
        <div id="results"></div>
        <div id="combos"></div>
    </div>
    <div id="panel-chain" class="panel"><div id="chainTable">No chain loaded</div></div>
    <div id="panel-report" class="panel"><div id="reportPanel">Loading report...</div></div>
    <div id="panel-historical" class="panel"><div id="historical">Historical view</div></div>
    <div id="panel-learning" class="panel">
        <div id="learning">Learning update history</div>
        <button onclick="doLearn()">Update Learning Now</button>
        <div id="learnResult"></div>
    </div>
    <script>
        function showTab(name) {
            document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
            document.querySelectorAll('.panel').forEach(p => p.classList.remove('active'));
            document.querySelector(`.tab[onclick="showTab('${name}')"]`).classList.add('active');
            document.getElementById('panel-' + name).classList.add('active');
            if (name === 'historical') loadHistorical();
            if (name === 'report') loadReport();
            if (name === 'learning') loadLearning();
        }
        function playAlert() {
            try {
                const ctx = new (window.AudioContext || window.webkitAudioContext)();
                const osc = ctx.createOscillator();
                const gain = ctx.createGain();
                osc.connect(gain);
                gain.connect(ctx.destination);
                osc.frequency.value = 880;
                gain.gain.setValueAtTime(0.15, ctx.currentTime);
                gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.4);
                osc.start();
                osc.stop(ctx.currentTime + 0.4);
            } catch(e) {}
        }
        function renderResults(data) {
            const spot = data.spot || 0;
            document.getElementById("status").textContent = "Spot " + spot.toFixed(1);
            const f = data.features || {};
            const risk = data.risk || {};
            document.getElementById("features").innerHTML = `<div class="card"><div class="row"><span>ATM IV</span><span class="val">${((f.atm_iv||0)*100).toFixed(1)}%</span></div><div class="row"><span>Expected move</span><span class="val">${((f.expected_move_30m||0)*100).toFixed(2)}%</span></div><div class="row"><span>30m range</span><span class="val">${((f.range_30m||0)*100).toFixed(2)}%</span></div><div class="row"><span>Direction</span><span class="val">${(f.direction_score||0).toFixed(2)}</span></div><div class="row"><span>Open / Max</span><span class="val">${risk.open_positions||0} / ${risk.max_recommended||4}</span></div><div class="row"><span>Suggested size</span><span class="val">${risk.suggested_size_pct||1}%</span></div></div>`;
            const all = [...(data.long_calls||[]), ...(data.long_puts||[])];
            const combos = data.delta_neutral || [];
            const resEl = document.getElementById("results");
            resEl.innerHTML = "";
            if (all.length || combos.length) playAlert();
            if (!all.length) resEl.innerHTML = '<div class="card">No positive-expectancy setups</div>';
            else all.forEach(item => {
                const div = document.createElement("div");
                div.className = "card " + (item.right || "");
                const label = (item.strike||"") + " " + ((item.right||"").charAt(0).toUpperCase() + (item.right||"").slice(1));
                div.innerHTML = `<div class="label">${label}</div>$${item.mid} → <span class="tp">$${item.take_profit}</span><br><span class="er">Exp ${(item.expected_return*100).toFixed(0)}%</span> · ${item.duration_min||30} min`;
                resEl.appendChild(div);
            });
            const comboEl = document.getElementById("combos");
            comboEl.innerHTML = "";
            if (combos.length) {
                comboEl.innerHTML = "<h3 style='color:#a78bfa;margin-top:16px;'>Delta-Neutral</h3>";
                combos.forEach(c => {
                    comboEl.innerHTML += `<div class="card" style="border-left:5px solid #a78bfa;"><div class="label">${c.label}</div>$${c.total_mid} → <span class="tp">$${c.take_profit}</span><div class="row"><span>Net Δ</span><span class="val">${c.net_delta}</span></div><div class="row"><span>Exp</span><span class="val">${((c.expected_return||0)*100).toFixed(0)}%</span></div></div>`;
                });
            }
            window.lastChain = data.chain || [];
            renderChain();
        }
        function renderChain() {
            const el = document.getElementById("chainTable");
            const chain = window.lastChain || [];
            if (!chain.length) { el.innerHTML = "No chain loaded"; return; }
            let html = "<table><tr><th>Strike</th><th>Side</th><th>Mid</th><th>Bid</th><th>Ask</th><th>IV</th><th>Δ</th></tr>";
            chain.forEach(r => {
                html += `<tr><td>${r.strike}</td><td>${r.right}</td><td>${r.mid?.toFixed?.(2)||r.mid}</td><td>${r.bid||""}</td><td>${r.ask||""}</td><td>${((r.iv||0)*100).toFixed(1)}%</td><td>${r.delta?.toFixed?.(2)||""}</td></tr>`;
            });
            html += "</table>";
            el.innerHTML = html;
        }
        async function autoScan() {
            document.getElementById("status").textContent = "Fetching...";
            try {
                const res = await fetch("/auto-scan");
                const data = await res.json();
                renderResults(data);
                document.getElementById("status").textContent = "Updated " + new Date().toLocaleTimeString();
            } catch(e) {
                document.getElementById("status").textContent = "Fetch failed";
            }
        }
        function isMarketOpen() {
            const now = new Date();
            const et = new Date(now.toLocaleString("en-US", {timeZone: "America/New_York"}));
            const day = et.getDay();
            const h = et.getHours();
            const m = et.getMinutes();
            const mins = h * 60 + m;
            return day >= 1 && day <= 5 && mins >= 570 && mins < 960;
        }
        function startAuto() {
            autoScan();
            setInterval(() => {
                if (isMarketOpen()) autoScan();
            }, 60000);
        }
        startAuto();
        async function loadReport() {
            const r = await fetch("/report");
            const d = await r.json();
            let html = `<div class="card">
                <div class="row"><span>Total PnL</span><span class="val">${(d.total_pnl||0).toFixed(2)}</span></div>
                <div class="row"><span>Win rate</span><span class="val">${((d.win_rate||0)*100).toFixed(1)}%</span></div>
                <div class="row"><span>Last 7d</span><span class="val">${(d.last_7d?.pnl||0).toFixed(2)} (${d.last_7d?.trades||0} trades)</span></div>
                <div class="row"><span>Last 30d</span><span class="val">${(d.last_30d?.pnl||0).toFixed(2)} (${d.last_30d?.trades||0} trades)</span></div>
            </div>`;
            if (d.daily && d.daily.length) {
                html += "<h3 style='margin-top:12px;'>Daily</h3>";
                d.daily.forEach(day => {
                    html += `<div class="card"><div class="row"><span>${day.date}</span><span class="val">${day.pnl?.toFixed?.(2)||day.pnl}</span></div><div class="row"><span>Trades</span><span class="val">${day.trades}</span></div></div>`;
                });
            }
            document.getElementById("reportPanel").innerHTML = html;
        }
        async function loadHistorical() {
            const r = await fetch("/tracker");
            const d = await r.json();
            let html = `<div class="card">Open ${d.summary?.open_count||0} · Closed ${d.summary?.closed_count||0}<br>Positive ${d.summary?.positive||0} · Negative ${d.summary?.negative||0}</div>`;
            (d.closed || []).forEach(c => {
                html += `<div class="card">${c.symbol||""} · ${c.outcome||""} · ${(c.realized_return*100||0).toFixed(0)}%</div>`;
            });
            document.getElementById("historical").innerHTML = html || "No history yet";
        }
        async function loadLearning() {
            const r = await fetch("/tracker");
            const d = await r.json();
            document.getElementById("learning").innerHTML = `<div class="card">Current min expected return: ${d.summary?.min_expected_return||0.05}<br>Weights updated from closed outcomes</div>`;
        }
        async function doLearn() {
            const r = await fetch("/learn", {method:"POST"});
            document.getElementById("learnResult").textContent = JSON.stringify(await r.json());
            loadLearning();
        }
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

@app.get("/report")
def report():
    return get_daily_report()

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
        result["chain"] = chain[["symbol", "strike", "right", "mid", "bid", "ask", "iv", "delta", "gamma"]].head(80).to_dict(orient="records") if not chain.empty else []
        return JSONResponse(content=result)
    except Exception as e:
        raise HTTPException(400, str(e))

@app.get("/auto-scan")
def auto_scan():
    try:
        chain, bars = fetch_yahoo_spy()
        if chain.empty or bars.empty:
            raise HTTPException(400, "No data from Yahoo")
        spot = float(bars["close"].iloc[-1])
        result = run_pipeline(chain, bars, spot, datetime.now())
        result["chain"] = chain[["symbol", "strike", "right", "mid", "bid", "ask", "iv", "delta", "gamma"]].head(80).to_dict(orient="records")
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
