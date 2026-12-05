#!/usr/bin/env python3
"""
SPX 0DTE opportunity identifier – full feature version.
Multi-horizon expected return, take-profit targets, residual scoring, strangles.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Optional, Callable
from scipy.optimize import minimize
from scipy.stats import norm
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse, HTMLResponse
import io

app = FastAPI(title="SPX 0DTE Opportunity Scanner")

HORIZONS = [5, 15, 30, 60]


def load_snapshot_from_dfs(chain: pd.DataFrame, bars: pd.DataFrame):
    spot = float(bars["close"].iloc[-1])
    ts = bars.index[-1].to_pydatetime() if isinstance(bars.index, pd.DatetimeIndex) else datetime.now()
    minutes_to_close = 300.0
    return chain, bars, spot, ts, minutes_to_close


def svi_w(k, a, b, rho, m, sigma):
    return a + b * (rho * (k - m) + np.sqrt((k - m) ** 2 + sigma ** 2))


def calibrate_svi(strikes, ivs, spot, T):
    valid = np.isfinite(ivs) & (ivs > 0.03) & (ivs < 2.0)
    if valid.sum() < 5:
        return None, lambda K: 0.18
    k = np.log(strikes[valid] / spot)
    w_mkt = (ivs[valid] ** 2) * T

    def obj(x):
        return np.mean((svi_w(k, *x) - w_mkt) ** 2)

    x0 = [np.median(w_mkt) * 0.6, 0.12, -0.35, 0.0, 0.12]
    bounds = [(1e-5, 1.5), (1e-4, 1.5), (-0.9, 0.9), (-0.8, 0.8), (0.01, 1.0)]
    res = minimize(obj, x0, bounds=bounds, method="L-BFGS-B")
    params = res.x

    def iv_fn(K):
        kk = np.log(np.asarray(K) / spot)
        w = svi_w(kk, *params)
        return float(np.sqrt(max(w / max(T, 1e-8), 1e-8)))

    return params, iv_fn


def add_svi_residuals(chain: pd.DataFrame, iv_fn: Callable, spot: float) -> pd.DataFrame:
    df = chain.copy()
    residuals = []
    for _, r in df.iterrows():
        try:
            residuals.append(r["iv"] - iv_fn(r["strike"]))
        except Exception:
            residuals.append(np.nan)
    df["iv_residual"] = residuals
    return df


def compute_multi_horizon_features(bars: pd.DataFrame) -> Dict[str, float]:
    feats = {}
    if bars is None or len(bars) < 5:
        for h in HORIZONS:
            feats[f"ret_{h}m"] = 0.0
        feats["expected_move_30m"] = 0.005
        return feats

    closes = bars["close"].astype(float)
    last = closes.iloc[-1]
    for h in HORIZONS:
        if len(closes) > h:
            feats[f"ret_{h}m"] = last / closes.iloc[-h - 1] - 1.0
        else:
            feats[f"ret_{h}m"] = 0.0

    if len(closes) >= 30:
        recent = closes.iloc[-30:]
        feats["realized_range_30m"] = (recent.max() - recent.min()) / last
        feats["expected_move_30m"] = max(feats["realized_range_30m"] * 0.6, 0.003)
    else:
        feats["realized_range_30m"] = 0.005
        feats["expected_move_30m"] = 0.005
    return feats


def estimate_take_profit_and_ev(row, spot, expected_move, direction_score):
    mid = row["mid"]
    strike = row["strike"]
    right = row["right"]
    delta = abs(row.get("delta", 0.3))

    dist = abs(strike - spot) / spot
    residual = row.get("iv_residual", 0.0)
    inside_move = dist < expected_move * 1.5
    base_prob = delta * 0.7 if inside_move else delta * 0.3
    if residual < 0:
        base_prob *= 1.15

    if (right == "call" and direction_score > 0) or (right == "put" and direction_score < 0):
        base_prob *= 1.1

    base_prob = float(np.clip(base_prob, 0.05, 0.65))

    target_gain = 0.5 + max(0, -residual) * 2
    take_profit = round(mid * (1 + target_gain), 2)

    expected_payoff = base_prob * take_profit + (1 - base_prob) * (mid * 0.3)
    expected_return = (expected_payoff - mid) / mid if mid > 0 else 0.0

    return {
        "take_profit": take_profit,
        "est_prob": round(base_prob, 3),
        "expected_return": round(expected_return, 3),
    }


def score_single_legs(chain: pd.DataFrame, direction_score: float, spot: float, expected_move: float, max_debit: float = 2.8):
    df = chain[
        (chain["mid"] > 0.08) & (chain["mid"] <= max_debit) &
        (chain["delta"].abs().between(0.12, 0.48))
    ].copy()
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()

    df["gamma_per_dollar"] = df["gamma"] / (df["mid"] + 1e-8)
    df["base"] = df["gamma_per_dollar"] * 40

    extras = df.apply(lambda r: estimate_take_profit_and_ev(r, spot, expected_move, direction_score), axis=1, result_type="expand")
    df = pd.concat([df, extras], axis=1)

    if "iv_residual" in df.columns:
        df["residual_boost"] = -df["iv_residual"].fillna(0) * 8
    else:
        df["residual_boost"] = 0.0

    df["score"] = df["base"] + df["residual_boost"] + df["expected_return"] * 20

    calls = df[df["right"] == "call"].copy()
    puts = df[df["right"] == "put"].copy()
    if not calls.empty:
        calls["score"] = calls["score"] + max(direction_score, 0) * 12
        calls = calls.sort_values("score", ascending=False).head(8)
    if not puts.empty:
        puts["score"] = puts["score"] + max(-direction_score, 0) * 12
        puts = puts.sort_values("score", ascending=False).head(8)
    return calls, puts


def generate_strangles(chain: pd.DataFrame, spot: float, expected_move: float, max_debit: float = 5.5) -> pd.DataFrame:
    calls = chain[(chain["right"] == "call") & (chain["strike"] > spot + 5)]
    puts = chain[(chain["right"] == "put") & (chain["strike"] < spot - 5)]
    records = []
    for _, call in calls.iterrows():
        target = spot - (call["strike"] - spot)
        if puts.empty:
            continue
        put = puts.iloc[(puts["strike"] - target).abs().argsort()[:1]]
        if put.empty:
            continue
        put = put.iloc[0]
        total = call["mid"] + put["mid"]
        if total <= 0.15 or total > max_debit:
            continue
        width = (call["strike"] - put["strike"]) / 2
        residual = 0.0
        if "iv_residual" in call and "iv_residual" in put:
            residual = (call.get("iv_residual", 0) + put.get("iv_residual", 0)) / 2
        tp = round(total * 1.45, 2)
        score = (call["gamma"] + put["gamma"]) / total * 30 - residual * 5
        records.append({
            "call_strike": call["strike"],
            "put_strike": put["strike"],
            "total_mid": round(total, 2),
            "width": round(width, 1),
            "take_profit": tp,
            "score": round(score, 2),
            "call_symbol": call.get("symbol", ""),
            "put_symbol": put.get("symbol", ""),
        })
    if not records:
        return pd.DataFrame()
    return pd.DataFrame(records).sort_values("score", ascending=False).head(6)


def run_pipeline(chain, bars, spot, timestamp, minutes_to_close) -> dict:
    flags = []
    feats = compute_multi_horizon_features(bars)

    dir_score = 0.0
    dir_score += feats.get("ret_5m", 0) * 40
    dir_score += feats.get("ret_15m", 0) * 70
    dir_score += feats.get("ret_30m", 0) * 40
    feats["direction_score"] = float(np.clip(dir_score, -3.0, 3.0))
    expected_move = feats.get("expected_move_30m", 0.005)

    T = max(minutes_to_close / (365.25 * 24 * 60), 1e-6)
    params, iv_fn = calibrate_svi(chain["strike"].values, chain["iv"].values, spot, T)
    if params is not None:
        chain = add_svi_residuals(chain, iv_fn, spot)
        feats["svi_ok"] = 1.0
        feats["mean_iv_residual"] = float(chain["iv_residual"].mean())
    else:
        flags.append("svi_fallback")
        feats["svi_ok"] = 0.0

    calls, puts = score_single_legs(chain, feats["direction_score"], spot, expected_move)
    strangles = generate_strangles(chain, spot, expected_move)

    cols = ["symbol", "strike", "right", "mid", "iv", "delta", "score", "take_profit", "est_prob", "expected_return"]
    return {
        "timestamp": str(timestamp),
        "spot": spot,
        "features": feats,
        "long_calls": calls[cols].to_dict(orient="records") if not calls.empty else [],
        "long_puts": puts[cols].to_dict(orient="records") if not puts.empty else [],
        "strangles": strangles.to_dict(orient="records") if not strangles.empty else [],
        "diagnostics": {
            "direction_score": feats["direction_score"],
            "expected_move_30m": expected_move,
            "n_calls": len(calls),
            "n_puts": len(puts),
            "n_strangles": len(strangles),
            "svi_ok": feats["svi_ok"],
        },
        "quality_flags": flags,
    }


@app.get("/", response_class=HTMLResponse)
def root():
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <title>SPX 0DTE Scanner</title>
        <style>
            body { font-family: -apple-system, sans-serif; margin: 16px; background: #111; color: #eee; }
            h1 { font-size: 1.3em; }
            form { margin-top: 16px; }
            input, button { width: 100%; margin: 8px 0; padding: 12px; font-size: 16px; border-radius: 8px; box-sizing: border-box; }
            button { background: #0a7; color: white; border: none; }
            #result { margin-top: 16px; white-space: pre-wrap; background: #1a1a1a; padding: 12px; border-radius: 8px; font-size: 12px; max-height: 60vh; overflow: auto; }
        </style>
    </head>
    <body>
        <h1>SPX 0DTE Scanner</h1>
        <p>Upload chain + bars to see opportunities with take-profit and expected return.</p>
        <form id="scanForm">
            <label>Chain CSV</label>
            <input type="file" name="chain_file" accept=".csv" required>
            <label>Bars CSV</label>
            <input type="file" name="bars_file" accept=".csv" required>
            <button type="submit">Scan</button>
        </form>
        <div id="result"></div>
        <script>
            document.getElementById("scanForm").onsubmit = async (e) => {
                e.preventDefault();
                const data = new FormData(e.target);
                document.getElementById("result").textContent = "Scanning...";
                try {
                    const res = await fetch("/scan", { method: "POST", body: data });
                    const json = await res.json();
                    document.getElementById("result").textContent = JSON.stringify(json, null, 2);
                } catch (err) {
                    document.getElementById("result").textContent = "Error: " + err;
                }
            };
        </script>
    </body>
    </html>
    """


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/scan")
async def scan(
    chain_file: UploadFile = File(...),
    bars_file: UploadFile = File(...),
):
    try:
        chain_bytes = await chain_file.read()
        bars_bytes = await bars_file.read()

        chain = pd.read_csv(io.BytesIO(chain_bytes)) if chain_file.filename.endswith(".csv") else pd.read_parquet(io.BytesIO(chain_bytes))
        bars = pd.read_csv(io.BytesIO(bars_bytes)) if bars_file.filename.endswith(".csv") else pd.read_parquet(io.BytesIO(bars_bytes))

        if "datetime" in bars.columns:
            bars["datetime"] = pd.to_datetime(bars["datetime"])
            bars = bars.set_index("datetime")

        chain, bars, spot, ts, mtc = load_snapshot_from_dfs(chain, bars)
        result = run_pipeline(chain, bars, spot, ts, mtc)
        return JSONResponse(content=result)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
