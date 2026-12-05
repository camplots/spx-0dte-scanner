#!/usr/bin/env python3
"""
SPX 0DTE opportunity identifier – Render-ready FastAPI version.
Deploy as a web service on Render.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Callable, Tuple
from pathlib import Path
from scipy.optimize import minimize
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import io

app = FastAPI(title="SPX 0DTE Opportunity Scanner")

# ============================================================
# Core functions (same as CLI version)
# ============================================================

def load_snapshot_from_dfs(chain: pd.DataFrame, bars: pd.DataFrame):
    """Helper when data is already loaded."""
    spot = float(bars["close"].iloc[-1])
    ts = bars.index[-1].to_pydatetime() if isinstance(bars.index, pd.DatetimeIndex) else datetime.now()
    minutes_to_close = 300.0  # placeholder; compute properly in production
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


def score_single_legs(chain: pd.DataFrame, direction_score: float, max_debit: float = 2.8):
    df = chain[
        (chain["mid"] > 0.08) & (chain["mid"] <= max_debit) &
        (chain["delta"].abs().between(0.12, 0.48))
    ].copy()
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()

    df["gamma_per_dollar"] = df["gamma"] / (df["mid"] + 1e-8)
    df["base"] = df["gamma_per_dollar"] * 60
    if "iv_residual" in df.columns:
        df["residual_boost"] = -df["iv_residual"].fillna(0) * 8
    else:
        df["residual_boost"] = 0.0

    calls = df[df["right"] == "call"].copy()
    puts = df[df["right"] == "put"].copy()
    if not calls.empty:
        calls["score"] = calls["base"] + calls["residual_boost"] + max(direction_score, 0) * 15
        calls = calls.sort_values("score", ascending=False).head(8)
    if not puts.empty:
        puts["score"] = puts["base"] + puts["residual_boost"] + max(-direction_score, 0) * 15
        puts = puts.sort_values("score", ascending=False).head(8)
    return calls, puts


def run_pipeline(chain, bars, spot, timestamp, minutes_to_close) -> dict:
    flags = []
    feats = {}

    if len(bars) >= 16:
        feats["ret_15m"] = bars["close"].iloc[-1] / bars["close"].iloc[-16] - 1
    else:
        feats["ret_15m"] = 0.0
    feats["direction_score"] = float(np.clip(feats["ret_15m"] * 90, -2.5, 2.5))

    T = max(minutes_to_close / (365.25 * 24 * 60), 1e-6)
    params, iv_fn = calibrate_svi(chain["strike"].values, chain["iv"].values, spot, T)
    if params is not None:
        chain = add_svi_residuals(chain, iv_fn, spot)
        feats["svi_ok"] = 1.0
        feats["mean_iv_residual"] = float(chain["iv_residual"].mean())
    else:
        flags.append("svi_fallback")
        feats["svi_ok"] = 0.0

    calls, puts = score_single_legs(chain, feats["direction_score"])

    return {
        "timestamp": str(timestamp),
        "spot": spot,
        "features": feats,
        "long_calls": calls[["symbol", "strike", "right", "mid", "iv", "delta", "score"]].to_dict(orient="records") if not calls.empty else [],
        "long_puts": puts[["symbol", "strike", "right", "mid", "iv", "delta", "score"]].to_dict(orient="records") if not puts.empty else [],
        "diagnostics": {
            "direction_score": feats["direction_score"],
            "n_calls": len(calls),
            "n_puts": len(puts),
            "svi_ok": feats["svi_ok"],
        },
        "quality_flags": flags,
    }


# ============================================================
# API endpoints
# ============================================================

@app.get("/")
def root():
    return {"status": "ok", "message": "SPX 0DTE Opportunity Scanner", "endpoints": ["/health", "/scan"]}


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.post("/scan")
async def scan(
    chain_file: UploadFile = File(...),
    bars_file: UploadFile = File(...),
):
    """
    Upload chain.csv/parquet and bars.csv/parquet.
    Returns ranked opportunities.
    """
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
