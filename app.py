#!/usr/bin/env python3
"""SPX Unchained. Long premium only. Positive expectancy or it is not a trade."""

from __future__ import annotations

import base64
import json
import math
import os
import random
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from http.cookiejar import CookieJar
from pathlib import Path
from zoneinfo import ZoneInfo

from fastapi import Body, FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

@asynccontextmanager
async def _lifespan(_app):
    try:
        _pull_store()
        _start_iv_recorder()
    except Exception:
        pass
    yield


app = FastAPI(title="SPX Unchained", lifespan=_lifespan)

YEAR_MIN = 365.25 * 24 * 60
ET = ZoneInfo("America/New_York")
DEFAULT_WEIGHTS = {
    "gammaPerDollar": 18.0,
    "residual": 14.0,
    "expectedReturn": 42.0,
    "direction": 10.0,
    "ivRv": 12.0,
    "flow": 12.0,
    "minExpectedReturn": 0.04,
}

_CACHE: dict = {"at": 0.0, "payload": None}
_PRIOR_FILE = Path(__file__).resolve().parent / "data" / "prior.json"


def _load_prior():
    try:
        data = json.loads(_PRIOR_FILE.read_text())
    except (OSError, json.JSONDecodeError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    return {
        "spot": data.get("spot"),
        "asOf": data.get("asOf"),
        "quotes": data.get("quotes") if isinstance(data.get("quotes"), list) else [],
        "history": data.get("history") if isinstance(data.get("history"), list) else [],
    }


def _save_prior(prior):
    _PRIOR_FILE.parent.mkdir(parents=True, exist_ok=True)
    _PRIOR_FILE.write_text(json.dumps({
        "spot": prior.get("spot"),
        "asOf": prior.get("asOf"),
        "quotes": prior.get("quotes") or [],
        "history": prior.get("history") or [],
    }))


_PRIOR = _load_prior()
_CRUMB = {"v": "", "at": 0.0}
_COOL = {"until": 0.0}
_LOCK = threading.Lock()
_DISK = "/tmp/spy-desk-last.json"
_BUNDLE = Path(__file__).resolve().parent / "data" / "spy_last.json"
_SPY_FILE = Path(__file__).resolve().parent / "data" / "spy_minutes.json"
_SPX_FILE = Path(__file__).resolve().parent / "data" / "spx_minutes.json"
_IV_FILE = Path(__file__).resolve().parent / "data" / "iv_minutes.json"
_HOSTS = ("https://query1.finance.yahoo.com", "https://query2.finance.yahoo.com")
_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"


def clamp(n, lo, hi):
    return max(lo, min(hi, n))


def n_cdf(x: float) -> float:
    a1, a2, a3, a4, a5, p = 0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429, 0.3275911
    sign = -1 if x < 0 else 1
    t = 1 / (1 + p * abs(x))
    y = 1 - ((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t * math.exp(-x * x / 2)
    return 0.5 * (1 + sign * y)


def n_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)


def d1(s, k, t, sig):
    if t <= 1e-8 or sig <= 1e-6:
        return 8 if s >= k else -8
    return (math.log(s / k) + 0.5 * sig * sig * t) / (sig * math.sqrt(t))


def bs_price(s, k, t, sig, right):
    if t <= 1e-8:
        return max(0.0, s - k if right == "call" else k - s)
    dd1 = d1(s, k, t, sig)
    dd2 = dd1 - sig * math.sqrt(t)
    call = s * n_cdf(dd1) - k * n_cdf(dd2)
    return max(call, 0.0) if right == "call" else max(call - s + k, 0.0)


def greeks(s, k, t, sig, right):
    sig = max(sig, 1e-4)
    tt = max(t, 1e-8)
    dd1 = d1(s, k, tt, sig)
    gamma = n_pdf(dd1) / (s * sig * math.sqrt(tt))
    call_delta = n_cdf(dd1)
    delta = call_delta if right == "call" else call_delta - 1
    theta_year = (-s * n_pdf(dd1) * sig) / (2 * math.sqrt(tt))
    return delta, gamma if math.isfinite(gamma) else 0.0, theta_year / YEAR_MIN


def implied_vol(spot, strike, t, price, right):
    intrinsic = max(0.0, spot - strike if right == "call" else strike - spot)
    if price <= intrinsic + 0.03 or t < 1 / (365.25 * 24 * 4):
        return None
    lo, hi = 0.02, 2.5
    if bs_price(spot, strike, t, hi, right) < price:
        return None
    if bs_price(spot, strike, t, lo, right) > price:
        return None
    for _ in range(36):
        mid = (lo + hi) / 2
        if bs_price(spot, strike, t, mid, right) > price:
            hi = mid
        else:
            lo = mid
    iv = (lo + hi) / 2
    if iv < 0.03 or iv > 2.2:
        return None
    return iv


def _median(xs):
    ys = sorted(v for v in xs if isinstance(v, (int, float)))
    if not ys:
        return None
    n = len(ys)
    return ys[n // 2] if n % 2 else (ys[n // 2 - 1] + ys[n // 2]) / 2


def iv_decay_from_bars(spot_bars, call_bars, put_bars, strike, expiration):
    """ATM IV path of this chain's own call and put, versus the prior three sessions."""
    by_day = {}
    for minute, spot in spot_bars.items():
        dt = datetime.fromtimestamp(int(minute) * 60, ET)
        if dt.weekday() >= 5:
            continue
        clock = dt.hour * 60 + dt.minute
        if clock < 9 * 60 + 30 or clock >= 16 * 60:
            continue
        offset = clock - (9 * 60 + 30)
        t_years = (expiration - int(minute) * 60) / (365.25 * 24 * 3600)
        ivs = []
        for bars, right in ((call_bars, "call"), (put_bars, "put")):
            price = bars.get(minute)
            if price is None:
                continue
            iv = implied_vol(spot, strike, t_years, price, right)
            if iv is not None:
                ivs.append(iv)
        if not ivs:
            continue
        day = dt.strftime("%Y-%m-%d")
        by_day.setdefault(day, []).append((offset, sum(ivs) / len(ivs)))
    days = sorted(by_day)
    usable = []
    for day in days:
        pts = by_day[day]
        if len(pts) < 40:
            continue
        buckets = [[] for _ in range(78)]
        for offset, iv in pts:
            b = min(77, offset // 5)
            buckets[b].append(iv)
        level = [_median(b) for b in buckets]
        # carry a bucket only from a real print; do not fill long gaps
        open_iv = next((v for v in level[:6] if v is not None), None)
        if open_iv is None:
            continue
        change = [None if v is None else v - open_iv for v in level]
        last_iv = next((v for v in reversed(level) if v is not None), open_iv)
        usable.append({"day": day, "open": open_iv, "last": last_iv, "level": level, "change": change})
    if not usable:
        return None
    latest = usable[-1]
    refs = usable[-4:-1]
    reference = []
    for i in range(78):
        xs = [row["change"][i] for row in refs if row["change"][i] is not None]
        reference.append(sum(xs) / len(xs) if xs else None)
    ref_end = [row["last"] - row["open"] for row in refs]
    return {
        "strike": strike,
        "sessionDate": latest["day"],
        "refDates": [row["day"] for row in refs],
        "openIv": r3(latest["open"]),
        "lastIv": r3(latest["last"]),
        "change": r3(latest["last"] - latest["open"]),
        "refChange": r3(sum(ref_end) / len(ref_end)) if ref_end else None,
        "session": [None if v is None else r3(v) for v in latest["change"]],
        "reference": [None if v is None else r3(v) for v in reference],
    }


def occ_symbol(expiration, right, strike):
    day = datetime.fromtimestamp(expiration, timezone.utc).strftime("%y%m%d")
    side = "C" if right == "call" else "P"
    return f"SPY{day}{side}{int(round(strike * 1000)):08d}"


def _minute_bars(opener, symbol):
    raw = json.loads(_get(opener, "https://query1.finance.yahoo.com/v8/finance/chart/" + symbol + "?interval=1m&range=5d&includePrePost=false"))
    result = raw["chart"]["result"][0]
    stamps = result.get("timestamp") or []
    closes = result["indicators"]["quote"][0]["close"]
    bars = {}
    for stamp, price in zip(stamps, closes):
        if isinstance(price, (int, float)) and price > 0:
            bars[int(stamp) // 60] = float(price)
    return bars


def chain_iv_decay(opener, spot, expiration):
    strike = float(round(spot))
    call = _minute_bars(opener, occ_symbol(expiration, "call", strike))
    put = _minute_bars(opener, occ_symbol(expiration, "put", strike))
    spy = _minute_bars(opener, "SPY")
    return iv_decay_from_bars(spy, call, put, strike, expiration)


def gauss(rng):
    u = v = 0.0
    while u == 0:
        u = rng.random()
    while v == 0:
        v = rng.random()
    return math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v)


def median(xs):
    if not xs:
        return 0.0
    s = sorted(xs)
    return s[len(s) // 2]


def svi_w(k, p):
    x = k - p["m"]
    return p["a"] + p["b"] * (p["rho"] * x + math.sqrt(x * x + p["sigma"] * p["sigma"]))


def fit_svi(pts):
    w0 = max(median([p["w"] for p in pts]) or 1e-4, 1e-8)
    if len(pts) < 5:
        return {"a": w0, "b": w0, "rho": -0.2, "m": 0.0, "sigma": 0.1}, 1.0
    best = {"a": w0 * 0.55, "b": max(w0 * 1.1, 1e-6), "rho": -0.3, "m": 0.0, "sigma": 0.12}
    scale = {"a": w0, "b": w0, "rho": 0.2, "m": 0.04, "sigma": 0.06}

    def loss(p):
        if p["b"] <= 0 or p["sigma"] <= 0.01 or abs(p["rho"]) >= 0.999:
            return 1e9
        if p["b"] * (1 + abs(p["rho"])) > 4:
            return 1e6
        s = 0.0
        for pt in pts:
            w = svi_w(pt["k"], p)
            if w <= 0:
                return 1e6
            z = (w - pt["w"]) / w0
            az = abs(z)
            s += z * z if az < 1.5 else 1.5 * (2 * az - 1.5)
        return s / len(pts)

    step, best_l = 1.0, loss(best)
    for _ in range(70):
        for key in ("a", "b", "rho", "m", "sigma"):
            for direction in (1, -1):
                trial = dict(best)
                trial[key] = best[key] + direction * step * scale[key]
                if key == "rho":
                    trial["rho"] = clamp(trial["rho"], -0.95, 0.95)
                if key == "a":
                    trial["a"] = max(1e-8, trial["a"])
                if key == "b":
                    trial["b"] = clamp(trial["b"], 1e-8, 2)
                if key == "sigma":
                    trial["sigma"] = clamp(trial["sigma"], 0.02, 1.2)
                if key == "m":
                    trial["m"] = clamp(trial["m"], -0.4, 0.4)
                val = loss(trial)
                if val < best_l:
                    best, best_l = trial, val
        step *= 0.86
    raw = sum((svi_w(pt["k"], best) - pt["w"]) ** 2 for pt in pts)
    return best, math.sqrt(raw / len(pts))


def et_parts(now: datetime):
    local = now.astimezone(ET)
    mins = local.hour * 60 + local.minute
    open_ = local.weekday() < 5 and 9 * 60 + 30 <= mins < 16 * 60
    to_close = (16 * 60 - mins) if open_ else 0
    return open_, to_close, local.strftime("%Y-%m-%d")


def ret(closes, n):
    if len(closes) <= n:
        return 0.0
    prev = closes[-1 - n]
    return closes[-1] / prev - 1 if prev > 0 else 0.0


def mc_book(rng, spot, t_exp, horizon_min, path_sig, spike_p, spike_mult, drift, legs, debit, take_profit, n, iv_decay=0.0):
    h = max(horizon_min, 1) / YEAR_MIN
    remain = max(t_exp - h, 1 / YEAR_MIN)
    path_sig = max(path_sig, 0.04)
    pnl = 0.0
    hits = 0
    for _ in range(n):
        z = gauss(rng) + drift
        st = spot * math.exp(-0.5 * path_sig * path_sig * h + path_sig * math.sqrt(h) * z)
        spike = rng.random() < spike_p
        value = 0.0
        for leg in legs:
            base = max(leg["iv"], 0.04)
            end_iv = max(0.04, base + iv_decay)
            sig = end_iv * (spike_mult if spike else 1)
            anchor = bs_price(spot, leg["strike"], t_exp, base, leg["right"])
            nxt = bs_price(st, leg["strike"], remain, sig, leg["right"])
            theo = (leg["mid"] * nxt) / anchor if anchor > 0.02 else nxt
            value += leg["qty"] * max(0.0, theo - leg["half"])
        if value >= take_profit:
            hits += 1
        pnl += min(value, take_profit) - debit
    mean = pnl / n
    return (mean / debit if debit > 0 else 0.0), hits / n


def move_needed(gain, abs_delta, gamma, spot):
    if gain <= 0:
        return 0.0
    quad = 0.5 * gamma * spot * spot
    lin = abs_delta * spot
    if quad < 1e-6:
        return gain / lin if lin > 1 else 9.0
    return (-lin + math.sqrt(lin * lin + 4 * quad * gain)) / (2 * quad)


def target_inside(debit, abs_delta, gamma, spot, band, scale=1.0):
    room = abs_delta * spot * band + 0.5 * gamma * spot * spot * band * band
    if not (room > debit * 0.05):
        return None
    sized = debit / max(scale, 1e-6)
    want = debit * (0.42 if sized < 0.45 else 0.26 if sized < 1.3 else 0.16)
    gain = min(max(want, debit * 0.05), room)
    tp = round((debit + gain) * 100) / 100
    need = move_needed(tp - debit, abs_delta, gamma, spot)
    step = max(0.01, round(debit * 0.002, 2))
    while need > band and tp >= debit + step:
        tp = round((tp - step) * 100) / 100
        need = move_needed(max(tp - debit, 0), abs_delta, gamma, spot)
    if not (tp > debit) or need > band:
        return None
    return tp, need


def r2(n):
    return round(n * 100) / 100


def r3(n):
    return round(n * 1000) / 1000


def _blank_flow(label, history, hold_prior=False):
    return {
        "ready": False, "minutes": 0, "dSpot": 0, "optImpulse": 0, "spotImpulse": 0, "lead": 0,
        "callPremium": 0, "putPremium": 0, "callPrints": 0, "putPrints": 0, "callRich": 0, "putRich": 0,
        "skewShift": 0, "persistence": 0, "building": False, "leading": False, "label": label,
        "strikes": [], "history": history, "holdPrior": hold_prior,
    }


def _wing_iv(rows, spot, right):
    xs = [r["iv"] for r in rows if r["right"] == right and (r["strike"] > spot * 1.004 if right == "call" else r["strike"] < spot * 0.996)]
    return median(xs)


def read_flow(chain, spot, as_of, expected_move15, prior):
    if not prior or not prior.get("quotes"):
        return _blank_flow("Snapshot saved. The next scan compares it with this chain and reads premium the spot move does not explain.", [])
    try:
        minutes = (datetime.fromisoformat(as_of) - datetime.fromisoformat(prior["asOf"])).total_seconds() / 60
    except Exception:
        minutes = 0
    if not math.isfinite(minutes) or minutes > 90:
        return _blank_flow("Last chain is too old to read a shift. This pass starts the tape again.", [])
    if minutes < 0.25:
        return _blank_flow(
            "Snapshot kept. That scan was too soon to see a shift, so the earlier chain was not replaced. Wait about a minute.",
            prior.get("history") or [],
            True,
        )
    prev = {f"{q['right']}:{q['strike']}": q for q in prior["quotes"]}
    d_s = spot - prior["spot"]
    num = den = call_prem = put_prem = call_prints = put_prints = 0.0
    call_rich_n = call_rich_d = put_rich_n = put_rich_d = 0.0
    strikes = []
    for c in chain:
        p = prev.get(f"{c['right']}:{c['strike']}")
        if not p:
            continue
        expected = p["mid"] + p["delta"] * d_s + 0.5 * p["gamma"] * d_s * d_s + p["thetaPerMin"] * minutes
        residual = c["mid"] - expected
        d_vol = max(0.0, c["volume"] - p["volume"])
        d_iv = c["iv"] - p["iv"]
        w = d_vol if d_vol > 0 else 0.2
        edge = residual / max(p["mid"], 0.05)
        sign = 1 if c["right"] == "call" else -1
        num += edge * sign * w
        den += w
        if c["right"] == "call":
            call_prem += d_vol * c["mid"]
            call_prints += d_vol
            call_rich_n += residual * w
            call_rich_d += w
        else:
            put_prem += d_vol * c["mid"]
            put_prints += d_vol
            put_rich_n += residual * w
            put_rich_d += w
        strikes.append({"strike": c["strike"], "right": c["right"], "residual": residual, "dVol": d_vol, "dIv": d_iv, "w": w})
    if den <= 0:
        return _blank_flow("No overlapping strikes to compare.", prior.get("history") or [])
    quote_impulse = clamp((num / den) / 0.04, -1, 1)
    printed = call_prints + put_prints
    print_impulse = clamp(((call_prem - put_prem) / max(call_prem + put_prem, 1)) / 0.4, -1, 1) if printed >= 25 else 0
    w_print = 0.4 if printed >= 25 else 0
    opt_impulse = clamp(quote_impulse * (1 - w_print) + print_impulse * w_print, -1, 1)
    if minutes > 20:
        opt_impulse *= 0.6
    spot_ret = d_s / prior["spot"] if prior["spot"] else 0
    spot_impulse = clamp(spot_ret / max(expected_move15, 0.0008), -1, 1)
    lead = clamp(opt_impulse - spot_impulse, -1, 1)
    history = list(prior.get("history") or [])
    history.append({"t": as_of, "impulse": r3(opt_impulse), "spotRet": r3(spot_ret)})
    history = history[-8:]
    side_sign = 0 if opt_impulse == 0 else (1 if opt_impulse > 0 else -1)
    recent = history[-4:]
    held = 0 if side_sign == 0 else sum(1 for h in recent if (1 if h["impulse"] > 0 else -1 if h["impulse"] < 0 else 0) == side_sign and abs(h["impulse"]) >= 0.12)
    persistence = side_sign * clamp(held / 4, 0, 1)
    prev_impulse = prior["history"][-1]["impulse"] if prior.get("history") else 0
    building = abs(opt_impulse) >= 0.22 and held >= 2 and abs(opt_impulse) + 0.04 >= abs(prev_impulse)
    spot_sign = 0 if spot_impulse == 0 else (1 if spot_impulse > 0 else -1)
    opposed = abs(opt_impulse) >= 0.25 and side_sign != 0 and spot_sign != 0 and spot_sign != side_sign and abs(spot_impulse) > 0.35
    leading = abs(opt_impulse) >= 0.25 and not opposed and abs(spot_impulse) < max(0.22, abs(opt_impulse) * 0.65)
    skew_shift = _wing_iv(chain, spot, "put") - _wing_iv(chain, spot, "call") - (_wing_iv(prior["quotes"], prior["spot"], "put") - _wing_iv(prior["quotes"], prior["spot"], "call"))
    side = "call" if opt_impulse > 0.12 else "put" if opt_impulse < -0.12 else "flat"
    label = "Quotes are tracking the spot. No extra demand on either wing yet."
    if side != "flat":
        name = "Call" if side == "call" else "Put"
        names = name + "s"
        if leading and building:
            label = f"{names} are being paid up ahead of the spot, and that bid has held across the last reads."
        elif leading:
            label = f"{name} premium is richer than the spot move explains. The tape has not caught up."
        elif opposed:
            label = "Option demand and the spot are pulling apart. Treat the lean as contested."
        elif building:
            label = f"{name} demand is building, and the spot is already moving with it."
        else:
            label = f"{names} are slightly richer than the hedge. Not a lead yet."
    if minutes > 20:
        label += " The gap between chains was long, so this read is softer."
    strikes.sort(key=lambda s: abs(s["residual"]) * s["w"], reverse=True)
    top = [{
        "strike": s["strike"], "right": s["right"], "residual": r3(s["residual"]),
        "dVol": round(s["dVol"]), "dIv": r3(s["dIv"]),
    } for s in strikes[:6]]
    return {
        "ready": True, "minutes": r3(minutes), "dSpot": r3(d_s), "optImpulse": r3(opt_impulse),
        "spotImpulse": r3(spot_impulse), "lead": r3(lead), "callPremium": r2(call_prem), "putPremium": r2(put_prem),
        "callPrints": round(call_prints), "putPrints": round(put_prints),
        "callRich": r3(call_rich_n / call_rich_d if call_rich_d else 0),
        "putRich": r3(put_rich_n / put_rich_d if put_rich_d else 0),
        "skewShift": r3(skew_shift), "persistence": r3(persistence), "building": building, "leading": leading,
        "label": label, "strikes": top, "history": history, "holdPrior": False,
    }


def order_flow(closes, volumes, chain):
    buy = sell = buy15 = sell15 = delta = 0.0
    n = len(closes)
    for i in range(1, n):
        v = max(0.0, volumes[i] if i < len(volumes) else 0.0)
        up = closes[i] > closes[i - 1]
        dn = closes[i] < closes[i - 1]
        b = v if up else (0.0 if dn else v / 2)
        s = v if dn else (0.0 if up else v / 2)
        buy += b
        sell += s
        if i >= n - 15:
            buy15 += b
            sell15 += s
        delta += b - s

    def imb(b, s):
        return (b - s) / (b + s) if b + s > 0 else 0.0

    call_n = call_w = put_n = put_w = 0.0
    for c in chain:
        spread = c["ask"] - c["bid"]
        px = float(c.get("last") or 0)
        if not (spread > 0.01 and px > 0):
            continue
        loc = clamp((px - c["bid"]) / spread, 0, 1)
        lift = (loc - 0.5) * 2
        w = max(c["volume"], 1) * max(abs(c["delta"]), 0.05)
        if c["right"] == "call":
            call_n += lift * w
            call_w += w
        else:
            put_n += lift * w
            put_w += w
    call_lift = 0.0
    put_lift = 0.0
    book = 0.0
    tape = imb(buy, sell)
    recent = imb(buy15, sell15)
    score = r3(clamp(recent, -1, 1))
    tape_side = "buyers" if recent > 0.12 else "sellers" if recent < -0.12 else "flat"
    label = "Up-volume and down-volume are balanced on the last 15 minutes."
    if tape_side == "buyers":
        label = "Up-volume is ahead on the last 15 minutes."
    elif tape_side == "sellers":
        label = "Down-volume is ahead on the last 15 minutes."
    return {
        "score": score, "tape": r3(tape), "recent": r3(recent), "book": 0.0,
        "callLift": 0.0, "putLift": 0.0,
        "buy": round(buy), "sell": round(sell), "delta": round(delta), "label": label,
    }


def _read_rows(path):
    try:
        rows = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return []
    return rows if isinstance(rows, list) else []


def record_spx_minutes(stamps, closes):
    """Keep actual 1-minute SPX prints. Prices only, no filled bars."""
    rows = _read_rows(_SPX_FILE)
    have = {row.get("t") for row in rows}
    for stamp, price in zip(stamps or [], closes or []):
        if not isinstance(price, (int, float)) or price < 1000 or not stamp:
            continue
        dt = datetime.fromtimestamp(int(stamp), ET)
        if dt.weekday() >= 5:
            continue
        clock = dt.hour * 60 + dt.minute
        if clock < 9 * 60 + 30 or clock >= 16 * 60:
            continue
        key = dt.strftime("%Y-%m-%dT%H:%M")
        if key in have:
            continue
        rows.append({"t": key, "day": dt.strftime("%Y-%m-%d"), "min": clock - (9 * 60 + 30), "c": round(float(price), 4)})
        have.add(key)
    if not rows:
        return
    rows.sort(key=lambda row: row["t"])
    _SPX_FILE.parent.mkdir(parents=True, exist_ok=True)
    _SPX_FILE.write_text(json.dumps(rows[-8000:]))
    _gh_write("data/spx_minutes.json", _SPX_FILE.read_text(), "Save SPX minutes")


def _spx_minute_rows():
    rows = [row for row in _read_rows(_SPX_FILE) if isinstance(row.get("c"), (int, float)) and row["c"] > 1000]
    if rows:
        return rows
    return [row for row in _read_rows(_SPY_FILE) if isinstance(row.get("c"), (int, float)) and row["c"] > 1000]


def _range_rv(window):
    if len(window) < 4:
        return None
    last = window[-1]["c"]
    if last <= 0:
        return None
    span = window[-1]["min"] - window[0]["min"]
    if span <= 0 or span > 8:
        return None
    width = (max(row["c"] for row in window) - min(row["c"] for row in window)) / last
    return (width / math.sqrt(span / YEAR_MIN)) * 0.55


def _rv_series(day_rows):
    ordered = sorted(day_rows, key=lambda row: row["min"])
    out = []
    for i in range(len(ordered)):
        window = ordered[max(0, i - 5): i + 1]
        rv = _range_rv(window)
        if rv is None:
            continue
        out.append({"min": ordered[i]["min"], "rv": r3(rv)})
    return out


def vol_state(live_iv):
    bars = _spx_minute_rows()
    by_day = {}
    for row in bars:
        by_day.setdefault(row["day"], []).append(row)
    iv_bars = _read_rows(Path(__file__).resolve().parent / "data" / "iv_minutes.json")
    iv_by = {}
    for row in iv_bars:
        iv_by.setdefault(row["day"], []).append(row)
    base = {
        "sessionDate": "",
        "liveIv": r3(live_iv) if live_iv else None,
        "refIv": r3(live_iv) if live_iv else None,
        "avgImplied": None,
        "avgReady": False,
        "impliedSessions": len(iv_by),
        "rvNow": None,
        "spike": False,
        "flex": 0.0,
        "lift": 0.0,
        "rv": [],
        "implied": [],
        "impliedAvg": [],
        "spikes": [],
        "note": "No SPX minute bars are stored yet, so realized vol is not plotted.",
    }
    if not by_day:
        return base
    latest = sorted(by_day)[-1]
    rv = _rv_series(by_day[latest])
    implied = []
    if latest in iv_by:
        implied = [{"min": row["min"], "atmIv": row["atmIv"]} for row in sorted(iv_by[latest], key=lambda row: row["min"])]
    complete = [day for day in sorted(iv_by) if len(iv_by[day]) >= 30]
    ref_days = complete[-2:]
    avg_ready = len(ref_days) >= 2
    implied_avg = []
    avg_level = None
    if avg_ready:
        levels = []
        for day in ref_days:
            vals = [row["atmIv"] for row in iv_by[day]]
            levels.append(sum(vals) / len(vals))
        avg_level = sum(levels) / len(levels)
        for minute in range(391):
            found = []
            for day in ref_days:
                hit = next((row["atmIv"] for row in iv_by[day] if row["min"] == minute), None)
                if hit is not None:
                    found.append(hit)
            if len(found) == len(ref_days):
                implied_avg.append({"min": minute, "atmIv": r3(sum(found) / len(found))})
    ref_iv = avg_level if avg_ready and avg_level else live_iv
    spikes = []
    for point in rv:
        ref = ref_iv
        if implied_avg:
            hit = next((row["atmIv"] for row in implied_avg if row["min"] == point["min"]), None)
            if hit is not None:
                ref = hit
        if ref and point["rv"] > ref * 1.5:
            spikes.append(point["min"])
    rv_now = rv[-1]["rv"] if rv else None
    today_iv = implied[-1]["atmIv"] if implied else live_iv
    slope = 0.0
    if len(implied) >= 3:
        window = implied[-15:]
        span = window[-1]["min"] - window[0]["min"]
        if span >= 2:
            slope = (window[-1]["atmIv"] - window[0]["atmIv"]) / span
    lift = (today_iv / avg_level - 1) if avg_ready and avg_level else 0.0
    flex = clamp(lift / 0.25, 0, 1) if lift > 0.02 else 0.0
    spike = bool(rv_now and ref_iv and rv_now > ref_iv * 1.5)
    if avg_ready:
        note = f"Realized is the 5-minute range of the SPX tape, on the same scale as the chain IV. Dashed is the average implied vol of {', '.join(ref_days)}, only at minutes those sessions were stored. A spike is realized more than 1.5× that average."
    else:
        note = "Realized is the 5-minute range of stored SPX minute bars. The flat line is the chain's ATM IV at the last read. The day's implied path and the 3-session average are drawn only from minutes this desk has stored. A spike is realized more than 1.5× that implied reference."
    return {
        "sessionDate": latest,
        "liveIv": r3(live_iv) if live_iv else None,
        "refIv": r3(ref_iv) if ref_iv else None,
        "avgImplied": r3(avg_level) if avg_level else None,
        "avgReady": avg_ready,
        "impliedSessions": len(iv_by),
        "rvNow": r3(rv_now) if rv_now else None,
        "spike": spike,
        "flex": r3(flex),
        "lift": r3(lift),
        "ivSlope": r3(slope),
        "rv": rv,
        "implied": implied,
        "impliedAvg": implied_avg,
        "spikes": spikes,
        "note": note,
    }


def analyze(tape, weights=None, prior=None):
    weights = {**DEFAULT_WEIGHTS, **(weights or {})}
    spot = tape["spot"]
    now = datetime.fromisoformat(tape["asOf"].replace("Z", "+00:00"))
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    open_, to_close, ymd = et_parts(now)
    exp = datetime.fromtimestamp(tape["expiration"], tz=timezone.utc)
    minutes_to_expiry = max(1.0, (exp - now).total_seconds() / 60)
    t_exp = minutes_to_expiry / YEAR_MIN
    exp_day = exp.astimezone(ET).strftime("%Y-%m-%d")
    same_day = exp_day == ymd

    raw_v = tape.get("volumes") or []
    paired = []
    for i, c in enumerate(tape["closes"]):
        if isinstance(c, (int, float)) and c > 0:
            paired.append((float(c), float(raw_v[i]) if i < len(raw_v) else 0.0))
    closes = [c for c, _ in paired]
    volumes = [v for _, v in paired]
    last = closes[-1] if closes else spot
    window = closes[-30:]
    range30 = (max(window) - min(window)) / last if len(window) > 2 else 0.004
    realized = (range30 / math.sqrt(30 / YEAR_MIN)) * 0.55 if range30 > 0 else 0.16

    priced = []
    for c in tape["contracts"]:
        mid = (c["bid"] + c["ask"]) / 2
        if mid > 0.02 and 0.02 < c["iv"] < 3 and abs(c["strike"] - spot) / spot < 0.08:
            priced.append({**c, "mid": mid})

    near = sorted(priced, key=lambda c: abs(c["strike"] - spot))[:6]
    atm_iv = median([c["iv"] for c in near]) or 0.16

    pts = []
    for c in priced:
        wing = c["strike"] >= spot if c["right"] == "call" else c["strike"] <= spot
        log_k = abs(math.log(c["strike"] / spot))
        if wing and c["mid"] > 0.08 and log_k < 0.045 and atm_iv * 0.5 < c["iv"] < atm_iv * 2.2:
            pts.append({"k": math.log(c["strike"] / spot), "w": c["iv"] * c["iv"] * t_exp})
    params, rmse = fit_svi(pts)

    chain = []
    for c in priced:
        delta, gamma, theta = greeks(spot, c["strike"], t_exp, c["iv"], c["right"])
        fitted_var = max(svi_w(math.log(c["strike"] / spot), params), 1e-8)
        fitted = math.sqrt(fitted_var / t_exp)
        chain.append({**c, "delta": delta, "gamma": gamma, "thetaPerMin": theta, "fittedIv": fitted, "residual": c["iv"] - fitted})

    calls = [c for c in chain if c["right"] == "call"]
    puts = [c for c in chain if c["right"] == "put"]
    otm_call = median([c["iv"] for c in calls if c["strike"] > spot * 1.004])
    otm_put = median([c["iv"] for c in puts if c["strike"] < spot * 0.996])
    call_vol = sum(c["volume"] for c in calls)
    put_vol = sum(c["volume"] for c in puts)
    ret5, ret15, ret30 = ret(closes, 5), ret(closes, 15), ret(closes, 30)
    price_dir = clamp(ret5 * 80 + ret15 * 120 + ret30 * 60, -3, 3)
    vol = vol_state(atm_iv)
    ref_iv = vol["refIv"] or atm_iv
    rv_now = vol["rvNow"] or 0
    spike_now = bool(vol["spike"])
    flex = vol["flex"] or 0
    forecast = atm_iv * 0.4 + realized * 0.6 if realized > atm_iv else atm_iv
    if spike_now and rv_now > ref_iv:
        forecast = max(forecast, ref_iv * 0.45 + rv_now * 0.55)
    hurdle = weights["minExpectedReturn"] * (1 - 0.25 * flex)
    expected_move15 = forecast * math.sqrt(15 / YEAR_MIN)
    flow = read_flow(chain, spot, tape["asOf"], expected_move15, prior)
    ofi = order_flow(closes, volumes, chain)
    direction = clamp(price_dir + ((flow["optImpulse"] * 1.15 + (flow["lead"] * 0.35 if flow["leading"] else 0)) if flow["ready"] else 0) + ofi["score"] * 0.5, -3, 3)

    features = {
        "spot": spot,
        "atmIv": atm_iv,
        "expectedMove15": expected_move15,
        "expectedMove30": forecast * math.sqrt(30 / YEAR_MIN),
        "expectedMove60": forecast * math.sqrt(60 / YEAR_MIN),
        "ret5": ret5,
        "ret15": ret15,
        "ret30": ret30,
        "range30": range30,
        "realizedAnn": realized,
        "forecastVol": forecast,
        "ivRvGap": realized - atm_iv,
        "direction": direction,
        "ivSkew": (otm_put or atm_iv) - (otm_call or atm_iv),
        "pcVolume": (call_vol / put_vol) if put_vol else 1,
        "minutesToExpiry": minutes_to_expiry,
        "minutesToClose": to_close,
        "sameDay": same_day,
        "marketOpen": open_,
        "expiryLabel": exp_day,
        "asOf": tape["asOf"],
        "sviError": rmse,
        "rv5": rv_now,
        "ivAvg3": vol["avgImplied"],
        "ivLift": vol["lift"],
        "ivFlex": flex,
        "rvSpike": spike_now,
        "crush": crush,
    }

    scale = 10.0 if spot > 2000 else 1.0
    hold_cap = max(8, min(to_close or 30, 60)) if same_day else 60
    if flex > 0:
        hold_cap = min((to_close or 90) if same_day else 90, hold_cap + round(15 * flex))
    rich = max(forecast - atm_iv, 0)
    cheapness = clamp(rich / max(atm_iv, 0.08), 0, 1)
    spike_mult = 1.12 + 0.18 * cheapness
    open_min = max(0.0, 390.0 - float(to_close or 0)) if open_ else 390.0
    slope = float(vol.get("ivSlope") or 0)
    # Predictable sharp drops, not the slow session drift.
    # Open: overnight premium is sold in the first 20 minutes, about 1.8 vol points.
    # Close: a same-day expiry usually gives back IV in the last 30 minutes, about 1.2.
    open_left = max(0.0, 20.0 - open_min)
    close_left = max(0.0, 30.0 - float(to_close or 0)) if same_day else 0.0
    crush = "open" if open_left > 0 else "close" if close_left > 0 else ""
    rng = random.Random((round(spot * 100) * 131 + tape["expiration"] // 60) & 0xFFFFFFFF)

    def iv_decay_for(mins):
        hold = max(mins, 1)
        drift = slope * hold
        open_hit = 0.018 * min(hold, open_left) / 20.0 if open_left else 0.0
        close_hit = 0.012 * min(hold, close_left) / 30.0 if close_left else 0.0
        steep = min(0.0, slope) * hold if slope < -0.001 else 0.0
        return clamp(drift - open_hit - close_hit + steep, -0.08, 0.04)

    def band_for(mins):
        forecast_move = forecast * math.sqrt(max(mins, 1) / YEAR_MIN)
        range_cap = max(range30, 0.0006)
        if flex > 0:
            opened = range_cap + (forecast_move - range_cap) * flex
            return min(forecast_move, max(opened, range_cap))
        return min(forecast_move, range_cap)

    def quote(c):
        bid = float(c.get("bid") or 0)
        ask = float(c.get("ask") or 0)
        if bid <= 0 or ask <= bid:
            return 0.0, 0.0, 0.0, True
        half = (ask - bid) / 2
        wide = c["mid"] > 0 and (ask - bid) > c["mid"] * 0.4
        return bid, ask, half, wide

    singles, bench = [], []
    pool = [c for c in chain if scale * 0.06 <= c["mid"] <= scale * 0.8 and 0.03 <= abs(c["delta"]) <= 0.45]
    pool.sort(key=lambda c: abs(abs(c["delta"]) - 0.22))
    for c in pool[:40]:
        bid, ask, half, wide = quote(c)
        if wide or ask <= 0 or ask < 0.08 * scale or ask > 0.8 * scale:
            continue
        align = direction if c["right"] == "call" else -direction
        flow_align = (flow["optImpulse"] if c["right"] == "call" else -flow["optImpulse"]) if flow["ready"] else 0
        horizons = []
        for mins in (10, 15, 25):
            m = min(mins, hold_cap, 25)
            if m >= 8 and m not in horizons:
                horizons.append(m)
        picked = None
        for duration in horizons:
            band = band_for(duration)
            sized = target_inside(ask, abs(c["delta"]), c["gamma"], spot, band, scale)
            if not sized:
                continue
            tp, need = sized
            theta_drag = abs(c["thetaPerMin"]) * duration
            ev, prob = mc_book(
                rng, spot, t_exp, duration, forecast, 0.05 * cheapness, spike_mult,
                clamp(align, -1.2, 1.2) * 0.22,
                [{"right": c["right"], "strike": c["strike"], "qty": 1, "iv": c["iv"], "mid": c["mid"], "half": half}],
                ask, tp, 80, iv_decay_for(duration),
            )
            if picked is None or ev > picked["ev"]:
                picked = {"duration": duration, "band": band, "tp": tp, "need": need, "ev": ev, "prob": prob, "theta": theta_drag, "bid": bid}
        if not picked or picked["bid"] + 1e-9 >= picked["tp"]:
            continue
        g_per = c["gamma"] / ask
        snap = _signal_snap(features, ofi, flow, {
            "residual": c["residual"],
            "align": align,
            "flowAlign": flow_align,
            "gammaPerDollar": g_per,
            "moneyness": abs(c["strike"] - spot) / spot,
            "absDelta": abs(c["delta"]),
            "spreadPct": (c["ask"] - c["bid"]) / c["mid"] if c["mid"] else 0,
            "volume": c.get("volume") or 0,
        })
        score = (
            g_per * weights["gammaPerDollar"]
            - c["residual"] * weights["residual"]
            + picked["ev"] * weights["expectedReturn"]
            + max(align, 0) * weights["direction"]
            + max(flow_align, 0) * weights.get("flow", 12)
            + max(features["ivRvGap"], 0) * weights["ivRv"]
            + _discovered_score(weights, snap)
        )
        thesis = (
            f"residual {c['residual'] * 100:.1f} vol pts vs the fit · "
            f"path {forecast * 100:.0f}% vs mark {c['iv'] * 100:.0f}% · "
            f"pay the ask ${ask:.2f}, target needs {picked['need'] * 100:.2f}% inside a {picked['band'] * 100:.2f}% band · "
            f"reprice already includes ~${picked['theta']:.2f} of decay"
        )
        if flow["ready"] and flow_align > 0.2:
            thesis += " · " + ("option demand is ahead of the spot on this side" if flow["leading"] else "option demand leans this side")
        if flex > 0:
            thesis += " · live IV is above its 3-session average, so the target is allowed farther toward the forecast move"
        elif spike_now:
            thesis += " · the last 5 minutes realized more than 1.5× the implied reference, so the path uses that spike"
        idea = {
            "id": f"{c['right']}-{c['strike']}",
            "kind": "single",
            "label": f"{c['strike']:g} {'Call' if c['right'] == 'call' else 'Put'}",
            "legs": [{"right": c["right"], "strike": c["strike"], "qty": 1, "mid": c["mid"], "delta": c["delta"]}],
            "debit": r2(ask),
            "sellBid": r2(bid),
            "takeProfit": picked["tp"],
            "expectedReturn": r3(picked["ev"]),
            "estProb": r3(picked["prob"]),
            "durationMin": picked["duration"],
            "holdReason": (
                f"Hold {picked['duration']} min. A single is capped at 25 min because it is unhedged. "
                f"Tried 10, 15 and 25 and kept the one with the best expected return. "
                f"Closes earlier if a later chain's bid is at ${picked['tp']:.2f}."
            ),
            "requiredMove": picked["need"],
            "band": picked["band"],
            "score": score,
            "netDelta": r3(c["delta"]),
            "residual": c["residual"],
            "thesis": thesis,
            "snap": snap,
        }
        (singles if picked["ev"] >= hurdle else bench).append(idea)

    combos = []
    cands_c = sorted([c for c in calls if scale * 0.1 <= c["mid"] <= scale * 2.4 and 0.12 <= abs(c["delta"]) <= 0.45], key=lambda c: abs(c["strike"] - spot))[:6]
    cands_p = sorted([c for c in puts if scale * 0.1 <= c["mid"] <= scale * 2.4 and 0.12 <= abs(c["delta"]) <= 0.45], key=lambda c: abs(c["strike"] - spot))[:6]
    for call in cands_c:
        for put in cands_p:
            if abs(call["strike"] - put["strike"]) > spot * 0.03:
                continue
            for cq in (1, 2):
                for pq in (1, 2):
                    net_delta = cq * call["delta"] + pq * put["delta"]
                    if abs(net_delta) > 0.12:
                        continue
                    bid_c, ask_c, half_c, wide_c = quote(call)
                    bid_p, ask_p, half_p, wide_p = quote(put)
                    if wide_c or wide_p:
                        continue
                    debit = cq * ask_c + pq * ask_p
                    sell = cq * bid_c + pq * bid_p
                    if debit < 0.3 * scale or debit > 4.5 * scale:
                        continue
                    duration = min(40, hold_cap)
                    band = band_for(duration)
                    gamma = cq * call["gamma"] + pq * put["gamma"]
                    sized = target_inside(debit, abs(net_delta), gamma, spot, band, scale)
                    if not sized:
                        continue
                    tp, need = sized
                    if sell + 1e-9 >= tp:
                        continue
                    theta_drag = (abs(call["thetaPerMin"]) * cq + abs(put["thetaPerMin"]) * pq) * duration
                    ev, prob = mc_book(
                        rng, spot, t_exp, duration, forecast, 0.22 * cheapness, spike_mult, 0,
                        [
                            {"right": "call", "strike": call["strike"], "qty": cq, "iv": call["iv"], "mid": call["mid"], "half": half_c},
                            {"right": "put", "strike": put["strike"], "qty": pq, "iv": put["iv"], "mid": put["mid"], "half": half_p},
                        ],
                        debit, tp, 60, iv_decay_for(duration),
                    )
                    structure = "straddle" if abs(call["strike"] - put["strike"]) < spot * 0.004 else "strangle"
                    residual = (call["residual"] + put["residual"]) / 2
                    snap = _signal_snap(features, ofi, flow, {
                        "residual": residual,
                        "align": 0,
                        "flowAlign": 0,
                        "gammaPerDollar": gamma / debit,
                        "moneyness": abs(call["strike"] - spot) / spot,
                        "absDelta": abs(net_delta),
                        "spreadPct": ((call["ask"] - call["bid"]) + (put["ask"] - put["bid"])) / debit if debit else 0,
                        "volume": (call.get("volume") or 0) + (put.get("volume") or 0),
                    })
                    idea = {
                        "id": f"{structure}-{call['strike']}c{cq}-{put['strike']}p{pq}",
                        "kind": structure,
                        "label": f"{call['strike']:g}C ×{cq} / {put['strike']:g}P ×{pq}",
                        "legs": [
                            {"right": "call", "strike": call["strike"], "qty": cq, "mid": call["mid"], "delta": call["delta"]},
                            {"right": "put", "strike": put["strike"], "qty": pq, "mid": put["mid"], "delta": put["delta"]},
                        ],
                        "debit": r2(debit),
                        "sellBid": r2(sell),
                        "takeProfit": tp,
                        "expectedReturn": r3(ev),
                        "estProb": r3(prob),
                        "durationMin": duration,
                        "holdReason": (
                            f"Hold {duration} min. A strangle or straddle is capped at 40 min or the session cap ({hold_cap}), whichever is smaller. "
                            f"Closes earlier if a later chain's bid is at ${tp:.2f}."
                        ),
                        "requiredMove": need,
                        "band": band,
                        "score": ev * weights["expectedReturn"] - residual * weights["residual"] + max(features["ivRvGap"], 0) * weights["ivRv"] * 1.4 + max(flow["callRich"], 0) * weights.get("flow", 12) * 0.35 + max(flow["putRich"], 0) * weights.get("flow", 12) * 0.35 - abs(net_delta) * 8 + _discovered_score(weights, snap),
                        "netDelta": r3(net_delta),
                        "residual": residual,
                        "thesis": (
                            f"Long-only {structure}, net delta {net_delta:.2f}. "
                            f"Path {forecast * 100:.0f}% against marks {call['iv'] * 100:.0f}% / {put['iv'] * 100:.0f}%. "
                            f"Needs {need * 100:.2f}% inside {band * 100:.2f}%. Decay in the reprice ~${theta_drag:.2f}."
                            + (" Live IV is above its 3-session average, so the band is opened." if flex > 0 else "")
                            + (" The last 5 minutes are a realized spike versus the implied reference." if spike_now and flex <= 0 else "")
                        ),
                        "snap": snap,
                    }
                    (combos if ev >= hurdle else bench).append(idea)
    combos.sort(key=lambda i: i["score"], reverse=True)

    seen, ideas = set(), []
    for idea in singles:
        if idea["label"] in seen:
            continue
        seen.add(idea["label"])
        ideas.append(idea)
        if len(ideas) == 8:
            break

    used, kept = set(), []
    for row in combos:
        key = "|".join(f"{leg['right']}{leg['strike']}" for leg in row["legs"])
        if key in used or any(_too_close(row, have) for have in kept):
            continue
        used.add(key)
        kept.append(row)
        if len(kept) == 4:
            break

    taken = {i["id"] for i in ideas + kept}
    watch_src = [i for i in bench if i["id"] not in taken]
    watch_src.sort(key=lambda i: i["expectedReturn"], reverse=True)
    watch, labels = [], set()
    for row in watch_src:
        if row["label"] in labels:
            continue
        labels.add(row["label"])
        watch.append(row)
        if len(watch) == 4:
            break

    chain_view = [c for c in chain if abs(c["strike"] - spot) / spot < 0.035]
    chain_view.sort(key=lambda c: (c["strike"], 0 if c["right"] == "call" else 1))
    slim = [{k: c[k] for k in ("strike", "right", "mid", "iv", "fittedIv", "residual", "delta", "gamma", "volume", "openInterest")} for c in chain_view]

    return {
        "features": features,
        "chain": slim,
        "ideas": ideas,
        "combos": kept,
        "watch": watch,
        "hurdle": hurdle,
        "volTape": vol,
        "closes": closes[-120:],
        "volumes": volumes[-120:],
        "ofi": ofi,
        "flow": flow,
        "quotes": [{k: c[k] for k in ("right", "strike", "mid", "iv", "volume", "delta", "gamma", "thetaPerMin")} for c in chain],
    }


def _opener():
    jar = CookieJar()
    return urllib.request.build_opener(urllib.request.HTTPCookieProcessor(jar))


def _get(opener, url):
    req = urllib.request.Request(url, headers={"User-Agent": _UA, "Accept": "application/json,text/plain,*/*"})
    try:
        with opener.open(req, timeout=12) as res:
            return res.read()
    except urllib.error.HTTPError as exc:
        if exc.code == 429:
            raise RuntimeError("429") from exc
        raise


def _crumb(opener):
    if _CRUMB["v"] and time.time() - _CRUMB["at"] < 20 * 60:
        return _CRUMB["v"]
    last = None
    for host in _HOSTS:
        try:
            raw = _get(opener, host + "/v1/test/getcrumb").decode().strip()
        except RuntimeError as exc:
            if str(exc) == "429":
                raise
            last = exc
            continue
        except Exception as exc:  # noqa: BLE001 — try the other host
            last = exc
            continue
        if raw and not raw.startswith("<") and not raw.startswith("{"):
            _CRUMB["v"] = raw
            _CRUMB["at"] = time.time()
            return raw
    if _CRUMB["v"]:
        return _CRUMB["v"]
    raise RuntimeError("CBOE fetch failed") from last


def _session_open():
    now = datetime.now(ET)
    if now.weekday() >= 5:
        return False
    minute = now.hour * 60 + now.minute
    return 9 * 60 + 30 <= minute < 16 * 60


def _ttl():
    return 50 if _session_open() else 15


def _remember(payload):
    _CACHE["at"] = time.time()
    _CACHE["payload"] = payload
    try:
        with open(_DISK, "w", encoding="utf-8") as handle:
            json.dump({"at": _CACHE["at"], "payload": payload}, handle)
    except OSError:
        pass


def _saved():
    if _CACHE["payload"]:
        return _CACHE["payload"]
    try:
        with open(_DISK, encoding="utf-8") as handle:
            blob = json.load(handle)
    except (OSError, json.JSONDecodeError):
        return None
    payload = blob.get("payload")
    if not payload:
        return None
    _CACHE["payload"] = payload
    _CACHE["at"] = float(blob.get("at") or 0)
    return payload


def _stale(reason):
    saved = _saved()
    if not saved:
        return None
    stale = dict(saved)
    stale.pop("live", None)
    when = datetime.fromtimestamp(_CACHE["at"], timezone.utc).astimezone(ET).strftime("%H:%M ET")
    stale["notice"] = f"CBOE delayed data is being used. Showing the stored chain from {when}, not a new print. The journal was not touched."
    if reason:
        stale["notice"] = stale["notice"] + " " + reason
    return stale


def _bundled_tape():
    try:
        return json.loads(_BUNDLE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _from_tape(tape, notice):
    prior = _PRIOR if _PRIOR.get("quotes") else None
    payload = analyze(tape, prior=prior)
    quotes = payload.pop("quotes")
    if not payload["flow"].get("holdPrior"):
        _PRIOR["spot"] = tape["spot"]
        _PRIOR["asOf"] = tape["asOf"]
        _PRIOR["quotes"] = quotes
        _PRIOR["history"] = payload["flow"]["history"]
    payload["flow"].pop("holdPrior", None)
    payload["source"] = "stored-spy"
    payload["contractCount"] = len(tape["contracts"])
    payload["notice"] = notice
    return payload


def _fallback(notice):
    saved = _stale(notice) if notice else None
    if saved:
        return saved
    cached = _saved()
    if cached:
        out = dict(cached)
        out.pop("live", None)
        out["notice"] = notice
        return out
    tape = _bundled_tape()
    if not tape:
        raise RuntimeError("No stored chain, and CBOE did not return a chain.")
    return _from_tape(tape, notice)


def _cboe_json(url):
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": _UA,
            "Accept": "application/json,text/plain,*/*",
            "Referer": "https://www.cboe.com/",
            "Origin": "https://www.cboe.com",
        },
    )
    with urllib.request.urlopen(req, timeout=25) as res:
        return json.loads(res.read())


def _front_expiry_code(codes):
    now = datetime.now(ET)
    today = now.strftime("%y%m%d")
    after_close = now.hour > 16 or (now.hour == 16 and now.minute >= 15)
    ordered = sorted(code for code in codes if code.isdigit() and len(code) == 6)
    for code in ordered:
        if after_close and code > today:
            return code
        if not after_close and code >= today:
            return code
    return ordered[-1] if ordered else None


def _occ_date(symbol):
    text = str(symbol or "")
    for i in range(len(text) - 6):
        chunk = text[i:i + 6]
        if chunk.isdigit() and i + 6 < len(text) and text[i + 6] in "CP":
            return chunk
    return None


_YAHOO_ERROR = {"text": ""}


def _px(value):
    if isinstance(value, dict):
        value = value.get("raw")
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0


def _yahoo_get(url):
    req = urllib.request.Request(
        url,
        headers={"User-Agent": _UA, "Accept": "text/html,application/json;q=0.9,*/*;q=0.8", "Referer": "https://finance.yahoo.com/"},
    )
    with urllib.request.urlopen(req, timeout=40) as res:
        return res.read()


def _yahoo_api_result():
    cj = CookieJar()
    opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor(cj))

    def get(url):
        req = urllib.request.Request(url, headers={"User-Agent": _UA, "Accept": "application/json,text/plain,*/*", "Referer": "https://finance.yahoo.com/"})
        with opener.open(req, timeout=40) as res:
            return res.read()

    try:
        get("https://fc.yahoo.com")
    except Exception:
        pass
    crumb = get("https://query1.finance.yahoo.com/v1/test/getcrumb").decode().strip()
    if not crumb or crumb.startswith("<") or len(crumb) > 40:
        raise RuntimeError("Yahoo did not return a crumb")
    raw = get("https://query2.finance.yahoo.com/v7/finance/options/%5ESPX?crumb=" + urllib.parse.quote(crumb))
    return json.loads(raw)["optionChain"]["result"][0]


def _yahoo_page_result():
    page = _yahoo_get("https://finance.yahoo.com/quote/%5ESPX/options/").decode("utf-8", "replace")
    start = page.find('{\\"optionChain\\"')
    if start < 0:
        raise RuntimeError("Yahoo page had no option chain")
    end = start
    while True:
        end = page.find('"', end)
        if end < 0:
            raise RuntimeError("Yahoo page chain was cut off")
        slashes = 0
        k = end - 1
        while k >= 0 and page[k] == "\\":
            slashes += 1
            k -= 1
        if slashes % 2 == 0:
            break
        end += 1
    data = json.loads(json.loads('"' + page[start:end] + '"'))
    return data["optionChain"]["result"][0]


def _spy_volume_by_minute():
    """SPY minute volume, keyed by ET minute. The index chart has no volume."""
    try:
        raw = _yahoo_get("https://query1.finance.yahoo.com/v8/finance/chart/SPY?interval=1m&range=5d&includePrePost=false")
        result = json.loads(raw)["chart"]["result"][0]
        stamps = result.get("timestamp") or []
        volumes = ((result.get("indicators") or {}).get("quote") or [{}])[0].get("volume") or []
    except Exception:
        return {}
    out = {}
    for stamp, vol in zip(stamps, volumes):
        if not stamp or not isinstance(vol, (int, float)) or vol <= 0:
            continue
        dt = datetime.fromtimestamp(int(stamp), ET)
        out[dt.strftime("%Y-%m-%dT%H:%M")] = float(vol)
    return out


def backfill_iv_sessions(days=3):
    """Store ATM IV from the last sessions' own SPXW call and put minute bars."""
    spots = {}
    try:
        raw = _yahoo_get("https://query1.finance.yahoo.com/v8/finance/chart/%5ESPX?interval=1m&range=5d&includePrePost=false")
        result = json.loads(raw)["chart"]["result"][0]
        for stamp, price in zip(result.get("timestamp") or [], (result["indicators"]["quote"][0].get("close") or [])):
            if isinstance(price, (int, float)) and price > 1000 and stamp:
                spots[int(stamp)] = float(price)
    except Exception:
        return 0
    by_day = {}
    for stamp, price in spots.items():
        dt = datetime.fromtimestamp(stamp, ET)
        if dt.weekday() >= 5:
            continue
        clock = dt.hour * 60 + dt.minute
        if clock < 9 * 60 + 30 or clock >= 16 * 60:
            continue
        by_day.setdefault(dt.strftime("%Y-%m-%d"), []).append((stamp, price, clock - (9 * 60 + 30)))
    stored = _read_iv_bars()
    have = {row.get("t") for row in stored}
    wrote = 0
    for day in sorted(by_day)[-days:]:
        rows = by_day[day]
        if len(rows) < 30:
            continue
        atm = round(rows[0][1] / 5) * 5
        code = datetime.strptime(day, "%Y-%m-%d").strftime("%y%m%d")
        exp = datetime.strptime(day, "%Y-%m-%d").replace(hour=16, minute=0, tzinfo=ET)
        sides = {}
        for right, letter in (("call", "C"), ("put", "P")):
            symbol = f"SPXW{code}{letter}{int(atm * 1000):08d}"
            try:
                raw = _yahoo_get(
                    "https://query1.finance.yahoo.com/v8/finance/chart/" + symbol + "?interval=1m&range=5d&includePrePost=false"
                )
                result = json.loads(raw)["chart"]["result"][0]
                side = {}
                for stamp, price in zip(result.get("timestamp") or [], (result["indicators"]["quote"][0].get("close") or [])):
                    if isinstance(price, (int, float)) and price > 0 and stamp:
                        side[int(stamp) // 60] = float(price)
                sides[right] = side
            except Exception:
                sides[right] = {}
        for stamp, spot, minute in rows:
            key = datetime.fromtimestamp(stamp, ET).strftime("%Y-%m-%dT%H:%M")
            if key in have:
                continue
            t_exp = max((exp.timestamp() - stamp) / (365.25 * 24 * 3600), 1 / (365.25 * 24 * 4))
            ivs = {}
            for right in ("call", "put"):
                price = sides.get(right, {}).get(stamp // 60)
                if price is None:
                    continue
                iv = implied_vol(spot, atm, t_exp, price, right)
                if iv:
                    ivs[right] = iv
            if len(ivs) < 1:
                continue
            call_iv = ivs.get("call", ivs.get("put"))
            put_iv = ivs.get("put", ivs.get("call"))
            stored.append({
                "t": key, "day": day, "min": minute, "spot": round(spot, 2), "strike": atm,
                "callIv": round(call_iv, 4), "putIv": round(put_iv, 4),
                "atmIv": round((call_iv + put_iv) / 2, 4),
            })
            have.add(key)
            wrote += 1
    if wrote:
        stored.sort(key=lambda row: row["t"])
        _IV_FILE.parent.mkdir(parents=True, exist_ok=True)
        _IV_FILE.write_text(json.dumps(stored[-5000:]))
    return wrote


def _yahoo_minutes():
    """Real 1-minute SPX closes from Yahoo. Empty if the chart is not there."""
    try:
        raw = _yahoo_get("https://query1.finance.yahoo.com/v8/finance/chart/%5ESPX?interval=1m&range=5d&includePrePost=false")
        result = json.loads(raw)["chart"]["result"][0]
        stamps = result.get("timestamp") or []
        quote = (result.get("indicators") or {}).get("quote") or [{}]
        closes = quote[0].get("close") or []
        volumes = quote[0].get("volume") or []
    except Exception:
        return [], []
    out_c, out_v, out_s = [], [], []
    for stamp, price, vol in zip(stamps, closes, volumes or [0] * len(closes)):
        if not isinstance(price, (int, float)) or price < 1000 or not stamp:
            continue
        out_c.append(float(price))
        out_v.append(float(vol or 0))
        out_s.append(int(stamp))
    if out_s:
        record_spx_minutes(out_s, out_c)
    volumes = _spy_volume_by_minute()
    aligned = []
    for stamp, vol in zip(out_s, out_v):
        key = datetime.fromtimestamp(int(stamp), ET).strftime("%Y-%m-%dT%H:%M")
        aligned.append(volumes.get(key, vol))
    return out_c[-120:], aligned[-120:]


def _tape_from_yahoo(result):
    block = (result.get("options") or [None])[0]
    if not block:
        raise RuntimeError("Yahoo chain had no contracts")
    rows = []
    for side, right in (("calls", "call"), ("puts", "put")):
        for row in block.get(side) or []:
            bid = _px(row.get("bid"))
            ask = _px(row.get("ask"))
            strike = _px(row.get("strike"))
            if strike <= 0 or bid <= 0 or ask < bid:
                continue
            rows.append({
                "strike": strike,
                "right": right,
                "bid": bid,
                "ask": ask,
                "last": _px(row.get("lastPrice")),
                "volume": _px(row.get("volume")),
                "openInterest": _px(row.get("openInterest")),
                "symbol": str(row.get("contractSymbol") or ""),
                "quoted": True,
            })
    by_strike = {}
    for row in rows:
        by_strike.setdefault(row["strike"], {})[row["right"]] = row
    forwards = []
    for strike, sides in by_strike.items():
        call, put = sides.get("call"), sides.get("put")
        if not call or not put:
            continue
        call_mid = (call["bid"] + call["ask"]) / 2
        put_mid = (put["bid"] + put["ask"]) / 2
        width = (call["ask"] - call["bid"]) + (put["ask"] - put["bid"])
        if call_mid <= 0.05 or put_mid <= 0.05 or width > max(call_mid, put_mid):
            continue
        forwards.append((abs(call_mid - put_mid), strike + call_mid - put_mid))
    if len(forwards) < 3:
        raise RuntimeError("Yahoo chain had no usable call and put pair")
    forwards.sort()
    spot = median([fwd for _, fwd in forwards[:8]])
    if not spot or spot < 1000:
        raise RuntimeError("Yahoo forward was not a usable underlying")
    code = next((d for d in (_occ_date(row["symbol"]) for row in rows) if d), None)
    if not code:
        raise RuntimeError("Yahoo chain had no expiry")
    exp_local = datetime.strptime("20" + code, "%Y%m%d").replace(hour=16, minute=0, tzinfo=ET)
    now = datetime.now(ET)
    if exp_local <= now:
        raise RuntimeError("Yahoo front expiry is already past")
    t_exp = max((exp_local - now).total_seconds() / 60.0, 1.0) / YEAR_MIN
    contracts = []
    for row in rows:
        if abs(row["strike"] - spot) / spot > 0.04:
            continue
        mid = (row["bid"] + row["ask"]) / 2
        iv = implied_vol(spot, row["strike"], t_exp, mid, row["right"])
        if not iv:
            continue
        contracts.append({**row, "iv": iv})
    if len(contracts) < 20:
        raise RuntimeError(f"Yahoo chain only priced {len(contracts)} contracts")
    closes, volumes = _yahoo_minutes()
    if closes:
        if abs(closes[-1] - spot) / spot > 1e-8:
            closes.append(spot)
            volumes.append(0.0)
    else:
        closes, volumes = [spot], [0.0]
    fetched = datetime.now(timezone.utc)
    stamp = fetched.astimezone(ET).strftime("%Y-%m-%dT%H:%M:%S")
    return {
        "spot": spot,
        "closes": closes,
        "volumes": volumes,
        "expiration": int(exp_local.timestamp()),
        "contracts": contracts,
        "asOf": fetched.isoformat(),
        "quoteTime": stamp,
        "spotTime": stamp,
        "source": "yahoo-15m",
        "expiryCode": code,
    }


def _yahoo_tape():
    """15-minute delayed SPX bids and asks. The index last sale is not the quote."""
    errors = []
    for name, fetch in (("api", _yahoo_api_result), ("page", _yahoo_page_result)):
        try:
            return _tape_from_yahoo(fetch())
        except Exception as exc:
            errors.append(f"{name}: {exc.__class__.__name__}: {exc}")
    raise RuntimeError(" | ".join(errors)[:400])


def load_tape():
    """Yahoo 15-minute SPX bids and asks. CBOE is only the fallback."""
    try:
        tape = _yahoo_tape()
        _YAHOO_ERROR["text"] = ""
        return tape
    except Exception as exc:
        _YAHOO_ERROR["text"] = f"Yahoo quotes failed ({exc})."
        data = _cboe_json("https://cdn-api.cboe.com/api/global/delayed_quotes/options/_SPX.json")
        payload = data.get("data") or {}
        spot = float(payload.get("current_price") or 0)
        quote_time = str(payload.get("last_trade_time") or "")
        options = payload.get("options") or []
        codes = set()
        parsed = []
        for opt in options:
            symbol = str(opt.get("option") or "")
            if len(symbol) < 15:
                continue
            tail = symbol[-15:]
            code, right_char, strike_raw = tail[:6], tail[6], tail[7:]
            if right_char not in ("C", "P") or not code.isdigit():
                continue
            codes.add(code)
            parsed.append((code, right_char, strike_raw, opt))
        chosen = _front_expiry_code(codes)
        contracts = []
        for code, right_char, strike_raw, opt in parsed:
            if code != chosen:
                continue
            strike = int(strike_raw) / 1000.0
            if strike <= 0 or abs(strike - spot) / spot > 0.04:
                continue
            bid = float(opt.get("bid") or 0)
            ask = float(opt.get("ask") or 0)
            last_px = float(opt.get("last_trade_price") or 0)
            mid = (bid + ask) / 2 if bid > 0 and ask > 0 else last_px
            iv = float(opt.get("iv") or 0)
            if mid <= 0.05 or not (0.02 < iv < 3.0):
                continue
            contracts.append({
                "strike": strike,
                "right": "call" if right_char == "C" else "put",
                "bid": bid or mid,
                "ask": ask or mid,
                "last": last_px,
                "iv": iv,
                "volume": float(opt.get("volume") or 0),
                "openInterest": float(opt.get("open_interest") or 0),
                "quoted": bid > 0 and ask > 0,
            })
        closes, volumes, stamps = [], [], []
        try:
            chart = _cboe_json("https://cdn.cboe.com/api/global/delayed_quotes/charts/intraday/_SPX.json")
            for row in chart.get("data") or []:
                price = (row.get("price") or {}).get("close")
                if not isinstance(price, (int, float)) or price <= 0:
                    continue
                closes.append(float(price))
                vol = row.get("volume") or 0
                if isinstance(vol, dict):
                    vol = vol.get("total_options_volume") or 0
                volumes.append(float(vol or 0))
                text = str(row.get("datetime") or "")
                try:
                    dt = datetime.fromisoformat(text).replace(tzinfo=ET)
                    stamps.append(int(dt.timestamp()))
                except ValueError:
                    stamps.append(0)
            if stamps and any(stamps):
                record_spx_minutes(stamps, closes)
        except Exception:
            pass
        quote_dt = _quote_dt(quote_time)
        quote_ts = int(quote_dt.timestamp()) if quote_dt else 0
        aligned_c, aligned_v = [], []
        for price, vol, stamp in zip(closes, volumes, stamps or [0] * len(closes)):
            if quote_ts and stamp and stamp > quote_ts + 90:
                continue
            aligned_c.append(price)
            aligned_v.append(vol)
        if spot > 0 and (not aligned_c or abs(aligned_c[-1] - spot) / spot > 1e-8):
            aligned_c.append(spot)
            aligned_v.append(0.0)
        if spot > 0 and len(contracts) >= 20 and chosen:
            exp = datetime.strptime("20" + chosen, "%Y%m%d").replace(hour=21, tzinfo=timezone.utc)
            return {
                "spot": spot,
                "closes": aligned_c or [spot],
                "volumes": aligned_v or [0.0],
                "expiration": int(exp.timestamp()),
                "contracts": contracts,
                "asOf": quote_dt.astimezone(timezone.utc).isoformat() if quote_dt else datetime.now(timezone.utc).isoformat(),
                "quoteTime": quote_time,
                "spotTime": quote_time,
                "source": "cboe-delayed",
                "expiryCode": chosen,
            }
    except Exception:
        pass
    bundled = _bundled_tape()
    if bundled:
        bundled = dict(bundled)
        bundled["source"] = "stored-spy"
        return bundled
    raise RuntimeError("No CBOE data and no bundled fallback")


def _read_iv_bars():
    try:
        rows = json.loads(_IV_FILE.read_text())
    except (OSError, json.JSONDecodeError):
        return []
    return rows if isinstance(rows, list) else []


def _atm_mark(tape):
    spot = float(tape["spot"])
    near = [c for c in tape["contracts"] if abs(c["strike"] - spot) / spot < 0.01 and 0.02 < float(c.get("iv") or 0) < 3]
    if not near:
        return None
    strike = min(near, key=lambda c: abs(c["strike"] - spot))["strike"]
    call = next((c for c in near if c["right"] == "call" and c["strike"] == strike), None)
    put = next((c for c in near if c["right"] == "put" and c["strike"] == strike), None)
    if not call or not put:
        return None
    return {"strike": float(strike), "callIv": float(call["iv"]), "putIv": float(put["iv"]), "atmIv": (float(call["iv"]) + float(put["iv"])) / 2}


def record_iv_minute(tape):
    """Store the chain's own ATM implied vol for this minute. No model, no fill."""
    mark = _atm_mark(tape)
    if not mark:
        return
    now = datetime.fromisoformat(str(tape["asOf"]).replace("Z", "+00:00"))
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    et = now.astimezone(ET)
    if et.weekday() >= 5:
        return
    clock = et.hour * 60 + et.minute
    if clock < 9 * 60 + 30 or clock >= 16 * 60:
        return
    stamp = et.strftime("%Y-%m-%dT%H:%M")
    bars = _read_iv_bars()
    if any(row.get("t") == stamp for row in bars):
        return
    bars.append({
        "t": stamp,
        "day": et.strftime("%Y-%m-%d"),
        "min": clock - (9 * 60 + 30),
        "spot": round(float(tape["spot"]), 2),
        "strike": mark["strike"],
        "callIv": round(mark["callIv"], 4),
        "putIv": round(mark["putIv"], 4),
        "atmIv": round(mark["atmIv"], 4),
    })
    _IV_FILE.parent.mkdir(parents=True, exist_ok=True)
    _IV_FILE.write_text(json.dumps(bars[-5000:]))
    _gh_write("data/iv_minutes.json", _IV_FILE.read_text(), "Save IV minutes")


def iv_session_plot():
    bars = _read_iv_bars()
    by_day = {}
    for row in bars:
        by_day.setdefault(row["day"], []).append(row)
    if not by_day:
        return {
            "sessionDate": "",
            "strike": None,
            "points": [],
            "reference": [],
            "refDays": [],
            "sessions": 0,
            "count": 0,
            "note": "No implied vol has been recorded yet. While the cash session is open, each minute stores the chain's own ATM call IV and put IV. The line is those stored marks only.",
        }
    days = sorted(by_day)
    latest = days[-1]
    points = sorted(by_day[latest], key=lambda row: row["min"])
    complete = [day for day in days if len(by_day[day]) >= 30]
    ref_days = complete[-2:]
    reference = []
    if len(ref_days) >= 2:
        for minute in range(391):
            found = []
            for day in ref_days:
                hit = next((row["atmIv"] for row in by_day[day] if row["min"] == minute), None)
                if hit is not None:
                    found.append(hit)
            if len(found) == len(ref_days):
                reference.append({"min": minute, "atmIv": round(sum(found) / len(found), 4)})
    if len(ref_days) >= 2:
        note = "Solid lines are this session's stored call, put, and ATM IV from the chain. Dashed is the average ATM IV of " + ", ".join(ref_days) + ", and only at minutes those sessions actually recorded."
    else:
        note = f"Recorded {len(points)} minute{'s' if len(points) != 1 else ''} on {latest} from the chain's own IV. A reference is drawn once two sessions are on file. Sessions stored: {len(days)}."
    return {
        "sessionDate": latest,
        "strike": points[-1]["strike"],
        "points": [{"min": row["min"], "atmIv": row["atmIv"], "callIv": row["callIv"], "putIv": row["putIv"]} for row in points],
        "reference": reference,
        "refDays": ref_days if len(ref_days) >= 2 else [],
        "sessions": len(days),
        "count": len(bars),
        "openIv": points[0]["atmIv"],
        "lastIv": points[-1]["atmIv"],
        "note": note,
    }


def _iv_recorder():
    while True:
        time.sleep(60)
        try:
            scan_payload(force=True)
        except Exception:
            pass


def _start_iv_recorder():
    global _IV_STARTED
    if _IV_STARTED:
        return
    _IV_STARTED = True
    threading.Thread(target=_iv_recorder, daemon=True, name="iv-minutes").start()


_BOOK = Path(__file__).resolve().parent / "data" / "book.json"
_DISCOVERED_KEYS = ("range30", "atmIv", "skew", "pcVolume", "moneyness")


def _signal_snap(features, ofi, flow, extra):
    open_min = 0.0
    if features.get("marketOpen"):
        open_min = max(0.0, 390.0 - float(features.get("minutesToClose") or 0))
    return {
        "residual": r3(extra.get("residual") or 0),
        "ivRvGap": r3(features.get("ivRvGap") or 0),
        "directionAlign": r3(extra.get("align") or 0),
        "flowAlign": r3(extra.get("flowAlign") or 0),
        "gammaPerDollar": r3(extra.get("gammaPerDollar") or 0),
        "range30": r3(features.get("range30") or 0),
        "atmIv": r3(features.get("atmIv") or 0),
        "skew": r3(features.get("ivSkew") or 0),
        "pcVolume": r3(features.get("pcVolume") or 0),
        "moneyness": r3(extra.get("moneyness") or 0),
        "absDelta": r3(extra.get("absDelta") or 0),
        "spreadPct": r3(extra.get("spreadPct") or 0),
        "contractVolume": r3(extra.get("volume") or 0),
        "ret5": r3(features.get("ret5") or 0),
        "ret15": r3(features.get("ret15") or 0),
        "ret30": r3(features.get("ret30") or 0),
        "ofiScore": r3((ofi or {}).get("score") or 0),
        "flowLead": r3((flow or {}).get("lead") or 0),
        "minutesFromOpen": r3(open_min),
        "minutesToExpiry": r3(features.get("minutesToExpiry") or 0),
        "rvSpike": 1.0 if features.get("rvSpike") else 0.0,
        "ivFlex": r3(features.get("ivFlex") or 0),
        "cheapness": r3(max(float(features.get("forecastVol") or 0) - float(features.get("atmIv") or 0), 0)),
    }


def _discovered_score(weights, values):
    found = weights.get("discovered") if isinstance(weights.get("discovered"), dict) else {}
    total = 0.0
    for key, coef in found.items():
        try:
            total += float(coef) * float(values.get(key) or 0)
        except (TypeError, ValueError):
            continue
    return total


def _empty_book():
    return {"rows": [], "weights": {k: float(v) for k, v in DEFAULT_WEIGHTS.items()}, "discovered": {}, "notes": []}


def load_book():
    try:
        data = json.loads(_BOOK.read_text())
    except (OSError, json.JSONDecodeError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    rows = data.get("rows") if isinstance(data.get("rows"), list) else []
    notes = data.get("notes") if isinstance(data.get("notes"), list) else []
    weights = {k: float(v) for k, v in DEFAULT_WEIGHTS.items()}
    raw = data.get("weights") if isinstance(data.get("weights"), dict) else {}
    for key in weights:
        try:
            weights[key] = float(raw.get(key, weights[key]))
        except (TypeError, ValueError):
            pass
    discovered = {}
    raw_d = data.get("discovered") if isinstance(data.get("discovered"), dict) else {}
    for key, value in raw_d.items():
        try:
            discovered[str(key)] = float(value)
        except (TypeError, ValueError):
            continue
    search = data.get("search") if isinstance(data.get("search"), list) else []
    return {"rows": rows[:400], "weights": weights, "discovered": discovered, "notes": notes[:40], "search": search[:40]}


_BOOK_LOCK = threading.Lock()


_FROZEN = ("debit", "takeProfit", "durationMin", "legs", "label", "spot", "expiration", "entryQuote", "manual", "kind", "snap", "ts", "expectedReturn")


def _keep_entry(base, incoming):
    out = dict(base)
    if base.get("status") == "closed":
        return out
    if incoming.get("status") == "closed":
        out["status"] = "closed"
        out["exitDebit"] = incoming.get("exitDebit")
        out["realizedReturn"] = incoming.get("realizedReturn")
        out["closedTs"] = incoming.get("closedTs")
        out["closeReason"] = incoming.get("closeReason")
        out["liveMark"] = incoming.get("liveMark", base.get("liveMark"))
        out["profitLoss"] = incoming.get("profitLoss", base.get("profitLoss"))
        out["path"] = incoming.get("path") or base.get("path") or []
        out["markNote"] = ""
        return out
    if incoming.get("liveMark") is not None:
        out["liveMark"] = incoming["liveMark"]
    if incoming.get("profitLoss") is not None:
        out["profitLoss"] = incoming["profitLoss"]
    if isinstance(incoming.get("path"), list):
        out["path"] = incoming["path"]
    if "markNote" in incoming:
        out["markNote"] = incoming.get("markNote") or ""
    if out.get("entryBid") is None and incoming.get("entryBid") is not None:
        out["entryBid"] = incoming["entryBid"]
    for key in _FROZEN:
        if key in base:
            out[key] = base[key]
    return out


def _merge_rows(disk_rows, incoming_rows):
    by_id = {}
    for row in list(disk_rows or []):
        if isinstance(row, dict) and row.get("id") and row.get("label"):
            by_id[row["id"]] = row
    for row in list(incoming_rows or []):
        if not isinstance(row, dict) or not row.get("id") or not row.get("label"):
            continue
        prev = by_id.get(row["id"])
        by_id[row["id"]] = row if prev is None else _keep_entry(prev, row)
    rows = list(by_id.values())
    rows.sort(key=lambda row: str(row.get("ts") or ""), reverse=True)
    return rows[:400]


_GH_TOKEN = os.environ.get("GITHUB_TOKEN", "").strip()
_GH_REPO = os.environ.get("GITHUB_REPO", "camplots/spx-0dte-scanner").strip()
_GH_BRANCH = os.environ.get("GITHUB_DATA_BRANCH", "data").strip() or "data"
_GH_SHA = {}


def _gh_request(method, path, payload=None):
    if not _GH_TOKEN:
        return None
    url = "https://api.github.com/repos/" + _GH_REPO + path
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={
            "Authorization": "Bearer " + _GH_TOKEN,
            "Accept": "application/vnd.github+json",
            "User-Agent": "rail",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as res:
            raw = res.read()
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        return None
    except Exception:
        return None


def _gh_read(path):
    doc = _gh_request("GET", "/contents/" + path + "?ref=" + urllib.parse.quote(_GH_BRANCH))
    if not isinstance(doc, dict) or not doc.get("content"):
        return None
    _GH_SHA[path] = doc.get("sha")
    try:
        return base64.b64decode(doc["content"]).decode()
    except Exception:
        return None


def _gh_write(path, text, message):
    if not _GH_TOKEN:
        return False
    body = {
        "message": message,
        "content": base64.b64encode(text.encode()).decode(),
        "branch": _GH_BRANCH,
    }
    if path in _GH_SHA and _GH_SHA[path]:
        body["sha"] = _GH_SHA[path]
    else:
        current = _gh_request("GET", "/contents/" + path + "?ref=" + urllib.parse.quote(_GH_BRANCH))
        if isinstance(current, dict) and current.get("sha"):
            body["sha"] = current["sha"]
    doc = _gh_request("PUT", "/contents/" + path, body)
    if isinstance(doc, dict) and (doc.get("content") or {}).get("sha"):
        _GH_SHA[path] = doc["content"]["sha"]
        return True
    return False


def _pull_store():
    if not _GH_TOKEN:
        return
    for path, local in (("data/book.json", _BOOK), ("data/iv_minutes.json", _IV_FILE), ("data/spx_minutes.json", _SPX_FILE)):
        text = _gh_read(path)
        if not text:
            continue
        try:
            json.loads(text)
        except json.JSONDecodeError:
            continue
        local.parent.mkdir(parents=True, exist_ok=True)
        local.write_text(text)


def save_book(book):
    with _BOOK_LOCK:
        try:
            current = json.loads(_BOOK.read_text())
        except (OSError, json.JSONDecodeError):
            current = {}
        disk_rows = current.get("rows") if isinstance(current, dict) and isinstance(current.get("rows"), list) else []
        out = dict(book)
        out["rows"] = _merge_rows(disk_rows, book.get("rows"))
        _BOOK.parent.mkdir(parents=True, exist_ok=True)
        tmp = _BOOK.with_suffix(".tmp")
        tmp.write_text(json.dumps(out))
        tmp.replace(_BOOK)
        text = _BOOK.read_text()
    _gh_write("data/book.json", text, "Save book")


def _exit_bid(contracts, right, strike):
    for contract in contracts:
        if contract.get("right") != right:
            continue
        if abs(float(contract.get("strike") or 0) - float(strike)) > 0.6:
            continue
        if not contract.get("quoted"):
            continue
        bid = float(contract.get("bid") or 0)
        if bid > 0:
            return bid
    return None


def _lock_row(row, exit_debit, reason):
    if row.get("status") == "closed":
        return False
    debit = float(row.get("debit") or 0)
    exit_debit = round(float(exit_debit), 2)
    row["status"] = "closed"
    row["exitDebit"] = exit_debit
    row["realizedReturn"] = round((exit_debit - debit) / debit, 3) if debit else 0.0
    row["profitLoss"] = round((exit_debit - debit) * 100, 2)
    row["closedTs"] = datetime.now(timezone.utc).isoformat()
    row["closeReason"] = reason
    return True


def mark_open(book, tape, session_open):
    now = datetime.now(timezone.utc)
    contracts = tape.get("contracts") or []
    book = load_book()
    changed = False
    locked = False
    for row in book["rows"]:
        if row.get("status") == "closed":
            continue
        total = 0.0
        priced = True
        for leg in row.get("legs") or []:
            px = _exit_bid(contracts, leg.get("right"), leg.get("strike"))
            if px is None:
                priced = False
                break
            total += px * float(leg.get("qty") or 1)
        if not priced:
            row["markNote"] = "No bid for this strike on the latest chain."
            changed = True
            continue
        mark = round(total, 2)
        row["liveMark"] = mark
        row["profitLoss"] = round((mark - float(row.get("debit") or 0)) * 100, 2)
        path = row.get("path") if isinstance(row.get("path"), list) else []
        stamp = str(tape.get("quoteTime") or tape.get("asOf") or now.isoformat())
        if not path or path[-1].get("t") != stamp:
            path.append({"t": stamp, "bid": mark, "pnl": row["profitLoss"]})
            row["path"] = path[-80:]
        opened = datetime.fromisoformat(row["ts"])
        if opened.tzinfo is None:
            opened = opened.replace(tzinfo=timezone.utc)
        elapsed = (now - opened).total_seconds() / 60.0
        tp = row.get("takeProfit")
        if row.get("entryBid") is None:
            row["entryBid"] = mark
        hit = tp is not None and mark + 1e-9 >= float(tp)
        due = elapsed >= float(row.get("durationMin") or 0)
        track = session_open or bool(row.get("manual"))
        entry_quote = str(row.get("entryQuote") or "")
        this_quote = str(tape.get("quoteTime") or tape.get("asOf") or "")
        same_quote = bool(entry_quote) and entry_quote == this_quote
        too_soon = elapsed < 2.0
        if hit and not same_quote and not too_soon:
            locked = _lock_row(row, mark, "target") or locked
            row["markNote"] = ""
        elif hit:
            row["markNote"] = "Bid is at the target on the entry read. It is not a sale until a later chain."
        elif track and due and not same_quote and not too_soon:
            locked = _lock_row(row, mark, "time") or locked
            row["markNote"] = ""
        elif due:
            row["markNote"] = "Hold is over. It locks on the next chain read, or lock the sale yourself."
        else:
            row["markNote"] = ""
        changed = True
    if changed:
        save_book(book)
        if locked:
            book = _maybe_refit(load_book())
    return book


def fill_sample(book, payload, tape):
    """Keep up to 10 open. Take the strongest that still pay after the gates."""
    features = payload.get("features") or {}
    if not features.get("marketOpen"):
        return book
    to_close = features.get("minutesToClose")
    if to_close is None or float(to_close) < 50:
        payload["notice"] = (payload.get("notice") or "").rstrip() + " Sample fill is off: under 50 minutes to the close."
        return book
    book = load_book()
    open_rows = [row for row in book["rows"] if row.get("status") != "closed"]
    if len(open_rows) >= 10:
        return book
    need = 10 - len(open_rows)
    held = {row.get("label") for row in open_rows}
    pool = list(payload.get("ideas") or []) + list(payload.get("combos") or []) + list(payload.get("watch") or [])
    pool.sort(key=lambda idea: (float(idea.get("score") or -9), float(idea.get("expectedReturn") or -9)), reverse=True)
    chosen = []
    for idea in pool:
        if len(chosen) >= need:
            break
        label = idea.get("label")
        if label in held or any(_too_close(idea, have) for have in list(open_rows) + chosen):
            continue
        if float(idea.get("expectedReturn") or -9) < 0:
            continue
        if float(idea.get("sellBid") or 0) + 1e-9 >= float(idea.get("takeProfit") or 0):
            continue
        duration = float(idea.get("durationMin") or 0)
        if float(to_close) < duration + 20:
            continue
        idea = dict(idea)
        idea["manual"] = True
        idea["sample"] = True
        chosen.append(idea)
        held.add(label)
    if chosen:
        record_ideas(book, chosen, tape)
        payload["notice"] = (payload.get("notice") or "").rstrip() + f" Took the strongest {len(chosen)}. Cap is 10 open."
    return load_book()


def _too_close(left, right, tol=15):
    a = left.get("legs") if isinstance(left, dict) else None
    b = right.get("legs") if isinstance(right, dict) else None
    if not a or not b or len(a) != len(b):
        return False
    used = set()
    for leg in a:
        hit = None
        for i, other in enumerate(b):
            if i in used or leg.get("right") != other.get("right"):
                continue
            if abs(float(leg.get("strike") or 0) - float(other.get("strike") or 0)) <= tol:
                hit = i
                break
        if hit is None:
            return False
        used.add(hit)
    return True


def record_ideas(book, ideas, tape):
    book = load_book()
    now = datetime.now(timezone.utc)
    wrote = False
    for idea in ideas:
        label = idea.get("label")
        if not label:
            continue
        if any(row.get("label") == label and row.get("status") != "closed" for row in book["rows"]):
            continue
        if any(row.get("status") != "closed" and _too_close(idea, row) for row in book["rows"]):
            continue
        duplicate = False
        for row in book["rows"]:
            if row.get("label") != label:
                continue
            ts = datetime.fromisoformat(row["ts"])
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            if (now - ts).total_seconds() < 20 * 60:
                duplicate = True
                break
        if duplicate:
            continue
        book["rows"].insert(0, {
            "id": f"{idea.get('id')}-{int(now.timestamp() * 1000)}",
            "ts": now.isoformat(),
            "label": label,
            "kind": idea.get("kind"),
            "debit": idea.get("debit"),
            "entryAsk": idea.get("debit"),
            "takeProfit": idea.get("takeProfit"),
            "durationMin": idea.get("durationMin"),
            "holdReason": idea.get("holdReason") or "",
            "expectedReturn": idea.get("expectedReturn"),
            "snap": dict(idea.get("snap") or {}),
            "legs": [{"right": leg.get("right"), "strike": leg.get("strike"), "qty": leg.get("qty") or 1} for leg in (idea.get("legs") or [])],
            "expiration": tape.get("expiration"),
            "spot": tape.get("spot"),
            "status": "open",
            "exitDebit": None,
            "realizedReturn": None,
            "closedTs": None,
            "closeReason": None,
            "liveMark": None,
            "markNote": "",
            "manual": bool(idea.get("manual")),
            "sample": bool(idea.get("sample")),
            "entryQuote": str(tape.get("quoteTime") or tape.get("asOf") or ""),
            "order": {
                "venue": "paper",
                "state": "working_entry",
                "entryLimit": idea.get("debit"),
                "entryWaitMin": 3 if idea.get("kind") in ("strangle", "straddle") else 2,
                "exit": "legs",
            },
        })
        wrote = True
    book["rows"] = book["rows"][:400]
    if wrote:
        save_book(book)
    return wrote


def _quote_side(contracts, right, strike, side):
    for contract in contracts:
        if contract.get("right") != right:
            continue
        if abs(float(contract.get("strike") or 0) - float(strike)) > 0.6:
            continue
        if not contract.get("quoted"):
            continue
        px = float(contract.get(side) or 0)
        if px > 0:
            return px
    return None


def manage_orders(book, tape):
    """Paper order process. Entry is a limit. Exit sells each option on its own, never as a combo."""
    now = datetime.now(timezone.utc)
    contracts = tape.get("contracts") or []
    book = load_book()
    changed = False
    for row in book["rows"]:
        if row.get("status") == "closed":
            continue
        order = row.get("order") if isinstance(row.get("order"), dict) else None
        if not order:
            continue
        opened = datetime.fromisoformat(row["ts"])
        if opened.tzinfo is None:
            opened = opened.replace(tzinfo=timezone.utc)
        elapsed = (now - opened).total_seconds() / 60.0
        if order.get("state") == "working_entry":
            asks = []
            for leg in row.get("legs") or []:
                ask = _quote_side(contracts, leg.get("right"), leg.get("strike"), "ask")
                if ask is None:
                    asks = None
                    break
                asks.append(ask * float(leg.get("qty") or 1))
            if asks is None:
                order["note"] = "No ask. Entry limit stays."
            else:
                ask_now = round(sum(asks), 2)
                limit = float(order.get("entryLimit") or row.get("debit") or 0)
                if ask_now <= limit + 1e-9:
                    order["state"] = "filled"
                    order["filledAt"] = now.isoformat()
                    order["fillAsk"] = ask_now
                    order["note"] = "Filled at the ask. Exit will sell each option on its own."
                    shares = []
                    for leg in row.get("legs") or []:
                        ask = _quote_side(contracts, leg.get("right"), leg.get("strike"), "ask") or 0
                        shares.append(ask * float(leg.get("qty") or 1))
                    total = sum(shares) or 1
                    target = float(row.get("takeProfit") or ask_now)
                    order["exitLegs"] = []
                    for leg, share in zip(row.get("legs") or [], shares):
                        order["exitLegs"].append({
                            "right": leg.get("right"),
                            "strike": leg.get("strike"),
                            "qty": leg.get("qty") or 1,
                            "limit": round(target * share / total, 2),
                            "state": "working",
                        })
                elif elapsed >= float(order.get("entryWaitMin") or 3):
                    order["state"] = "cancelled"
                    order["note"] = "Entry limit was not filled. Cancelled. Not a trade."
                    row["status"] = "cancelled"
                    row["closeReason"] = "unfilled"
                    row["closedTs"] = now.isoformat()
                    row["exitDebit"] = None
                    row["realizedReturn"] = None
                    row["profitLoss"] = None
            changed = True
        elif order.get("state") == "filled":
            due = elapsed >= float(row.get("durationMin") or 0)
            sold = []
            for leg in order.get("exitLegs") or []:
                bid = _quote_side(contracts, leg.get("right"), leg.get("strike"), "bid")
                if bid is None:
                    sold = None
                    break
                if due or bid + 1e-9 >= float(leg.get("limit") or 0):
                    leg["state"] = "sold"
                    leg["fillBid"] = bid
                sold.append(bid * float(leg.get("qty") or 1) if leg.get("state") == "sold" else 0)
            if sold is None:
                order["note"] = "No bid on a leg."
            elif all(leg.get("state") == "sold" for leg in order.get("exitLegs") or []):
                exit_px = round(sum(sold), 2)
                _lock_row(row, exit_px, "target" if not due else "time")
                order["state"] = "closed"
                order["note"] = "Closed by selling each option. Not sent as a combo."
            else:
                order["note"] = "Holding. Each leg sells on its own limit, or at the bid if the hold ends."
            changed = True
    if changed:
        save_book(book)
    return book
    if len(xs) < 5 or len(xs) != len(ys):
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = dx = dy = 0.0
    for x, y in zip(xs, ys):
        a, b = x - mx, y - my
        num += a * b
        dx += a * a
        dy += b * b
    den = math.sqrt(dx * dy)
    return num / den if den else 0.0


def _pearson(xs, ys):
    if len(xs) < 5 or len(xs) != len(ys):
        return None
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = dx = dy = 0.0
    for x, y in zip(xs, ys):
        a, b = x - mx, y - my
        num += a * b
        dx += a * a
        dy += b * b
    den = math.sqrt(dx * dy)
    return num / den if den else 0.0


def _learn_return(value):
    return max(-0.15, min(0.15, float(value)))


def _maybe_refit(book):
    closed = [row for row in book.get("rows") or [] if row.get("status") == "closed" and row.get("closeReason") != "unfilled" and row.get("realizedReturn") is not None]
    if len(closed) < 5:
        return book
    return refit_book(book)


def refit_book(book):
    closed = [row for row in book["rows"] if row.get("status") == "closed" and row.get("closeReason") != "unfilled" and row.get("realizedReturn") is not None]
    frozen = [(row.get("id"), row.get("realizedReturn"), row.get("exitDebit")) for row in closed]
    if len(closed) < 5:
        book["notes"].insert(0, {"ts": datetime.now(timezone.utc).isoformat(), "text": f"Need 5 closed marks. Have {len(closed)}. Nothing was refit."})
        book["notes"] = book["notes"][:40]
        save_book(book)
        return book
    win = [row for row in closed if _learn_return(row["realizedReturn"]) > 0.08]
    lose = [row for row in closed if _learn_return(row["realizedReturn"]) < -0.08]
    n = len(closed)
    trust = max(0.0, min(1.0, (n - 5) / 35.0))
    shrink = n / (n + 24.0)

    def mean_snap(rows, key):
        if not rows:
            return 0.0
        return sum(float((row.get("snap") or {}).get(key) or 0) for row in rows) / len(rows)

    nxt = dict(book["weights"])
    for key, feature, up in (
        ("residual", "residual", False),
        ("ivRv", "ivRvGap", True),
        ("direction", "directionAlign", True),
        ("flow", "flowAlign", True),
        ("gammaPerDollar", "gammaPerDollar", True),
        ("expectedReturn", "expectedReturn", True),
    ):
        if not win or not lose:
            continue
        edge = mean_snap(win, feature) - mean_snap(lose, feature)
        direction = edge if up else -edge
        if not math.isfinite(direction) or abs(direction) < 1e-6:
            continue
        step = 0.06 * trust
        nxt[key] = max(2.0, min(80.0, nxt[key] * (1 + step if direction > 0 else 1 - step)))
        base = DEFAULT_WEIGHTS.get(key)
        if base:
            span = 0.25 + 0.75 * trust
            nxt[key] = max(base * (1 - span), min(base * (1 + span), nxt[key]))
    hurdle_step = (0.008 if len(win) < len(lose) else 0.004) * trust
    if len(win) < len(lose):
        nxt["minExpectedReturn"] = min(0.16, nxt["minExpectedReturn"] + hurdle_step)
    else:
        nxt["minExpectedReturn"] = max(0.03, nxt["minExpectedReturn"] - hurdle_step)
    ys = [_learn_return(row["realizedReturn"]) for row in closed]
    keys = sorted({key for row in closed for key in (row.get("snap") or {}) if key != "expectedReturn"})

    def series(name):
        if "*" in name:
            left, right = name.split("*", 1)
            return [float((row.get("snap") or {}).get(left) or 0) * float((row.get("snap") or {}).get(right) or 0) for row in closed]
        return [float((row.get("snap") or {}).get(name) or 0) for row in closed]

    def vary(xs):
        return max(xs) - min(xs) if xs else 0

    search = []
    found = {}
    for key in keys:
        xs = series(key)
        if vary(xs) < 1e-6:
            search.append({"key": key, "rho": None, "kept": False, "why": "no variation"})
            continue
        rho = _pearson(xs, ys)
        shrunk = None if rho is None else rho * shrink
        if shrunk is None or abs(shrunk) < 0.35:
            search.append({"key": key, "rho": None if rho is None else round(rho, 2), "kept": False, "why": "small sample" if rho and abs(rho) >= 0.35 else "under 0.35"})
            continue
        found[key] = round(max(-8.0, min(8.0, shrunk * 6 * trust)), 3)
        search.append({"key": key, "rho": round(rho, 2), "kept": True, "why": "kept"})
    if len(closed) >= 8:
        moving = sorted(keys, key=lambda key: vary(series(key)), reverse=True)[:6]
        for i, left in enumerate(moving):
            for right in moving[i + 1:]:
                name = f"{left}*{right}"
                xs = series(name)
                if vary(xs) < 1e-6:
                    continue
                rho = _pearson(xs, ys)
                shrunk = None if rho is None else rho * shrink
                if shrunk is None or abs(shrunk) < 0.35:
                    search.append({"key": name, "rho": None if rho is None else round(rho, 2), "kept": False, "why": "small sample" if rho and abs(rho) >= 0.35 else "under 0.35"})
                    continue
                found[name] = round(max(-8.0, min(8.0, shrunk * 6 * trust)), 3)
                search.append({"key": name, "rho": round(rho, 2), "kept": True, "why": "kept"})
    book["weights"] = nxt
    book["discovered"] = found
    book["search"] = search[:40]
    kept = [row["key"] for row in search if row.get("kept")]
    text = f"Searched {len(search)} signals on {n} locked marks. A result is capped at 15% for learning, and the move is shrunk until 40 closes. Kept {len(kept)}: {', '.join(kept) if kept else 'none'}. Prior marks were not rewritten."
    book["notes"].insert(0, {"ts": datetime.now(timezone.utc).isoformat(), "text": text})
    book["notes"] = book["notes"][:40]
    for row, (rid, ret, exit_debit) in zip(closed, frozen):
        if row.get("id") != rid or row.get("realizedReturn") != ret or row.get("exitDebit") != exit_debit:
            raise RuntimeError("refit changed a locked result")
    save_book(book)
    return book


_LAST_QUOTE = {"t": ""}


def _quote_dt(raw):
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=ET)
    return dt.astimezone(ET)


def _fmt_et(dt):
    return dt.strftime("%a %d %b, %I:%M %p ET").replace(" 0", " ")


def scan_payload(force=False):
    with _LOCK:
        now = time.time()
        if now < _COOL["until"]:
            return _fallback("Next live read is on a cool-down.")
        cached = _saved()
        if not force and cached and cached.get("live") and now - _CACHE["at"] < _ttl():
            cached = dict(cached)
            cached["book"] = load_book()
            return cached
        try:
            tape = load_tape()
        except Exception as exc:
            _COOL["until"] = time.time() + (600 if "429" in str(exc) else 120)
            return _fallback("Next live read is paused so the limit can clear.")
        prior = _PRIOR if _PRIOR.get("quotes") else None
        book = load_book()
        weights = dict(book["weights"])
        weights["discovered"] = book.get("discovered") or {}
        payload = analyze(tape, weights=weights, prior=prior)
        quotes = payload.pop("quotes")
        if not payload["flow"].get("holdPrior"):
            _PRIOR["spot"] = tape["spot"]
            _PRIOR["asOf"] = tape["asOf"]
            _PRIOR["quotes"] = quotes
            _PRIOR["history"] = payload["flow"]["history"]
            _save_prior(_PRIOR)
        payload["flow"].pop("holdPrior", None)
        payload["source"] = tape.get("source", "cboe-delayed")
        payload["contractCount"] = len(tape["contracts"])
        payload["live"] = payload["source"] in ("cboe-delayed", "yahoo-15m")
        if payload["live"]:
            mark_open(book, tape, bool(payload["features"].get("marketOpen")))
            manage_orders(book, tape)
            if payload["source"] == "yahoo-15m":
                if payload["features"].get("marketOpen"):
                    record_ideas(book, list(payload["ideas"]) + list(payload["combos"]), tape)
                    fill_sample(book, payload, tape)
                    record_iv_minute(tape)
                spot = payload["features"]["spot"]
                payload["notice"] = f"Yahoo bid/ask, about 15 minutes delayed. Underlying is the forward from this chain, {spot:.2f}, not the index last sale."
            else:
                quote = _quote_dt(tape.get("quoteTime"))
                if payload["features"].get("marketOpen"):
                    record_ideas(book, list(payload["ideas"]) + list(payload["combos"]), tape)
                    fill_sample(book, payload, tape)
                    record_iv_minute(tape)
                    payload["notice"] = f"Last CBOE print is {_fmt_et(quote)}." if quote else ""
                elif quote:
                    stamp = _fmt_et(quote)
                    seen = _LAST_QUOTE["t"]
                    moved = seen != quote.isoformat()
                    _LAST_QUOTE["t"] = quote.isoformat()
                    stale = quote.date() != datetime.now(ET).date()
                    if not seen:
                        payload["notice"] = f"Last CBOE print is {stamp}." + (" The cash session has not printed a newer SPX quote." if stale else "")
                    elif moved:
                        payload["notice"] = f"Print moved. Last CBOE print is {stamp}."
                    else:
                        payload["notice"] = f"Scan read CBOE again. Print unchanged: {stamp}."
                    if stale:
                        payload["features"]["sameDay"] = False
                        payload["features"]["expiryLabel"] = stamp
                else:
                    payload["notice"] = "Cash session is closed. Chain is the delayed CBOE read. Open recommendations are not written until the session is open. A locked result is not rewritten."
                if quote:
                    payload["notice"] = (payload.get("notice") or "").rstrip() + " Underlying used is this print, not a later futures quote."
        else:
            payload["notice"] = "CBOE did not return a chain. Showing the stored chain. The book was not changed."
        payload["book"] = load_book()
        if _YAHOO_ERROR["text"] and payload.get("source") != "yahoo-15m":
            payload["notice"] = (_YAHOO_ERROR["text"] + " " + (payload.get("notice") or "")).strip()
        _remember(payload)
        _COOL["until"] = 0.0
        return payload


@app.get("/health")
def health():
    return {"status": "ok", "service": "spx-yahoo-15m", "version": "take-41", "store": "github" if _GH_TOKEN else "local", "broker": "paper", "sample": "10"}


@app.post("/api/book/merge")
def api_merge(body: dict = Body(...)):
    incoming = body.get("rows") if isinstance(body.get("rows"), list) else []
    book = load_book()
    book["rows"] = _merge_rows(book.get("rows"), incoming)
    save_book(book)
    return load_book()


@app.get("/api/book")
def api_book():
    return load_book()


@app.post("/api/book/close")
def api_close(body: dict = Body(...)):
    try:
        exit_debit = float(body.get("exitDebit"))
    except (TypeError, ValueError):
        return load_book()
    if exit_debit < 0:
        return load_book()
    book = load_book()
    for row in book["rows"]:
        if row.get("id") == body.get("id") and row.get("status") != "closed":
            before = row.get("realizedReturn")
            _lock_row(row, exit_debit, "manual")
            if before is not None and row.get("status") == "closed" and row.get("realizedReturn") != before:
                row["realizedReturn"] = before
            save_book(book)
            book = _maybe_refit(load_book())
            break
    return load_book()


@app.post("/api/book/take")
def api_take(body: dict = Body(...)):
    payload = _CACHE.get("payload") or {}
    wanted = str(body.get("id") or "")
    ideas = list(payload.get("watch") or []) + list(payload.get("ideas") or []) + list(payload.get("combos") or [])
    idea = next((row for row in ideas if str(row.get("id")) == wanted), None)
    book = load_book()
    if any(row.get("label") == idea.get("label") and row.get("status") != "closed" for row in book["rows"]):
        book["error"] = "That trade is already open. It is on Journal."
        return book
        book["error"] = "That trade is not on the last scan. Scan again, then take it."
        return book
    sell = idea.get("sellBid")
    target = idea.get("takeProfit")
    if sell is not None and target is not None and float(sell) + 1e-9 >= float(target):
        book["error"] = "The bid is already at the sell target. Not a trade."
        return book
    taken = dict(idea)
    taken["manual"] = True
    features = payload.get("features") or {}
    record_ideas(book, [taken], {
        "expiration": features.get("expiration"),
        "spot": features.get("spot"),
        "quoteTime": features.get("asOf") or "",
    })
    book = load_book()
    book.pop("error", None)
    return book


@app.post("/api/book/refit")
def api_refit():
    return refit_book(load_book())


@app.post("/api/scan")
def api_scan_post(body: dict = Body(default={})):
    rows = body.get("rows") if isinstance(body, dict) and isinstance(body.get("rows"), list) else []
    if rows:
        book = load_book()
        book["rows"] = _merge_rows(book.get("rows"), rows)
        save_book(book)
    return api_scan(int((body or {}).get("fresh") or 0))


@app.get("/api/scan")
def api_scan(fresh: int = 0):
    try:
        payload = scan_payload(force=bool(fresh))
        if isinstance(payload, dict) and "error" not in payload:
            payload["ivTape"] = iv_session_plot()
            payload["book"] = load_book()
            payload.pop("ivDecay", None)
        return payload
    except Exception as exc:  # noqa: BLE001 — surface the fetch failure to the desk
        msg = str(exc)
        if "429" in msg or "rate-limit" in msg.lower():
            msg = "CBOE delayed data is being used. The stored chain will show once this deploy is live. The journal was not touched."
        return JSONResponse({"error": msg}, status_code=503)


@app.get("/", response_class=HTMLResponse)
def root():
    return HTML_PAGE


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>SPX Unchained</title>
<link rel="preconnect" href="https://fonts.googleapis.com" />
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap" rel="stylesheet" />
<style>
  :root { --bg:#121110; --surface:#1c1a19; --raised:#262220; --fg:#f6efe8; --muted:#a89e96; --line:#342e2c; --accent:#f0a3b0; --call:#3f9d6e; --put:#d15a4a; --ink:#2a161b; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--fg); font-family:"IBM Plex Sans",system-ui,sans-serif; }
  button { font:inherit; cursor:pointer; }
  header, nav, section { padding:16px; }
  .shelf { padding:12px 16px 0; }
  header { border-bottom:1px solid var(--line); }
  .kicker { font-family:"IBM Plex Mono",monospace; letter-spacing:.16em; color:var(--accent); font-size:12px; margin:0; }
  h1 { font-size:26px; margin:4px 0; }
  .lede { color:var(--muted); max-width:40rem; font-size:14px; }
  .row { display:flex; flex-wrap:wrap; gap:8px; align-items:center; }
  .between { display:flex; justify-content:space-between; gap:12px; flex-wrap:wrap; align-items:flex-end; }
  button.ghost, button.solid { border-radius:14px; padding:12px 16px; }
  button.ghost { background:var(--surface); color:var(--fg); border:1px solid var(--line); }
  button.solid { background:var(--accent); color:var(--ink); border:0; font-weight:600; box-shadow:0 6px 16px rgba(240,163,176,.18); }
  button.solid:disabled { opacity:.5; }
  nav button.on { box-shadow:inset 0 0 0 1px rgba(42,22,27,.15); }
  .stats { display:grid; grid-template-columns:repeat(2,1fr); gap:8px; margin-top:14px; }
  @media (min-width:720px) { .stats { grid-template-columns:repeat(5,1fr); } header, nav, section, .shelf { padding:16px 24px; } .shelf { padding-top:12px; padding-bottom:0; } }
  .stat, .card, .empty { background:var(--surface); border:1px solid var(--line); border-radius:14px; }
  .stat { padding:8px 12px; }
  .stat b { display:block; font-family:"IBM Plex Mono",monospace; font-weight:500; }
  .stat span, .muted, .note { color:var(--muted); }
  .note { font-family:"IBM Plex Mono",monospace; font-size:12px; }
  nav { display:grid; grid-template-columns:repeat(5, minmax(0, 1fr)); gap:6px; position:sticky; top:0; z-index:5; background:var(--bg); border-bottom:1px solid var(--line); }
  nav button { border:0; border-radius:12px; padding:10px 2px; background:var(--surface); color:var(--muted); text-align:center; font-size:13px; line-height:1.1; }
  nav button.on { background:var(--accent); color:var(--ink); font-weight:600; }
  .layout { display:grid; gap:14px; }
  @media (min-width:960px) { .layout { grid-template-columns:1fr 280px; } .split { grid-template-columns:1fr 1fr; } }
  .card, .empty { padding:14px; }
  .empty { font-size:14px; color:var(--muted); }
  .idea { display:flex; overflow:hidden; padding:0; }
  .idea .bar { width:4px; }
  .idea .body { padding:14px; width:100%; }
  .idea h3 { margin:0; font-size:18px; }
  .call { color:var(--call); } .put { color:var(--put); }
  .rail { position:relative; height:64px; margin-top:8px; overflow:hidden; }
  .band { position:absolute; top:28px; height:8px; background:var(--raised); border-radius:99px; }
  .spotline { position:absolute; top:16px; width:1px; height:32px; background:var(--fg); }
  .dot { position:absolute; top:24px; width:12px; height:12px; border-radius:99px; transform:translateX(-50%); }
  .chain { border:1px solid var(--line); border-radius:14px; overflow:auto; }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  table { width:100%; border-collapse:collapse; font-size:13px; min-width:640px; }
  th, td { text-align:left; padding:8px 10px; }
  th { color:var(--muted); font-weight:500; background:var(--raised); }
  tr + tr td { border-top:1px solid var(--line); }
  .chain { border:1px solid var(--line); border-radius:14px; overflow:hidden; }
  .pair { display:grid; grid-template-columns:1fr 4.25rem 1fr; gap:8px; align-items:center; padding:8px 10px; }
  .pair + .pair { border-top:1px solid var(--line); }
  .pair.head { background:var(--raised); color:var(--muted); font-size:11px; }
  .pair.atm { background:var(--raised); }
  .pair .k { text-align:center; font-family:"IBM Plex Mono",monospace; font-weight:600; }
  .pair.atm .k { color:var(--accent); }
  .pair .call, .pair .put { font-family:"IBM Plex Mono",monospace; font-size:14px; }
  .pair .put { text-align:right; }
  .pair .call span, .pair .put span { display:block; color:var(--muted); font-size:11px; font-weight:400; }
  .pair.head .put { text-align:right; }
  input { background:var(--bg); color:var(--fg); border:1px solid var(--line); border-radius:12px; padding:8px 10px; width:7rem; font-family:"IBM Plex Mono",monospace; }
  svg { width:100%; height:200px; display:block; }
  #view { scroll-margin-top: 72px; }
  .jcard h3 { margin:0; font-size:18px; }
  .jcard .between { align-items:center; }
  .jcard .stats { grid-template-columns:1fr 1fr !important; }
  .jcard .meta { display:grid; grid-template-columns:1fr 1fr; gap:8px; margin-top:10px; }
  .jcard .meta p { margin:0; }
  .jcard form { display:grid; grid-template-columns:1fr; gap:8px; justify-items:center; margin-top:12px; }
  .jcard form input { width:8rem; height:44px; text-align:center; }
  .jcard form button { width:100%; height:44px; text-align:center; }
  .pop { position:fixed; inset:0; background:rgba(10,8,8,.62); z-index:20; display:flex; align-items:center; justify-content:center; padding:16px; }
  .pop .card { width:min(420px, 100%); }
</style>
</head>
<body>
<header>
  <div class="between">
    <div>
      <p class="kicker">RAIL</p>
      <h1>SPX Unchained</h1>
      <p class="lede">Learning and development, optimisation via accumulated trade outcomes paired with modest, self-reflective, squid like personality disorders</p>
    </div>
    <div class="row">
      <button class="solid" id="scan">Scan now</button>
    </div>
  </div>
</header>
<nav id="tabs"></nav>
<div class="shelf" id="shelf">
  <p class="note" id="note">Waiting on the chain <button class="ghost" id="sound" style="margin-left:8px;padding:2px 8px;font-size:11px">Sound on</button></p>
  <div class="stats" id="stats"></div>
  <div id="pressure"></div>
</div>
<section id="view"></section>
<div id="pop"></div>
<script>
const TABS = [["trades","Trades"],["chain","Chain"],["journal","Journal"],["learning","Learn"],["report","Report"]];
const KEY = "rail-book-v1";
const WEIGHTS0 = {gammaPerDollar:18, residual:14, expectedReturn:42, direction:10, ivRv:12, flow:12, minExpectedReturn:0.04};
let tab = "trades", scan = null, soundOn = true, busy = false, seen = new Set(), armed = false, flowHot = false, lastScan = 0;
let audio = null;
let book = loadBook();
const $ = (id) => document.getElementById(id);

function loadBook(){
  try {
    const p = JSON.parse(localStorage.getItem(KEY) || "");
    return { rows: Array.isArray(p.rows) ? p.rows : [], weights: {...WEIGHTS0, ...(p.weights||{})}, discovered: p.discovered || {}, notes: p.notes || [] };
  } catch { return { rows: [], weights: {...WEIGHTS0}, discovered: {}, notes: [] }; }
}
function freeze(base, next){
  const out = {...base};
  if (base.status === "closed") return out;
  if (next.status === "closed") {
    out.status = "closed";
    out.exitDebit = next.exitDebit;
    out.realizedReturn = next.realizedReturn;
    out.closedTs = next.closedTs;
    out.closeReason = next.closeReason;
    out.liveMark = next.liveMark;
    if (Array.isArray(next.path)) out.path = next.path;
    out.markNote = "";
    return out;
  }
  if (next.liveMark != null) out.liveMark = next.liveMark;
  if (Array.isArray(next.path)) out.path = next.path;
  if ("markNote" in next) out.markNote = next.markNote || "";
  return out;
}
function mergeRows(left, right){
  const by = new Map();
  [...(left||[]), ...(right||[])].forEach(row => {
    if (!row || !row.id || !row.label) return;
    const prev = by.get(row.id);
    by.set(row.id, prev ? freeze(prev, row) : row);
  });
  return [...by.values()].sort((a,b) => String(b.ts||"").localeCompare(String(a.ts||""))).slice(0,400);
}
function remember(next){
  if (!next || !Array.isArray(next.rows)) return book;
  book = {
    ...book,
    ...next,
    rows: mergeRows(book.rows, next.rows),
    weights: next.weights || book.weights,
    notes: next.notes || book.notes,
    discovered: next.discovered || book.discovered
  };
  try { localStorage.setItem(KEY, JSON.stringify(book)); } catch (e) {}
  return book;
}
function pct(n,d=2){ return (n*100).toFixed(d) + "%"; }
function money(n){ const s = n<0?"-":""; return s + "$" + Math.abs(n).toFixed(2); }
function dollars(debit, realized){ return realized * debit * 100; }

function unlock(){
  const Ctx = window.AudioContext || window.webkitAudioContext;
  if (!Ctx) return;
  if (!audio) audio = new Ctx();
  if (audio.state === "suspended") audio.resume();
  armed = true;
}

let popq = [];
function showTrade(row){
  if (!row) return;
  popq.push(row);
  drawPop();
}
function drawPop(){
  const box = $("pop");
  if (!box) return;
  const row = popq[0];
  if (!row) { box.innerHTML = ""; return; }
  const more = popq.length > 1 ? `<p class="note">${popq.length - 1} more</p>` : "";
  box.innerHTML = `<div class="pop"><article class="card">
    <p class="kicker">Trade placed</p>
    <h2 style="margin:6px 0 10px">${row.label}</h2>
    <div class="stats">
      <div class="stat"><span>Paid (ask)</span><b>${money(row.debit)}</b></div>
      <div class="stat"><span>Profit target</span><b class="call">${money(row.takeProfit)}</b></div>
      <div class="stat"><span>Hold</span><b>${row.durationMin} min</b></div>
      <div class="stat"><span>Expected</span><b>${pct(row.expectedReturn||0,1)}</b></div>
    </div>
    ${more}
    <button class="solid" id="popok" type="button" style="margin-top:12px;width:100%">OK</button>
  </article></div>`;
  $("popok").onclick = () => { popq.shift(); drawPop(); };
}
  if (!soundOn || !armed || !audio) return;
  const now = audio.currentTime;
  [[0,740],[0.16,988]].forEach(([t,f]) => {
    const o = audio.createOscillator(), g = audio.createGain();
    o.type = "sine";
    o.frequency.value = f;
    o.connect(g); g.connect(audio.destination);
    g.gain.setValueAtTime(0.0001, now+t);
    g.gain.exponentialRampToValueAtTime(0.22, now+t+0.02);
    g.gain.exponentialRampToValueAtTime(0.0001, now+t+0.28);
    o.start(now+t); o.stop(now+t+0.3);
  });
}

function ago(ms){
  const s = Math.max(0, Math.round((Date.now() - ms) / 1000));
  if (s < 60) return s + "s ago";
  return Math.floor(s/60) + "m " + (s%60) + "s ago";
}

function ingest(ideas){
  const now = Date.now();
  ideas.forEach(idea => {
    if (book.rows.some(r => r.label === idea.label && now - new Date(r.ts).getTime() < 20*60*1000)) return;
    book.rows.unshift({
      id: idea.id + "-" + now, ts: new Date().toISOString(), label: idea.label, kind: idea.kind,
      debit: idea.debit, takeProfit: idea.takeProfit, durationMin: idea.durationMin,
      expectedReturn: idea.expectedReturn, snap: idea.snap, status: "open",
      exitDebit: null, realizedReturn: null, closedTs: null
    });
  });
  book.rows = book.rows.slice(0, 400);
  remember(book);
}

async function run(force){
  busy = true; paint();
  try {
    const res = await fetch("/api/scan", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({fresh: force ? 1 : 0, rows: (book && book.rows) || []})
    });
    let data = {};
    try { data = await res.json(); }
    catch { data = { error: res.status === 429 ? "CBOE delayed data is being used. Showing the stored chain if one is already loaded. The journal was not touched." : "Scan failed (" + res.status + ")" }; }
    if (!res.ok || data.error) throw new Error(data.error || "Scan failed");
    const before = new Set((book.rows||[]).filter(r => r.status==="open").map(r => r.id));
    const ids = [...data.ideas, ...data.combos].map(i => i.id);
    const fresh = ids.filter(id => !seen.has(id));
    const hot = data.flow && data.flow.ready && data.flow.leading && data.flow.building;
    if (data.book && Array.isArray(data.book.rows)) remember(data.book);
    const addedRows = (book.rows||[]).filter(r => r.status==="open" && !before.has(r.id));
    if (addedRows.length && data.features.marketOpen) addedRows.forEach(showTrade);
    if ((addedRows.length || (seen.size && fresh.length) || (hot && !flowHot)) && data.features.marketOpen && soundOn) chime();
    flowHot = hot;
    seen = new Set(ids);
    scan = data;
    lastScan = Date.now();
  } catch (err) {
    scan = scan || null;
    $("note").textContent = err.message || "Scan failed";
  } finally { busy = false; paint(); }
}

function paint(){
  const f = scan && scan.features;
  $("scan").textContent = busy ? "Reading chain…" : "Scan now";
  $("scan").disabled = busy;
  $("tabs").innerHTML = TABS.map(([id,label]) => `<button type="button" class="${id===tab?"on":""}" data-tab="${id}">${label}</button>`).join("");
  const board = tab === "trades";
  $("shelf").style.display = board ? "" : "none";
  $("stats").innerHTML = board && f ? [
    ["Spot", f.spot.toFixed(2)], ["Expiry", f.sameDay ? "0DTE" : f.expiryLabel],
    ["Session", f.marketOpen ? "Open" : "Closed"], ["ATM IV", pct(f.atmIv,1)],
    ["Forecast", pct(f.forecastVol,1)], ["30m band", pct(f.expectedMove30)],
    ["30m range", pct(f.range30)], ["IV vs realized", pct(f.ivRvGap,1)], ["Direction", f.direction.toFixed(2)],
    ["Flow", scan.flow && scan.flow.ready ? scan.flow.optImpulse.toFixed(2) : "—"]
  ].map(([k,v]) => `<div class="stat"><span>${k}</span><b>${v}</b></div>`).join("") : "";
  $("pressure").innerHTML = board ? pressure() + ofiCard() : "";
  if (board && f) {
    const when = new Date(f.asOf).toLocaleTimeString();
    const age = lastScan ? ` Last scan <span id="age">${ago(lastScan)}</span>.` : "";
    const base = "Chain as of " + when + "." + age;
    $("note").innerHTML = (scan.notice ? scan.notice : base) + ` <button class="ghost" id="sound" style="margin-left:8px;padding:2px 8px;font-size:11px">Sound ${soundOn?"on":"off"}</button>`;
  } else {
    $("note").innerHTML = `<button class="ghost" id="sound" style="padding:2px 8px;font-size:11px">Sound ${soundOn?"on":"off"}</button>`;
  }
  const view = {trades: trades, chain: chain, journal: journal, learning: learning, report: report}[tab];
  const needsScan = tab === "trades" || tab === "chain";
  $("view").innerHTML = (!needsScan || scan) && view ? view() : `<p class="empty">No chain yet.</p>`;
  bind();
}

function volM(n){
  const a = Math.abs(n), s = n < 0 ? "-" : "";
  if (a >= 1e6) return s + (a/1e6).toFixed(1) + "M";
  if (a >= 1e3) return s + (a/1e3).toFixed(0) + "k";
  return s + String(Math.round(a));
}
function ofiCard(){
  const o = scan && scan.ofi;
  if (!o) return "";
  const x = ((Number(o.score) + 1) / 2) * 100;
  const tone = o.score >= 0 ? "var(--call)" : "var(--put)";
  return `<div class="card" style="margin-top:14px"><div class="between"><h2>Order flow</h2><p class="note">${o.score>=0?"+":""}${Number(o.score).toFixed(2)}</p></div>
    <div style="position:relative;height:8px;background:var(--raised);border-radius:99px;margin-top:12px"><div style="position:absolute;left:50%;top:0;bottom:0;width:1px;background:var(--muted)"></div><div style="position:absolute;top:50%;left:${x}%;width:12px;height:12px;border-radius:99px;background:${tone};transform:translate(-50%,-50%)"></div></div>
    <div class="between note" style="margin-top:8px"><span>Sellers</span><span>Buyers</span></div>
    <p class="muted" style="font-size:14px">${o.label}</p>
    <p class="note">15m tape ${(o.recent*100).toFixed(0)} buy side · session delta ${volM(o.delta)} · call quotes ${(o.callLift*100).toFixed(0)} · put quotes ${(o.putLift*100).toFixed(0)}</p>
    <p class="note">Up-volume versus down-volume on the 1-minute bars, and whether the quote sits on the ask or the bid. Not exchange aggressor prints.</p></div>`;
}

function pressure(){
  const flow = scan && scan.flow;
  if (!flow) return "";
  const x = ((flow.optImpulse + 1) / 2) * 100;
  const tone = flow.optImpulse >= 0 ? "var(--call)" : "var(--put)";
  const strikes = (flow.strikes || []).map(s => `<div class="between note"><span class="${s.right==="call"?"call":"put"}">${s.strike} ${s.right==="call"?"Call":"Put"}</span><span>${s.residual>=0?"+":""}${Number(s.residual).toFixed(2)} unexplained · ${s.dVol} new</span></div>`).join("");
  const bars = (flow.history || []).map(h => `<div style="width:8px;height:${Math.max(12, Math.abs(h.impulse)*100)}%;background:${h.impulse>=0?"var(--call)":"var(--put)"};border-radius:2px"></div>`).join("");
  const tag = flow.ready ? `${flow.optImpulse>0.12?"calls":flow.optImpulse<-0.12?"puts":"flat"} ${flow.optImpulse.toFixed(2)}` : "baseline";
  return `<div class="card" style="margin-top:14px"><div class="between"><h2>Options pressure</h2><p class="note">${tag}${flow.leading?" · leading":""}${flow.building?" · building":""}</p></div>
    <div style="position:relative;height:8px;background:var(--raised);border-radius:99px;margin-top:12px"><div style="position:absolute;left:50%;top:0;bottom:0;width:1px;background:var(--muted)"></div><div style="position:absolute;top:50%;left:${x}%;width:12px;height:12px;border-radius:99px;background:${tone};transform:translate(-50%,-50%)"></div></div>
    <div class="between note" style="margin-top:8px"><span>Puts paid up</span><span>Calls paid up</span></div>
    <p class="muted" style="font-size:14px">${flow.label}</p>
    ${flow.ready ? `<p class="note">Spot ${flow.dSpot>=0?"+":""}${Number(flow.dSpot).toFixed(2)} · call prints ${money(flow.callPremium)} (${flow.callPrints}) · put prints ${money(flow.putPremium)} (${flow.putPrints}) · skew ${(flow.skewShift*100).toFixed(1)} vol pts</p>` : ""}
    ${bars ? `<div style="display:flex;align-items:flex-end;gap:4px;height:32px;margin-top:10px">${bars}</div>` : ""}
    <div style="display:grid;gap:4px;margin-top:8px">${strikes}</div></div>`;
}

function liveOpp(idea){
  return !(typeof idea.sellBid === "number" && idea.sellBid >= idea.takeProfit);
}

function heldRows(){
  return (book.rows || []).filter(r => r.status !== "closed" && r.label);
}
function held(){
  return new Set(heldRows().map(r => r.label));
}
function near(a, b){
  const al = a.legs || [], bl = b.legs || [];
  if (!al.length || al.length !== bl.length) return false;
  const used = new Set();
  return al.every(leg => {
    const i = bl.findIndex((other, n) => !used.has(n) && other.right === leg.right && Math.abs(other.strike - leg.strike) <= 15);
    if (i < 0) return false;
    used.add(i);
    return true;
  });
}
  return new Set((book.rows || []).filter(r => r.status !== "closed").map(r => r.label));
}

function card(idea, muted){
  if (!liveOpp(idea) || held().has(idea.label)) return "";
  const open = [...heldRows()];
  if (open.some(row => near(idea, row))) return "";
  const right = idea.legs[0] && idea.legs[0].right;
  const tone = muted ? "var(--line)" : idea.kind==="single" && right==="put" ? "var(--put)" : idea.kind==="single" ? "var(--call)" : "var(--accent)";
  return `<article class="card idea" style="opacity:${muted?0.8:1}">
    <div class="bar" style="background:${tone}"></div>
    <div class="body">
      <div class="between"><h3>${idea.label}</h3><p class="note">${muted?"Under hurdle":"Clears hurdle"}</p></div>
      <div class="stats" style="margin-top:10px">
        <div class="stat"><span>Pay (ask)</span><b>${money(idea.debit)}</b></div>
        <div class="stat"><span>Bid (sell)</span><b>${money(idea.sellBid)}</b></div>
        <div class="stat"><span>Profit target</span><b class="call">${money(idea.takeProfit)}</b></div>
        <div class="stat"><span>If target hits</span><b>${money((idea.takeProfit-idea.debit)*100)}</b></div>
      </div>
        <div class="stat"><span>Hold</span><b>${idea.durationMin} min</b></div>
      <button class="solid take" data-take="${idea.id}" type="button" style="margin-top:10px">Take it</button>
    </div></article>`;
}

function rail(){
  const f = scan.features, ideas = [...scan.ideas, ...scan.combos, ...scan.watch].filter(liveOpp);
  const band = f.expectedMove30;
  const pad = Math.max(f.spot * Math.max(band*3, 0.012), 1);
  const lo = f.spot - pad, hi = f.spot + pad;
  const x = (s) => Math.max(4, Math.min(96, ((s-lo)/(hi-lo))*100));
  const dots = ideas.flatMap(idea => idea.legs.map(leg =>
    `<div class="dot" style="left:${x(leg.strike)}%;background:${leg.right==="call"?"var(--call)":"var(--put)"}" title="${idea.label}"></div>`
  )).join("");
  return `<div class="card"><div class="between note"><span>${lo.toFixed(1)}</span><span>Spot ${f.spot.toFixed(2)} · band ${pct(band)}</span><span>${hi.toFixed(1)}</span></div>
    <div class="rail"><div class="band" style="left:${x(f.spot*(1-band))}%;width:${x(f.spot*(1+band))-x(f.spot*(1-band))}%"></div>
    <div class="spotline" style="left:${x(f.spot)}%"></div>${dots}</div></div>`;
}

function logicList(){
  const f = scan.features || {}, v = scan.volTape || {};
  const live = typeof v.liveIv === "number" ? pct(v.liveIv,1) : "—";
  const rv = typeof v.rvNow === "number" ? pct(v.rvNow,1) : "—";
  const avg = v.avgReady && typeof v.avgImplied === "number" ? pct(v.avgImplied,1) : "not stored yet";
  return `${volChart(v)}<article class="card" style="margin-top:14px"><h2>What the scanner uses</h2>
    <p class="note">Chain ATM ${live} · 5m realized ${rv} · 3-session implied average ${avg} · hurdle ${pct(scan.hurdle,1)} · forecast ${pct(f.forecastVol,1)}${v.spike?" · realized spike is in the path":""}${v.flex>0?" · higher IV has opened the band":""}</p>
    <ul class="muted" style="font-size:14px;padding-left:18px;display:grid;gap:8px">
      <li>SPX front expiry from the delayed CBOE chain. Long calls, long puts, or long straddles and strangles. No credit, no spreads.</li>
      <li>Dollar limits scale with the index. A single is cheap only, about $0.60 to $8, because it is unhedged. A combo leg is about $1 to $24, and the combo debit about $3 to $45.</li>
      <li>You pay the ask. You sell at the bid. A recorded price is never the mid.</li>
      <li>The chain is fit with an SVI surface. Residual is that contract's IV minus the fit. A rich mark is penalised.</li>
      <li>Forecast vol is the ATM IV. If the last 30 minutes' range, annualized, is wider than that IV, the forecast blends toward the tape. If the last 5 minutes realized more than 1.5× the implied reference, the forecast is lifted to that spike.</li>
      <li>Take-profit is cut until the move it needs sits inside the band. The band is the smaller of the forecast move and the recent range.</li>
      <li>If the live ATM IV is above the average of the stored sessions, the hurdle eases by up to a quarter and the band opens toward the forecast move. That average is the sessions on file. It is not filled in. A third session is added when that cash session is stored.</li>
      <li>The path is a Monte Carlo reprice at the forecast vol, with the time decay and the spread haircut. A trade is shown only when expected return clears the hurdle. Under the hurdle it stays on the watch list. It is written only if you take it, or automatically during the cash session if it clears.</li>
      <li>Direction uses the 5, 15 and 30 minute returns, plus option premium the spot move does not explain. Calls paid up ahead of the tape lean long calls. Puts paid up lean long puts.</li>
      <li>Order flow is up-volume versus down-volume on the 1-minute bars. Volume is the SPY minute volume at the same clock time, because the index chart has none. It nudges direction. It is not a trade by itself.</li>
      <li>The session tape carries a volume profile. The heaviest price is the POC.</li>
      <li>Realized vol on the chart is the 5-minute high-low range of stored SPX minute bars. A dot is where that range is more than 1.5× the implied reference. There is no second implied path until this desk has stored the chain's own IV each minute.</li>
      <li>Implied vol is stored from the chain once a minute while the cash session is open. The reference average is those stored minutes only. It is not filled in.</li>
      <li>Two trades are the same trade if each leg is within 15 points of the other. The second is not shown and is not taken.</li>
      <li>A name you take stores the ask you paid, the sell target, and the legs. Those do not change. A later chain updates only the bid. It closes when a later chain's bid is at the target, not on the chain you bought. A locked result is not rewritten. Refit changes the weights the next scan uses.</li>
    </ul>
    <p class="note">Surface RMSE ${Number(f.sviError||0).toFixed(4)} · skew ${pct(f.ivSkew||0,1)} · call/put volume ${Number(f.pcVolume||0).toFixed(2)} · forecast ${pct(f.forecastVol||0,1)}</p>
  </article>`;
}

function trades(){
  const f = scan.features;
  const open = held();
  const ideas = scan.ideas.filter(i => liveOpp(i) && !open.has(i.label));
  const combos = scan.combos.filter(i => liveOpp(i) && !open.has(i.label));
  const watch = scan.watch.filter(i => liveOpp(i) && !open.has(i.label));
  const live = ideas.length + combos.length, best = watch[0];
  const hours = f.minutesToExpiry/60;
  let empty = "";
  if (!live) {
    empty = `<p class="empty">${f.sameDay
      ? `Same-day expiry, and nothing cleared ${pct(scan.hurdle,0)} after you pay the ask and the path is marked at the contract’s own IV.`
      : `Front expiry is ${f.expiryLabel}, about ${hours.toFixed(0)}h out — not a same-day 0DTE. Gamma on that tenor does not pay a short scalp unless forecast vol is rich versus the mark.`}
      ${best ? ` Closest that still fits the band: ${best.label} at ${pct(best.expectedReturn,1)}, under the ${pct(scan.hurdle,0)} hurdle.` : " Nothing even fit a target inside the forecast band."}</p>`;
  }
  return `<div class="layout"><div style="display:grid;gap:12px">
    ${book.error ? `<p class="empty">${book.error}</p>` : ""}
    ${rail()}${empty}
    ${ideas.map(i => card(i,false)).join("")}
    ${combos.length ? `<h2 style="color:var(--accent)">Delta-neutral long combos</h2>` : ""}
    ${combos.map(i => card(i,false)).join("")}
    ${watch.length ? `<h2 class="muted">Under the hurdle</h2><p class="muted" style="font-size:14px">From this chain read. Take it records the purchase. The next chain read updates the bid against the sell target.</p>` : ""}
    ${watch.map(i => card(i,true)).join("")}
  </div></div>${logicList()}`;
}

function tapeChart(closes, volumes){
  const ys = [], vs = [];
  (closes || []).forEach((c, i) => {
    if (typeof c === "number" && c > 0) {
      ys.push(c);
      vs.push(Number((volumes || [])[i]) || 0);
    }
  });
  if (ys.length < 2) return "";
  const min = Math.min(...ys), max = Math.max(...ys), last = ys[ys.length-1];
  const pad = Math.max((max-min)*0.12, 0.15);
  const lo = min - pad, hi = max + pad, span = hi - lo || 1;
  const W = 360, H = 176, L = 52, R = 6, P = 88, T = 14, B = 10;
  const X = i => L + (i/(ys.length-1))*(W-L-R-P);
  const Y = p => T + (1-(p-lo)/span)*(H-T-B);
  const d = ys.map((p,i) => (i?"L":"M")+X(i).toFixed(1)+" "+Y(p).toFixed(1)).join(" ");
  const step = span > 6 ? 1 : span > 2 ? 0.5 : 0.25;
  let lines = "";
  for (let p = Math.ceil(lo/step)*step; p < hi && lines.length < 4000; p += step) {
    const y = Y(p);
    lines += `<line x1="${L}" x2="${W-R-P}" y1="${y.toFixed(1)}" y2="${y.toFixed(1)}" stroke="var(--line)" stroke-width="1"/>`;
    lines += `<text x="${L-6}" y="${(y+3).toFixed(1)}" text-anchor="end" fill="var(--muted)" font-size="10" font-family="IBM Plex Mono,monospace">${p.toFixed(2)}</text>`;
  }
  const bins = 12;
  const buckets = Array(bins).fill(0);
  const width = max - min || 1;
  ys.forEach((p, i) => {
    const k = Math.max(0, Math.min(bins-1, Math.round(((p-min)/width)*(bins-1))));
    buckets[k] += vs[i];
  });
  const peak = Math.max(...buckets, 0);
  let poc = 0;
  buckets.forEach((b, i) => { if (b > buckets[poc]) poc = i; });
  const binPrice = i => min + ((i + 0.5) / bins) * width;
  let bars = "";
  if (peak > 0) {
    const h = Math.max(4, (H-T-B)/bins - 2);
    buckets.forEach((b, i) => {
      if (!b) return;
      const y = Y(binPrice(i));
      const w = Math.max(2, (b/peak)*(P-8));
      bars += `<rect x="${(W-R-w).toFixed(1)}" y="${(y-h/2).toFixed(1)}" width="${w.toFixed(1)}" height="${h.toFixed(1)}" rx="1" fill="${i===poc?"var(--accent)":"var(--muted)"}" opacity="${i===poc?0.95:0.35}"/>`;
    });
    const py = Y(binPrice(poc));
    lines += `<line x1="${L}" x2="${W-R-P}" y1="${py.toFixed(1)}" y2="${py.toFixed(1)}" stroke="var(--accent)" stroke-dasharray="2 3" stroke-width="1"/>`;
  }
  const ly = Y(last);
  lines += `<line x1="${L}" x2="${W-R-P}" y1="${ly.toFixed(1)}" y2="${ly.toFixed(1)}" stroke="var(--fg)" stroke-dasharray="3 3" stroke-width="1"/>`;
  lines += `<text x="${W-R-P-2}" y="${(ly-3).toFixed(1)}" text-anchor="end" fill="var(--fg)" font-size="10" font-family="IBM Plex Mono,monospace">${last.toFixed(2)}</text>`;
  const pocPx = peak > 0 ? binPrice(poc) : 0;
  return `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet">${lines}<path d="${d}" fill="none" stroke="var(--accent)" stroke-width="1.6"/>${bars}</svg>
    <p class="note">High ${max.toFixed(2)} · Low ${min.toFixed(2)} · Last ${last.toFixed(2)}${peak>0?` · POC ${pocPx.toFixed(2)}`:""}</p>`;
}

function volChart(d){
  if (!d || !Array.isArray(d.rv) || d.rv.length < 2) {
    return `<div class="card" style="margin-top:14px"><h2>5-minute SPX range vs last chain IV</h2><p class="muted">${(d && d.note) || "No minute bars stored yet."}</p></div>`;
  }
  const ys = d.rv.map(p => p.rv).concat((d.implied||[]).map(p => p.atmIv)).concat((d.impliedAvg||[]).map(p => p.atmIv));
  if (typeof d.liveIv === "number") ys.push(d.liveIv);
  const min = Math.min(...ys), max = Math.max(...ys);
  const pad = Math.max((max-min)*0.12, 0.01);
  const lo = Math.max(0, min-pad), hi = max+pad, span = hi-lo || 1;
  const W = 340, H = 180, L = 42, R = 8, T = 12, B = 20;
  const X = m => L + (Math.max(0, Math.min(390, m))/390)*(W-L-R);
  const Y = v => T + (1-(v-lo)/span)*(H-T-B);
  const line = (rows, key, gap) => {
    let out = "", pen = false, prev = null;
    rows.forEach(p => {
      const v = p[key];
      if (typeof v !== "number" || (prev!=null && p.min-prev > gap)) pen = false;
      if (typeof v !== "number") { prev = p.min; return; }
      out += (pen?"L":"M") + X(p.min).toFixed(1) + " " + Y(v).toFixed(1);
      pen = true; prev = p.min;
    });
    return out;
  };
  const hot = new Set(d.spikes || []);
  const ticks = [max, (max+min)/2, min];
  let grid = ticks.map(v => `<line x1="${L}" x2="${W-R}" y1="${Y(v).toFixed(1)}" y2="${Y(v).toFixed(1)}" stroke="var(--line)"/><text x="${L-4}" y="${(Y(v)+3).toFixed(1)}" text-anchor="end" fill="var(--muted)" font-size="10" font-family="IBM Plex Mono,monospace">${(v*100).toFixed(0)}</text>`).join("");
  [["9:30",0],["12:00",150],["4:00",390]].forEach(([label, m], n) => {
    grid += `<text x="${X(m).toFixed(1)}" y="${H-4}" text-anchor="${n===2?"end":n===0?"start":"middle"}" fill="var(--muted)" font-size="10" font-family="IBM Plex Mono,monospace">${label}</text>`;
  });
  const flat = !(d.implied && d.implied.length) && typeof d.liveIv === "number"
    ? `<line x1="${L}" x2="${W-R}" y1="${Y(d.liveIv).toFixed(1)}" y2="${Y(d.liveIv).toFixed(1)}" stroke="var(--fg)" stroke-width="1.4" stroke-dasharray="4 3"/><text x="${W-R}" y="${(Y(d.liveIv)-4).toFixed(1)}" text-anchor="end" fill="var(--fg)" font-size="10" font-family="IBM Plex Mono,monospace">last ATM IV</text>`
    : "";
  const dots = typeof d.liveIv === "number" ? d.rv.filter(p => hot.has(p.min) && (d.rv.find(q => q.min===p.min-1) ? !hot.has(p.min-1) : true)).map(p => `<circle cx="${X(p.min).toFixed(1)}" cy="${Y(p.rv).toFixed(1)}" r="2.2" fill="var(--put)"/>`).join("") : "";
  const rvNow = typeof d.rvNow === "number" ? (d.rvNow*100).toFixed(1)+"%" : "—";
  const live = typeof d.liveIv === "number" ? (d.liveIv*100).toFixed(1)+"%" : "—";
  const avg = d.avgReady && typeof d.avgImplied === "number" ? (d.avgImplied*100).toFixed(1)+"%" : "not stored";
  return `<div class="card" style="margin-top:14px"><h2>5-minute SPX range vs last chain IV</h2>
    <p class="note">${d.sessionDate || ""} · range now ${rvNow} · flat line ${live} · 3-session implied path ${avg}</p>
    <svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid meet">${grid}${flat}
      <path d="${line(d.impliedAvg||[], "atmIv", 8)}" fill="none" stroke="var(--muted)" stroke-width="1.4" stroke-dasharray="4 3"/>
      <path d="${line(d.implied||[], "atmIv", 8)}" fill="none" stroke="var(--call)" stroke-width="1.5"/>
      <path d="${line(d.rv, "rv", 8)}" fill="none" stroke="var(--accent)" stroke-width="1.6"/>
      ${dots}
    </svg>
    <p class="note">One moving line only: how wide SPX was over the prior five minutes. The flat line is a single IV, the chain at the last read. A dot marks where a spike starts. There is no second vol path until implied minutes are stored.</p></div>`;
}

function svgLine(series, color){
  const ys = series.filter(p => p.y!=null).map(p => p.y);
  if (ys.length < 2) return "";
  const min = Math.min(...ys), max = Math.max(...ys), span = max-min || 1;
  const d = series.filter(p => p.y!=null).map((p,i,arr) => {
    const x = (i/(arr.length-1))*100, y = 10 + (1-(p.y-min)/span)*80;
    return (i?"L":"M") + x.toFixed(2) + " " + y.toFixed(2);
  }).join(" ");
  return `<path d="${d}" fill="none" stroke="${color}" stroke-width="1.6" vector-effect="non-scaling-stroke"/>`;
}

function chain(){
  const by = new Map();
  scan.chain.forEach(row => {
    if (Math.abs(row.strike - scan.features.spot)/scan.features.spot > 0.025) return;
    const cur = by.get(row.strike) || {strike: row.strike};
    cur[row.right] = row.iv; cur.fit = row.fittedIv; by.set(row.strike, cur);
  });
  const smile = [...by.values()].sort((a,b)=>a.strike-b.strike);
  const smileSvg = `<svg viewBox="0 0 100 100" preserveAspectRatio="none">${svgLine(smile.map(p=>({y:p.call})),"var(--call)")}${svgLine(smile.map(p=>({y:p.put})),"var(--put)")}${svgLine(smile.map(p=>({y:p.fit})),"var(--accent)")}</svg>`;
  const tapeSvg = tapeChart(scan.closes, scan.volumes);
  const book = new Map();
  scan.chain.forEach(r => {
    const cur = book.get(r.strike) || {strike: r.strike};
    cur[r.right] = r;
    book.set(r.strike, cur);
  });
  const strikes = [...book.values()].sort((a,b) => a.strike - b.strike);
  let atm = strikes.length ? strikes[0].strike : scan.features.spot;
  strikes.forEach(r => { if (Math.abs(r.strike - scan.features.spot) < Math.abs(atm - scan.features.spot)) atm = r.strike; });
  const wing = (r, right) => {
    if (!r) return `<span class="muted">—</span>`;
    return `<div class="${right}"><b>${r.mid.toFixed(2)}</b><span>${pct(r.iv,0)} · Δ ${r.delta.toFixed(2)}</span></div>`;
  };
  const pairs = strikes.map(r => `<div class="pair${r.strike===atm?" atm":""}">${wing(r.call,"call")}<div class="k">${r.strike}</div>${wing(r.put,"put")}</div>`).join("");
  return `<h2 class="page">Chain</h2><div class="layout split">
    <div class="card"><h2 class="muted">IV smile vs SVI fit</h2>${smileSvg}</div>
    <div class="card"><h2 class="muted">Session tape</h2>${tapeSvg}</div>
  </div>${ofiCard()}${volChart(scan.volTape)}<div class="chain" style="margin-top:14px"><div class="pair head"><span>Call</span><span class="k">Strike</span><span class="put">Put</span></div>${pairs}</div>`;
}

function left(row){
  const opened = new Date(row.ts).getTime();
  const end = opened + (Number(row.durationMin) || 0) * 60000;
  const ms = end - Date.now();
  if (!isFinite(ms) || ms <= 0) return "0:00";
  const m = Math.floor(ms / 60000), s = Math.floor((ms % 60000) / 1000);
  return m + ":" + String(s).padStart(2, "0");
}

function pnlOf(paid, mark, stored){
  if (typeof stored === "number") return stored;
  if (paid == null || mark == null) return null;
  return Math.round((mark - paid) * 10000) / 100;
}

function pathChart(row){
  const pts = Array.isArray(row.path) ? row.path.filter(p => p && isFinite(p.pnl)) : [];
  if (pts.length < 2) return `<p class="note">Path starts on the next chain read.</p>`;
  const ys = pts.map(p => p.pnl);
  const lo = Math.min(0, ...ys), hi = Math.max(0, ...ys);
  const span = hi - lo || 1;
  const x = i => pts.length===1 ? 0 : (i/(pts.length-1))*100;
  const y = v => 28 - ((v-lo)/span)*24;
  const line = pts.map((p,i) => `${i?"L":"M"}${x(i).toFixed(1)},${y(p.pnl).toFixed(1)}`).join(" ");
  const zero = y(0);
  const end = ys[ys.length-1];
  return `<svg viewBox="0 0 100 32" preserveAspectRatio="none" style="width:100%;height:56px;margin-top:8px">
    <line x1="0" x2="100" y1="${zero}" y2="${zero}" stroke="var(--line)" stroke-dasharray="2 2"/>
    <path d="${line}" fill="none" stroke="${end>=0?"var(--call)":"var(--put)"}" stroke-width="1.6"/>
  </svg><p class="note">Position value from the paid ask. Zero is flat. Last ${money(end)}.</p>`;
}

function journal(){
  const open = book.rows.filter(r => r.status==="open");
  const closed = book.rows.filter(r => r.status==="closed" && r.closeReason!=="unfilled");
  const pnl = r => pnlOf(r.debit, r.status==="closed" ? r.exitDebit : r.liveMark, r.profitLoss);
  const closedPnl = closed.map(pnl).filter(n => n!=null);
  const total = closedPnl.reduce((s,n)=>s+n, 0);
  const wins = closedPnl.filter(n => n>0).length;
  const tiles = [
    ["Open", String(open.length)],
    ["Closed", String(closed.length)],
    ["Wins", closed.length ? wins+"/"+closed.length : "—"],
    ["Profit/loss", closedPnl.length ? money(total) : "—"]
  ];
  const openHtml = open.length ? open.map(r => {
    const now = r.liveMark;
    const n = pnl(r);
    const tone = n==null ? "muted" : n>=0 ? "call" : "put";
    return `<article class="card jcard"><div class="between"><h3>${r.label}</h3><p class="${tone}" style="font-family:IBM Plex Mono,monospace">${n==null?"—":money(n)}</p></div>
      <div class="stats">
        <div class="stat"><span>Paid (ask)</span><b>${money(r.debit)}</b></div>
        <div class="stat"><span>Bid (sell)</span><b>${now==null?"—":money(now)}</b></div>
        <div class="stat"><span>Profit target</span><b class="call">${money(r.takeProfit)}</b></div>
        <div class="stat"><span>Profit/loss</span><b class="${tone}">${n==null?"—":money(n)}</b></div>
      </div>
      <div class="meta">
        <p class="note">Time left <b data-left="${r.id}">${left(r)}</b></p>
        <p class="note" style="text-align:right">${r.durationMin} min hold</p>
      </div>
      ${r.order?`<p class="note">${r.order.state==="working_entry"?"Entry limit "+money(r.order.entryLimit)+" · on the book "+r.order.entryWaitMin+" min":r.order.state==="filled"?"Filled at the ask. Selling each option on its own.":r.order.note||r.order.state}</p>`:""}
      ${r.markNote?`<p class="note">${r.markNote}</p>`:""}
      ${pathChart(r)}
      <form data-id="${r.id}"><input value="${now==null?"":now}" inputmode="decimal" aria-label="Close at"/><button class="solid" type="submit">Close Position</button></form></article>`;
  }).join("") : `<p class="empty">Nothing open.</p>`;
  const reason = r => r.closeReason==="target" ? "Sold at target" : r.closeReason==="time" ? "Hold ended" : r.closeReason==="manual" ? "Sold by you" : r.closeReason==="unfilled" ? "Not filled" : "Closed";
  const closedHtml = closed.length ? closed.slice(0,40).map(r => {
    const n = pnl(r);
    const tone = n==null ? "muted" : n>=0 ? "call" : "put";
    return `<article class="card jcard"><div class="between"><h3>${r.label}</h3><p class="${tone}" style="font-family:IBM Plex Mono,monospace">${n==null?"—":money(n)}</p></div>
      <div class="between note" style="margin-top:8px"><span>Ask ${money(r.debit)} → bid ${money(r.exitDebit||0)}</span><span>${reason(r)} · ${r.durationMin} min</span></div>
      ${pathChart(r)}</article>`;
  }).join("") : `<p class="empty">No closed trades.</p>`;
  return `<h2 class="page">Journal</h2>
    <div class="stats">${tiles.map(([k,v])=>`<div class="stat"><span>${k}</span><b class="${k==="Profit/loss"?(total>=0?"call":"put"):""}">${v}</b></div>`).join("")}</div>
    <p class="muted" style="margin-top:10px">You pay the ask. You sell at the bid. Profit/loss is that bid minus that ask, times $100. Mid is not used.</p>
    <h2 style="margin-top:16px">Open · ${open.length}</h2>${openHtml}
    <h2 style="margin-top:16px">Closed · ${closed.length}</h2>${closedHtml}`;
}

function mean(xs){ return xs.length ? xs.reduce((s,x)=>s+x,0)/xs.length : 0; }
function pearson(xs, ys){
  if (xs.length < 5) return null;
  const mx = mean(xs), my = mean(ys);
  let num=0, dx=0, dy=0;
  xs.forEach((x,i) => { const a=x-mx, b=ys[i]-my; num+=a*b; dx+=a*a; dy+=b*b; });
  const den = Math.sqrt(dx*dy);
  return den ? num/den : 0;
}
function refit(){
  fetch("/api/book/refit", { method: "POST" }).then(r => r.json()).then(data => {
    if (data && Array.isArray(data.rows)) book = data;
    paint();
  }).catch(() => { $("note").textContent = "Refit did not reach the server."; });
}

function learning(){
  const closed = book.rows.filter(r => r.status==="closed" && r.closeReason!=="unfilled");
  const weights = Object.entries(book.weights||{}).map(([k,v]) => `<div class="between"><span class="muted">${k}</span><b>${Number(v).toFixed(3)}</b></div>`).join("");
  const search = (book.search || []).slice().sort((a,b) => Number(b.kept) - Number(a.kept) || Math.abs(b.rho||0) - Math.abs(a.rho||0));
  const rows = search.length ? search.map(r => `<div class="between"><span>${r.key}</span><span class="note">${r.rho==null?"—":Number(r.rho).toFixed(2)} · ${r.kept?"kept":"dropped"}</span></div>`).join("") : `<p class="empty">No search yet. It runs after 5 locked results. New trades store the wider snap.</p>`;
  const notes = (book.notes||[]).slice(0,8).map(n => `<p class="note">${n.text}</p>`).join("");
  return `<h2 class="page">Learn</h2><div class="layout split"><div class="card"><h2>Weights</h2><p class="muted">On a close, once 5 results are locked, it searches every stored signal. A result is capped at 15% for this search. The correlation is shrunk until 40 closes, so a small sample cannot move the score. It does not rewrite a locked result.</p><div style="display:grid;gap:8px;margin-top:10px;font-family:IBM Plex Mono,monospace;font-size:14px">${weights}</div><button class="solid" id="refit" style="margin-top:14px">Search again</button></div>
    <div class="card"><h2>Signal search</h2><p class="muted">${closed.length} locked. Pearson of the entry snap versus the locked return.</p><div style="display:grid;gap:8px;margin-top:10px">${rows}</div>${notes}</div></div>`;
}

function report(){
  const closed = book.rows.filter(r => r.status==="closed" && r.closeReason!=="unfilled" && r.realizedReturn!=null && r.closedTs);
  const by = new Map();
  closed.forEach(r => {
    const date = r.closedTs.slice(0,10);
    const cur = by.get(date) || {date, pnl:0, n:0, wins:0};
    cur.pnl += dollars(r.debit, r.realizedReturn); cur.n += 1; if (r.realizedReturn>0) cur.wins += 1;
    by.set(date, cur);
  });
  const days = [...by.values()].sort((a,b)=>a.date.localeCompare(b.date));
  const sum = list => list.reduce((s,r)=>s+dollars(r.debit, r.realizedReturn), 0);
  const winRate = list => list.length ? list.filter(r => r.realizedReturn>0).length / list.length : 0;
  const since = d => { const cut = Date.now()-d*86400000; return closed.filter(r => new Date(r.closedTs).getTime() >= cut); };
  const tiles = [["Locked P&L", money(sum(closed))],["Win rate", pct(winRate(closed),1)],["7 day", money(sum(since(7)))+" · "+since(7).length],["30 day", money(sum(since(30)))+" · "+since(30).length]];
  const curve = days.map((d,i) => ({y: days.slice(0,i+1).reduce((s,x)=>s+x.pnl,0)}));
  const chart = curve.length>1 ? `<svg viewBox="0 0 100 100" preserveAspectRatio="none">${svgLine(curve,"var(--accent)")}</svg>` : `<p class="muted">Equity draws after two locked days.</p>`;
  const list = days.slice().reverse().map(d => `<article class="card"><div class="between note"><span>${d.date}</span><span class="${d.pnl>=0?"call":"put"}">${money(d.pnl)}</span></div><p class="note">${d.n} marks · ${d.wins} green</p></article>`).join("");
  return `<h2 class="page">Report</h2><div class="stats">${tiles.map(([k,v])=>`<div class="stat"><span>${k}</span><b>${v}</b></div>`).join("")}</div>
    <div class="card" style="margin-top:14px"><h2 class="muted">Locked equity, $ per contract</h2>${chart}</div>
    ${days.length?"":`<p class="empty">No locked results yet. The report only counts marks you close.</p>`}
    <div style="display:grid;gap:10px;margin-top:12px">${list}</div>`;
}

function bind(){
  document.querySelectorAll("[data-tab]").forEach(b => b.onclick = () => {
    tab = b.dataset.tab;
    paint();
    window.scrollTo(0, $("tabs").offsetTop);
  });
  document.querySelectorAll("[data-take]").forEach(b => b.onclick = async () => {
    b.disabled = true;
    const res = await fetch("/api/book/take", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify({id: b.dataset.take})});
    if (res.ok) remember(await res.json());
    paint();
  });
  document.querySelectorAll("form[data-id]").forEach(form => form.onsubmit = async (e) => {
    e.preventDefault();
    const n = Number(form.querySelector("input").value);
    if (!isFinite(n) || n < 0) return;
    const res = await fetch("/api/book/close", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify({id: form.dataset.id, exitDebit: n})});
    if (res.ok) remember(await res.json());
    paint();
  });
  const refitBtn = $("refit");
  if (refitBtn) refitBtn.onclick = async () => {
    const res = await fetch("/api/book/refit", {method:"POST"});
    if (res.ok) remember(await res.json());
    paint();
  };
  const soundBtn = $("sound");
  if (soundBtn) soundBtn.onclick = (e) => {
    e.stopPropagation();
    unlock();
    soundOn = !soundOn;
    if (soundOn) chime();
    paint();
  };
}

$("scan").onclick = () => { unlock(); run(true); };
document.body.addEventListener("pointerdown", unlock, {once:false});
setInterval(() => { if (!busy) run(true); }, 60000);
setInterval(() => {
  const age = document.getElementById("age");
  if (age && lastScan) age.textContent = ago(lastScan);
  if (tab !== "journal") return;
  (book.rows || []).filter(r => r.status === "open").forEach(r => {
    const el = document.querySelector(`[data-left="${r.id}"]`);
    if (el) el.textContent = left(r);
  });
}, 1000);
fetch("/api/book").then(r => r.ok ? r.json() : null).then(async data => {
  const local = loadBook();
  if ((local.rows || []).length) book = local;
  if (data && Array.isArray(data.rows)) remember(data);
  const have = new Set(((data && data.rows) || []).map(r => r.id));
  const missing = (book.rows || []).filter(r => !have.has(r.id));
  if ((book.rows || []).length && (missing.length || !(data && data.rows && data.rows.length))) {
    const res = await fetch("/api/book/merge", {method:"POST", headers:{"Content-Type":"application/json"}, body: JSON.stringify({rows: book.rows})});
    if (res.ok) remember(await res.json());
  }
  if (!busy) paint();
  run(true);
}).catch(() => run(true));
</script>
</body>
</html>
"""
