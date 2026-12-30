"""Read-only delayed SPX chain adapter. Does not access or modify any book or orders."""
import math,re,time,threading
from datetime import datetime,timezone
from statistics import median
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import app as legacy

api=FastAPI(title="SPX delayed market data")
api.add_middleware(CORSMiddleware,allow_origins=["https://spx-strangle-scanner-3xl3hz.camelai.app"],allow_methods=["GET"],allow_headers=["*"])
_lock=threading.Lock()
_cache={"time":0,"value":None}

def num(value):
    try:
        v=float(value.get("raw") if isinstance(value,dict) else value)
        return v if math.isfinite(v) else None
    except (ValueError,TypeError):return None

def yahoo():
    errors=[]
    for fn in (legacy._yahoo_api_result,legacy._yahoo_page_result):
        try:
            result=fn()
            opts=(result.get("options") or [None])[0]
            if not opts:raise ValueError("No option chain")
            by={}
            for key,pre in (("calls","c"),("puts","p")):
                for r in opts.get(key,[]):
                    k=num(r.get("strike")); b=num(r.get("bid"));a=num(r.get("ask"))
                    if k is None or k<=0 or b is None or a is None or b<=0 or a<b:continue
                    row=by.setdefault(k,{"strike":k})
                    row[pre+"_bid"],row[pre+"_ask"]=b,a
                    row[pre+"_iv"]=num(r.get("impliedVolatility"))
                    row[pre+"_volume"]=num(r.get("volume"))
                    row[pre+"_oi"]=num(r.get("openInterest"))
                    symbol=str(r.get("contractSymbol") or "")
                    m=re.search(r"(\\d{6})[CP]\\d{8}$",symbol)
                    if m:row["expiry"]="20"+m.group(1)
            forward=[]
            for k,r in by.items():
                if all(x in r for x in ("c_bid","c_ask","p_bid","p_ask")):
                    cm=(r["c_bid"]+r["c_ask"])/2;pm=(r["p_bid"]+r["p_ask"])/2
                    forward.append((abs(cm-pm),k+cm-pm))
            forward.sort()
            if len(forward)<3:raise ValueError("Not enough complete strikes")
            spot=median([v for _,v in forward[:8]])
            if spot<1000:raise ValueError("Unusable SPX forward")
            codes=[r.get("expiry") for r in by.values() if r.get("expiry")]
            if not codes:raise ValueError("Expiry not supplied")
            code=max(set(codes),key=codes.count)
            rows=[{k:v for k,v in r.items() if k!="expiry"} for r in by.values() if r.get("expiry")==code and abs(r["strike"]-spot)<250]
            if len(rows)<10:raise ValueError("Too few option strikes")
            return {"expiry":code,"spot":spot,"quotes":rows,"source":"Yahoo delayed","timeBasis":"fetch time; quote timestamps unavailable"}
        except Exception as e:errors.append(type(e).__name__+": "+str(e)[:120])
    raise ValueError("Yahoo unavailable: "+" | ".join(errors))

def cboe():
    raw=legacy._cboe_json("https://cdn-api.cboe.com/api/global/delayed_quotes/options/_SPX.json")
    data=raw.get("data") or {};spot=num(data.get("current_price")); opts=data.get("options") or []
    if not spot or spot<1000:raise ValueError("No SPX spot")
    by={}
    today=datetime.now(legacy.ET).strftime("%Y%m%d")
    for o in opts:
        symbol=str(o.get("option") or "");m=re.search(r"(\\d{6})([CP])(\\d{8})$",symbol)
        if not m:continue
        exp="20"+m.group(1);k=int(m.group(3))/1000
        if exp<today or abs(k-spot)>250:continue
        b=num(o.get("bid"));a=num(o.get("ask"))
        if b is None or a is None or b<=0 or a<b:continue
        pre=m.group(2).lower();r=by.setdefault((exp,k),{"strike":k})
        r[pre+"_bid"],r[pre+"_ask"]=b,a
        r[pre+"_iv"]=num(o.get("iv"));r[pre+"_volume"]=num(o.get("volume"));r[pre+"_oi"]=num(o.get("open_interest"))
    if not by:raise ValueError("No usable CBOE options")
    code=sorted(set(e for e,k in by))[0];rows=[r for (e,k),r in by.items() if e==code]
    if len(rows)<10:raise ValueError("Too few option strikes")
    return {"expiry":code,"spot":spot,"quotes":rows,"source":"CBOE delayed","timeBasis":"fetch time; individual quote timestamps unavailable","underlyingTradeTime":str(data.get("last_trade_time") or "")}

@api.get("/health")
def health():return {"status":"ok","mode":"read-only"}
@api.get("/chain")
def chain():
    with _lock:
        if _cache["value"] and time.time()-_cache["time"]<60:return _cache["value"]
        errors=[]
        for fn in (yahoo,cboe):
            try:
                data=fn()
                data.update(observedAt=datetime.now(timezone.utc).isoformat(),delayed=True,quoteTime=None)
                _cache.update(time=time.time(),value=data)
                return data
            except Exception as e:errors.append(type(e).__name__+": "+str(e)[:250])
        return JSONResponse({"error":"No delayed chain available","details":errors},status_code=503)
