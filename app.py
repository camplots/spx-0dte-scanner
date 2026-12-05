#!/usr/bin/env python3
"""
SPX 0DTE Scanner – minimal working version.
"""
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
import sqlite3
from pathlib import Path
import json

app = FastAPI(title="SPX 0DTE Scanner")

DB_PATH = Path("/tmp/scanner.db")

def init_db():
    try:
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
    except Exception as e:
        print(f"DB init warning: {e}")

init_db()

HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>0DTE Scanner</title>
    <style>
        body { font-family: system-ui, sans-serif; background: #05070d; color: #f1f5f9; margin: 0; padding: 16px; }
        h1 { font-size: 1.5rem; }
        .card { background: #0f1420; border-radius: 14px; padding: 16px; margin: 12px 0; border: 1px solid #1e2636; }
        .ok { color: #22c55e; }
    </style>
</head>
<body>
    <h1>0DTE Scanner</h1>
    <div class="card">
        <div class="ok">Service is running</div>
        <div id="status">Loading...</div>
    </div>
    <script>
        fetch("/health").then(r => r.json()).then(d => {
            document.getElementById("status").textContent = "Health: " + d.status;
        }).catch(() => {
            document.getElementById("status").textContent = "Health check failed";
        });
    </script>
</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
def root():
    return HTML_PAGE

@app.get("/health")
def health():
    return {"status": "ok", "db": str(DB_PATH.exists())}

@app.get("/auto-scan")
def auto_scan():
    return {"status": "minimal", "message": "Full scan not yet enabled in this version"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
