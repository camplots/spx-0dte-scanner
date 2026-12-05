# Deploy SPX 0DTE Scanner to Render

## Steps

1. Create a new GitHub repository and push these files:
   - `app.py`
   - `requirements.txt`
   - `render.yaml` (optional)

2. In Render dashboard:
   - New → Web Service
   - Connect your GitHub repo
   - Runtime: Python
   - Build Command: `pip install -r requirements.txt`
   - Start Command: `uvicorn app:app --host 0.0.0.0 --port $PORT`

3. Deploy. Once live, test with:
   - GET `/health`
   - POST `/scan` with two files: `chain_file` and `bars_file`

## Local test

```bash
pip install -r requirements.txt
uvicorn app:app --reload
```

Then open http://localhost:8000/docs for interactive API.
