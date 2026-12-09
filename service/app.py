"""CairoGo service starter (V4). Keep the /health, /predict and /decide contracts unchanged.
/predict : {"records": [...]} -> {"predictions": [{"trip_id", "p_fail"}]}                       (runs predict.py)
/decide  : {"records": [...]} -> {"decisions": [{"trip_id", "action", "p_fail", "est_loss", "est_benefit"}],
                                  "summary": {...}}                                              (runs predict.py then policy.py)
Capacity and budget are computed for the batch you send (15% of the records, 3 EGP per record)."""
from __future__ import annotations
import json, subprocess, sys, tempfile
from pathlib import Path
from typing import Any
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parents[1]
PREDICT, POLICY = ROOT / "predict.py", ROOT / "policy.py"


class Batch(BaseModel):
    records: list[dict[str, Any]]


app = FastAPI(title="CairoGo Risk & Decision API", version="4.0")


def _run(cmd, what):
    try: p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=300)
    except subprocess.TimeoutExpired: raise HTTPException(status_code=500, detail=f"{what} timed out")
    if p.returncode != 0: raise HTTPException(status_code=500, detail=(p.stderr or p.stdout or f"{what} failed")[-1000:])


def _predict(records, td):
    if not records: raise HTTPException(status_code=400, detail="records must not be empty")
    if not PREDICT.exists(): raise HTTPException(status_code=500, detail="predict.py not found at team submission root")
    inp, out = Path(td) / "in.csv", Path(td) / "pred.csv"
    pd.DataFrame(records).to_csv(inp, index=False)
    _run([sys.executable, str(PREDICT), "--input", str(inp), "--output", str(out)], "predict.py")
    df = pd.read_csv(out)
    if list(df.columns) != ["trip_id", "p_fail"]: raise HTTPException(status_code=500, detail="predict.py output must be trip_id,p_fail")
    return inp, out, df


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(batch: Batch):
    with tempfile.TemporaryDirectory() as td:
        _, _, df = _predict(batch.records, td)
        return {"predictions": df.to_dict(orient="records")}


@app.post("/decide")
def decide(batch: Batch):
    if not POLICY.exists(): raise HTTPException(status_code=500, detail="policy.py not found at team submission root")
    with tempfile.TemporaryDirectory() as td:
        inp, pred, _ = _predict(batch.records, td)
        dec, summ = Path(td) / "dec.csv", Path(td) / "summary.json"
        _run([sys.executable, str(POLICY), "--input", str(inp), "--predictions", str(pred), "--output", str(dec), "--summary", str(summ)], "policy.py")
        d = pd.read_csv(dec)[["trip_id", "action", "p_fail", "est_loss", "est_benefit"]]
        return {"decisions": d.to_dict(orient="records"), "summary": json.load(open(summ))}
