"""Usage: python service/test_request.py http://127.0.0.1:8000 [holdout_inputs.csv]
Checks GET /health, then (if a CSV is given) sends its first 5 rows to POST /predict and prints the answer."""
import csv, json, sys, urllib.request
base = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")
print("health:", urllib.request.urlopen(base + "/health", timeout=10).read().decode())
if len(sys.argv) < 3:
    print("To test /predict, pass your pack's holdout_inputs.csv as the second argument."); raise SystemExit(0)
rows = []
with open(sys.argv[2], encoding="utf-8-sig") as f:
    for i, r in enumerate(csv.DictReader(f)):
        if i == 5: break
        rows.append({k: (None if v == "" else v) for k, v in r.items()})
req = urllib.request.Request(base + "/predict", data=json.dumps({"records": rows}).encode(), headers={"Content-Type": "application/json"})
print(urllib.request.urlopen(req, timeout=120).read().decode())
