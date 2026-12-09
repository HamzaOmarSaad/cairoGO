import json, subprocess, sys, urllib.request
import pandas as pd

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
N = 40

df = pd.read_csv("data/holdout_inputs.csv").head(N)
df.to_csv("tmp_in.csv", index=False)

subprocess.run([sys.executable, "predict.py", "--input", "tmp_in.csv", "--output", "tmp_pred.csv"], check=True)
subprocess.run([sys.executable, "policy.py", "--input", "tmp_in.csv", "--predictions", "tmp_pred.csv",
                "--output", "tmp_dec.csv", "--policy", "proposed"], check=True)

records = json.loads(df.to_json(orient="records"))
req = urllib.request.Request(BASE + "/decide",
                             data=json.dumps({"records": records}).encode(),
                             headers={"Content-Type": "application/json"})
resp = json.load(urllib.request.urlopen(req))
api = pd.DataFrame(resp["decisions"]).sort_values("trip_id").reset_index(drop=True)
loc = pd.read_csv("tmp_dec.csv").sort_values("trip_id").reset_index(drop=True)

print("shapes:", api.shape, loc.shape)
print("local columns:", loc.columns.tolist())
print("actions equal:", (api["action"].values == loc["action"].values).all())
if "est_benefit" in loc.columns:
    print("max benefit diff:", abs(api["est_benefit"].values - loc["est_benefit"].values).max())
print("actions taken:", (api["action"] != "NO_ACTION").sum(), "of", len(api))
print("summary:", resp["summary"])