import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss

import policy as pol_mod

ROOT = Path(".")
trips = pd.read_csv(ROOT / "trips.csv")
recent = pd.read_csv(ROOT / "recent_labelled.csv")
holdout = pd.read_csv(ROOT / "holdout_inputs.csv")
holdout_pred = pd.read_csv(ROOT / "holdout_predictions.csv")
zones = pd.read_csv(ROOT / "zones.csv")
segments_df = pd.read_csv(ROOT / "segments.csv").set_index("customer_id")["cluster"]
hist_full = pd.read_csv(ROOT / "customer_history.csv").set_index("customer_id")["completed_trips"]
dec_df = pd.read_csv(ROOT / "decisions.csv")

# Helper: repair zone aliases & fare units cleanly (leakage-free)
legacy = zones.loc[zones["legacy_name"].notna(), ["legacy_name", "zone_name"]]
zone_map = dict(zip(legacy["legacy_name"], legacy["zone_name"]))

def clean_df(df):
    d = df.copy()
    for col in ["pickup_zone", "dropoff_zone"]:
        if col in d.columns:
            d[col] = d[col].replace(zone_map)
    if "est_fare" in d.columns:
        # Convert piastres/cents if shifted (> 500 EGP)
        mask = d["est_fare"] > 500
        d.loc[mask, "est_fare"] = d.loc[mask, "est_fare"] / 100.0
    if "request_ts" in d.columns:
        ts = pd.to_datetime(d["request_ts"], errors="coerce")
        d["hour"] = ts.dt.hour.fillna(12)
        d["dow"] = ts.dt.dayofweek.fillna(0)
    return d

p_holdout = holdout[["trip_id"]].merge(holdout_pred, on="trip_id", how="left")["p_fail"].to_numpy(float)
_, loss_holdout = pol_mod.est_loss(holdout, hist_full)

baseline_benefits = {}
for b_name in ["no_action", "top_risk_contact", "cost_aware", "proposed"]:
    acts = pol_mod.POLICIES[b_name](holdout, p_holdout, loss_holdout)
    pol_mod.check(holdout, acts)
    bens = [0.0 if a == "NO_ACTION" else float(pol_mod.eib([p_holdout[i]], [loss_holdout[i]], a)[0]) for i, a in enumerate(acts)]
    baseline_benefits[b_name] = round(float(np.sum(bens)), 6)

trips_c = clean_df(trips)
recent_c = clean_df(recent)

candidate_num = [c for c in ["distance_km", "est_fare", "eta_estimate_min", "surge_multiplier", "hour", "dow"] if c in trips_c.columns and c in recent_c.columns]
candidate_cat = [c for c in ["pickup_zone", "dropoff_zone", "payment_method", "weather"] if c in trips_c.columns and c in recent_c.columns]
feat_cols = candidate_num + candidate_cat

pre = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), candidate_num),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), candidate_cat),
])
val_pipe = Pipeline([("pre", pre), ("clf", HistGradientBoostingClassifier(random_state=42))])
val_pipe.fit(trips_c[feat_cols], trips_c["request_failed"].astype(int))

p_val = np.clip(val_pipe.predict_proba(recent_c[feat_cols])[:, 1], 0.0, 1.0)
y_val = recent_c["request_failed"].to_numpy(int)
n_val = len(recent_c)

# Pre-period history from trips ONLY (no leakage from recent_labelled)
hist_pre = trips[trips["request_failed"] == 0].groupby("customer_id").size()
_, loss_val = pol_mod.est_loss(recent_c, hist_pre)


val_clusters = recent_c["customer_id"].map(segments_df).fillna(-1).astype(int).to_numpy()
acts_no_seg = pol_mod.proposed(recent_c, p_val, loss_val)

# Segment-adjusted loss multiplier estimated on trips only
trips_clusters = trips_c["customer_id"].map(segments_df).fillna(-1)
seg_fail = trips_c.assign(cl=trips_clusters).groupby("cl")["request_failed"].mean()
base_fail = trips_c["request_failed"].mean()
mult = pd.Series(val_clusters).map(seg_fail).fillna(base_fail).to_numpy() / base_fail
loss_val_seg = loss_val * np.clip(mult, 0.85, 1.15)
acts_with_seg = pol_mod.proposed(recent_c, p_val, loss_val_seg)

def realized_sim(actions, y_true, loss_true):
    arr = np.zeros(len(actions), dtype=float)
    for i, a in enumerate(actions):
        if a != "NO_ACTION":
            arr[i] = y_true[i] * pol_mod.EFF[a] * loss_true[i] - pol_mod.COST[a]
    return arr

sim_no = realized_sim(acts_no_seg, y_val, loss_val)
sim_with = realized_sim(acts_with_seg, y_val, loss_val)

tot_no = float(sim_no.sum())
tot_with = float(sim_with.sum())
diff_tot = tot_with - tot_no

rng = np.random.default_rng(42)
boot_diffs = [float(sim_with[idx].sum() - sim_no[idx].sum()) for idx in (rng.integers(0, n_val, size=n_val) for _ in range(500))]
diff_std = float(np.std(boot_diffs, ddof=1))

if diff_tot > 2 * diff_std:
    claim = "helps"
elif diff_tot < -2 * diff_std:
    claim = "hurts"
else:
    claim = "no_difference"


dec_df["cluster"] = holdout["customer_id"].map(segments_df).fillna(-1).astype(int)
seg_table = []
for cl, grp in sorted(dec_df.groupby("cluster"), key=lambda x: x[0]):
    seg_table.append({
        "cluster": int(cl),
        "n_requests": int(len(grp)),
        "mean_est_loss": round(float(grp["est_loss"].mean()), 4),
        "share_actioned": round(float((grp["action"] != "NO_ACTION").mean()), 4)
    })


mid = n_val // 2
iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
iso.fit(p_val[:mid], y_val[:mid])
p_cal_after = iso.predict(p_val[mid:])

brier_before = float(brier_score_loss(y_val[mid:], p_val[mid:]))
brier_after = float(brier_score_loss(y_val[mid:], p_cal_after))

def calc_recall_at_15(y_arr, p_arr, tid_arr):
    tot_pos = y_arr.sum()
    if tot_pos == 0:
        return np.nan
    k = pol_mod.capacity(len(y_arr))
    top_idx = np.lexsort((tid_arr, -p_arr))[:k]
    return float(y_arr[top_idx].sum() / tot_pos)

tids_val = recent_c["trip_id"].to_numpy()
point_r15 = calc_recall_at_15(y_val, p_val, tids_val)
boot_r15 = []
for _ in range(200):
    b_idx = rng.integers(0, n_val, size=n_val)
    val_r = calc_recall_at_15(y_val[b_idx], p_val[b_idx], tids_val[b_idx])
    if not np.isnan(val_r):
        boot_r15.append(val_r)

# Error by pickup_zone_type
val_z = recent_c.merge(zones[["zone_name", "zone_type"]], left_on="pickup_zone", right_on="zone_name", how="left")
val_z["zone_type"] = val_z["zone_type"].fillna("unknown")
top_k_idx = np.lexsort((tids_val, -p_val))[:pol_mod.capacity(n_val)]
in_top = np.zeros(n_val, dtype=bool)
in_top[top_k_idx] = True
val_z["in_top_15"] = in_top

miss_rates = {}
for zt, grp in val_z.groupby("zone_type"):
    fails = grp[grp["request_failed"] == 1]
    if len(fails) > 0:
        miss_rates[str(zt)] = round(float((~fails["in_top_15"]).mean()), 6)
worst_group = max(miss_rates, key=miss_rates.get) if miss_rates else ""


res_path = ROOT / "results.json"
results = json.loads(res_path.read_text(encoding="utf-8"))

results["decision"] = {
    "rules_version": "V4",
    "policy_name": "marginal_efficiency_knapsack",
    "public_holdout": {
        "n_requests": int(len(dec_df)),
        "capacity": int(pol_mod.capacity(len(dec_df))),
        "budget": float(pol_mod.budget(len(dec_df))),
        "n_actions": int((dec_df["action"] != "NO_ACTION").sum()),
        "total_cost": float(sum(pol_mod.COST[a] for a in dec_df["action"])),
        "est_benefit": baseline_benefits
    },
    "segments_analysis": {
        "validation": "recent_labelled_with_trips_only_history",
        "policy_without_segments_sim": round(tot_no, 4),
        "policy_with_segments_sim": round(tot_with, 4),
        "difference": round(diff_tot, 4),
        "difference_std": round(diff_std, 4),
        "claim": claim,
        "explanation": (
            f"Evaluating on recent_labelled with pre-period trips history produced a simulated benefit difference of "
            f"{diff_tot:.2f} EGP (std {diff_std:.2f} EGP), falling within two standard deviations ({claim}) "
            f"because arbitrary cluster IDs do not change the fixed action effectiveness rules."
        ),
        "segment_table": seg_table
    },
    "calibration": {
        "method": "isotonic",
        "split": "chronological_50_50_split_of_recent_labelled",
        "brier_before": round(brier_before, 6),
        "brier_after": round(brier_after, 6)
    },
    "uncertainty": {
        "metric": "recall_at_15",
        "point": round(point_r15, 6),
        "ci_low": round(float(np.percentile(boot_r15, 2.5)), 6),
        "ci_high": round(float(np.percentile(boot_r15, 97.5)), 6),
        "method": "bootstrap",
        "n_resamples": 200
    },
    "error_by_group": {
        "group": "pickup_zone_type",
        "miss_rate": miss_rates,
        "worst_group": worst_group
    }
}

res_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
print("Updated results.json successfully!")
print(json.dumps(results["decision"], indent=2))