import json
import pandas as pd

dec = pd.read_csv("decisions.csv")
rules = json.load(open("DECISION_RULES.json", encoding="utf-8"))

cost_map = {k: v["cost"] for k, v in rules["actions"].items()}
n_requests = int(len(dec))
capacity = int(n_requests * rules["capacity_share"])
budget = float(round(n_requests * rules["budget_per_request"], 2))
action_counts = dec["action"].value_counts().to_dict()
n_actions = int((dec["action"] != "NO_ACTION").sum())
total_cost = float(round(dec["action"].map(cost_map).fillna(0).sum(), 2))
est_benefit_total = float(round(dec["est_benefit"].sum(), 2))

summary = {
    "n_requests": n_requests,
    "capacity": capacity,
    "budget": budget,
    "n_actions": n_actions,
    "actions_by_type": {k: int(v) for k, v in action_counts.items()},
    "total_cost": total_cost,
    "est_benefit_total": est_benefit_total,
    "note": "estimated benefit under published assumptions - simulated, not observed profit",
}

with open("dashboard/summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print(json.dumps(summary, indent=2))