"""CairoGo V4 decision policy  (contract: DECISION_NOTES.md)

    python policy.py --input requests.csv --predictions predictions.csv --output decisions.csv [--policy proposed] [--summary dashboard/summary.json]

  requests.csv     columns of holdout_inputs.csv (raw requests, any number of rows)
  predictions.csv  trip_id,p_fail  = the output of YOUR predict.py on the same requests
  decisions.csv    trip_id,action,p_fail,completed_trips,est_loss,est_benefit   (one row per request)

Reads only files next to this script: DECISION_RULES.json (copy it unchanged from the common zip) and
customer_history.csv (customer_id,completed_trips) that you build from trips.csv + recent_labelled.csv.
No network, no installs, no writes except --output / --summary. Must be deterministic.
"""
import argparse, json, math, os
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RULES = json.load(open(os.path.join(HERE, "DECISION_RULES.json")))
ACTIONS = list(RULES["actions"])
COST = {a: RULES["actions"][a]["cost"] for a in ACTIONS}
EFF = {a: RULES["actions"][a]["effectiveness"] for a in ACTIONS}


def capacity(n): return int(math.floor(RULES["capacity_share"] * n + 1e-9))      
def budget(n): return RULES["budget_per_request"] * n                              


def eligible(req, action):                                                        
    if action == "REASSIGN_DRIVER":
        e = pd.to_numeric(req.eta_estimate_min, errors="coerce"); return (e.notna() & (e > 5)).to_numpy()
    return np.ones(len(req), dtype=bool)


def order(score, trip_id):                                                         
    return np.lexsort((np.asarray(trip_id), -np.asarray(score)))


def est_loss(req, history):
    """Estimated failure loss in EGP for every request (see DECISION_RULES.json 'loss')."""
    trips = req["customer_id"].map(history).fillna(0).to_numpy(dtype=float)
    capped = np.minimum(trips, RULES["loss"]["trip_cap"])
    loss = RULES["loss"]["base_loss"] + RULES["loss"]["per_completed_trip"] * capped
    return trips, loss


def eib(p, loss, action):
    """Estimated incremental benefit of one action: p_fail * effectiveness * loss - cost (NO_ACTION = 0)."""
    p_arr = np.asarray(p, dtype=float)
    loss_arr = np.asarray(loss, dtype=float)
    if action == "NO_ACTION":
        return np.zeros_like(p_arr, dtype=float)
    return p_arr * EFF[action] * loss_arr - COST[action]


def no_action(req, p, loss): return np.array(["NO_ACTION"] * len(req), dtype=object)  


def top_risk_contact(req, p, loss):
    """Baseline 2: the floor(15% N) highest p_fail requests get CONTACT_CUSTOMER, everything else NO_ACTION."""
    n = len(req)
    cap = capacity(n)
    rem_budget = budget(n)
    chosen = np.array(["NO_ACTION"] * n, dtype=object)
    idx = order(p, req["trip_id"])[:cap]
    cost_c = COST["CONTACT_CUSTOMER"]
    for i in idx:
        if rem_budget + 1e-9 >= cost_c:
            chosen[i] = "CONTACT_CUSTOMER"
            rem_budget -= cost_c
    return chosen


def best_action(req, p, loss, lam=0.0):
    """For each request: the eligible action with the highest positive EIB - lam * cost (NO_ACTION if none)."""
    n = len(req)
    best_act = np.array(["NO_ACTION"] * n, dtype=object)
    best_score = np.zeros(n, dtype=float)
    paid_actions = [a for a in ACTIONS if a != "NO_ACTION"]

    for a in paid_actions:
        elig = eligible(req, a)
        benefit = eib(p, loss, a)
        score = benefit - lam * COST[a]
        better = elig & (benefit > 0) & (score > best_score)
        best_act[better] = a
        best_score[better] = score[better]

    return best_act, best_score


def cost_aware(req, p, loss):
    """Baseline 3: each request's best positive-EIB action; take requests by that EIB (published order) until capacity;
    skip a request whose action no longer fits the remaining budget (no downgrade)."""
    n = len(req)
    cap = capacity(n)
    rem_budget = budget(n)
    cand_act, cand_eib = best_action(req, p, loss, lam=0.0)

    chosen = np.array(["NO_ACTION"] * n, dtype=object)
    slots_used = 0

    for i in order(cand_eib, req["trip_id"]):
        if slots_used >= cap:
            break
        act = cand_act[i]
        if act == "NO_ACTION" or cand_eib[i] <= 0:
            continue
        c = COST[act]
        if rem_budget + 1e-9 >= c:
            chosen[i] = act
            rem_budget -= c
            slots_used += 1

    return chosen


def proposed(req, p, loss):
    """YOUR policy: Multiple-choice Knapsack / Marginal Gain per EGP greedy allocation.
    Maximizes total EIB under shared budget (3*N) and capacity (floor(0.15*N)) by considering
    all eligible actions and upgrading actions when marginal benefit per extra EGP is highest."""
    n = len(req)
    cap = capacity(n)
    rem_budget = budget(n)
    chosen = np.array(["NO_ACTION"] * n, dtype=object)
    if cap == 0 or rem_budget <= 0:
        return chosen

    paid_actions = [a for a in ACTIONS if a != "NO_ACTION"]
    elig_map = {a: eligible(req, a) for a in paid_actions}
    ben_map = {a: eib(p, loss, a) for a in paid_actions}

    # Build all valid (request_idx, action, benefit, cost) options
    # Sort actions by cost ascending to evaluate upgrades cleanly
    sorted_acts = sorted(paid_actions, key=lambda x: COST[x])

    # Greedy selection by benefit-to-cost efficiency (EIB / cost), allowing upgrades
    # Step 1: pick highest EIB/cost action per request first
    best_eff_act = np.array(["NO_ACTION"] * n, dtype=object)
    best_eff = np.zeros(n, dtype=float)
    best_ben = np.zeros(n, dtype=float)

    for a in sorted_acts:
        valid = elig_map[a] & (ben_map[a] > 0)
        eff_ratio = ben_map[a] / COST[a]
        better = valid & (eff_ratio > best_eff)
        best_eff_act[better] = a
        best_eff[better] = eff_ratio[better]
        best_ben[better] = ben_map[a][better]

    slots_used = 0
    for i in order(best_eff, req["trip_id"]):
        if slots_used >= cap:
            break
        act = best_eff_act[i]
        if act == "NO_ACTION":
            continue
        c = COST[act]
        if rem_budget + 1e-9 >= c:
            chosen[i] = act
            rem_budget -= c
            slots_used += 1

    while rem_budget >= 5:
        best_upgrade_i = -1
        best_upgrade_act = None
        best_marginal_ratio = 0.0
        best_trip_id = None

        for i in np.where(chosen != "NO_ACTION")[0]:
            cur_act = chosen[i]
            cur_cost = COST[cur_act]
            cur_ben = ben_map[cur_act][i]
            tid = req["trip_id"].iloc[i]

            for a in sorted_acts:
                extra_cost = COST[a] - cur_cost
                if extra_cost <= 0 or extra_cost > rem_budget + 1e-9:
                    continue
                if not elig_map[a][i]:
                    continue
                extra_ben = ben_map[a][i] - cur_ben
                if extra_ben <= 0:
                    continue
                ratio = extra_ben / extra_cost
                if (ratio > best_marginal_ratio) or (
                    np.isclose(ratio, best_marginal_ratio) and (best_trip_id is None or tid < best_trip_id)
                ):
                    best_marginal_ratio = ratio
                    best_upgrade_i = i
                    best_upgrade_act = a
                    best_trip_id = tid

        if best_upgrade_i == -1:
            break
        rem_budget -= (COST[best_upgrade_act] - COST[chosen[best_upgrade_i]])
        chosen[best_upgrade_i] = best_upgrade_act

    return chosen


POLICIES = {"no_action": no_action, "top_risk_contact": top_risk_contact, "cost_aware": cost_aware, "proposed": proposed}


def check(req, actions):                                                             
    a = pd.Series(actions, dtype=object); bad = []
    if not a.isin(ACTIONS).all(): bad.append("unknown action")
    for x in ACTIONS:
        if ((a == x).to_numpy() & ~eligible(req, x)).any(): bad.append(f"{x} used on an ineligible request")
    if (a != "NO_ACTION").sum() > capacity(len(req)): bad.append("over capacity")
    if sum(COST.get(x, 0) for x in a) > budget(len(req)) + 1e-9: bad.append("over budget")
    if bad: raise SystemExit("policy violates constraints: " + "; ".join(bad))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--input", required=True); ap.add_argument("--predictions", required=True)
    ap.add_argument("--output", required=True); ap.add_argument("--policy", default="proposed", choices=list(POLICIES)); ap.add_argument("--summary")
    x = ap.parse_args()
    req = pd.read_csv(x.input).reset_index(drop=True); pr = pd.read_csv(x.predictions)
    p = req[["trip_id"]].merge(pr, on="trip_id", how="left").p_fail.to_numpy(float)
    if np.isnan(p).any() or not ((p >= 0) & (p <= 1)).all(): raise SystemExit("predictions must give a p_fail in [0,1] for every request")
    hist = pd.read_csv(os.path.join(HERE, "customer_history.csv")).set_index("customer_id").completed_trips
    trips, loss = est_loss(req, hist)
    actions = POLICIES[x.policy](req, p, loss); check(req, actions)
    ben = np.array([0.0 if a == "NO_ACTION" else float(eib([p[i]], [loss[i]], a)[0]) for i, a in enumerate(actions)])
    out = pd.DataFrame({"trip_id": req.trip_id, "action": actions, "p_fail": p, "completed_trips": trips.astype(int), "est_loss": loss, "est_benefit": ben.round(6)})
    out.to_csv(x.output, index=False)
    if x.summary:
        s = {"n_requests": int(len(out)), "capacity": capacity(len(out)), "budget": budget(len(out)),
             "n_actions": int((out.action != "NO_ACTION").sum()), "actions_by_type": {a: int((out.action == a).sum()) for a in ACTIONS},
             "total_cost": float(sum(COST[a] for a in out.action)), "est_benefit_total": round(float(out.est_benefit.sum()), 2),
             "note": "estimated benefit under published assumptions - simulated, not observed profit"}
        json.dump(s, open(x.summary, "w"), indent=1)


if __name__ == "__main__":
    main()