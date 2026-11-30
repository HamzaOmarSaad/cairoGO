# Part 2 - Operational Decision Layer (2.0 marks)

Your model tells Operations **how likely** each request is to fail. Operations still has to decide **what to do** about it, with limited people and a limited budget. In this part you turn probabilities into actions.

> **Honesty rule.** Every money number in this part is an **estimate under published assumptions**. The effect of each action below is an *assumption given by management*, not something learned from data. CairoGo never ran an experiment that measured it. Call your numbers "estimated benefit (simulated)", never "profit".

## 1. The rules (also in `DECISION_RULES.json` - copy it unchanged next to your `policy.py`)

| Action | Cost (EGP) | Assumed effectiveness | Eligible when |
|---|---|---|---|
| `NO_ACTION` | 0 | 0.00 | always |
| `CONTACT_CUSTOMER` (call / message the customer) | 5 | 0.15 | always |
| `REASSIGN_DRIVER` (offer the request to a closer driver) | 15 | 0.35 | `eta_estimate_min` is known **and** > 5 |
| `OFFER_INCENTIVE` (bonus to the driver for this trip) | 30 | 0.55 | always |

"Effectiveness 0.35" means: *if the request would have failed*, this action prevents the failure 35% of the time.

**Customer value proxy.** `completed_trips` = the customer's requests with `request_failed == 0` in `trips.csv` + `recent_labelled.csv` (an unknown customer has 0). This is information available *before* the request. It is a proxy for how much a customer is worth, not a measured lifetime value.

**Estimated failure loss** (EGP): `est_loss = 50 + 10 * min(completed_trips, 15)` (from 50 for a new customer to 200 for a loyal one).

**Estimated incremental benefit** of giving action *a* to a request:

`est_benefit = p_fail * effectiveness(a) * est_loss - cost(a)`        (`NO_ACTION` = 0, the reference)

**Constraints** for a batch of N requests (the public holdout, the hidden requests, or any batch sent to `/decide`):
- one action per request;
- at most `floor(0.15 * N)` requests get an action other than `NO_ACTION` (capacity);
- total cost `<= 3 * N` EGP (budget). Costs are whole EGP, so there is no rounding issue; the budget is never exceeded, not even by 1 EGP;
- `REASSIGN_DRIVER` only where eligible;
- sorting ties: **score descending, then `trip_id` ascending**;
- if nothing has a positive benefit, `NO_ACTION` everywhere is a valid plan.

## 2. Baselines you must compute (on the public holdout, with your own `p_fail`)
1. `no_action` - everything `NO_ACTION` (benefit 0).
2. `top_risk_contact` - the `floor(0.15 N)` highest `p_fail` requests get `CONTACT_CUSTOMER`.
3. `cost_aware` - every request gets its eligible action with the highest *positive* `est_benefit`; requests are taken in decreasing order of that benefit until capacity is full; a request whose action no longer fits the remaining budget is **skipped** (no downgrade, keep going).
4. `proposed` - **your** policy. It must respect every constraint. It does **not** have to beat the baselines: if it does not, say so and explain why.

## 3. The policy contract (graded on requests you have never seen)

    python policy.py --input requests.csv --predictions predictions.csv --output decisions.csv [--policy proposed] [--summary dashboard/summary.json]

- `requests.csv` has the columns of `holdout_inputs.csv`; `predictions.csv` is the output of **your** `predict.py` on the same requests.
- `decisions.csv` columns, exactly: `trip_id,action,p_fail,completed_trips,est_loss,est_benefit` (one row per request).
- `policy.py` reads only files next to it: `DECISION_RULES.json` and `customer_history.csv` (`customer_id,completed_trips`, built with `build_history.py`). No network, no installs, deterministic.
- The staff run your `predict.py` and then your `policy.py` on hidden requests, twice. A policy that memorises public `trip_id`s and does nothing for new ones will fail.
- The starter (`decision_starter/`) has the input/output, the constraint checker and the rules ready; you write the TODOs.

## 4. Do customer segments help the decisions?
Use your Part 1 segments (`segments.csv`). Compare, **on your validation data** (for example: train on `trips`, decide on `recent_labelled`, build the customer history from `trips` only so it is known before those requests):
- your policy **without** segments, and
- a version that **uses** segments (for example the segment's average loss, a segment-specific threshold, or excluding a segment).

Report both simulated benefits (with the true labels of your validation data), the difference, its standard deviation (bootstrap over requests) and a claim: `helps` if difference > 2 std, `hurts` if < -2 std, otherwise `no_difference`. **An honest "no_difference" or "hurts" earns full marks.** The simulator never gives a bonus for using clusters: cluster numbers are arbitrary labels.

Also report a `segment_table` on the public holdout: per cluster (`-1` = customer not in `segments.csv`) the number of requests, mean `est_loss` and the share that received an action.

## 5. Probability quality (decisions use the size of `p_fail`, not just the ranking)
On your validation data (never the holdout):
- **Calibration**: Brier score before and after a calibration method of your choice (for example isotonic or Platt, fitted on one part of your validation data and evaluated on another).
- **Uncertainty**: a bootstrap interval for one validation metric (for example recall in the top 15%).
- **Error by group**: share of failures *missed* (outside the top 15%) per pickup zone type, and the worst type.

## 6. How the 2.0 marks are computed (all automatic)
| | What is checked | Marks |
|---|---|---|
| A | `decisions.csv` on the public holdout: ids, actions + eligibility, capacity, budget | 0.40 |
| B | `p_fail` = your holdout predictions; `est_loss` = the rule; `est_benefit` = the formula; the four reported baselines = the staff recomputation from your own predictions (1% tolerance) | 0.50 |
| C | `segment_table` correct; claim consistent with your numbers (2-std rule); explanation | 0.40 |
| D | calibration reported; your hidden-request Brier score better than predicting the base rate (<= 0.85 x); uncertainty; error by group | 0.35 |
| E | `policy.py` reproduces `decisions.csv` (0.05); hidden decisions valid and identical on two runs (0.10); hidden simulated benefit >= 0.9 x your *own* top-risk-contact baseline on the same predictions and > 0 (0.15); robustness batch (unseen customers, missing values) valid (0.05) | 0.35 |

No mark depends on matching a staff action list or on the highest absolute benefit.

## 7. What you will notice (and should explain)
- The estimated benefit of a plan is usually **higher** than its simulated benefit with the true labels: choosing the requests with the highest estimates also picks the ones where the model is most optimistic. Calibration reduces this gap.
- A cheap action on many requests is not always better than an expensive action on fewer: the budget, not only the capacity, decides.
