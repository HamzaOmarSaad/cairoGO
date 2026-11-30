# Decision starter (Part 2)

1. Copy `policy.py`, `build_history.py` and `DECISION_RULES.json` to the ROOT of your team repository (next to predict.py). Do not edit DECISION_RULES.json.
2. `python build_history.py <your_CairoGo_pack_folder>` -> writes `customer_history.csv`.
3. Complete the TODOs in `policy.py` (formula, baselines, your proposed policy). The rules, the constraint checker and the input/output are ready.
4. Public holdout decisions:

        python predict.py --input <pack>/holdout_inputs.csv --output holdout_predictions.csv
        python policy.py --input <pack>/holdout_inputs.csv --predictions holdout_predictions.csv --output decisions.csv --summary dashboard/summary.json

5. Baselines for results.json: run with `--policy no_action`, `top_risk_contact`, `cost_aware`, `proposed` (to a scratch output file) and sum `est_benefit`.
6. Validation analysis (segments, calibration, uncertainty, error by group): your own notebook/scripts on labelled data; see DECISION_NOTES.md sections 4-5.
