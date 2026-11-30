# predict.py and policy.py contract (predict.py: 0.75 of Part 1; policy.py: part of Part 2)
Staff will run, inside an isolated environment with NO internet:
    python predict.py --input in.csv --output out.csv
- `in.csv` has exactly the columns of `holdout_inputs.csv`. `out.csv` must have columns `trip_id,p_fail` (probability 0-1), one row per input trip.
- Your script may read only files inside your own repo folder (saved model, config, small lookup tables derived from customers/drivers/zones). Do not include raw trips, holdout or reviews data. It must not download anything, install packages, or write outside the output file.
- Supported grader environment: Python 3.13.x, numpy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, scipy 1.17.0, joblib 1.5.3. Train/save your final model with the same scikit-learn version (see service/requirements.txt). Anything else will not be installed for predict.py.
- It must finish in under 5 minutes, using less than 4 GB of memory.
- It will be run on the holdout inputs, where it must reproduce the file you submitted (mean absolute difference <= 0.02), and on other requests of the same kind that you have never seen. It must be a real model that can score any request; it cannot look answers up.
- New data may contain values never seen in training (new drivers or customers, new categories, missing values). predict.py must still return a valid probability for every row.
- Your submitted result files (holdout_predictions.csv, results.json, ...) are NOT available when it runs.
- Feature fixes (for example the unit change you found) must be inside predict.py, because new data arrives raw.
- **policy.py** (Part 2) is run right after predict.py on the same hidden requests: `python policy.py --input in.csv --predictions out.csv --output decisions.csv`, twice (results must be identical). It reads only `DECISION_RULES.json` and `customer_history.csv` next to it. Rules and output columns: DECISION_NOTES.md.
- Grading also runs your service (`service/app.py`) and your Docker image with the same inputs; the API answers must equal predict.py / policy.py.
