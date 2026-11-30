# Part 3 - End-to-End Service & Dashboard (1.0 mark)

This part turns your model **and your decisions** into something another program can call and a manager can understand.

## What you submit (inside the team ZIP)

```text
predict.py, policy.py, model files, DECISION_RULES.json, customer_history.csv      <- at the ZIP root
service/
  app.py              # FastAPI: GET /health, POST /predict, POST /decide (starter provided)
  Dockerfile          # starter provided
  requirements.txt    # pinned versions - do not change them
  test_request.py
  README_SERVICE.md
dashboard/
  app.py  (Streamlit or Gradio)   OR   index.html (static)
  summary.json        # written by: python policy.py ... --summary dashboard/summary.json
  dashboard.png       # one screenshot of your dashboard
```

## Marks
| Component | How it is checked | Marks |
|---|---|---|
| `/predict` | the staff start your service and compare its probabilities with your `predict.py` on 40 requests | 0.20 |
| `/decide` | same 40 requests: actions and benefits must equal your `policy.py` | 0.20 |
| Docker | the staff build your `service/Dockerfile`; `/predict` (0.15) and `/decide` (0.15) must give the same answers inside the container | 0.30 |
| Dashboard runs | the staff run your dashboard (Streamlit script runs without error / Gradio app answers / static HTML is valid and says that money figures are simulated) | 0.10 |
| `summary.json` | matches your `decisions.csv` (requests, actions per type, cost, capacity, budget, estimated benefit) | 0.05 |
| Screenshot | a TA checks 5 items, 0.03 each: (1) risk summary + model comparison, (2) requests to act on + recommended actions, (3) budget and capacity used, (4) estimated benefit clearly labelled as simulated, (5) customer segments + a business recommendation | 0.15 |

Style, colours and hosting earn nothing. The screenshot must show *your* numbers, consistent with your files.

## API contract
`POST /predict` and `POST /decide` accept `{"records": [ {"trip_id": 123, ...all columns of holdout_inputs.csv} ]}`.
- `/predict` returns `{"predictions": [{"trip_id": 123, "p_fail": 0.73}]}`
- `/decide` returns `{"decisions": [{"trip_id", "action", "p_fail", "est_loss", "est_benefit"}], "summary": {...}}`

Capacity and budget apply to the batch you send (15% of the records, 3 EGP per record). The starter already does JSON -> CSV -> `predict.py` -> `policy.py` -> JSON.

## Testing Docker

```bash
docker build -f service/Dockerfile -t cairogo-team .
docker run --rm -p 8000:8000 cairogo-team
python service/test_request.py http://127.0.0.1:8000 <your_pack>/holdout_inputs.csv
```

No Docker on your laptop? Any machine where you can run Docker works (a lab PC, a teammate's laptop, a cloud development environment). Your mark never depends on where you tested it: the staff build the submitted Dockerfile themselves.

The `service/Dockerfile` must keep the starter instruction set (one `FROM python:3.13-slim`, `WORKDIR`, `COPY`, `RUN pip install --no-cache-dir -r ...`, `ENV`, `EXPOSE`, `USER`, `CMD` with uvicorn and `service.app:app`), and `service/requirements.txt` must keep the pinned versions. `check_submission.py` tells you if anything is outside this pattern.

## Dashboard
Use **Streamlit, Gradio or a static HTML page**. The starter `dashboard_starter/app.py` (Streamlit) already reads `results.json`, `decisions.csv` and `summary.json`. Staff run dashboards with streamlit 1.60.0 / gradio 6.20.0 and the pinned scientific stack, with no internet: do not load files from the web.

## Public deployment
Not required and not graded. The service and dashboard are assessed locally from your ZIP.
