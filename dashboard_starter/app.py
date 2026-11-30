"""CairoGo dashboard starter (V4, Streamlit).  Run from the team folder:   streamlit run dashboard/app.py
Reads the team's own files (results.json, holdout_predictions.csv, decisions.csv, segments.csv, dashboard/summary.json).
Replace every TODO with your team's real content. Allowed alternatives: Gradio (dashboard/app.py) or static HTML (dashboard/index.html).
Graded (0.30): the app starts (0.10), dashboard/summary.json matches decisions.csv (0.05), screenshot checklist (0.15)."""
import json, os
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rd = lambda f: os.path.join(ROOT, f)
res = json.load(open(rd("results.json"))) if os.path.exists(rd("results.json")) else {}
dec = pd.read_csv(rd("decisions.csv")) if os.path.exists(rd("decisions.csv")) else pd.DataFrame(columns=["trip_id", "action", "p_fail", "est_benefit"])
summ = json.load(open(rd("dashboard/summary.json"))) if os.path.exists(rd("dashboard/summary.json")) else {}

st.set_page_config(page_title="CairoGo Operations", layout="wide")
st.title("CairoGo Operations - risk and recommended actions")
st.warning("All money figures are ESTIMATES under the published decision assumptions (simulated, not observed profit).")

a, b, c, d = st.columns(4)
a.metric("Requests", summ.get("n_requests", len(dec)))
b.metric("Actions used / capacity", f"{summ.get('n_actions', 0)} / {summ.get('capacity', '?')}")
c.metric("Budget used (EGP)", f"{summ.get('total_cost', 0):,.0f} / {summ.get('budget', 0):,.0f}")
d.metric("Estimated benefit (EGP)", f"{summ.get('est_benefit_total', 0):,.0f}")

st.header("1. Failure-risk summary and model comparison")
v = res.get("validation", {})
rows = [{"model": k, "AUC": m.get("auc"), "recall@15%": m.get("recall_at_15")} for k, m in v.items() if isinstance(m, dict) and "auc" in m]
st.dataframe(pd.DataFrame(rows)) if rows else st.info("TODO: show your fair time-based model comparison")

st.header("2. Requests to act on first")
st.dataframe(dec[dec.action != "NO_ACTION"].sort_values("est_benefit", ascending=False).head(15))

st.header("3. Recommended actions and budget")
st.bar_chart(dec.action.value_counts())
eb = (res.get("decision", {}).get("public_holdout", {}) or {}).get("est_benefit", {})
st.dataframe(pd.DataFrame([eb]).T.rename(columns={0: "estimated benefit (EGP)"})) if eb else st.info("TODO: baselines vs your policy")

st.header("4. Customer segments")
st.info("TODO: show your segments (size, profile) and whether they helped the decisions")

st.header("5. Recommendation")
st.success("TODO: one operational recommendation a manager could act on")
