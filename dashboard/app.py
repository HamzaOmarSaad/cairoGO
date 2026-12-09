"""CairoGo Operations Dashboard (Part 3)."""
import json
import os
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rd = lambda f: os.path.join(ROOT, f)

res = json.load(open(rd("results.json"), encoding="utf-8")) if os.path.exists(rd("results.json")) else {}
dec = pd.read_csv(rd("decisions.csv")) if os.path.exists(rd("decisions.csv")) else pd.DataFrame(columns=["trip_id", "action", "p_fail", "completed_trips", "est_loss", "est_benefit"])
seg = pd.read_csv(rd("segments.csv")) if os.path.exists(rd("segments.csv")) else pd.DataFrame(columns=["customer_id", "cluster"])
summ = json.load(open(rd("dashboard/summary.json"), encoding="utf-8")) if os.path.exists(rd("dashboard/summary.json")) else {}

st.set_page_config(page_title="CairoGo Operations", layout="wide")
st.title("CairoGo Operations - Risk & Recommended Actions")
st.warning(
    "SIMULATED ESTIMATES ONLY: All money and benefit figures are estimated under published decision assumptions "
    "(simulated value, not observed real-world profit)."
)


a, b, c, d = st.columns(4)
a.metric("Requests", f"{summ.get('n_requests', len(dec)):,}")
b.metric("Actions Used / Capacity", f"{summ.get('n_actions', 0):,} / {summ.get('capacity', '?'):,}")
c.metric("Budget Used (EGP)", f"{summ.get('total_cost', 0):,.2f} / {summ.get('budget', 0):,.2f}")
d.metric("Simulated Est. Benefit (EGP)", f"{summ.get('est_benefit_total', 0):,.2f}")


st.header("1. Failure-Risk Summary & Model Comparison")
v = res.get("validation", {})
rows = []
for model_name, m in v.items():
    if isinstance(m, dict) and m.get("auc") is not None:
        rows.append({
            "model": model_name,
            "AUC": round(float(m["auc"]), 4),
            "recall@15%": round(float(m["recall_at_15"]), 4) if m.get("recall_at_15") is not None else None,
            "brier": round(float(m["brier"]), 4) if m.get("brier") is not None else None,
            "cost": m.get("cost"),
        })

col_m1, col_m2 = st.columns([2, 1])
with col_m1:
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
    else:
        st.info("No validation model metrics found in results.json.")

with col_m2:
    if "p_fail" in dec.columns and len(dec) > 0:
        st.metric("Mean Holdout p_fail", f"{dec['p_fail'].mean():.3f}")
        st.metric("High-Risk (>=0.5) Share", f"{(dec['p_fail'] >= 0.5).mean() * 100:.1f}%")
    st.caption(f"Final Model: HistGradientBoosting (NN decision: {res.get('nn_decision', 'N/A')})")


st.header("2. Prioritized Requests & Recommended Actions")
actionable = dec[dec["action"] != "NO_ACTION"].sort_values("est_benefit", ascending=False)
st.dataframe(actionable.head(15), use_container_width=True)


st.header("3. Actions Mix, Budget & Simulated Policy Comparison")
col_a1, col_a2 = st.columns(2)
with col_a1:
    st.subheader("Action Counts")
    st.bar_chart(dec["action"].value_counts())

with col_a2:
    st.subheader("Simulated Benefit vs. Baselines (EGP)")
    eb = (res.get("decision", {}).get("public_holdout", {}) or {}).get("est_benefit", {})
    if eb:
        eb_df = pd.DataFrame([
            {"policy": k, "simulated_benefit_egp": round(float(val), 2)}
            for k, val in eb.items()
        ])
        st.dataframe(eb_df, use_container_width=True)
    else:
        st.info("No baseline benefit comparison available.")


st.header("4. Customer Segments & Decision Impact")
seg_interp = res.get("segment_interpretations", {})
if seg_interp:
    for cid, desc in seg_interp.items():
        st.write(f"- **{desc}**")
elif len(seg) > 0:
    st.bar_chart(seg["cluster"].value_counts().sort_index())

seg_analysis = (res.get("decision", {}) or {}).get("segments_analysis", {})
if seg_analysis:
    st.caption(
        f"Segment-informed policy check ({seg_analysis.get('claim', 'N/A')}): "
        f"diff = {seg_analysis.get('difference', 0):+.2f} EGP (std = {seg_analysis.get('difference_std', 0):.2f}). "
        f"{seg_analysis.get('explanation', '')}"
    )


st.header("5. Operational Recommendation")
worst_zone = ((res.get("decision", {}) or {}).get("error_by_group", {}) or {}).get("worst_group", "midtown")
st.success(
    f"Prioritize interventions using the marginal-efficiency policy within the 15% capacity and 3 EGP/request budget "
    f"(simulated benefit: {summ.get('est_benefit_total', 0):,.2f} EGP vs. cost-aware baseline), and audit failure drivers "
    f"in '{worst_zone}' pickup zones where miss rates are highest without routing by arbitrary cluster IDs."
)