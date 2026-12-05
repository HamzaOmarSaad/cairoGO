# results.json schema - V4 (all keys required unless marked optional)
```
team_id (= leader ID, string), version (int, from PACK_VERSION.json), self_reported_holdout_recall (float: estimate from LABELLED validation data; NOT the hidden holdout labels; its difference from hidden truth is not an integrity flag)
join: {unmatched_before: float (SHARE of trips.csv rows whose pickup_zone has no match, 0-1), unmatched_zones: [str], fix: str}
shift: {field: "est_fare"|"distance_km", day_estimate: "YYYY-MM-DD", detail: {...optional}}
leakage: {columns_removed: [str], single_feature_auc: {col: float}}
mnar: {weather_missing_share, weather_missing_fail_diff, rating_missing_share, rating_missing_fail_diff, interpretation: "informative"|"random"}
confounding: {global_slope, within_slope, confounder: str}     # minutes per km, completed trips of `trips` only
validation: {logistic:{auc,recall_at_15,brier,cost}, hgb:{...}, knn_fixed:{k,...}, local_k:{...}, nn:{auc, recall_at_15, hidden_layers:[int,...], early_stopping:true|false}}   # time-based validation; nn = scikit-learn MLPClassifier; nn requires AUC/recall here, NOT extra brier/cost JSON fields (they may be documented in team_analysis.ipynb)
nn_scaling: {auc_scaled, auc_unscaled}        # same MLP with and without scaling
nn_decision: "deploy"|"do_not_deploy"         # deploy only if the network is clearly better than your best other model
knn_scaling: "scaled"|"unscaled"
investigation: {recall_before_fix, recall_after_fix}            # on recent_labelled
local_k: {k_selected_on:"train_only", n_resamples, delta_cost_mean, delta_cost_std, claim, mean_k_by_zone_type:{type:float}, failure_case_trip_ids:[int,int,int], failure_reasons:[str,str,str]}
segmentation: {method, k, features:[str,...], scaled: true|false, silhouette: float, stability_ari: float, stability_method: str}
      # your own diagnostics. Graded WITHOUT comparing to any staff clustering: valid coverage, 2 <= k <= 10, every cluster 2%-80% of customers,
      # clusters must differ on the customers' profile, diagnostics reported, an interpretation for every cluster. cluster labels in segments.csv are integers.
segment_interpretations: {"<cluster id>": "one sentence (>= 8 words) naming the segment and quoting the numbers that justify it"}
review_disagreements: [{review_id, nb_pred, svm_pred, why}, ... at least 5]   # 5 different reviews where NB and SVM predict DIFFERENT labels; why = your explanation (>= 8 words)
decision: {                                            # Part 2 - see DECISION_NOTES.md
  rules_version: "V4", policy_name: str,
  public_holdout: {n_requests, capacity, budget, n_actions, total_cost,
                   est_benefit: {no_action: 0, top_risk_contact: float, cost_aware: float, proposed: float}},   # EGP, estimated with YOUR holdout p_fail
  segments_analysis: {validation: str, policy_without_segments_sim: float, policy_with_segments_sim: float,
                      difference: float, difference_std: float, claim: "helps"|"no_difference"|"hurts", explanation: str (>= 20 words),
                      segment_table: [{cluster:int, n_requests:int, mean_est_loss:float, share_actioned:float}, ...]},   # on the public holdout; cluster -1 = customer not in segments.csv
  calibration: {method: str, split: str, brier_before: float, brier_after: float},          # on YOUR validation data, never the holdout
  uncertainty: {metric: str, point: float, ci_low: float, ci_high: float, method: str, n_resamples: int},
  error_by_group: {group: "pickup_zone_type", miss_rate: {zone_type: float, ...every zone type}, worst_group: str}
}
```

Team submission also requires `team_analysis.ipynb` at ZIP root (no separate mark): reproducible evidence for Tasks 1-7 and Part 2. It may import supporting `.py` files included in the ZIP. Do not embed raw dataset outputs.
