"""Measure the effect of repairing the recent fare-unit change (Task 6)."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss
from .feature_repairs import repair_fare_units

NUMERIC = ['distance_km', 'surge_multiplier', 'est_fare', 'eta_estimate_min']
CATEGORICAL = ['pickup_zone', 'dropoff_zone', 'weather', 'payment_method', 'service_level']
FEATURES = NUMERIC + CATEGORICAL

def _top_fraction_recall(y_true, probability, fraction=0.15):
    y_true = np.asarray(y_true, dtype=int)
    probability = np.asarray(probability, dtype=float)
    n_review = int(np.floor(fraction * len(y_true)))
    top = np.argsort(-probability, kind='mergesort')[:n_review]
    positives = int(y_true.sum())
    return float(y_true[top].sum() / positives) if positives else 0.0

def _make_pipeline():
    numeric = Pipeline([
        ('impute', SimpleImputer(strategy='median', add_indicator=True)),
        ('scale', StandardScaler()),
    ])
    categorical = Pipeline([
        ('impute', SimpleImputer(strategy='constant', fill_value='__MISSING__')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])
    preprocess = ColumnTransformer([
        ('numeric', numeric, NUMERIC),
        ('categorical', categorical, CATEGORICAL),
    ], sparse_threshold=0)
    model = HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.08, max_leaf_nodes=15,
        l2_regularization=1.0, random_state=42,
    )
    return Pipeline([('preprocess', preprocess), ('model', model)])

def run_recent_period_investigation(data_dir='data', results_path='results.json'):
    """Train on earlier historical requests and compare raw vs repaired recent data.

    The same untouched HGB model scores both versions of each recent request;
    only the known est_fare unit repair changes between the two evaluations.
    """
    data_dir = Path(data_dir)
    history = pd.read_csv(data_dir / 'trips.csv')
    recent_raw = pd.read_csv(data_dir / 'recent_labelled.csv')
    history['request_ts'] = pd.to_datetime(history['request_ts'], errors='coerce')
    recent_raw['request_ts'] = pd.to_datetime(recent_raw['request_ts'], errors='coerce')
    history['request_failed'] = pd.to_numeric(history['request_failed'], errors='coerce')
    recent_raw['request_failed'] = pd.to_numeric(recent_raw['request_failed'], errors='coerce')

    # Task 1 found that the measurement change begins on 2026-09-02. The
    # historical period is earlier and supplies a chronological training set.
    history = history.dropna(subset=['request_ts', 'request_failed']).sort_values(
        ['request_ts', 'trip_id'], kind='mergesort').reset_index(drop=True)
    recent_raw = recent_raw.dropna(subset=['request_ts', 'request_failed']).sort_values(
        ['request_ts', 'trip_id'], kind='mergesort').reset_index(drop=True)
    if history['request_ts'].max() >= pd.Timestamp('2026-09-02'):
        raise ValueError('Historical training rows overlap the audited fare unit change.')
    if recent_raw['request_ts'].min() < pd.Timestamp('2026-09-02'):
        raise ValueError('recent_labelled contains rows before the audited unit change.')

    train = repair_fare_units(history)
    recent_fixed = repair_fare_units(recent_raw)
    y_train = train['request_failed'].astype(int)
    y_recent = recent_raw['request_failed'].astype(int).to_numpy()
    model = _make_pipeline()
    model.fit(train[FEATURES], y_train)

    # Keep labels and rows identical; the contrast isolates the feature repair.
    p_before = model.predict_proba(recent_raw[FEATURES])[:, 1]
    p_after = model.predict_proba(recent_fixed[FEATURES])[:, 1]
    before = {
        'recall_at_15': _top_fraction_recall(y_recent, p_before),
        'auc': float(roc_auc_score(y_recent, p_before)),
        'brier': float(brier_score_loss(y_recent, p_before)),
    }
    after = {
        'recall_at_15': _top_fraction_recall(y_recent, p_after),
        'auc': float(roc_auc_score(y_recent, p_after)),
        'brier': float(brier_score_loss(y_recent, p_after)),
    }
    delta = after['recall_at_15'] - before['recall_at_15']
    print(f"Historical training: n={len(train):,}, {train.request_ts.min()} through {train.request_ts.max()}")
    print(f"Recent evaluation: n={len(recent_raw):,}, {recent_raw.request_ts.min()} through {recent_raw.request_ts.max()}")
    print(f"Median est_fare raw EGP/piastres scale: {recent_raw.est_fare.median():.1f}; "
          f"after repair: {recent_fixed.est_fare.median():.2f} EGP.")
    print(f"Recall@15 before unit repair: {before['recall_at_15']:.4f}; "
          f"after: {after['recall_at_15']:.4f}; change: {delta:+.4f}.")
    print(f"AUC before/after: {before['auc']:.4f}/{after['auc']:.4f}; "
          f"Brier before/after: {before['brier']:.4f}/{after['brier']:.4f}.")
    print('Interpretation: the raw post-change fare scale is incompatible with the earlier-period training scale; '
          'divide est_fare by 100 from 2026-09-02 before scoring.')

    results_path = Path(results_path)
    results = json.loads(results_path.read_text(encoding='utf-8'))
    results['investigation'] = {
        'recall_before_fix': before['recall_at_15'],
        'recall_after_fix': after['recall_at_15'],
        'metric': 'Recall among failures in the highest-risk floor(15% of recent_labelled requests).',
        'cause': 'est_fare changes from EGP to piastres beginning 2026-09-02.',
        'repair': 'divide est_fare by 100 for request_ts on or after 2026-09-02 before prediction.',
        'training_n': int(len(train)),
        'recent_n': int(len(recent_raw)),
        'before': before,
        'after': after,
        'recall_change': float(delta),
        'same_model_and_rows': True,
    }
    results_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('Updated results.json investigation block.')
    return {'before': before, 'after': after, 'recall_change': float(delta), 'model': model}
