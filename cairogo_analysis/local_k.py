"""Training-only Local-k research experiment for CairoGo Task 5."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score, brier_score_loss

from .feature_repairs import repair_fare_units

K_GRID = (3, 5, 9, 15, 25)
LOCAL_NEIGHBOURHOOD = 30
PREDICTION_NEIGHBOURS = 3
THRESHOLD = 0.20
COST_FN = 4.0
NUMERIC_FEATURES = [
    'distance_km', 'surge_multiplier', 'est_fare', 'eta_estimate_min',
    'request_hour_sin', 'request_hour_cos',
]
CATEGORICAL_FEATURES = ['pickup_zone_type']
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
INVESTIGATED_FEATURES = ('distance_km', 'est_fare', 'eta_estimate_min')


def _cost(y, probability):
    y = np.asarray(y, dtype=int)
    predicted = np.asarray(probability) >= THRESHOLD
    fn = int(np.sum((y == 1) & ~predicted))
    fp = int(np.sum((y == 0) & predicted))
    return float((COST_FN * fn + fp) / len(y))


def _recall_at_15(y_true, probability):
    y_true = np.asarray(y_true, dtype=int)
    n_review = int(np.floor(0.15 * len(y_true)))
    top = np.argsort(-np.asarray(probability), kind='mergesort')[:n_review]
    positives = int(y_true.sum())
    return float(y_true[top].sum() / positives) if positives else 0.0


def _prepare_features(frame, pickup_zone_type):
    prepared = frame.copy()
    prepared['request_ts'] = pd.to_datetime(prepared['request_ts'], errors='coerce')
    hour = (prepared['request_ts'].dt.hour + prepared['request_ts'].dt.minute / 60.0).fillna(12.0)
    prepared['request_hour_sin'] = np.sin(2 * np.pi * hour / 24.0)
    prepared['request_hour_cos'] = np.cos(2 * np.pi * hour / 24.0)
    prepared['pickup_zone_type'] = prepared['pickup_zone'].map(pickup_zone_type).fillna('__UNKNOWN__')
    for col in ['distance_km', 'surge_multiplier', 'est_fare', 'eta_estimate_min']:
        prepared[col] = pd.to_numeric(prepared[col], errors='coerce')
    return prepared


def _preprocessor():
    numeric = Pipeline([
        ('impute', SimpleImputer(strategy='median', add_indicator=True)),
        ('scale', StandardScaler()),
    ])
    categorical = Pipeline([
        ('impute', SimpleImputer(strategy='constant', fill_value='__MISSING__')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])
    return ColumnTransformer([
        ('numeric', numeric, NUMERIC_FEATURES),
        ('categorical', categorical, CATEGORICAL_FEATURES),
    ], sparse_threshold=0)


def _training_neighbours(X):
    """Return each training row's nearest 30 other rows."""
    count = max(LOCAL_NEIGHBOURHOOD, max(K_GRID))
    if len(X) <= count:
        raise ValueError(
            f"At least {count + 1} training rows are required to find "
            f"{count} neighbours; received {len(X)}."
        )
    index = NearestNeighbors(
        n_neighbors=count,
        algorithm='kd_tree',
        metric='euclidean',
        leaf_size=40,
    )
    index.fit(X)
    _, neighbours = index.kneighbors(
        None, n_neighbors=count, return_distance=True
    )
    return index, neighbours


def _local_k_labels(y, X, neighbours):
    """Choose each row's k using LOOCV inside its own 30-row neighbourhood.

    For target i, its 30 nearest *other* rows define the local sample. Each
    local row j is predicted from the other local rows, so j's label is held
    out. The target i is outside that sample throughout this tuning step.
    """
    y = np.asarray(y, dtype=int)
    k_values = np.asarray(K_GRID, dtype=int)
    if X.shape[0] != len(y) or neighbours.shape[0] != len(y):
        raise ValueError('X, y, and neighbours must contain the same rows.')
    if neighbours.shape[1] < LOCAL_NEIGHBOURHOOD:
        raise ValueError('The neighbour array is smaller than the local neighbourhood.')

    n = len(y)
    local_ids = neighbours[:, :LOCAL_NEIGHBOURHOOD]
    losses = np.zeros((n, len(k_values)), dtype=float)

    for i in range(n):
        ids = local_ids[i]
        local_X = X[ids]
        local_y = y[ids]
        distances = pairwise_distances(local_X, metric='euclidean')
        # j cannot vote for itself during its leave-one-out prediction.
        np.fill_diagonal(distances, np.inf)
        local_order = np.argsort(distances, axis=1, kind='stable')

        for col, k in enumerate(k_values):
            loo_neighbours = local_order[:, :k]
            loo_probability = local_y[loo_neighbours].mean(axis=1)
            predicted = loo_probability >= THRESHOLD
            fn = (local_y == 1) & ~predicted
            fp = (local_y == 0) & predicted
            losses[i, col] = (COST_FN * fn.sum() + fp.sum()) / len(ids)

    chosen_k = k_values[np.argmin(losses, axis=1)]
    neighbour_labels = y[neighbours[:, :max(K_GRID)]]
    active = np.arange(max(K_GRID))[None, :] < chosen_k[:, None]
    neighbour_sum = (neighbour_labels * active).sum(axis=1)
    consensus = (2.0 * y + neighbour_sum) / (2.0 + chosen_k)
    return chosen_k, consensus


def _claim_from_deltas(deltas):
    mean_delta = float(np.mean(deltas))
    std_delta = float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0
    if mean_delta < -2.0 * std_delta:
        claim = 'improves'
    elif mean_delta > 2.0 * std_delta:
        claim = 'worse'
    else:
        claim = 'no_difference'
    return mean_delta, std_delta, claim


def _relative_feature_difference(request_value, neighbour_values):
    values = pd.to_numeric(pd.Series(neighbour_values), errors='coerce').dropna()
    if pd.isna(request_value) or values.empty:
        return None
    request_value = float(request_value)
    median_value = float(values.median())
    scale = max(abs(request_value), abs(median_value), 1.0)
    return {
        'request_value': request_value,
        'neighbour_median': median_value,
        'absolute_difference': abs(request_value - median_value),
        'relative_difference': abs(request_value - median_value) / scale,
    }


def _failure_explanation(case):
    neighbours = case['neighbours']
    failed = sum(item['actual_failure'] for item in neighbours)
    consensus_values = [item['consensus'] for item in neighbours]
    risk_span = f"{min(consensus_values):.2f}–{max(consensus_values):.2f}"
    zone_matches = case['same_zone_neighbours']
    neighbour_records = ', '.join(
        f"{item['trip_id']} (actual={item['actual_failure']}, consensus={item['consensus']:.2f})"
        for item in neighbours
    )
    if case['actual'] == 0:
        signal = (f"the local vote overestimated risk: {failed}/{len(neighbours)} neighbours failed, "
                  f"their stored consensus ranged {risk_span}, yet this trip succeeded")
    else:
        signal = (f"the local vote underestimated risk: {failed}/{len(neighbours)} neighbours failed, "
                  f"their stored consensus ranged {risk_span}, yet this trip failed")
    return (
        f"Trip {case['trip_id']} was a {case['error_type']} (actual={case['actual']}, "
        f"p_fail={case['p_fail']:.3f}); {signal}. "
        f"The nearest training records were {neighbour_records}; "
        f"{zone_matches}/{len(neighbours)} shared its pickup-zone type. "
        "This is an overconfident local signal that missed this trip's exception; neighbor similarity "
        "describes the prediction error but cannot establish the trip's causal outcome."
    )

def run_local_k_experiment(data_dir='data', results_path='results.json'):
    """Run five expanding forward-time Local-k vs best fixed-k comparisons."""
    data_dir = Path(data_dir)
    old = pd.read_csv(data_dir / 'trips.csv')
    recent = pd.read_csv(data_dir / 'recent_labelled.csv')
    zones = pd.read_csv(data_dir / 'zones.csv')
    data = pd.concat([old, recent], ignore_index=True)
    data['request_ts'] = pd.to_datetime(data['request_ts'], errors='coerce')
    data['request_failed'] = pd.to_numeric(data['request_failed'], errors='coerce')
    data = data.dropna(subset=['request_ts', 'request_failed']).sort_values(
        ['request_ts', 'trip_id'], kind='mergesort'
    ).reset_index(drop=True)
    data = repair_fare_units(data)
    zone_type_by_name = dict(zip(zones['zone_name'], zones['zone_type']))
    zone_type_by_name.update(dict(zip(zones['legacy_name'], zones['zone_type'])))
    data = _prepare_features(data, zone_type_by_name)

    # Preserve the five expanding, contiguous future validation blocks.
    test_size = max(1, int(np.floor(0.08 * len(data))))
    splitter = TimeSeriesSplit(n_splits=5, test_size=test_size)
    fold_results = []
    failure_cases = []
    mean_k_by_zone = {}
    validation_labels = []
    validation_probabilities = []

    for fold_number, (train_idx, valid_idx) in enumerate(splitter.split(data), start=1):
        train, valid = data.iloc[train_idx], data.iloc[valid_idx]
        y_train = train['request_failed'].astype(int).to_numpy()
        y_valid = valid['request_failed'].astype(int).to_numpy()
        transform = _preprocessor()
        X_train = transform.fit_transform(train[FEATURES])
        X_valid = transform.transform(valid[FEATURES])
        _, neighbours = _training_neighbours(X_train)

        # Fixed-k selection remains training-only leave-one-out evaluation.
        fixed_loo_probs = np.stack([
            y_train[neighbours[:, :k]].mean(axis=1) for k in K_GRID
        ], axis=1)
        fixed_train_costs = [
            _cost(y_train, fixed_loo_probs[:, j]) for j in range(len(K_GRID))
        ]
        fixed_position = int(np.argmin(fixed_train_costs))
        best_fixed_k = int(K_GRID[fixed_position])

        chosen_k, consensus = _local_k_labels(y_train, X_train, neighbours)
        validation_index = NearestNeighbors(
            n_neighbors=max(K_GRID), algorithm='kd_tree',
            metric='euclidean', leaf_size=40,
        ).fit(X_train)
        valid_distances, valid_neighbours = validation_index.kneighbors(
            X_valid, return_distance=True
        )
        local_probability = consensus[
            valid_neighbours[:, :PREDICTION_NEIGHBOURS]
        ].mean(axis=1)
        fixed_probability = y_train[
            valid_neighbours[:, :best_fixed_k]
        ].mean(axis=1)
        validation_labels.extend(y_valid.tolist())
        validation_probabilities.extend(local_probability.tolist())
        local_cost = _cost(y_valid, local_probability)
        fixed_cost = _cost(y_valid, fixed_probability)
        fold_results.append({
            'fold': fold_number,
            'train_n': int(len(train)), 'validation_n': int(len(valid)),
            'train_end': train['request_ts'].iloc[-1].isoformat(),
            'validation_start': valid['request_ts'].iloc[0].isoformat(),
            'validation_end': valid['request_ts'].iloc[-1].isoformat(),
            'best_fixed_k': best_fixed_k,
            'fixed_k_training_loo_cost': float(fixed_train_costs[fixed_position]),
            'fixed_cost': float(fixed_cost), 'local_k_cost': float(local_cost),
            'delta_cost_local_minus_fixed': float(local_cost - fixed_cost),
            'local_recall_at_15': float(_recall_at_15(y_valid, local_probability)),
            'fixed_recall_at_15': float(_recall_at_15(y_valid, fixed_probability)),
        })

        if fold_number == 5:
            # Fold 5's expanding training window contains each training row once.
            train_types = train['pickup_zone_type'].astype(str).to_numpy()
            mean_k_by_zone = {
                str(zone): float(chosen_k[train_types == zone].mean())
                for zone in sorted(np.unique(train_types))
            }

            wrong = np.flatnonzero(
                (local_probability >= THRESHOLD) != (y_valid == 1)
            )
            # Largest distance from threshold means most confident mistakes.
            ranked_wrong = sorted(
                wrong,
                key=lambda i: abs(local_probability[i] - THRESHOLD),
                reverse=True,
            )
            for i in ranked_wrong[:3]:
                request = valid.iloc[i]
                neighbour_ids = valid_neighbours[i, :PREDICTION_NEIGHBOURS]
                neighbour_rows = train.iloc[neighbour_ids]
                feature_differences = {
                    feature: _relative_feature_difference(
                        request[feature], neighbour_rows[feature]
                    )
                    for feature in INVESTIGATED_FEATURES
                }
                neighbour_details = []
                for position, neighbour_id in enumerate(neighbour_ids):
                    row = train.iloc[neighbour_id]
                    neighbour_details.append({
                        'trip_id': int(row['trip_id']),
                        'distance_in_scaled_feature_space': float(valid_distances[i, position]),
                        'actual_failure': int(y_train[neighbour_id]),
                        'consensus': float(consensus[neighbour_id]),
                        'pickup_zone_type': str(row['pickup_zone_type']),
                        'features': {
                            feature: (
                                float(row[feature]) if pd.notna(row[feature]) else None
                            )
                            for feature in INVESTIGATED_FEATURES
                        },
                    })
                failure_cases.append({
                    'trip_id': int(request['trip_id']),
                    'actual': int(y_valid[i]),
                    'p_fail': float(local_probability[i]),
                    'error_type': 'false positive' if y_valid[i] == 0 else 'false negative',
                    'pickup_zone_type': str(request['pickup_zone_type']),
                    'request_features': {
                        feature: (
                            float(request[feature]) if pd.notna(request[feature]) else None
                        )
                        for feature in INVESTIGATED_FEATURES
                    },
                    'neighbour_consensus': [item['consensus'] for item in neighbour_details],
                    'same_zone_neighbours': int(
                        (neighbour_rows['pickup_zone_type'] == request['pickup_zone_type']).sum()
                    ),
                    'feature_differences': feature_differences,
                    'neighbours': neighbour_details,
                })

    deltas = [row['delta_cost_local_minus_fixed'] for row in fold_results]
    delta_mean, delta_std, claim = _claim_from_deltas(deltas)
    if mean_k_by_zone:
        highest_zone = max(mean_k_by_zone, key=mean_k_by_zone.get)
        lowest_zone = min(mean_k_by_zone, key=mean_k_by_zone.get)
        interpretation = (
            f"{highest_zone} has the highest mean selected k_i "
            f"({mean_k_by_zone[highest_zone]:.2f}), while {lowest_zone} "
            f"has the lowest ({mean_k_by_zone[lowest_zone]:.2f}). "
            "This is a descriptive difference in locally selected neighbourhood "
            "sizes, not evidence of a causal zone effect."
        )
    else:
        interpretation = 'No zone-level interpretation is available.'

    failure_ids = [case['trip_id'] for case in failure_cases]
    failure_reasons = [_failure_explanation(case) for case in failure_cases]
    validation_y = np.asarray(validation_labels, dtype=int)
    validation_p = np.asarray(validation_probabilities, dtype=float)
    validation_cost = float(
        COST_FN * np.sum((validation_y == 1) & (validation_p < THRESHOLD))
        + np.sum((validation_y == 0) & (validation_p >= THRESHOLD))
    )
    validation_metrics = {
        'auc': float(roc_auc_score(validation_y, validation_p)),
        'recall_at_15': _recall_at_15(validation_y, validation_p),
        'brier': float(brier_score_loss(validation_y, validation_p)),
        'cost': validation_cost,
    }
    summary = {
        'k_selected_on': 'train_only', 'n_resamples': len(fold_results),
        'delta_cost_mean': delta_mean, 'delta_cost_std': delta_std, 'claim': claim,
        'mean_k_by_zone_type': mean_k_by_zone,
        'failure_case_trip_ids': failure_ids, 'failure_reasons': failure_reasons,
        'k_grid': list(K_GRID), 'local_neighbourhood_size': LOCAL_NEIGHBOURHOOD,
        'prediction_neighbours': PREDICTION_NEIGHBOURS, 'threshold': THRESHOLD,
        'cost_definition': '(4*FN + FP)/n', 'fold_results': fold_results,
        'interpretation': interpretation,

    }
    results_path = Path(results_path)
    results = json.loads(results_path.read_text(encoding='utf-8'))
    results['local_k'] = summary
    results.setdefault('validation', {})['local_k'] = validation_metrics
    results_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + '\n', encoding='utf-8'
    )
    print(
        f"Local-k vs best fixed-k across {len(fold_results)} forward folds: "
        f"mean delta cost={delta_mean:+.5f}, std={delta_std:.5f}; claim={claim}."
    )
    print(
        f"k grid={list(K_GRID)}; local neighbourhood={LOCAL_NEIGHBOURHOOD}; "
        f"prediction uses {PREDICTION_NEIGHBOURS} nearest consensus labels; "
        f"threshold={THRESHOLD:.2f}; cost=(4*FN+FP)/n."
    )
    print('Fold results:\n', pd.DataFrame(fold_results).round(4).to_string(index=False))
    print('Mean selected k_i by pickup zone type:', {
        key: round(value, 2) for key, value in mean_k_by_zone.items()
    })
    print('Failure cases:')
    for trip_id, reason in zip(failure_ids, failure_reasons):
        print(f'  {trip_id}: {reason}')
    print('Updated results.json local_k block.')
    return summary
