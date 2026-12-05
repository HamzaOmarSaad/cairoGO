"""Chronological comparison of the required Task 3 classifiers."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss

from .feature_repairs import repair_fare_units, repair_zone_names


def run_model_comparison(data_dir='data', results_path='results.json'):
    """Fit required models on shared chronological rows and write schema fields."""
    data_path = Path(data_dir)
    target = 'request_failed'
    numeric = ['distance_km', 'surge_multiplier', 'est_fare', 'eta_estimate_min']
    categorical = ['pickup_zone', 'dropoff_zone', 'weather', 'payment_method', 'service_level']
    features = numeric + categorical

    model_data = pd.concat([
        pd.read_csv(data_path / 'trips.csv'),
        pd.read_csv(data_path / 'recent_labelled.csv'),
    ], ignore_index=True)
    model_data['request_ts'] = pd.to_datetime(model_data['request_ts'], errors='coerce')
    model_data = model_data.dropna(subset=['request_ts', target]).sort_values(
        ['request_ts', 'trip_id'], kind='mergesort').reset_index(drop=True)

    # Apply the same canonical zone repair used in Task 1 before encoding.
    zones = pd.read_csv(data_path / 'zones.csv')
    model_data = repair_zone_names(model_data, zones)
    model_data = repair_fare_units(model_data)

    # Use a timestamp boundary so identical request times cannot straddle splits.
    boundary_index = int(len(model_data) * 0.80)
    split_timestamp = model_data['request_ts'].iloc[boundary_index]
    split_at = int(model_data['request_ts'].searchsorted(split_timestamp, side='left'))
    train_df = model_data.iloc[:split_at].copy()
    valid_df = model_data.iloc[split_at:].copy()
    X_train, y_train = train_df[features], train_df[target].astype(int)
    X_valid, y_valid = valid_df[features], valid_df[target].astype(int).to_numpy()

    category_pipe = Pipeline([
        ('impute', SimpleImputer(strategy='constant', fill_value='__MISSING__')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False)),
    ])

    def make_preprocessor(scale_numeric):
        numeric_steps = [('impute', SimpleImputer(strategy='median', add_indicator=True))]
        if scale_numeric:
            numeric_steps.append(('scale', StandardScaler()))
        numeric_pipe = Pipeline(numeric_steps)
        return ColumnTransformer([
            ('numeric', numeric_pipe, numeric),
            ('categorical', category_pipe, categorical),
        ], sparse_threshold=0)

    preprocessors = {
        'scaled': make_preprocessor(True),
        'unscaled': make_preprocessor(False),
    }

    def make_knn():
        return KNeighborsClassifier(n_neighbors=35, weights='distance',
                                    metric='minkowski', p=2, n_jobs=-1)

    def make_nn():
        return MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu', solver='adam',
                             alpha=0.001, learning_rate_init=0.001, max_iter=250,
                             early_stopping=True, validation_fraction=0.1,
                             n_iter_no_change=15, random_state=42)

    estimators = {
        'logistic': (LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42), 'scaled'),
        'hgb': (HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.08, max_leaf_nodes=15,
            l2_regularization=1.0, random_state=42), 'unscaled'),
        'knn_scaled': (make_knn(), 'scaled'),
        'knn_unscaled': (make_knn(), 'unscaled'),
        'nn_scaled': (make_nn(), 'scaled'),
        'nn_unscaled': (make_nn(), 'unscaled'),
    }

    def evaluate_ranking(y, probability):
        n = len(y)
        capacity = int(np.floor(0.15 * n))
        order = np.argsort(-probability, kind='mergesort')
        reviewed = np.zeros(n, dtype=bool)
        reviewed[order[:capacity]] = True
        recall = float(y[reviewed].sum() / y.sum()) if y.sum() else 0.0
        auc_value = float(roc_auc_score(y, probability)) if np.unique(y).size == 2 else None
        cost = float(reviewed.sum() + 4 * np.sum((y == 1) & ~reviewed))
        metrics = {
            'auc': auc_value,
            'recall_at_15': recall,
            'brier': float(brier_score_loss(y, probability)),
            'cost': cost,
        }
        return metrics

    comparison = {}
    for name, (estimator, scaling) in estimators.items():
        pipe = Pipeline([
            ('preprocess', preprocessors[scaling]),
            ('model', estimator),
        ])
        pipe.fit(X_train, y_train)
        probability = pipe.predict_proba(X_valid)[:, 1]
        comparison[name] = evaluate_ranking(y_valid, probability)
        print(f"{name:12s} AUC={comparison[name]['auc']} "
              f"Recall@15={comparison[name]['recall_at_15']:.4f} "
              f"Brier={comparison[name]['brier']:.4f} cost={comparison[name]['cost']:.0f}")

    best_knn_name = max(('knn_scaled', 'knn_unscaled'), key=lambda name: comparison[name]['auc'] or -1)
    submitted_knn_name = 'knn_scaled'
    nn_name = max(('nn_scaled', 'nn_unscaled'), key=lambda name: comparison[name]['auc'] or -1)
    other_names = ('logistic', 'hgb', best_knn_name)
    best_other_auc = max(comparison[name]['auc'] or -1 for name in other_names)
    best_other_recall = max(comparison[name]['recall_at_15'] for name in other_names)
    nn_deploy = (
        (comparison[nn_name]['auc'] or -1) > best_other_auc
        and comparison[nn_name]['recall_at_15'] > best_other_recall
    )
    final_model_name = nn_name if nn_deploy else max(
        other_names, key=lambda name: comparison[name]['auc'] or -1)

    print(f"KNN comparison: scaled AUC={comparison['knn_scaled']['auc']}; "
          f"unscaled AUC={comparison['knn_unscaled']['auc']}.")
    print('The submitted fixed-k KNN uses scaled features, as specified by Task 3.')
    print(f"NN comparison: scaled AUC={comparison['nn_scaled']['auc']}; "
          f"unscaled AUC={comparison['nn_unscaled']['auc']}; "
          f"decision={'deploy' if nn_deploy else 'do_not_deploy'} "
          '(deploy requires beating the best alternative in both AUC and Recall@15).')
    print(f"Chronological split: train n={len(train_df):,}; validation n={len(valid_df):,}; "
          f"validation={valid_df['request_ts'].iloc[0]} through {valid_df['request_ts'].iloc[-1]}.")

    results_path = Path(results_path)
    template = Path('results_template.json')
    results = json.loads((results_path if results_path.exists() else template).read_text(encoding='utf-8'))
    results['validation']['logistic'] = {
        key: comparison['logistic'][key] for key in ('auc', 'recall_at_15', 'brier', 'cost')}
    results['validation']['hgb'] = {
        key: comparison['hgb'][key] for key in ('auc', 'recall_at_15', 'brier', 'cost')}
    results['validation']['knn_fixed'] = {
        'k': 35,
        **{key: comparison[submitted_knn_name][key] for key in ('auc', 'recall_at_15', 'brier', 'cost')},
    }
    results['validation']['nn'] = {
        'auc': comparison[nn_name]['auc'],
        'recall_at_15': comparison[nn_name]['recall_at_15'],
        'hidden_layers': [64, 32],
        'early_stopping': True,
    }
    results['knn_scaling'] = 'scaled'
    results['nn_scaling'] = {
        'auc_scaled': comparison['nn_scaled']['auc'],
        'auc_unscaled': comparison['nn_unscaled']['auc'],
    }
    results['nn_decision'] = 'deploy' if nn_deploy else 'do_not_deploy'

    # Keep only schema-defined validation keys; detailed comparison evidence is
    # preserved in the notebook output instead of adding unlisted JSON keys.
    allowed_validation_keys = {'logistic', 'hgb', 'knn_fixed', 'local_k', 'nn'}
    results['validation'] = {
        key: value for key, value in results['validation'].items()
        if key in allowed_validation_keys
    }
    results_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('Updated schema-defined Task 3 fields in results.json.')

    return {
        'all_labeled_df': model_data,
        'comparison': comparison,
        'final_model_name': final_model_name,
        'final_preprocessor': preprocessors[estimators[final_model_name][1]],
        'final_estimator': estimators[final_model_name][0],
        'features': features,
        'target': target,
    }
