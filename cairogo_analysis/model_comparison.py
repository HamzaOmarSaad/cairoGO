"""Chronological comparison of required Task 3 classifiers."""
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
from .feature_repairs import repair_fare_units


def run_model_comparison(data_dir='data', results_path='results.json'):
    """Fit and compare all models on one forward-in-time split."""
    DATA = Path(data_dir)

    # Task 3: compare four classifiers on one chronological holdout.
    # Only request-time columns are used. The unit correction follows the Task 1 audit.

    TARGET = 'request_failed'
    NUMERIC = ['distance_km', 'surge_multiplier', 'est_fare', 'eta_estimate_min']
    CATEGORICAL = ['pickup_zone', 'dropoff_zone', 'weather', 'payment_method', 'service_level']
    FEATURES = NUMERIC + CATEGORICAL

    # Combine the older training period and the later labelled period, then sort once.
    # Holdout inputs are intentionally not used for preprocessing or model selection.
    model_data = pd.concat([
        pd.read_csv(DATA / 'trips.csv'),
        pd.read_csv(DATA / 'recent_labelled.csv')
    ], ignore_index=True)
    model_data['request_ts'] = pd.to_datetime(model_data['request_ts'], errors='coerce')
    model_data = model_data.dropna(subset=['request_ts', TARGET]).sort_values(
        ['request_ts', 'trip_id'], kind='mergesort').reset_index(drop=True)
    model_data = repair_fare_units(model_data)

    # Last 20% of requests is a single shared, forward-in-time validation period.
    split_at = int(len(model_data) * 0.80)
    train_df, valid_df = model_data.iloc[:split_at], model_data.iloc[split_at:]
    X_train, y_train = train_df[FEATURES], train_df[TARGET].astype(int)
    X_valid, y_valid = valid_df[FEATURES], valid_df[TARGET].astype(int).to_numpy()

    numeric_pipe = Pipeline([
        ('impute', SimpleImputer(strategy='median', add_indicator=True)),
        ('scale', StandardScaler())
    ])
    category_pipe = Pipeline([
        ('impute', SimpleImputer(strategy='constant', fill_value='__MISSING__')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    preprocess = ColumnTransformer([
        ('numeric', numeric_pipe, NUMERIC),
        ('categorical', category_pipe, CATEGORICAL)
    ], sparse_threshold=0)

    # All candidates share identical preprocessing and the same temporal split.
    # KNN and MLP use the scaled representation; tree boosting does not need scaling,
    # but uses the same transformed feature matrix for a controlled comparison.
    model_specs = {
        'logistic': LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42),
        'hgb': HistGradientBoostingClassifier(max_iter=150, learning_rate=0.08,
                                               max_leaf_nodes=15, l2_regularization=1.0,
                                               random_state=42),
        'knn_fixed': KNeighborsClassifier(n_neighbors=35, weights='distance',
                                          metric='minkowski', p=2, n_jobs=-1),
        'nn': MLPClassifier(hidden_layer_sizes=(64, 32), activation='relu', solver='adam',
                            alpha=0.001, learning_rate_init=0.001, max_iter=250,
                            early_stopping=True, validation_fraction=0.1,
                            n_iter_no_change=15, random_state=42)
    }

    # Cost proxy in review units: reviewing any request costs 1; an unreviewed
    # failure costs 4. Capacity follows the published 15% review limit.
    def evaluate_ranking(y, probability):
        n = len(y)
        capacity = int(np.floor(0.15 * n))
        order = np.argsort(-probability, kind='mergesort')
        reviewed = np.zeros(n, dtype=bool)
        reviewed[order[:capacity]] = True
        recall = float(y[reviewed].sum() / y.sum()) if y.sum() else 0.0
        cost = float(reviewed.sum() + 4 * np.sum((y == 1) & ~reviewed))
        return {
            'auc': float(roc_auc_score(y, probability)),
            'recall_at_15': recall,
            'brier': float(brier_score_loss(y, probability)),
            'cost': cost,
            'n_reviewed': int(reviewed.sum()),
            'capacity': int(capacity),
        }

    comparison = {}
    for model_name, estimator in model_specs.items():
        pipe = Pipeline([('preprocess', preprocess), ('model', estimator)])
        pipe.fit(X_train, y_train)
        p_valid = pipe.predict_proba(X_valid)[:, 1]
        comparison[model_name] = evaluate_ranking(y_valid, p_valid)
        print(f"{model_name:10s} AUC={comparison[model_name]['auc']:.4f} "
              f"Recall@15={comparison[model_name]['recall_at_15']:.4f} "
              f"Brier={comparison[model_name]['brier']:.4f} "
              f"cost={comparison[model_name]['cost']:.0f}")

    # Record the exact time boundary and cost assumptions for reproducibility.
    validation_start = valid_df['request_ts'].iloc[0]
    validation_end = valid_df['request_ts'].iloc[-1]
    print(f'Chronological split: train n={len(train_df):,}; validation n={len(valid_df):,}; '
          f'validation={validation_start} through {validation_end}')
    print('Cost proxy: 1 per reviewed request + 4 per unreviewed failure; '
          'capacity=floor(15% of validation requests).')

    # Populate Task 3's results fields while preserving all other results.json blocks.
    result_file = Path(results_path)
    template_file = Path('results_template.json')
    base_results = json.loads((result_file if result_file.exists() else template_file).read_text(encoding='utf-8'))
    for model_name in ('logistic', 'hgb', 'knn_fixed'):
        base_results['validation'][model_name] = {
            key: comparison[model_name][key] for key in ('auc', 'recall_at_15', 'brier', 'cost')
        }
    base_results['validation']['nn'] = {
        'auc': comparison['nn']['auc'],
        'recall_at_15': comparison['nn']['recall_at_15'],
        'brier': comparison['nn']['brier'],
        'cost': comparison['nn']['cost'],
        'hidden_layers': [64, 32],
        'early_stopping': True,
    }
    base_results['validation']['comparison'] = {
        'split': 'chronological 80/20; shared validation rows',
        'train_n': int(len(train_df)), 'validation_n': int(len(valid_df)),
        'validation_start': validation_start.isoformat(),
        'validation_end': validation_end.isoformat(),
        'recall_at_15_definition': 'Recall among failures in the highest-risk floor(15% of validation requests).',
        'cost_definition': '1 per reviewed request plus 4 per unreviewed failure; review capacity is 15%.',
        'best_by_auc': max(comparison, key=lambda name: comparison[name]['auc']),
        'best_by_recall_at_15': max(comparison, key=lambda name: comparison[name]['recall_at_15']),
        'best_by_cost': min(comparison, key=lambda name: comparison[name]['cost']),
    }
    result_file.write_text(json.dumps(base_results, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('Updated results.json Task 3 validation metrics.')

    return {'train_df': train_df, 'valid_df': valid_df, 'model_specs': model_specs, 'preprocess': preprocess, 'comparison': comparison, 'features': FEATURES, 'target': TARGET, 'evaluate_ranking': evaluate_ranking}
