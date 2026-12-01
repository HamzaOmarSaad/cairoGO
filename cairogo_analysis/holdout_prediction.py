"""Select, calibrate and score the final holdout model (Task 3b)."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression as PlattScaler
from sklearn.metrics import brier_score_loss
from .feature_repairs import repair_fare_units


def run_holdout_prediction(context, data_dir='data', results_path='results.json', predictions_path='holdout_predictions.csv'):
    """Use the Task 3 split context to estimate recall and score public holdout."""
    DATA = Path(data_dir)
    train_df = context['train_df']
    valid_df = context['valid_df']
    model_specs = context['model_specs']
    preprocess = context['preprocess']
    FEATURES = context['features']
    TARGET = context['target']
    evaluate_ranking = context['evaluate_ranking']

    # Task 3b: select the Task 3 winner, calibrate on a later training slice,
    # estimate holdout recall from untouched validation rows, and score holdout inputs.
    # Task 3 selected HistGradientBoosting on AUC, Recall@15 and the cost proxy.

    FINAL_MODEL_NAME = 'hgb'
    FINAL_ESTIMATOR = model_specs[FINAL_MODEL_NAME]

    # Three chronological partitions: fit base model, calibrate probabilities,
    # and evaluate on the same latest validation window used for Task 3.
    calibration_at = int(len(train_df) * 0.875)
    base_train = train_df.iloc[:calibration_at]
    calibration_df = train_df.iloc[calibration_at:]
    base_pipeline = Pipeline([('preprocess', clone(preprocess)),
                              ('model', clone(FINAL_ESTIMATOR))])
    base_pipeline.fit(base_train[FEATURES], base_train[TARGET].astype(int))

    # Platt scaling learns a monotonic mapping from raw model probability to
    # calibrated probability using only the later calibration slice.
    raw_cal = base_pipeline.predict_proba(calibration_df[FEATURES])[:, 1]
    y_cal = calibration_df[TARGET].astype(int).to_numpy()
    def probability_logit(p):
        p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p)).reshape(-1, 1)
    platt = PlattScaler(solver='lbfgs', max_iter=1000)
    platt.fit(probability_logit(raw_cal), y_cal)

    def calibrated_probability(frame):
        raw = base_pipeline.predict_proba(frame[FEATURES])[:, 1]
        return platt.predict_proba(probability_logit(raw))[:, 1]

    # Independent validation probabilities and ranking estimate.
    p_valid_raw = base_pipeline.predict_proba(valid_df[FEATURES])[:, 1]
    p_valid_calibrated = platt.predict_proba(probability_logit(p_valid_raw))[:, 1]
    y_valid_final = valid_df[TARGET].astype(int).to_numpy()
    valid_final_metrics = evaluate_ranking(y_valid_final, p_valid_raw)
    valid_brier_uncalibrated = brier_score_loss(y_valid_final, p_valid_raw)
    valid_brier_calibrated = brier_score_loss(y_valid_final, p_valid_calibrated)
    # Keep raw probabilities when calibration worsens held-out Brier score.
    use_calibration = valid_brier_calibrated < valid_brier_uncalibrated

    # The holdout label is hidden. Use the observed validation Recall@15 only as
    # an estimate; do not calculate or claim a true holdout recall.
    holdout_df = pd.read_csv(DATA / 'holdout_inputs.csv')
    holdout_df['request_ts'] = pd.to_datetime(holdout_df['request_ts'], errors='coerce')
    holdout_df = repair_fare_units(holdout_df)
    p_holdout_raw = base_pipeline.predict_proba(holdout_df[FEATURES])[:, 1]
    p_holdout = (platt.predict_proba(probability_logit(p_holdout_raw))[:, 1]
                 if use_calibration else p_holdout_raw)
    holdout_predictions = pd.DataFrame({
        'trip_id': holdout_df['trip_id'],
        'p_fail': p_holdout
    })
    holdout_predictions.to_csv(predictions_path, index=False, float_format='%.10f')

    print(f'Final selected model: {FINAL_MODEL_NAME} (HistGradientBoostingClassifier).')
    print(f'Calibration: Platt scaling fitted on chronological calibration rows '
          f'{calibration_df.request_ts.iloc[0]} through {calibration_df.request_ts.iloc[-1]}; '
          f'{"applied" if use_calibration else "not applied because validation Brier worsened"}.')
    print(f'Independent validation: n={len(valid_df):,}; '
          f'uncalibrated Brier={valid_brier_uncalibrated:.4f}; '
          f'calibrated Brier={valid_brier_calibrated:.4f}; '
          f'selected probability AUC={valid_final_metrics['auc']:.4f}.')
    print(f'Validation-based holdout Recall@15 estimate: '
          f'{valid_final_metrics['recall_at_15']:.4f} '
          f'({valid_final_metrics['recall_at_15']:.1%}); '
          'the true holdout recall is unknown because holdout labels are unavailable.')
    print('Holdout probability predictions (first 10 rows):')
    print(holdout_predictions.head(10).to_string(index=False))
    print(f'Wrote {len(holdout_predictions):,} holdout probabilities to holdout_predictions.csv.')

    # Preserve the existing results object and store only the self-reported estimate
    # and Task 3b calibration/selection evidence.
    result_file = Path(results_path)
    results_3b = json.loads(result_file.read_text(encoding='utf-8'))
    results_3b['self_reported_holdout_recall'] = float(valid_final_metrics['recall_at_15'])
    results_3b['validation']['final_model'] = FINAL_MODEL_NAME
    results_3b['validation']['calibration'] = {
        'method_tested': 'Platt sigmoid scaling',
        'applied': bool(use_calibration),
        'selection_rule': 'Apply only if independent validation Brier score improves.',
        'base_model_train_n': int(len(base_train)),
        'calibration_n': int(len(calibration_df)),
        'validation_brier_uncalibrated': float(valid_brier_uncalibrated),
        'validation_brier_calibrated': float(valid_brier_calibrated),
        'validation_auc_calibrated': float(valid_final_metrics['auc']),
        'validation_recall_at_15_calibrated': float(valid_final_metrics['recall_at_15']),
        'holdout_recall_is_estimate': True,
        'hidden_holdout_labels_used': False,
    }
    result_file.write_text(json.dumps(results_3b, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    return {'predictions': holdout_predictions, 'metrics': valid_final_metrics, 'calibration': results_3b['validation']['calibration']}
