"""Fit the selected Task 3 model on all labelled rows and score holdout inputs."""
from pathlib import Path
import json
import joblib
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.pipeline import Pipeline


from .feature_repairs import repair_fare_units, repair_zone_names


def run_holdout_prediction(context, data_dir='data', results_path='results.json',
                           predictions_path='holdout_predictions.csv'):
    """Estimate holdout recall from validation and score every public holdout row."""
    if sklearn.__version__ != '1.8.0':
        raise RuntimeError(
            f"The prediction artifact contract requires scikit-learn 1.8.0; "
            f"found {sklearn.__version__}."
        )
    data_path = Path(data_dir)
    features = context['features']
    target = context['target']
    model_name = context['final_model_name']
    model = clone(context['final_estimator'])
    preprocess = clone(context['final_preprocessor'])
    all_labeled = context['all_labeled_df']

    # Refit after model selection on every labelled row, including the validation
    # window, for the final public holdout predictions.
    final_pipeline = Pipeline([('preprocess', preprocess), ('model', model)])
    final_pipeline.fit(all_labeled[features], all_labeled[target].astype(int))

    holdout = pd.read_csv(data_path / 'holdout_inputs.csv')
    zones = pd.read_csv(data_path / 'zones.csv')

    legacy = zones.loc[zones['legacy_name'].notna(), ['legacy_name', 'zone_name']]
    joblib.dump({
        'pipeline': final_pipeline,
        'features': list(features),
        'zone_aliases': dict(zip(legacy['legacy_name'], legacy['zone_name'])),
        'fallback_p': float(all_labeled[target].astype(int).mean()),
    }, Path(predictions_path).with_name('model.joblib'))
    holdout = repair_zone_names(holdout, zones)
    holdout = repair_fare_units(holdout)

    probabilities = final_pipeline.predict_proba(holdout[features])[:, 1]
    predictions = pd.DataFrame({'trip_id': holdout['trip_id'], 'p_fail': probabilities})
    predictions.to_csv(predictions_path, index=False, float_format='%.10f')

    validation_metrics = context['comparison'][model_name]
    recall_estimate = float(validation_metrics['recall_at_15'])
    print(f'Final selected model: {model_name}; refit on {len(all_labeled):,} labelled rows.')
    print(f'Validation-based holdout Recall@15 estimate: {recall_estimate:.4f} '
          f'({recall_estimate:.1%}); holdout labels were not used.')
    print(f'Wrote {len(predictions):,} probabilities to {predictions_path}.')
    print(predictions.head(10).to_string(index=False))

    results_path = Path(results_path)
    results = json.loads(results_path.read_text(encoding='utf-8'))
    results['self_reported_holdout_recall'] = recall_estimate
    results_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    return {'predictions': predictions, 'recall_estimate': recall_estimate,
            'final_model': model_name}
