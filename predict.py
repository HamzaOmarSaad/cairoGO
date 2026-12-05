"""CairoGo predictor: python predict.py --input in.csv --output out.csv"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FARE_UNIT_CHANGE_DATE = pd.Timestamp('2026-09-02')
NUMERIC = ['distance_km', 'surge_multiplier', 'est_fare', 'eta_estimate_min']


def prep(df, zone_aliases, features):
    """All raw-data repairs live here, because new data arrives raw."""
    df = df.copy()
    # 1. legacy zone names -> canonical names
    for col in ('pickup_zone', 'dropoff_zone'):
        if col in df.columns:
            df[col] = df[col].replace(zone_aliases)
    # 2. est_fare: piastres -> EGP from 2026-09-02
    if 'est_fare' in df.columns and 'request_ts' in df.columns:
        ts = pd.to_datetime(df['request_ts'], errors='coerce', utc=True).dt.tz_localize(None)
        fare = pd.to_numeric(df['est_fare'], errors='coerce')
        df['est_fare'] = fare.where(~(ts >= FARE_UNIT_CHANGE_DATE), fare / 100.0)
    # 3. every feature must exist, with a safe dtype
    for col in features:
        if col not in df.columns:
            df[col] = np.nan
        if col in NUMERIC:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        else:
            df[col] = df[col].astype(object)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()

    bundle = joblib.load(HERE / 'model.joblib')
    features = bundle['features']

    df = pd.read_csv(args.input)
    if len(df) == 0:
        pd.DataFrame({'trip_id': [], 'p_fail': []}).to_csv(args.output, index=False)
        return
    X = prep(df, bundle['zone_aliases'], features)
    p = bundle['pipeline'].predict_proba(X[features])[:, 1]
    p = np.clip(np.nan_to_num(p, nan=bundle['fallback_p']), 0.0, 1.0)

    pd.DataFrame({'trip_id': df['trip_id'], 'p_fail': p}).to_csv(
        args.output, index=False, float_format='%.10f')


if __name__ == '__main__':
    main()