"""Shared, request-time feature repairs used across the CairoGo analyses."""
from __future__ import annotations

import pandas as pd

FARE_UNIT_CHANGE_DATE = pd.Timestamp('2026-09-02')

def repair_fare_units(frame, fare_col='est_fare', timestamp_col='request_ts', copy=True):
    """Convert post-change fare values from piastres to EGP once per raw input frame.

    Inputs are expected to be raw CairoGo request records. Returns a copy by
    default so source frames remain unchanged.
    """
    repaired = frame.copy() if copy else frame
    if fare_col not in repaired or timestamp_col not in repaired:
        return repaired
    timestamps = pd.to_datetime(repaired[timestamp_col], errors='coerce')
    fares = pd.to_numeric(repaired[fare_col], errors='coerce')
    changed = timestamps >= FARE_UNIT_CHANGE_DATE
    repaired.loc[changed, fare_col] = fares.loc[changed] / 100.0
    repaired[fare_col] = pd.to_numeric(repaired[fare_col], errors='coerce')
    return repaired
