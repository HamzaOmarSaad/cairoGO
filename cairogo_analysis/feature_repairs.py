"""Shared, request-time feature repairs used across the CairoGo analyses."""
from __future__ import annotations

import pandas as pd

FARE_UNIT_CHANGE_DATE = pd.Timestamp('2026-09-02')

def repair_zone_names(frame, zones, columns=('pickup_zone', 'dropoff_zone'), copy=True):
    """Replace legacy zone labels with canonical names from ``zones.csv``.

    ``frame`` and ``zones`` are DataFrames. The input frame is copied by
    default, so the same helper can be used safely in audits and model inputs.
    Missing labels and already-canonical labels are left unchanged.
    """
    repaired = frame.copy() if copy else frame
    legacy = zones.loc[zones['legacy_name'].notna(), ['legacy_name', 'zone_name']]
    aliases = dict(zip(legacy['legacy_name'], legacy['zone_name']))
    for column in columns:
        if column in repaired.columns:
            repaired[column] = repaired[column].replace(aliases)
    return repaired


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
