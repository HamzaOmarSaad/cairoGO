"""Customer profile construction, K-means diagnostics and segment output."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from .feature_repairs import repair_fare_units


def run_customer_segmentation(data_dir='data', results_path='results.json', segments_path='segments.csv'):
    """Build and persist customer segments and their validation evidence."""
    DATA = Path(data_dir)

    # Task 4: build customer profiles from trips.csv, standardize, and select a
    # reproducible K-means solution with silhouette and seed-stability diagnostics.

    SEGMENT_SEED = 42
    SEGMENT_KS = range(2, 11)
    SEGMENT_SEEDS = [7, 17, 99, 2026, 2718]

    segment_trips = pd.read_csv(DATA / 'trips.csv')
    segment_trips['request_ts'] = pd.to_datetime(segment_trips['request_ts'], errors='coerce')
    # Use the same audited unit repair as model training and prediction.
    segment_trips = repair_fare_units(segment_trips)
    segment_trips['distance_km'] = pd.to_numeric(segment_trips['distance_km'], errors='coerce')
    segment_trips['request_failed'] = pd.to_numeric(segment_trips['request_failed'], errors='coerce')

    # One profile row per customer, using request history in the supplied trips table.
    customer_profile = segment_trips.groupby('customer_id', as_index=False).agg(
        request_count=('trip_id', 'count'),
        failure_rate=('request_failed', 'mean'),
        mean_fare_egp=('est_fare', 'mean'),
        mean_distance_km=('distance_km', 'mean'),
    )
    profile_features = ['request_count', 'failure_rate', 'mean_fare_egp', 'mean_distance_km']
    profile_matrix = customer_profile[profile_features].replace([np.inf, -np.inf], np.nan)
    profile_matrix = profile_matrix.fillna(profile_matrix.median()).to_numpy(dtype=float)
    scaler = StandardScaler()
    profile_scaled = scaler.fit_transform(profile_matrix)

    # Select the highest-silhouette k among solutions that meet the assignment's
    # required 2%-80% customer share for every cluster.
    candidate_diagnostics = []
    for k in SEGMENT_KS:
        candidate = KMeans(n_clusters=k, n_init=20, random_state=SEGMENT_SEED)
        candidate_labels = candidate.fit_predict(profile_scaled)
        counts = np.bincount(candidate_labels, minlength=k)
        shares = counts / len(customer_profile)
        candidate_diagnostics.append({
            'k': k,
            'silhouette': float(silhouette_score(profile_scaled, candidate_labels)),
            'min_cluster_share': float(shares.min()),
            'max_cluster_share': float(shares.max()),
            'valid_size_constraints': bool((shares >= 0.02).all() and (shares <= 0.80).all()),
            'labels': candidate_labels,
            'model': candidate,
        })
    valid_candidates = [d for d in candidate_diagnostics if d['valid_size_constraints']]
    if not valid_candidates:
        raise RuntimeError('No k from 2 to 10 met the required 2%-80% cluster-size bounds.')
    selected = max(valid_candidates, key=lambda d: (d['silhouette'], -d['k']))
    selected_k = selected['k']
    segment_labels = selected['labels']
    customer_profile['cluster'] = segment_labels.astype(int)

    # Compare five fresh initializations with the selected solution; exclude
    # SEGMENT_SEED so the selected fit is not counted as a perfect self-match.
    stability_ari = []
    for seed in SEGMENT_SEEDS:
        rerun = KMeans(n_clusters=selected_k, n_init=20, random_state=seed)
        rerun_labels = rerun.fit_predict(profile_scaled)
        stability_ari.append(float(adjusted_rand_score(segment_labels, rerun_labels)))
    mean_stability_ari = float(np.mean(stability_ari))

    # Persist the exact required customer_id,cluster artifact.
    segments_output = customer_profile[['customer_id', 'cluster']].copy()
    segments_output['cluster'] = segments_output['cluster'].astype(int)
    segments_output.to_csv(segments_path, index=False)

    # Describe each group using original (unscaled) units and its measured size.
    cluster_profile = customer_profile.groupby('cluster').agg(
        customers=('customer_id', 'size'),
        request_count=('request_count', 'mean'),
        failure_rate=('failure_rate', 'mean'),
        mean_fare_egp=('mean_fare_egp', 'mean'),
        mean_distance_km=('mean_distance_km', 'mean'),
    ).sort_index()
    cluster_names = {}
    for cluster_id, row in cluster_profile.iterrows():
        if row['failure_rate'] >= 0.40:
            name = 'high-failure riders'
        elif row['request_count'] >= 8:
            name = 'frequent riders'
        elif row['mean_distance_km'] >= 14 and row['mean_fare_egp'] >= 130:
            name = 'long-distance premium riders'
        else:
            name = 'occasional lower-failure riders'
        cluster_names[str(int(cluster_id))] = (
            f"Cluster {int(cluster_id)}, {name}: {int(row['customers']):,} customers "
            f"({row['customers'] / len(customer_profile):.1%}); average "
            f"{row['request_count']:.2f} requests, failure rate "
            f"{row['failure_rate']:.1%}, fare EGP {row['mean_fare_egp']:.1f}, "
            f"distance {row['mean_distance_km']:.1f} km."
        )

    print(f'Customer profiles: {len(customer_profile):,}; features={profile_features}; '
          f'scaler=StandardScaler; selected k={selected_k}; '
          f'silhouette={selected["silhouette"]:.4f}.')
    print('Candidate silhouette and cluster shares:')
    for diag in candidate_diagnostics:
        print(f"  k={diag['k']}: silhouette={diag['silhouette']:.4f}, "
              f"cluster share range={diag['min_cluster_share']:.1%}-"
              f"{diag['max_cluster_share']:.1%}, "
              f"size constraints={'pass' if diag['valid_size_constraints'] else 'fail'}")
    print(f'Stability: mean ARI across seeds {SEGMENT_SEEDS} = {mean_stability_ari:.4f}; '
          f'individual ARIs={np.round(stability_ari, 4).tolist()}')
    print('Customer profile by cluster:\n', cluster_profile.round(3).to_string())
    print('Interpretations:')
    for sentence in cluster_names.values():
        print('-', sentence)
    print('Wrote segments.csv with one integer cluster per customer.')

    # Update only the Task 4 fields in results.json, preserving other task results.
    result_path = Path(results_path)
    template_path = Path('results_template.json')
    results = json.loads((result_path if result_path.exists() else template_path).read_text(encoding='utf-8'))
    results['segmentation'] = {
        'method': 'kmeans',
        'k': int(selected_k),
        'features': profile_features,
        'scaled': True,
        'silhouette': float(selected['silhouette']),
        'stability_ari': mean_stability_ari,
        'stability_method': f'mean ARI between selected labels and KMeans reruns for seeds {SEGMENT_SEEDS}',
        'candidate_diagnostics': [
            {key: value for key, value in diag.items() if key != 'labels' and key != 'model'}
            for diag in candidate_diagnostics
        ],
        'cluster_sizes': {str(int(k)): int(v) for k, v in customer_profile.cluster.value_counts().sort_index().items()},
        'unit_repair': 'Shared repair function applied; trips.csv ends 2026-09-01, before the 2026-09-02 switch, so no est_fare values changed.',
    }
    results['segment_interpretations'] = cluster_names
    result_path.write_text(json.dumps(results, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    return {'customer_profile': customer_profile, 'cluster_profile': cluster_profile, 'segments': segments_output, 'selected_k': selected_k, 'silhouette': float(selected['silhouette']), 'stability_ari': mean_stability_ari, 'interpretations': cluster_names}
