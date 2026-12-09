"""Build, check, and save the Task 4 customer segments."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from .feature_repairs import repair_fare_units


FEATURES = ["request_count", "failure_rate", "mean_fare_egp", "mean_distance_km"]
K_VALUES = range(2, 11)
SELECTION_SEED = 42
STABILITY_SEEDS = [7, 17, 99, 2026, 2718]
N_INIT = 20


def run_customer_segmentation(data_dir="data", results_path="results.json", segments_path="segments.csv"):
    """Create one K-means segment per customer and save Task 4 evidence."""
    data_dir = Path(data_dir)

    # Build one profile row per customer from the supplied trip history.
    trips = pd.read_csv(data_dir / "trips.csv")
    trips = repair_fare_units(trips)
    trips["distance_km"] = pd.to_numeric(trips["distance_km"], errors="coerce")
    trips["request_failed"] = pd.to_numeric(trips["request_failed"], errors="coerce")

    profiles = trips.groupby("customer_id", as_index=False).agg(
        request_count=("trip_id", "count"),
        failure_rate=("request_failed", "mean"),
        mean_fare_egp=("est_fare", "mean"),
        mean_distance_km=("distance_km", "mean"),
    )

    # Scale the four customer features before comparing customers with K-means.
    profile_values = profiles[FEATURES].replace([np.inf, -np.inf], np.nan)
    profile_values = profile_values.fillna(profile_values.median()).to_numpy(dtype=float)
    scaled_profiles = StandardScaler().fit_transform(profile_values)

    # Choose the highest-silhouette k whose clusters each contain 2%-80% of customers.
    candidates = []
    selected = None
    for k in K_VALUES:
        labels = KMeans(n_clusters=k, n_init=N_INIT, random_state=SELECTION_SEED).fit_predict(scaled_profiles)
        silhouette = float(silhouette_score(scaled_profiles, labels))
        shares = np.bincount(labels, minlength=k) / len(profiles)
        valid_sizes = bool((shares >= 0.02).all() and (shares <= 0.80).all())

        candidates.append({
            "k": k,
            "silhouette": silhouette,
            "min_share": float(shares.min()),
            "max_share": float(shares.max()),
            "valid_sizes": valid_sizes,
        })

        if valid_sizes and (selected is None or silhouette > selected["silhouette"]):
            selected = {"k": k, "silhouette": silhouette, "labels": labels}

    if selected is None:
        raise RuntimeError("No k from 2 to 10 met the 2%-80% cluster-size requirement.")

    selected_k = selected["k"]
    profiles["cluster"] = selected["labels"].astype(int)

    # Measure whether five new K-means initializations recover the same groups.
    stability_scores = []
    for seed in STABILITY_SEEDS:
        rerun_labels = KMeans(
            n_clusters=selected_k, n_init=N_INIT, random_state=seed
        ).fit_predict(scaled_profiles)
        stability_scores.append(adjusted_rand_score(selected["labels"], rerun_labels))
    stability_ari = float(np.mean(stability_scores))

    # Save the required customer_id,cluster file.
    segments = profiles[["customer_id", "cluster"]].copy()
    segments["cluster"] = segments["cluster"].astype(int)
    segments.to_csv(segments_path, index=False)

    # Summarize each cluster in the original feature units for interpretation.
    cluster_profiles = profiles.groupby("cluster").agg(
        customers=("customer_id", "size"),
        request_count=("request_count", "mean"),
        failure_rate=("failure_rate", "mean"),
        mean_fare_egp=("mean_fare_egp", "mean"),
        mean_distance_km=("mean_distance_km", "mean"),
    ).sort_index()

    interpretations = {}
    for cluster_id, row in cluster_profiles.iterrows():
        if row["failure_rate"] >= 0.40:
            name = "high-failure riders"
        elif row["request_count"] >= 8:
            name = "frequent riders"
        elif row["mean_distance_km"] >= 14 and row["mean_fare_egp"] >= 130:
            name = "long-distance premium riders"
        else:
            name = "occasional lower-failure riders"

        interpretations[str(int(cluster_id))] = (
            f"Cluster {int(cluster_id)}, {name}: {int(row['customers']):,} customers "
            f"({row['customers'] / len(profiles):.1%}); average "
            f"{row['request_count']:.2f} requests, failure rate "
            f"{row['failure_rate']:.1%}, fare EGP {row['mean_fare_egp']:.1f}, "
            f"distance {row['mean_distance_km']:.1f} km."
        )

    print(f"Customers: {len(profiles):,}; features: {FEATURES}; scaled: yes")
    print(f"Selected k={selected_k}; silhouette={selected['silhouette']:.4f}")
    for candidate in candidates:
        status = "pass" if candidate["valid_sizes"] else "fail"
        print(
            f"  k={candidate['k']}: silhouette={candidate['silhouette']:.4f}; "
            f"cluster shares={candidate['min_share']:.1%}-"
            f"{candidate['max_share']:.1%}; size check={status}"
        )
    print(f"Stability: mean ARI={stability_ari:.4f}; seeds={STABILITY_SEEDS}")
    print("Customer profile by cluster:\n", cluster_profiles.round(3).to_string())
    print("Interpretations:")
    for sentence in interpretations.values():
        print("-", sentence)

    # Update only Task 4 fields, preserving the rest of results.json.
    results_path = Path(results_path)
    template_path = Path("results_template.json")
    source_path = results_path if results_path.exists() else template_path
    results = json.loads(source_path.read_text(encoding="utf-8"))
    results["segmentation"] = {
        "method": "kmeans",
        "k": int(selected_k),
        "features": FEATURES,
        "scaled": True,
        "silhouette": selected["silhouette"],
        "stability_ari": stability_ari,
        "stability_method": (
            f"mean ARI between selected labels and KMeans reruns for seeds {STABILITY_SEEDS}"
        ),
    }
    results["segment_interpretations"] = interpretations
    results_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    return {
        "customer_profile": profiles,
        "cluster_profile": cluster_profiles,
        "segments": segments,
        "selected_k": selected_k,
        "silhouette": selected["silhouette"],
        "stability_ari": stability_ari,
        "interpretations": interpretations,
    }
