# Local-k kNN - Research Task

**Reference.** Li, J., Xu, H. & Zhang, S. (2026). *Adaptive kNN graph model.* Nature Communications, 17, 7491. https://doi.org/10.1038/s41467-026-74296-2

**The CairoGo Local-k task is a simplified teaching adaptation inspired by that paper. It is NOT a reproduction of the full algorithm.**

## Idea
A normal kNN (for example `sklearn.neighbors.KNeighborsClassifier`) uses ONE global k for every query and searches the neighbours at prediction time.
But some regions of the feature space are clean (a small k is best) and others are noisy (a large k averages the noise out).

| | Traditional kNN | The paper | This course task |
|---|---|---|---|
| k | one global k | learned per training sample (sparse kernel self-representation, l1 penalty) | chosen per training point from a small grid |
| Prediction | search neighbours and vote at query time | search a graph (HNSW) and read a precomputed decision | average the stored consensus of the nearest training points |
| Machinery | none | kernel / sparse optimisation, HNSW index, pre-computed voting | none: simple and from scratch |

## What you build
1. For every training point *i*, choose its own `k_i` from a small grid, using **leave-one-out error measured over the point's local neighbourhood** (never its own label).
2. Store for each point a **consensus label**: `(2*y_i + sum of its k_i neighbours' labels) / (2 + k_i)`.
3. For a new point, answer with the average consensus of its `r = 3` nearest training points.

**Out of scope:** the sparse self-representation / kernel machinery and the HNSW graph of the full paper.

## Your evaluation must include
- k grid and all tuning done on training data only (inner split); never touch the holdout for choices.
- At least 5 forward-in-time resamples; report mean +/- std of (cost of Local-k - cost of best fixed k). Cost = (4*FN + FP)/n at threshold 0.2.
- Mean `k_i` by pickup zone type, and your explanation of what you see.
- Three trips where Local-k is clearly wrong and why.
- A one-sentence claim: "improves", "no difference" or "worse" - which must follow from your numbers (rule: more than 2 std).
- For each of the three failure cases, one sentence saying why (`local_k.failure_reasons`).
Put all of it in `results.json -> local_k` (see RESULTS_SCHEMA).

**Goal:** implement a research-inspired idea, evaluate it honestly, and report what your numbers support.
