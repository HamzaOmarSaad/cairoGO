"""Train review classifiers and record five reproducible model disagreements.

The shared review text stays in the course data folder. Only review IDs,
predicted labels, and short explanations are written to results.json/notebook.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


EXAMPLES = [
    {
        "review_id": "4dd8d3086e",
        "why": (
            "Naive Bayes latches onto dish-name words and isolated positive terms; "
            "SVM gives more weight to explicit overall disappointment."
        ),
    },
    {
        "review_id": "a214daaeb0",
        "why": (
            "Naive Bayes notices freshness and fries vocabulary; SVM gives stronger "
            "weight to repeated soggy, greasy, and just-okay cues."
        ),
    },
    {
        "review_id": "9cd880edeb",
        "why": (
            "Naive Bayes leans on favorable food comments, whereas SVM weighs repeated "
            "service delays and the staff's failure to apologize more heavily."
        ),
    },
    {
        "review_id": "6c26ee6d01",
        "why": (
            "Naive Bayes is distracted by a positive cleanliness phrase, while SVM "
            "emphasizes repeated direct descriptions of an unclean restaurant."
        ),
    },
    {
        "review_id": "7cb400f55e",
        "why": (
            "Naive Bayes emphasizes dish names and a favorable flavor mention; SVM "
            "notices the lukewarm assessment and downgrades the review slightly."
        ),
    },
]


def _find_reviews_dir(reviews_dir: str | Path | None = None) -> Path:
    if reviews_dir is not None:
        path = Path(reviews_dir)
        if (path / "reviews_labelled.csv").is_file():
            return path
        raise FileNotFoundError(f"No reviews_labelled.csv in {path}")

    env_dir = os.environ.get("CAIROGO_REVIEWS_DIR")
    root = Path(__file__).resolve().parents[1]
    candidates = [
        Path(env_dir) if env_dir else None,
        Path("reviews"),
        root / "reviews",
        root / "CairoGo_common" / "CairoGo_common" / "reviews",
        root.parent.parent
        / "Student_1_common_and_Foundations_V4"
        / "CairoGo_common"
        / "CairoGo_common"
        / "reviews",
    ]
    for candidate in candidates:
        if candidate is not None and (candidate / "reviews_labelled.csv").is_file():
            return candidate
    raise FileNotFoundError(
        "Could not find the shared reviews folder. Place it at ./reviews or "
        "set CAIROGO_REVIEWS_DIR to the folder containing reviews_labelled.csv."
    )


def _classifier_pipelines() -> tuple[Pipeline, Pipeline]:
    def vectorizer() -> TfidfVectorizer:
        return TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=80_000,
            sublinear_tf=True,
            strip_accents="unicode",
        )

    nb = Pipeline(
        [
            ("tfidf", vectorizer()),
            ("classifier", MultinomialNB(alpha=0.5)),
        ]
    )
    svm = Pipeline(
        [
            ("tfidf", vectorizer()),
            ("classifier", LinearSVC(C=1.0, dual=True, max_iter=5000, random_state=42)),
        ]
    )
    return nb, svm


def run_review_disagreement_experiment(
    reviews_dir: str | Path | None = None,
    results_path: str | Path = "results.json",
) -> dict:
    """Fit both models on labelled reviews and validate examples on unlabeled ones."""
    data_dir = _find_reviews_dir(reviews_dir)
    labelled = pd.read_csv(data_dir / "reviews_labelled.csv")
    unlabeled = pd.read_csv(data_dir / "reviews_unlabeled.csv")
    required_labelled = {"review_id", "text", "rating_label"}
    required_unlabeled = {"review_id", "text"}
    if not required_labelled.issubset(labelled.columns):
        raise ValueError(f"Labelled reviews need columns {sorted(required_labelled)}")
    if not required_unlabeled.issubset(unlabeled.columns):
        raise ValueError(f"Unlabeled reviews need columns {sorted(required_unlabeled)}")
    if labelled[list(required_labelled)].isna().any().any():
        raise ValueError("Labelled reviews contain missing IDs, text, or labels.")
    if unlabeled[list(required_unlabeled)].isna().any().any():
        raise ValueError("Unlabeled reviews contain missing IDs or text.")

    labelled["review_id"] = labelled["review_id"].astype(str)
    unlabeled["review_id"] = unlabeled["review_id"].astype(str)
    if labelled["review_id"].duplicated().any() or unlabeled["review_id"].duplicated().any():
        raise ValueError("Review IDs must be unique within each review file.")
    overlap = set(labelled.review_id) & set(unlabeled.review_id)
    if overlap:
        raise ValueError("Training and disagreement review IDs must be disjoint.")

    nb, svm = _classifier_pipelines()
    nb.fit(labelled.text.astype(str), labelled.rating_label.astype(str))
    svm.fit(labelled.text.astype(str), labelled.rating_label.astype(str))
    nb_pred = nb.predict(unlabeled.text.astype(str))
    svm_pred = svm.predict(unlabeled.text.astype(str))
    disagreements = int((nb_pred != svm_pred).sum())

    indexed = unlabeled.set_index("review_id", drop=False)
    records = []
    for example in EXAMPLES:
        review_id = example["review_id"]
        if review_id not in indexed.index:
            raise ValueError(f"Selected disagreement review {review_id} is missing.")
        text = str(indexed.loc[review_id, "text"])
        nb_label = str(nb.predict([text])[0])
        svm_label = str(svm.predict([text])[0])
        if nb_label == svm_label:
            raise ValueError(f"Models no longer disagree on review {review_id}.")
        if len(example["why"].split()) < 8:
            raise ValueError(f"Explanation for {review_id} must contain at least 8 words.")
        records.append(
            {
                "review_id": review_id,
                "nb_pred": nb_label,
                "svm_pred": svm_label,
                "why": example["why"],
            }
        )

    result_path = Path(results_path)
    template_path = Path("results_template.json")
    source_path = result_path if result_path.exists() else template_path
    if not source_path.exists():
        raise FileNotFoundError("Provide results.json or results_template.json.")
    results = json.loads(source_path.read_text(encoding="utf-8"))
    results["review_disagreements"] = records
    result_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    summary = {
        "train_reviews": int(len(labelled)),
        "unlabeled_reviews_scored": int(len(unlabeled)),
        "disagreements": disagreements,
        "disagreement_share": float(disagreements / len(unlabeled)),
        "nb": "TF-IDF (1-2 grams) + MultinomialNB(alpha=0.5)",
        "svm": "TF-IDF (1-2 grams) + LinearSVC(C=1.0)",
        "examples": records,
        "raw_review_text_written": False,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary
