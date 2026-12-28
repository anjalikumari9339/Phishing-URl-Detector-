"""Train, compare, evaluate, and persist phishing URL detection models.

Usage:
    python train.py
    python train.py --data data/urls.csv --model-out models/phishing_model.joblib
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from features import FEATURE_NAMES, URLFeatureExtractor, URLNormalizer, get_registrable_domain

DEFAULT_DATA_PATH = Path("data/urls.csv")
DEFAULT_MODEL_PATH = Path("models/phishing_model.joblib")
DEFAULT_METRICS_PATH = Path("models/metrics.json")


def load_dataset(data_path: Path) -> Tuple[List[str], np.ndarray]:
    """Load, validate, and deduplicate a CSV dataset with 'url' and 'label' columns."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    df = pd.read_csv(data_path)
    required_cols = {"url", "label"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Dataset must contain columns {sorted(required_cols)}; found {list(df.columns)}")

    df = df[["url", "label"]].dropna().copy()
    df["url"] = df["url"].astype(str).str.strip()
    df = df[df["url"] != ""]
    df["label"] = df["label"].astype(int)

    if not set(df["label"].unique()).issubset({0, 1}):
        raise ValueError("Column 'label' must contain binary values (0 = safe, 1 = phishing)")

    df = df.drop_duplicates(subset=["url"], keep="first").reset_index(drop=True)
    if len(df) < 20 or df["label"].nunique() < 2:
        raise ValueError("Dataset must contain at least 20 unique URLs across both classes")

    return df["url"].tolist(), df["label"].to_numpy(dtype=int)


def build_candidate_pipelines(random_state: int = 42) -> Dict[str, Pipeline]:
    """Build candidate scikit-learn pipelines for comparison."""
    hybrid_features = FeatureUnion([
        (
            "lexical",
            Pipeline([
                ("extract", URLFeatureExtractor()),
                ("scale", StandardScaler()),
            ]),
        ),
        (
            "char_tfidf",
            Pipeline([
                ("normalize", URLNormalizer()),
                (
                    "tfidf",
                    TfidfVectorizer(
                        analyzer="char_wb",
                        ngram_range=(3, 5),
                        max_features=3000,
                        sublinear_tf=True,
                        min_df=2,
                    ),
                ),
            ]),
        ),
    ])

    return {
        "logistic_regression_hybrid": Pipeline([
            ("features", hybrid_features),
            ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
        ]),
        "random_forest_lexical": Pipeline([
            ("extract", URLFeatureExtractor()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=250,
                    max_depth=None,
                    min_samples_split=3,
                    class_weight="balanced",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]),
        "gradient_boosting_lexical": Pipeline([
            ("extract", URLFeatureExtractor()),
            (
                "clf",
                GradientBoostingClassifier(
                    n_estimators=150,
                    learning_rate=0.08,
                    max_depth=3,
                    random_state=random_state,
                ),
            ),
        ]),
    }


def _extract_top_lexical_features(model_name: str, pipeline: Pipeline, limit: int = 12) -> List[Dict[str, Any]]:
    """Return top lexical feature importances or weights for interpretability."""
    clf = pipeline.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        values = clf.feature_importances_
        pairs = [
            {"feature": name, "importance": round(float(val), 4)}
            for name, val in zip(FEATURE_NAMES, values)
        ]
        pairs.sort(key=lambda item: item["importance"], reverse=True)
        return pairs[:limit]

    if hasattr(clf, "coef_") and model_name == "logistic_regression_hybrid":
        coefs = clf.coef_[0][: len(FEATURE_NAMES)]
        pairs = [
            {"feature": name, "weight": round(float(val), 4)}
            for name, val in zip(FEATURE_NAMES, coefs)
        ]
        pairs.sort(key=lambda item: abs(item["weight"]), reverse=True)
        return pairs[:limit]

    return []


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> Dict[str, Any]:
    """Compute standard binary classification metrics."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "confusion_matrix": {
            "true_negative": int(cm[0][0]),
            "false_positive": int(cm[0][1]),
            "false_negative": int(cm[1][0]),
            "true_positive": int(cm[1][1]),
        },
        "classification_report": classification_report(
            y_true,
            y_pred,
            target_names=["Safe", "Phishing"],
            output_dict=True,
            zero_division=0,
        ),
    }


def train_and_evaluate(
    data_path: Path = DEFAULT_DATA_PATH,
    model_out: Path = DEFAULT_MODEL_PATH,
    metrics_out: Path = DEFAULT_METRICS_PATH,
    test_size: float = 0.2,
    random_state: int = 42,
    cv_folds: int = 5,
) -> Dict[str, Any]:
    """Run full training, CV comparison, holdout evaluation, and artifact saving."""
    urls, labels = load_dataset(data_path)

    X_train, X_test, y_train, y_test = train_test_split(
        urls,
        labels,
        test_size=test_size,
        stratify=labels,
        random_state=random_state,
    )

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }

    candidates = build_candidate_pipelines(random_state=random_state)
    cv_summary: Dict[str, Dict[str, float]] = {}
    group_cv_summary: Dict[str, Dict[str, float]] = {}
    groups = [get_registrable_domain(u) or f"__no_host__:{i}" for i, u in enumerate(urls)]
    group_cv = StratifiedGroupKFold(n_splits=cv_folds)

    for name, pipeline in candidates.items():
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
        )
        cv_summary[name] = {
            f"{metric}_mean": round(float(np.mean(scores[f"test_{metric}"])), 4)
            for metric in scoring
        }
        cv_summary[name].update({
            f"{metric}_std": round(float(np.std(scores[f"test_{metric}"])), 4)
            for metric in scoring
        })

        g_scores = cross_validate(
            pipeline,
            urls,
            labels,
            groups=groups,
            cv=group_cv,
            scoring=scoring,
            n_jobs=-1,
        )
        group_cv_summary[name] = {
            f"{metric}_mean": round(float(np.mean(g_scores[f"test_{metric}"])), 4)
            for metric in scoring
        }
        group_cv_summary[name].update({
            f"{metric}_std": round(float(np.std(g_scores[f"test_{metric}"])), 4)
            for metric in scoring
        })

    # Select best model by domain-grouped CV F1, tie-broken by standard CV F1 and ROC-AUC.
    best_name = max(
        cv_summary,
        key=lambda k: (
            group_cv_summary[k]["f1_mean"],
            cv_summary[k]["f1_mean"],
            group_cv_summary[k]["roc_auc_mean"],
        ),
    )
    best_pipeline = candidates[best_name]
    best_pipeline.fit(X_train, y_train)

    y_pred = best_pipeline.predict(X_test)
    y_proba = best_pipeline.predict_proba(X_test)[:, 1]
    test_metrics = evaluate_predictions(y_test, y_pred, y_proba)
    top_features = _extract_top_lexical_features(best_name, best_pipeline)

    trained_at = datetime.now(timezone.utc).isoformat()
    safe_count = int(np.sum(labels == 0))
    phishing_count = int(np.sum(labels == 1))

    metrics_payload: Dict[str, Any] = {
        "selected_model": best_name,
        "trained_at": trained_at,
        "dataset": {
            "path": str(data_path),
            "total_urls": len(urls),
            "safe_urls": safe_count,
            "phishing_urls": phishing_count,
            "unique_domains": len(set(groups)),
            "train_size": len(X_train),
            "test_size": len(X_test),
        },
        "cv_folds": cv_folds,
        "model_comparison_cv": cv_summary,
        "model_comparison_group_cv": group_cv_summary,
        "test_metrics": test_metrics,
        "feature_count": len(FEATURE_NAMES),
        "top_lexical_features": top_features,
    }

    model_bundle: Dict[str, Any] = {
        "pipeline": best_pipeline,
        "model_name": best_name,
        "feature_names": list(FEATURE_NAMES),
        "threshold": 0.5,
        "trained_at": trained_at,
        "dataset_size": len(urls),
        "test_metrics": {
            k: test_metrics[k] for k in ("accuracy", "precision", "recall", "f1", "roc_auc")
        },
    }

    model_out.parent.mkdir(parents=True, exist_ok=True)
    metrics_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_bundle, model_out)
    metrics_out.write_text(json.dumps(metrics_payload, indent=2) + "\n", encoding="utf-8")

    return metrics_payload


def _print_summary(metrics: Dict[str, Any]) -> None:
    ds = metrics["dataset"]
    print(
        f"Dataset: {ds['total_urls']} unique URLs "
        f"({ds['safe_urls']} safe, {ds['phishing_urls']} phishing, "
        f"{ds.get('unique_domains', 'N/A')} unique domains)"
    )
    print(f"Split: {ds['train_size']} train / {ds['test_size']} test ({metrics['cv_folds']}-fold CV)")

    for title, table in (
        ("Cross-Validation Model Comparison (Stratified URL Split):", metrics["model_comparison_cv"]),
        ("Domain-Grouped Cross-Validation (Leakage-Resistant):", metrics.get("model_comparison_group_cv", {})),
    ):
        if not table:
            continue
        print(f"\n{title}")
        print(f"{'Model':<30} {'Acc':>8} {'Prec':>8} {'Recall':>8} {'F1':>8} {'AUC':>8}")
        print("-" * 74)
        for name, row in table.items():
            marker = " *" if name == metrics["selected_model"] else ""
            print(
                f"{name + marker:<30} "
                f"{row['accuracy_mean']:>8.4f} "
                f"{row['precision_mean']:>8.4f} "
                f"{row['recall_mean']:>8.4f} "
                f"{row['f1_mean']:>8.4f} "
                f"{row['roc_auc_mean']:>8.4f}"
            )

    tm = metrics["test_metrics"]
    cm = tm["confusion_matrix"]
    print(f"\nSelected Model: {metrics['selected_model']}")
    print(
        f"Holdout Test Metrics -> Accuracy: {tm['accuracy']:.4f}, "
        f"Precision: {tm['precision']:.4f}, Recall: {tm['recall']:.4f}, "
        f"F1: {tm['f1']:.4f}, ROC-AUC: {tm['roc_auc']:.4f}"
    )
    print(
        f"Confusion Matrix -> TN: {cm['true_negative']}, FP: {cm['false_positive']}, "
        f"FN: {cm['false_negative']}, TP: {cm['true_positive']}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate phishing URL detection models.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to CSV dataset (url,label)")
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_PATH, help="Output path for saved model")
    parser.add_argument("--metrics-out", type=Path, default=DEFAULT_METRICS_PATH, help="Output path for metrics JSON")
    parser.add_argument("--test-size", type=float, default=0.2, help="Holdout test split fraction")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed for reproducibility")
    args = parser.parse_args()

    metrics = train_and_evaluate(
        data_path=args.data,
        model_out=args.model_out,
        metrics_out=args.metrics_out,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    _print_summary(metrics)
    print(f"\nSaved model to {args.model_out}")
    print(f"Saved metrics to {args.metrics_out}")


if __name__ == "__main__":
    main()
