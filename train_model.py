"""Train and evaluate a Random Forest using URL-derived features only."""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlsplit

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GroupShuffleSplit

from feature_extraction import FEATURE_COLUMNS, extract_features, normalize_url


PROJECT_DIR = Path(__file__).resolve().parent
DATASET_PATH = PROJECT_DIR / "dataset" / "PhiUSIIL_Phishing_URL_Dataset.csv"
MODEL_DIR = PROJECT_DIR / "models"
MODEL_PATH = MODEL_DIR / "phishing_model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"
CONFUSION_MATRIX_PATH = MODEL_DIR / "confusion_matrix.png"
FEATURE_IMPORTANCE_PATH = MODEL_DIR / "feature_importance.png"
RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_dataset(dataset_path: Path) -> tuple[pd.Series, pd.Series, dict[str, int]]:
    """Load required source columns, validate labels, and remove duplicate URLs."""
    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}\n"
            "Download the UCI PhiUSIIL dataset and place "
            "'PhiUSIIL_Phishing_URL_Dataset.csv' in the dataset folder. "
            "See dataset/README.md for instructions."
        )

    data = pd.read_csv(dataset_path, usecols=["URL", "label"])
    data = data.rename(columns={"label": "Label"})
    original_rows = len(data)
    data = data.dropna(subset=["URL", "Label"]).copy()
    data["URL"] = data["URL"].astype(str).str.strip()
    data = data[data["URL"] != ""]
    rows_after_cleaning = len(data)

    try:
        data["Label"] = pd.to_numeric(data["Label"], errors="raise").astype(int)
    except (TypeError, ValueError) as error:
        raise ValueError("The dataset's Label column must contain numeric labels 0 and 1.") from error

    unexpected_labels = sorted(set(data["Label"].unique()) - {0, 1})
    if unexpected_labels:
        raise ValueError(f"Unsupported labels {unexpected_labels}; expected UCI labels 0 and 1.")

    before_deduplication = len(data)
    data = data.drop_duplicates(subset=["URL"], keep="first")
    stats = {
        "input_rows": original_rows,
        "rows_missing_url_or_label": original_rows - rows_after_cleaning,
        "duplicate_urls_removed": before_deduplication - len(data),
        "rows_used": len(data),
    }
    if data["Label"].nunique() != 2:
        raise ValueError("The dataset must contain both phishing (0) and legitimate (1) labels.")

    return data["URL"], data["Label"], stats


def extract_dataset_features(urls: pd.Series) -> pd.DataFrame:
    """Extract exactly the inference-time URL features for each training row."""
    rows: list[dict[str, int]] = []
    for row_number, url in enumerate(urls, start=1):
        try:
            rows.append(extract_features(url))
        except ValueError as error:
            raise ValueError(
                f"Could not extract features from dataset row {row_number}: {error}"
            ) from error
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)


def save_confusion_matrix(y_true: pd.Series, y_pred: pd.Series) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    figure, axis = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Phishing", "Legitimate"],
        yticklabels=["Phishing", "Legitimate"],
        ax=axis,
    )
    axis.set_xlabel("Predicted label")
    axis.set_ylabel("True label")
    axis.set_title("Confusion Matrix")
    figure.tight_layout()
    figure.savefig(CONFUSION_MATRIX_PATH, dpi=160)
    plt.close(figure)


def save_feature_importance(model: RandomForestClassifier) -> None:
    importance = pd.Series(model.feature_importances_, index=FEATURE_COLUMNS)
    importance = importance.sort_values().tail(15)
    figure, axis = plt.subplots(figsize=(8, 6))
    importance.plot.barh(ax=axis, color="#14b8a6")
    axis.set_title("Top URL Feature Importances")
    axis.set_xlabel("Mean decrease in impurity")
    figure.tight_layout()
    figure.savefig(FEATURE_IMPORTANCE_PATH, dpi=160)
    plt.close(figure)


def main() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    urls, labels, dataset_stats = load_dataset(DATASET_PATH)

    print(f"Loaded {len(urls):,} unique URLs. Extracting URL-only features...")
    features = extract_dataset_features(urls)
    hostnames = [
        (urlsplit(normalize_url(url)).hostname or "").lower()
        for url in urls
    ]
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    train_indices, test_indices = next(splitter.split(features, labels, groups=hostnames))
    x_train = features.iloc[train_indices]
    x_test = features.iloc[test_indices]
    y_train = labels.iloc[train_indices]
    y_test = labels.iloc[test_indices]
    train_hosts = {hostnames[index] for index in train_indices}
    test_hosts = {hostnames[index] for index in test_indices}

    model = RandomForestClassifier(
        n_estimators=150,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    print(f"Training Random Forest on {len(x_train):,} URLs...")
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    metrics = {
        "dataset": "UCI PhiUSIIL Phishing URL Dataset",
        "source": "https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset",
        "target_labels": {"0": "phishing", "1": "legitimate"},
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "split_strategy": "GroupShuffleSplit by normalized hostname",
        "dataset_rows": dataset_stats,
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "train_host_count": len(train_hosts),
        "test_host_count": len(test_hosts),
        "train_test_host_overlap": len(train_hosts & test_hosts),
        "feature_count": len(FEATURE_COLUMNS),
        "features": list(FEATURE_COLUMNS),
        "class_distribution": {
            "phishing": int((labels == 0).sum()),
            "legitimate": int((labels == 1).sum()),
        },
        "evaluation": {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "precision_phishing": float(precision_score(y_test, predictions, pos_label=0)),
            "recall_phishing": float(recall_score(y_test, predictions, pos_label=0)),
            "f1_phishing": float(f1_score(y_test, predictions, pos_label=0)),
            "classification_report": classification_report(
                y_test,
                predictions,
                labels=[0, 1],
                target_names=["phishing", "legitimate"],
                output_dict=True,
                zero_division=0,
            ),
            "confusion_matrix": confusion_matrix(y_test, predictions, labels=[0, 1]).tolist(),
        },
    }
    joblib.dump(
        {
            "model": model,
            "feature_names": list(FEATURE_COLUMNS),
            "label_names": {0: "phishing", 1: "legitimate"},
        },
        MODEL_PATH,
    )
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_confusion_matrix(y_test, predictions)
    save_feature_importance(model)

    evaluation = metrics["evaluation"]
    print("\nEvaluation on the held-out test set")
    print(f"Accuracy:           {evaluation['accuracy']:.4f}")
    print(f"Phishing precision: {evaluation['precision_phishing']:.4f}")
    print(f"Phishing recall:    {evaluation['recall_phishing']:.4f}")
    print(f"Phishing F1-score:  {evaluation['f1_phishing']:.4f}")
    print("Confusion matrix (rows=true, columns=predicted; phishing, legitimate):")
    print(evaluation["confusion_matrix"])
    print(f"\nSaved model and evaluation files to {MODEL_DIR}")


if __name__ == "__main__":
    main()
