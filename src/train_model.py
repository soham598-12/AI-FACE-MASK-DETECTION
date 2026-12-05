"""Training and evaluation script for the AI Mask Detection System prototype model.

Loads images from `dataset/with_mask` and `dataset/without_mask`, extracts
computer-vision features via `src.features.extract_face_features`, trains a
scikit-learn Pipeline (StandardScaler + RandomForestClassifier), evaluates it
on a held-out test split and 5-fold cross-validation, and exports both the
trained model (`models/mask_detector.pkl`) and real evaluation metrics
(`models/model_metadata.json`).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
import cv2
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import FEATURE_NAMES, IMAGE_SIZE, extract_face_features

VALID_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

CLASS_LABELS = {
    0: "No Mask",
    1: "Mask Detected",
}


def load_dataset(dataset_dir: Path) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Load images from `with_mask` and `without_mask` and extract features."""
    class_dirs = {
        1: dataset_dir / "with_mask",
        0: dataset_dir / "without_mask",
    }

    features_list: list[np.ndarray] = []
    labels_list: list[int] = []
    counts = {"with_mask": 0, "without_mask": 0}

    for label, folder in class_dirs.items():
        if not folder.exists():
            raise FileNotFoundError(f"Missing dataset folder: {folder}")

        image_paths = sorted(
            p for p in folder.iterdir() if p.suffix.lower() in VALID_EXTENSIONS
        )
        for path in image_paths:
            bgr = cv2.imread(str(path))
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            feat = extract_face_features(rgb)
            features_list.append(feat)
            labels_list.append(label)
            if label == 1:
                counts["with_mask"] += 1
            else:
                counts["without_mask"] += 1

    if counts["with_mask"] == 0 or counts["without_mask"] == 0:
        raise ValueError(
            f"Both dataset classes must be non-empty. Found counts: {counts}"
        )

    X = np.vstack(features_list)
    y = np.array(labels_list, dtype=np.int64)
    return X, y, counts


def train_and_save_model(
    dataset_dir: Path,
    model_path: Path,
    metadata_path: Path,
) -> dict:
    """Train the mask classifier, evaluate on test split, and persist artifacts."""
    X, y, counts = load_dataset(dataset_dir)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=12,
                    min_samples_leaf=2,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="accuracy")

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
    clf: RandomForestClassifier = pipeline.named_steps["classifier"]
    importances = [
        {"feature": name, "importance": round(float(imp), 4)}
        for name, imp in sorted(
            zip(FEATURE_NAMES, clf.feature_importances_),
            key=lambda item: item[1],
            reverse=True,
        )
    ]

    metadata = {
        "model_name": "RandomForest Face Mask Classifier (Prototype)",
        "architecture": "YuNet Face Detector + 36-Feature CV Extractor + StandardScaler + RandomForestClassifier (200 trees)",
        "input_roi_size": list(IMAGE_SIZE),
        "num_features": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "class_labels": {str(k): v for k, v in CLASS_LABELS.items()},
        "dataset": {
            "with_mask_samples": counts["with_mask"],
            "without_mask_samples": counts["without_mask"],
            "total_samples": int(len(y)),
            "train_samples": int(len(y_train)),
            "test_samples": int(len(y_test)),
        },
        "metrics": {
            "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "test_precision": round(float(precision_score(y_test, y_pred)), 4),
            "test_recall": round(float(recall_score(y_test, y_pred)), 4),
            "test_f1": round(float(f1_score(y_test, y_pred)), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "cv_mean_accuracy": round(float(np.mean(cv_scores)), 4),
            "cv_std_accuracy": round(float(np.std(cv_scores)), 4),
            "confusion_matrix": cm.tolist(),
        },
        "top_features": importances[:10],
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("Training complete.")
    print(f"Dataset counts: {counts}")
    print(f"5-fold CV accuracy: {metadata['metrics']['cv_mean_accuracy']:.4f} +/- {metadata['metrics']['cv_std_accuracy']:.4f}")
    print(f"Test accuracy: {metadata['metrics']['test_accuracy']:.4f}")
    print(classification_report(y_test, y_pred, target_names=[CLASS_LABELS[0], CLASS_LABELS[1]]))
    return metadata


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent
    train_and_save_model(
        dataset_dir=project_root / "dataset",
        model_path=project_root / "models" / "mask_detector.pkl",
        metadata_path=project_root / "models" / "model_metadata.json",
    )
