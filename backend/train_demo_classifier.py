"""Train and evaluate VerifAI's demo-image classifier.

The held-out score only measures the generated illustration dataset and must
not be presented as real-world deepfake detection accuracy.
"""

import csv
import json
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "frontend" / "assets" / "samples"
MANIFEST = SAMPLES / "demo_manifest.csv"
MODEL_PATH = ROOT / "backend" / "weights" / "verifai_demo_hog_svm.joblib"
METRICS_PATH = ROOT / "backend" / "weights" / "verifai_demo_metrics.json"
SEED = 42


def make_hog():
    return cv2.HOGDescriptor((256, 256), (32, 32), (16, 16), (16, 16), 9)


def extract_features(hog, image_path):
    with Image.open(image_path) as source:
        image = np.asarray(source.convert("RGB"))
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    gray = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
    return hog.compute(gray).reshape(-1)


def build_classifier():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(C=1.0, kernel="linear", probability=True, class_weight="balanced", random_state=SEED)),
    ])


def main():
    with MANIFEST.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    special_samples = {
        "authentic_portrait_1.jpg": "REAL",
        "authentic_id_photo_2.jpg": "REAL",
        "deepfake_faceswap_1.jpg": "FAKE",
        "synthetic_diffusion_1.jpg": "FAKE",
    }
    for filename, label in special_samples.items():
        if (SAMPLES / filename).is_file():
            rows.append({"filename": filename, "label": label, "source": "hand-authored_smoke_sample"})
    hog = make_hog()
    x = np.stack([extract_features(hog, SAMPLES / row["filename"]) for row in rows])
    y = np.asarray([row["label"] for row in rows])
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=SEED, stratify=y
    )

    evaluation_model = build_classifier().fit(x_train, y_train)
    t0 = time.perf_counter()
    prediction = evaluation_model.predict(x_test)
    probabilities = evaluation_model.predict_proba(x_test)
    avg_latency_ms = round(((time.perf_counter() - t0) * 1000.0) / max(1, len(x_test)), 2)
    fake_index = list(evaluation_model.classes_).index("FAKE")
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, prediction, labels=["FAKE"], zero_division=0
    )
    matrix = confusion_matrix(y_test, prediction, labels=["REAL", "FAKE"])
    metrics = {
        "accuracy": float(accuracy_score(y_test, prediction)),
        "precision": float(precision[0]),
        "recall": float(recall[0]),
        "f1_score": float(f1[0]),
        "auc_roc": float(roc_auc_score(y_test == "FAKE", probabilities[:, fake_index])),
        "specificity": float(matrix[0, 0] / max(1, matrix[0].sum())),
        "inference_latency_ms": avg_latency_ms,
        "confusion_matrix": {
            "true_real": int(matrix[0, 0]), "false_fake": int(matrix[0, 1]),
            "false_real": int(matrix[1, 0]), "true_fake": int(matrix[1, 1]),
            "total_samples": int(matrix.sum()),
        },
        "evaluation_scope": "held-out split of generated stylized demo illustrations only",
        "evaluation_samples": int(len(y_test)),
        "training_samples": int(len(y_train)),
        "dataset_samples": int(len(y)),
        "split": "80/20 stratified; random_state=42",
        "feature_extractor": "OpenCV HOG (256x256 grayscale)",
        "classifier": "linear SVM with probability calibration",
    }

    # Refit on all labeled demo images for the app's bundled demo classifier.
    final_model = build_classifier().fit(x, y)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"classifier": final_model, "metrics": metrics}, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Saved demo classifier: {MODEL_PATH}")


if __name__ == "__main__":
    main()
