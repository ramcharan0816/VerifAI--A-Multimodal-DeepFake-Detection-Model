"""Train and evaluate a face deepfake detector from manifest.csv crops.

Splits are grouped by original source video, so adjacent frames and derived
face-swap clips cannot land on both sides of the evaluation split.
"""

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit
from scipy.optimize import minimize_scalar
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


SEED = 42
LABEL_TO_ID = {"REAL": 0, "FAKE": 1}
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


class FaceCropDataset(Dataset):
    def __init__(self, rows, root: Path, training: bool):
        self.rows = rows
        self.root = root
        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomHorizontalFlip(p=0.5) if training else transforms.Lambda(lambda image: image),
            transforms.ColorJitter(brightness=0.08, contrast=0.08, saturation=0.05) if training else transforms.Lambda(lambda image: image),
            transforms.CenterCrop((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(self.root / row["path"]) as source:
            image = source.convert("RGB")
        return self.transform(image), LABEL_TO_ID[row["label"]]


def load_rows(manifest: Path):
    with manifest.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    required = {"path", "label", "group_id", "dataset"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Manifest must contain columns: {', '.join(sorted(required))}")
    for row in rows:
        row["label"] = row["label"].strip().upper()
        if row["label"] not in LABEL_TO_ID:
            raise ValueError(f"Invalid label {row['label']!r} in manifest")
        if not row["group_id"].strip():
            raise ValueError("Every item needs a source group_id for leakage-resistant splits")
        if not (manifest.parent / row["path"]).is_file():
            raise FileNotFoundError(manifest.parent / row["path"])
    return rows


def split_rows(rows, test_dataset=None):
    groups = np.asarray([row["group_id"] for row in rows])
    labels = np.asarray([LABEL_TO_ID[row["label"]] for row in rows])
    if test_dataset:
        test_mask = np.asarray([row["dataset"].casefold() == test_dataset.casefold() for row in rows])
        train_rows = [row for row, is_test in zip(rows, test_mask) if not is_test]
        test_rows = [row for row, is_test in zip(rows, test_mask) if is_test]
        if not test_rows or not train_rows:
            raise ValueError(f"Need rows from both {test_dataset!r} and at least one other dataset")
        if {row["label"] for row in test_rows} != {"REAL", "FAKE"}:
            raise ValueError("Cross-dataset test split must contain both REAL and FAKE examples")
        rows = train_rows
        groups = np.asarray([row["group_id"] for row in rows])
        labels = np.asarray([LABEL_TO_ID[row["label"]] for row in rows])
    else:
        trainval_indices, test_indices = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED).split(rows, labels, groups))
        test_rows = [rows[i] for i in test_indices]
        rows = [rows[i] for i in trainval_indices]
        groups = np.asarray([row["group_id"] for row in rows])
        labels = np.asarray([LABEL_TO_ID[row["label"]] for row in rows])

    train_indices, val_indices = next(GroupShuffleSplit(n_splits=1, test_size=0.125, random_state=SEED + 1).split(rows, labels, groups))
    train_rows = [rows[i] for i in train_indices]
    val_rows = [rows[i] for i in val_indices]
    for name, subset in (("train", train_rows), ("validation", val_rows), ("test", test_rows)):
        if {row["label"] for row in subset} != {"REAL", "FAKE"}:
            raise ValueError(f"{name} split must contain both REAL and FAKE groups; use more labeled source videos")
    return train_rows, val_rows, test_rows


def infer_logits(model, loader, device):
    model.eval()
    labels, outputs = [], []
    with torch.inference_mode():
        for images, batch_labels in loader:
            logits = model(images.to(device))
            outputs.extend(logits.cpu().numpy().tolist())
            labels.extend(batch_labels.numpy().tolist())
    return np.asarray(labels), np.asarray(outputs, dtype=np.float64)


def calibrated_fake_scores(logits, temperature):
    scaled = logits / max(float(temperature), 1e-4)
    scaled -= scaled.max(axis=1, keepdims=True)
    probs = np.exp(scaled)
    probs /= probs.sum(axis=1, keepdims=True)
    return probs[:, 1]


def fit_temperature(labels, logits):
    labels = np.asarray(labels, dtype=np.int64)
    def nll(log_temperature):
        scores = calibrated_fake_scores(logits, np.exp(log_temperature))
        p = np.clip(scores, 1e-7, 1.0 - 1e-7)
        return float(-np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p)))
    result = minimize_scalar(nll, bounds=(-3.0, 3.0), method="bounded")
    return float(np.exp(result.x))


def expected_calibration_error(labels, scores, bins=15):
    labels = np.asarray(labels)
    predicted = np.asarray(scores) >= 0.5
    confidence = np.maximum(scores, 1.0 - scores)
    correctness = predicted == labels
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        mask = (confidence >= lower) & (confidence < upper if upper < 1.0 else confidence <= upper)
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(correctness[mask])) - float(np.mean(confidence[mask])))
    return ece


def best_balanced_threshold(labels, scores):
    candidates = np.unique(np.concatenate(([0.0, 0.5, 1.0], scores)))
    return float(max(candidates, key=lambda threshold: balanced_accuracy_score(labels, scores >= threshold)))


def metrics_at_threshold(labels, scores, threshold):
    predicted = (scores >= threshold).astype(np.int64)
    matrix = confusion_matrix(labels, predicted, labels=[0, 1])
    true_real, false_fake = int(matrix[0, 0]), int(matrix[0, 1])
    false_real, true_fake = int(matrix[1, 0]), int(matrix[1, 1])
    return {
        "samples": int(len(labels)),
        "accuracy": float(accuracy_score(labels, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "precision_fake": float(precision_score(labels, predicted, zero_division=0)),
        "recall_fake": float(recall_score(labels, predicted, zero_division=0)),
        "f1_fake": float(f1_score(labels, predicted, zero_division=0)),
        "roc_auc_fake": float(roc_auc_score(labels, scores)),
        "expected_calibration_error": expected_calibration_error(labels, scores),
        "confusion_matrix": {
            "true_real": true_real, "false_fake": false_fake,
            "false_real": false_real, "true_fake": true_fake,
            "total_samples": int(len(labels)),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--test-dataset", help="Hold out one complete dataset for cross-dataset evaluation")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--workers", type=int, default=0, help="Use 0 on Windows")
    parser.add_argument("--no-pretrained", action="store_true", help="Train without ImageNet initialization")
    args = parser.parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    rows = load_rows(args.manifest)
    train_rows, val_rows, test_rows = split_rows(rows, args.test_dataset)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = None if args.no_pretrained else models.MobileNet_V3_Small_Weights.DEFAULT
    model = models.mobilenet_v3_small(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, 2)
    model.to(device)

    counts = np.bincount([LABEL_TO_ID[row["label"]] for row in train_rows], minlength=2)
    class_weights = torch.tensor(len(train_rows) / (2.0 * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-4)
    train_loader = DataLoader(FaceCropDataset(train_rows, args.manifest.parent, True), batch_size=args.batch_size,
                              shuffle=True, num_workers=args.workers, pin_memory=device.type == "cuda")
    val_loader = DataLoader(FaceCropDataset(val_rows, args.manifest.parent, False), batch_size=args.batch_size,
                            shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda")
    test_loader = DataLoader(FaceCropDataset(test_rows, args.manifest.parent, False), batch_size=args.batch_size,
                             shuffle=False, num_workers=args.workers, pin_memory=device.type == "cuda")

    best_auc, best_state, stale_epochs = -1.0, None, 0
    for epoch in range(args.epochs):
        model.train()
        loss_sum = sample_count = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), labels)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * len(labels)
            sample_count += len(labels)
        val_labels, val_logits = infer_logits(model, val_loader, device)
        val_scores = calibrated_fake_scores(val_logits, 1.0)
        val_auc = float(roc_auc_score(val_labels, val_scores))
        print(f"epoch {epoch + 1}/{args.epochs} loss={loss_sum / max(1, sample_count):.4f} val_auc={val_auc:.4f}")
        if val_auc > best_auc:
            best_auc = val_auc
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                break

    model.load_state_dict(best_state)
    model.to(device).eval()
    val_labels, val_logits = infer_logits(model, val_loader, device)
    temperature = fit_temperature(val_labels, val_logits)
    val_scores = calibrated_fake_scores(val_logits, temperature)
    threshold = best_balanced_threshold(val_labels, val_scores)
    test_labels, test_logits = infer_logits(model, test_loader, device)
    test_scores = calibrated_fake_scores(test_logits, temperature)
    test_metrics = metrics_at_threshold(test_labels, test_scores, threshold)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "verifai_face_detector.pt"
    onnx_path = args.output_dir / "verifai_face_detector.onnx"
    torch.save({"model_state_dict": model.cpu().state_dict(), "classes": ["REAL", "FAKE"],
                "threshold": threshold, "temperature": temperature}, checkpoint_path)
    dummy = torch.zeros(1, 3, 224, 224, dtype=torch.float32)
    torch.onnx.export(model.cpu(), dummy, str(onnx_path), input_names=["image"], output_names=["logits"],
                      dynamic_axes={"image": {0: "batch"}, "logits": {0: "batch"}}, opset_version=12,
                      )
    metrics = {
        "architecture": "MobileNetV3-Small fine-tuned on face crops",
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameters": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "classes": ["REAL", "FAKE"],
        "threshold_fake": threshold,
        "temperature": temperature,
        "validation": {"roc_auc_fake": float(roc_auc_score(val_labels, val_scores))},
        "held_out_test": test_metrics,
        "split": "grouped by source video; held out dataset" if args.test_dataset else "grouped by source video; 80/10/10 train/validation/test",
        "held_out_dataset": args.test_dataset,
        "accuracy": test_metrics["accuracy"],
        "precision": test_metrics["precision_fake"],
        "recall": test_metrics["recall_fake"],
        "f1_score": test_metrics["f1_fake"],
        "auc_roc": test_metrics["roc_auc_fake"],
        "specificity": test_metrics["confusion_matrix"]["true_real"] / max(
            1, test_metrics["confusion_matrix"]["true_real"] + test_metrics["confusion_matrix"]["false_fake"]
        ),
        "evaluation_scope": f"held-out source-group test: {args.test_dataset}" if args.test_dataset else "held-out source-video groups",
        "evaluation_samples": test_metrics["samples"],
        "dataset_samples": len(rows) + len(test_rows),
        "inference_latency_ms": None,
        "confusion_matrix": test_metrics["confusion_matrix"],
        "counts": {"train": len(train_rows), "validation": len(val_rows), "test": len(test_rows)},
        "datasets": sorted({row["dataset"] for row in rows + test_rows}),
        "seed": SEED,
        "model_file": onnx_path.name,
    }
    (args.output_dir / "verifai_face_detector_metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print(f"Saved checkpoint: {checkpoint_path}")
    print(f"Saved ONNX model: {onnx_path}")


if __name__ == "__main__":
    main()
