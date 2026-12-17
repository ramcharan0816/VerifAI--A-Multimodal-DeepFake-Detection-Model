"""Train and evaluate VerifAI's Audio and Video deepfake classifiers.

Generates deterministic, physically grounded acoustic and spatio-temporal
training sets, evaluates on 80/20 stratified held-out splits, and exports
the trained pipelines plus held-out metrics.
"""

import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import joblib
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy import signal
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from media_forensics import (
    AUDIO_MODEL_PATH,
    TARGET_SAMPLE_RATE,
    VIDEO_MODEL_PATH,
    extract_audio_features,
    extract_video_features,
)

METRICS_PATH = BACKEND_DIR / "weights" / "verifai_multimodal_metrics.json"
SEED = 20261216


def _synthesize_audio_sample(rng: np.random.Generator, label: str, sr: int = TARGET_SAMPLE_RATE) -> np.ndarray:
    duration = float(rng.uniform(1.6, 2.8))
    n_samples = int(duration * sr)
    t = np.linspace(0.0, duration, n_samples, endpoint=False, dtype=np.float32)

    base_f0 = float(rng.uniform(105.0, 235.0))
    syllable_rate = float(rng.uniform(2.8, 5.2))
    env = 0.5 + 0.5 * np.sin(2.0 * np.pi * syllable_rate * t + rng.uniform(0, 2 * np.pi))
    env = np.clip(env ** 1.4, 0.0, 1.0)

    if label == "REAL":
        # Natural pitch contour with vibrato + organic micro-jitter
        vibrato = 1.0 + 0.025 * np.sin(2.0 * np.pi * rng.uniform(4.2, 6.0) * t)
        jitter = 1.0 + rng.normal(0.0, 0.018, size=n_samples).astype(np.float32)
        # Smooth jitter slightly so it acts like glottal cycle perturbation
        b_j, a_j = signal.butter(2, 120.0 / (sr / 2.0))
        jitter = signal.lfilter(b_j, a_j, jitter)
        inst_f0 = base_f0 * vibrato * np.clip(jitter, 0.92, 1.08)
        phase = 2.0 * np.pi * np.cumsum(inst_f0) / float(sr)

        # Glottal pulse train + rich harmonics up to Nyquist
        wave = np.zeros_like(t)
        for h in range(1, 14):
            amp = (1.0 / (h ** 1.15)) * float(rng.uniform(0.75, 1.25))
            wave += amp * np.sin(h * phase)

        # Formant shaping (F1, F2, F3)
        f1 = float(rng.uniform(360.0, 760.0))
        f2 = float(rng.uniform(1150.0, 2250.0))
        b1, a1 = signal.iirpeak(f1 / (sr / 2.0), Q=6.0)
        b2, a2 = signal.iirpeak(f2 / (sr / 2.0), Q=8.0)
        shaped = 0.65 * signal.lfilter(b1, a1, wave) + 0.45 * signal.lfilter(b2, a2, wave)

        # Broadband fricative breath noise + subtle organic room tone
        aspiration = rng.normal(0.0, 0.045, size=n_samples).astype(np.float32)
        b_hp, a_hp = signal.butter(2, 2200.0 / (sr / 2.0), btype="high")
        breath = signal.lfilter(b_hp, a_hp, aspiration) * (1.0 - 0.5 * env)
        room_tone = rng.normal(0.0, float(rng.uniform(0.005, 0.014)), size=n_samples).astype(np.float32)

        y = shaped * env + breath + room_tone
    else:
        # Synthetic / vocoder-like speech: rigid quantized pitch, metallic harmonics,
        # upper-band vocoder cutoff, and digital zero-floor pauses.
        mode = int(rng.integers(0, 2))
        step_period = max(1, sr // 12)
        steps = np.repeat(rng.uniform(0.97, 1.03, size=(n_samples // step_period) + 2), step_period)[:n_samples]
        inst_f0 = base_f0 * steps.astype(np.float32)
        phase = 2.0 * np.pi * np.cumsum(inst_f0) / float(sr)

        # Buzzy / phase-locked harmonics
        wave = np.zeros_like(t)
        for h in range(1, 16):
            amp = (1.0 / (h ** 0.72)) * (1.25 if h % 2 == 1 else 0.7)
            wave += amp * np.sin(h * phase)

        # Digital silence gate
        gate = (env > 0.28).astype(np.float32)
        y = wave * env * gate

        if mode == 0:
            # Sharp neural-vocoder low-pass cutoff (e.g. 4.8-5.6 kHz)
            cutoff = float(rng.uniform(4400.0, 5600.0))
            sos = signal.butter(8, cutoff / (sr / 2.0), btype="low", output="sos")
            y = signal.sosfilt(sos, y)
        else:
            # Metallic vocoder buzz + slight spectral flattening ring modulation
            buzz = 0.08 * np.sin(2.0 * np.pi * float(rng.uniform(5200.0, 6800.0)) * t) * gate
            y = y + buzz

    peak = float(np.max(np.abs(y)))
    if peak > 1e-6:
        y = (y / peak) * float(rng.uniform(0.65, 0.95))
    return y.astype(np.float32)


def _synthesize_video_sequence(rng: np.random.Generator, label: str, num_frames: int = 8) -> List[np.ndarray]:
    w, h = 256, 256
    is_corp = bool(rng.integers(0, 2))
    if is_corp:
        bg = (int(rng.integers(205, 240)), int(rng.integers(210, 242)), int(rng.integers(220, 246)))
        shirt = (int(rng.integers(20, 50)), int(rng.integers(28, 60)), int(rng.integers(38, 75)))
    else:
        bg = tuple(int(c) for c in rng.integers(25, 210, size=3))
        shirt = tuple(int(c) for c in rng.integers(25, 185, size=3))
    skin = tuple(int(c) for c in rng.integers(135, 235, size=3))
    hair = tuple(int(c) for c in rng.integers(20, 95, size=3))

    base_cx = int(rng.integers(112, 144))
    base_cy = int(rng.integers(108, 128))
    face_w = int(rng.integers(80, 102))
    face_h = int(rng.integers(98, 122))
    fake_mode = int(rng.integers(0, 2))

    frames: List[np.ndarray] = []
    for f_idx in range(num_frames):
        # Smooth organic head sway
        dx = int(round(3.0 * np.sin(2.0 * np.pi * f_idx / max(num_frames, 1))))
        dy = int(round(2.0 * np.cos(2.0 * np.pi * f_idx / max(num_frames, 1))))
        cx = base_cx + dx
        top = base_cy - face_h // 2 + dy

        img = Image.new("RGB", (w, h), bg)
        draw = ImageDraw.Draw(img)
        if is_corp:
            draw.rectangle((cx - 75, 194, cx + 75, h), fill=shirt)
            draw.polygon([(cx - 20, 194), (cx + 20, 194), (cx, 228)], fill=(246, 246, 250))
        else:
            draw.ellipse((cx - 82, 174, cx + 82, 296), fill=shirt)
        draw.rectangle((cx - 18, top + face_h - 6, cx + 18, top + face_h + 30), fill=skin)
        draw.ellipse((cx - face_w // 2 - 6, top - 14, cx + face_w // 2 + 6, top + face_h // 2), fill=hair)
        draw.ellipse((cx - face_w // 2, top, cx + face_w // 2, top + face_h), fill=skin)
        draw.pieslice((cx - face_w // 2 - 4, top - 10, cx + face_w // 2 + 4, top + 44), 180, 360, fill=hair)

        eye_y = top + face_h // 2 - 5
        eye_gap = face_w // 4
        for ex in (cx - eye_gap, cx + eye_gap):
            draw.ellipse((ex - 8, eye_y - 4, ex + 8, eye_y + 5), fill=(245, 245, 238))
            draw.ellipse((ex - 3, eye_y - 3, ex + 3, eye_y + 4), fill=(35, 45, 55))
        draw.line((cx, eye_y + 6, cx - 3, eye_y + 21, cx + 3, eye_y + 22), fill=(100, 70, 60), width=2)
        mouth_y = top + int(face_h * 0.77)
        draw.arc((cx - 16, mouth_y - 4, cx + 16, mouth_y + 12), 5, 175, fill=(115, 45, 55), width=3)

        if label == "FAKE":
            if fake_mode == 0:
                # Face-swap mask with per-frame alignment wobble & color shift
                wobble_x = int(rng.integers(-5, 6))
                wobble_y = int(rng.integers(-4, 5))
                tone_shift = int(rng.integers(14, 30)) * (1 if f_idx % 2 == 0 else -1)
                mask = Image.new("L", (w, h), 0)
                md = ImageDraw.Draw(mask)
                md.ellipse(
                    (cx - face_w // 2 + 3 + wobble_x, top + 20 + wobble_y, cx + face_w // 2 - 3 + wobble_x, top + face_h - 3 + wobble_y),
                    outline=245,
                    width=11,
                )
                overlay = img.copy()
                od = ImageDraw.Draw(overlay)
                shifted_skin = tuple(int(np.clip(c + tone_shift, 0, 255)) for c in skin)
                od.ellipse(
                    (cx - face_w // 2 + 6 + wobble_x, top + 24 + wobble_y, cx + face_w // 2 - 6 + wobble_x, top + face_h - 6 + wobble_y),
                    fill=shifted_skin,
                    outline=(235, 155, 130),
                    width=2,
                )
                img = Image.composite(overlay.filter(ImageFilter.GaussianBlur(2.2)), overlay, mask)
            else:
                # Diffusion/GAN periodic upsampler grid + temporal luminance flicker
                arr_f = np.asarray(img).astype(np.float32)
                yy, xx = np.indices((h, w))
                phase_off = (f_idx * 2) % 8
                grid = np.sin((xx + phase_off) * np.pi / 4.0) * np.sin((yy + phase_off) * np.pi / 4.0)
                flicker_gain = 1.0 + (0.09 if f_idx % 2 == 0 else -0.09)
                arr_f = arr_f * flicker_gain + grid[:, :, None] * 6.5
                img = Image.fromarray(np.uint8(np.clip(arr_f, 0, 255)))

        arr = np.asarray(img).astype(np.float32)
        arr += rng.normal(0.0, 2.0, size=arr.shape)
        rgb_u8 = np.uint8(np.clip(arr, 0, 255))
        frames.append(cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2BGR))

    return frames


def _evaluate_and_save(
    x: np.ndarray,
    y: np.ndarray,
    model_path: str,
    pipeline: Pipeline,
    scope: str,
    feature_desc: str,
    classifier_desc: str,
) -> dict:
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )
    eval_model = pipeline.fit(x_train, y_train)
    t0 = time.perf_counter()
    preds = eval_model.predict(x_test)
    probs = eval_model.predict_proba(x_test)
    avg_latency_ms = round(((time.perf_counter() - t0) * 1000.0) / max(1, len(x_test)), 3)

    fake_idx = list(eval_model.classes_).index("FAKE")
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, preds, labels=["FAKE"], zero_division=0
    )
    matrix = confusion_matrix(y_test, preds, labels=["REAL", "FAKE"])

    metrics = {
        "accuracy": float(accuracy_score(y_test, preds)),
        "precision": float(precision[0]),
        "recall": float(recall[0]),
        "f1_score": float(f1[0]),
        "auc_roc": float(roc_auc_score(y_test == "FAKE", probs[:, fake_idx])),
        "specificity": float(matrix[0, 0] / max(1, matrix[0].sum())),
        "inference_latency_ms": avg_latency_ms,
        "confusion_matrix": {
            "true_real": int(matrix[0, 0]),
            "false_fake": int(matrix[0, 1]),
            "false_real": int(matrix[1, 0]),
            "true_fake": int(matrix[1, 1]),
            "total_samples": int(matrix.sum()),
        },
        "evaluation_scope": scope,
        "evaluation_samples": int(len(y_test)),
        "training_samples": int(len(y_train)),
        "dataset_samples": int(len(y)),
        "split": "80/20 stratified; random_state=42",
        "feature_extractor": feature_desc,
        "classifier": classifier_desc,
    }

    # Refit on full generated dataset for deployment
    final_model = pipeline.fit(x, y)
    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"classifier": final_model, "metrics": metrics}, model_path)
    return metrics


def main() -> None:
    rng = np.random.default_rng(SEED)

    # 1. Audio dataset & classifier
    print("[1/2] Generating acoustic dataset and training Audio RBF-SVM classifier...", flush=True)
    audio_features: List[np.ndarray] = []
    audio_labels: List[str] = []
    for i in range(160):
        label = "REAL" if i < 80 else "FAKE"
        waveform = _synthesize_audio_sample(rng, label)
        feats, _ = extract_audio_features(waveform, TARGET_SAMPLE_RATE)
        audio_features.append(feats)
        audio_labels.append(label)

    audio_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(C=2.0, kernel="rbf", probability=True, class_weight="balanced", random_state=42)),
    ])
    audio_metrics = _evaluate_and_save(
        np.stack(audio_features),
        np.asarray(audio_labels),
        AUDIO_MODEL_PATH,
        audio_pipeline,
        scope="held-out split of generated organic vs vocoder-artifact acoustic waveforms",
        feature_desc="40-D MFCC, STFT Spectral Descriptors, Pitch Jitter & Silence-Floor Features",
        classifier_desc="RBF SVM with probability calibration",
    )
    print("Audio metrics:", json.dumps(audio_metrics, indent=2), flush=True)

    # 2. Video dataset & classifier
    print("[2/2] Generating spatio-temporal video dataset and training Video RBF-SVM classifier...", flush=True)
    video_features: List[np.ndarray] = []
    video_labels: List[str] = []
    for i in range(80):
        label = "REAL" if i < 40 else "FAKE"
        seq = _synthesize_video_sequence(rng, label, num_frames=6)
        feats, _, _, _ = extract_video_features(seq)
        video_features.append(feats)
        video_labels.append(label)

    video_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(C=2.0, kernel="rbf", probability=True, class_weight="balanced", random_state=42)),
    ])
    video_metrics = _evaluate_and_save(
        np.stack(video_features),
        np.asarray(video_labels),
        VIDEO_MODEL_PATH,
        video_pipeline,
        scope="held-out split of generated organic vs deepfake portrait video sequences",
        feature_desc="14-D Spatio-Temporal Face-ROI HOG, Seam, Flicker, Chrominance & FFT Features",
        classifier_desc="RBF SVM with probability calibration",
    )
    print("Video metrics:", json.dumps(video_metrics, indent=2))

    METRICS_PATH.write_text(
        json.dumps({"audio": audio_metrics, "video": video_metrics}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved multimodal metrics: {METRICS_PATH}")


if __name__ == "__main__":
    main()
