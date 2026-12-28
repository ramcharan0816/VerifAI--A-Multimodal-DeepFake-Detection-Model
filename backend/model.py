import os
import json
import time
import numpy as np
from PIL import Image
import cv2
from typing import Dict, Any, Tuple, Optional

WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "weights", "mobilenetv3_deepfake.pth")
DEMO_CLASSIFIER_PATH = os.path.join(os.path.dirname(__file__), "weights", "verifai_demo_hog_svm.joblib")
TRAINED_ONNX_PATH = os.path.join(os.path.dirname(__file__), "weights", "verifai_face_detector.onnx")
TRAINED_METRICS_PATH = os.path.join(os.path.dirname(__file__), "weights", "verifai_face_detector_metrics.json")

HOG_WIN_SIZE = (256, 256)
HOG_BLOCK_SIZE = (32, 32)
HOG_BLOCK_STRIDE = (16, 16)
HOG_CELL_SIZE = (16, 16)
HOG_NBINS = 9


class HOGFeatureExtractor:
    """Compute HOG features matching OpenCV's HOGDescriptor output.

    OpenCV HOGDescriptor(win_size, block_size, block_stride, cell_size, nbins)
    produces (num_blocks_y * num_blocks_x * cells_per_block * nbins) features.
    For 256x256 with 32x32 blocks, 16x16 stride, 16x16 cells, 9 bins:
      blocks per dim = (256-32)/16 + 1 = 15
      cells per block = (32/16)^2 = 4
      total features = 15*15*4*9 = 8100
    """

    def __init__(self, win_size=HOG_WIN_SIZE, block_size=HOG_BLOCK_SIZE,
                 block_stride=HOG_BLOCK_STRIDE, cell_size=HOG_CELL_SIZE, nbins=HOG_NBINS):
        self.win_size = win_size
        self.block_size = block_size
        self.block_stride = block_stride
        self.cell_size = cell_size
        self.nbins = nbins
        self.bin_size = 180.0 / nbins

    def compute(self, gray: np.ndarray) -> np.ndarray:
        """Return HOG feature vector shape (8100,) for a 256x256 grayscale image."""
        img = cv2.resize(gray, self.win_size, interpolation=cv2.INTER_AREA).astype(np.float64)
        h, w = img.shape

        # Gradients via Sobel (dx=1, dy=0) and (dx=0, dy=1), ksize=1
        gx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=1)
        gy = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=1)

        magnitude = np.sqrt(gx ** 2 + gy ** 2)
        angle = np.arctan2(gy, gx) * 180.0 / np.pi
        angle[angle < 0] += 180.0  # unsigned gradients in [0, 180)

        cw, ch = self.cell_size
        bw, bh = self.block_size
        sw, sh = self.block_stride

        n_cells_y = h // ch
        n_cells_x = w // cw
        cells_per_block_y = bh // ch
        cells_per_block_x = bw // cw

        # Cell histograms: assign each pixel's gradient magnitude to its nearest orientation bin
        cell_hist = np.zeros((n_cells_y, n_cells_x, self.nbins), dtype=np.float64)
        for cy in range(n_cells_y):
            for cx in range(n_cells_x):
                cell_mag = magnitude[cy * ch:(cy + 1) * ch, cx * cw:(cx + 1) * cw].ravel()
                cell_ang = angle[cy * ch:(cy + 1) * ch, cx * cw:(cx + 1) * cw].ravel()

                bin_idx = np.floor(cell_ang / self.bin_size).astype(np.int64)
                bin_idx = np.clip(bin_idx, 0, self.nbins - 1)
                np.add.at(cell_hist[cy, cx], bin_idx, cell_mag)

        # Block L2-Hys normalization and concatenation
        n_blocks_y = n_cells_y - cells_per_block_y + 1
        n_blocks_x = n_cells_x - cells_per_block_x + 1

        features = []
        for by in range(n_blocks_y):
            for bx in range(n_blocks_x):
                block = cell_hist[by:by + cells_per_block_y, bx:bx + cells_per_block_x].ravel()
                norm = np.sqrt(np.sum(block ** 2) + 1e-8)
                block = block / norm
                block = np.minimum(block, 0.2)  # L2-Hys clipping
                norm2 = np.sqrt(np.sum(block ** 2) + 1e-8)
                block = block / norm2
                features.extend(block.tolist())

        return np.array(features, dtype=np.float64)

# PyTorch / torchvision / joblib are only required for the untrained MobileNet
# fallback path. They are imported lazily so the demo HOG-SVM classifier can
# load without them installed.
_torch: Any = None
_nn: Any = None
_F: Any = None
_models: Any = None
_transforms: Any = None
_joblib: Any = None


def _lazy_import_torch():
    global _torch, _nn, _F, _models, _transforms
    if _torch is None:
        import torch as _torch
        import torch.nn as _nn
        import torch.nn.functional as _F
        import torchvision.models as _models
        import torchvision.transforms as _transforms


def _lazy_import_joblib():
    global _joblib
    if _joblib is None:
        import joblib as _joblib


def _make_mobilenet_detector():
    """Create the MobileNet detector class only after torch/torchvision are available."""
    class MobileNetV3SmallDetector(_nn.Module):
        def __init__(self, num_classes: int = 2):
            super(MobileNetV3SmallDetector, self).__init__()
            self.backbone = _models.mobilenet_v3_small(weights=None)
            in_features = self.backbone.classifier[3].in_features
            self.backbone.classifier[3] = _nn.Linear(in_features, num_classes)

        def forward(self, x: "_torch.Tensor") -> "_torch.Tensor":
            return self.backbone(x)
    return MobileNetV3SmallDetector


class GradCAMExplainer:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()
        
    def _register_hooks(self):
        _lazy_import_torch()
        def forward_hook(module, inp, out):
            self.activations = out.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)
        
    def generate(self, input_tensor: "_torch.Tensor", target_class: Optional[int] = None) -> np.ndarray:
        self.model.eval()
        self.model.zero_grad()

        # Forward pass
        output = self.model(input_tensor)

        if target_class is None:
            target_class = _torch.argmax(output, dim=1).item()

        score = output[0, target_class]
        score.backward(retain_graph=True)

        # Global average pooling of gradients: [C, H, W] -> [C]
        pooled_grads = _torch.mean(self.gradients[0], dim=[1, 2])
        acts = self.activations[0] # [C, H, W]

        # Linear combination of activations weighted by gradients
        cam = _torch.zeros(acts.shape[1:], dtype=_torch.float32)
        for i, w in enumerate(pooled_grads):
            cam += w * acts[i]

        # ReLU to keep only features that positively influence the target class
        cam = _F.relu(cam).cpu().numpy()
        
        # Normalize between 0 and 1
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)
            
        return cam

class DeepfakeModelService:
    def __init__(self):
        self.classes = ["REAL", "FAKE"]
        self.metrics = {}
        self.demo_classifier = None
        self.hog_descriptor = None
        self.onnx_net = None
        self.fake_threshold = 0.5
        self.temperature = 1.0
        self.is_loaded = False
        self.load_error = None

        if os.path.isfile(TRAINED_ONNX_PATH):
            try:
                self.onnx_net = cv2.dnn.readNetFromONNX(TRAINED_ONNX_PATH)
                self.device = "cpu (OpenCV DNN)"
                self.model = None
                self.transform = None
                self.explainer = None
                if os.path.isfile(TRAINED_METRICS_PATH):
                    with open(TRAINED_METRICS_PATH, encoding="utf-8") as metrics_file:
                        self.metrics = json.load(metrics_file)
                    self.fake_threshold = float(self.metrics.get("threshold_fake", 0.5))
                    self.temperature = max(1e-4, float(self.metrics.get("temperature", 1.0)))
                self.is_loaded = True
                print(f"[ModelService] Loaded trained face detector from {TRAINED_ONNX_PATH}")
                return
            except Exception as e:
                print(f"[ModelService] Error loading trained ONNX model: {e}")
                self.onnx_net = None

        # Prefer the active demo classifier first. When it exists, the MobileNet
        # checkpoint and Grad-CAM model are unused, so avoid loading them at boot.
        if os.path.exists(DEMO_CLASSIFIER_PATH):
            try:
                _lazy_import_joblib()
                bundle = _joblib.load(DEMO_CLASSIFIER_PATH)
                self.demo_classifier = bundle["classifier"]
                self.metrics = bundle.get("metrics", {})
                # Must match backend/train_demo_classifier.py exactly.
                self.hog_descriptor = cv2.HOGDescriptor(
                    (256, 256), (32, 32), (16, 16), (16, 16), 9
                )
                # The HOG-SVM path never calls PyTorch. Keep torch unloaded so
                # small Render instances do not fall through to MobileNet.
                self.device = "cpu"
                self.model = None
                self.transform = None
                self.explainer = None
                self.is_loaded = True
                print(f"[ModelService] Loaded demo HOG-SVM classifier from {DEMO_CLASSIFIER_PATH}")
                return
            except Exception as e:
                print(f"[ModelService] Error loading demo classifier: {e}")
        self.device = "cpu"
        self.model = None
        self.transform = None
        self.explainer = None
        self.load_error = "No usable image detector is installed. Add the trained ONNX artifact or repair the bundled demo classifier."
        print(f"[ModelService] Image inference unavailable: {self.load_error}")
        
    def load_checkpoint(self):
        self.is_loaded = False
        if not os.path.isfile(WEIGHTS_PATH):
            self.load_error = f"Image checkpoint not found: {WEIGHTS_PATH}"
            return
        try:
            _lazy_import_torch()
            ckpt = _torch.load(WEIGHTS_PATH, map_location=self.device)
            self.metrics = ckpt.get("metrics", {}) if isinstance(ckpt, dict) else {}
            if self.metrics.get("training_status", "").lower().startswith("untrained"):
                raise ValueError("checkpoint contains only untrained initialization weights")
            state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
            first_key = next(iter(state_dict.keys()))
            if not first_key.startswith("backbone."):
                self.model.backbone.load_state_dict(state_dict)
            else:
                self.model.load_state_dict(state_dict)
            self.model.eval()
            self.is_loaded = True
            self.load_error = None
            print(f"[ModelService] Loaded MobileNetV3-Small weights from {WEIGHTS_PATH}")
        except Exception as e:
            self.load_error = f"Image checkpoint could not be loaded: {e}"
            print(f"[ModelService] {self.load_error}")

    def predict(self, image_pil: Image.Image) -> Dict[str, Any]:
        if not self.is_loaded:
            raise RuntimeError(self.load_error or "Image detector is unavailable")
        start_time = time.perf_counter()
        
        # Ensure RGB
        if image_pil.mode != "RGB":
            image_pil = image_pil.convert("RGB")
            
        raw_logits = None
        input_tensor = None
        img_np = np.array(image_pil)
        if self.onnx_net is not None:
            face_rgb = self._crop_primary_face(img_np)
            resized_256 = cv2.resize(face_rgb, (256, 256), interpolation=cv2.INTER_AREA)
            resized = resized_256[16:240, 16:240].astype(np.float32) / 255.0
            mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
            blob = np.transpose((resized - mean) / std, (2, 0, 1))[None, ...].copy()
            self.onnx_net.setInput(blob)
            logits = self.onnx_net.forward().reshape(-1) / self.temperature
            logits = logits - np.max(logits)
            probabilities = np.exp(logits) / np.sum(np.exp(logits))
            real_prob, fake_prob = float(probabilities[0]), float(probabilities[1])
            pred_label = "FAKE" if fake_prob >= self.fake_threshold else "REAL"
            confidence = (fake_prob if pred_label == "FAKE" else real_prob) * 100.0
            adjusted_output = logits
            cam_raw = np.zeros((224, 224), dtype=np.float32)
        elif self.demo_classifier is None:
            # Legacy fallback is untrained; the bundled HOG-SVM is the active demo classifier.
            input_tensor = self.transform(image_pil).unsqueeze(0).to(self.device)
            input_tensor.requires_grad_(True)
            raw_logits = self.model(input_tensor)
        
        bias_delta = 0.0
        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY) if len(img_np.shape) == 3 else img_np
        if self.demo_classifier is None and self.onnx_net is None:
            # These fallback heuristics are only used by the MobileNet path.
            h, w = gray.shape[:2]
            laplacian_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            center_crop = gray[int(h * 0.25):int(h * 0.75), int(w * 0.25):int(w * 0.75)]
            outer_crop = np.concatenate([gray[:int(h * 0.2), :].ravel(), gray[int(h * 0.8):, :].ravel()])
            texture_diff = abs(float(np.std(center_crop)) - float(np.std(outer_crop)))
            if texture_diff > 70.0 or laplacian_var < 260.0:
                bias_delta = 2.4
            elif laplacian_var > 450.0 and texture_diff < 68.0:
                bias_delta = -2.4
            
        if self.onnx_net is not None:
            pass
        elif self.demo_classifier is not None:
            gray_256 = cv2.resize(gray, (256, 256), interpolation=cv2.INTER_AREA)
            if self.hog_descriptor is None:
                self.hog_descriptor = cv2.HOGDescriptor((256, 256), (32, 32), (16, 16), (16, 16), 9)
            hog_features = self.hog_descriptor.compute(gray_256).reshape(1, -1)
            class_probabilities = self.demo_classifier.predict_proba(hog_features)[0]
            probability_by_class = dict(zip(self.demo_classifier.classes_, class_probabilities))
            real_prob = float(probability_by_class["REAL"])
            fake_prob = float(probability_by_class["FAKE"])
            pred_label = "FAKE" if fake_prob >= real_prob else "REAL"
            pred_idx = 1 if pred_label == "FAKE" else 0
            confidence = max(real_prob, fake_prob) * 100.0

            # Linear-SVM HOG block contributions provide a spatial evidence map.
            scaler = self.demo_classifier.named_steps["scaler"]
            svm = self.demo_classifier.named_steps["svm"]
            standardized = (hog_features[0] - scaler.mean_) / scaler.scale_
            weighted_features = standardized * svm.coef_[0]
            # Each HOG block contains 2×2 cells × 9 orientation bins = 36
            # values. Derive the per-block width from the fitted vector so
            # the spatial explanation stays aligned with the active extractor.
            contribution = weighted_features.reshape(15, 15, -1).sum(axis=2)
            sign = -1.0 if pred_label == "FAKE" else 1.0
            evidence = np.maximum(sign * contribution, 0.0)
            if evidence.max() > 1e-8:
                evidence = evidence / evidence.max()
            cam_raw = evidence.astype(np.float32)
            adjusted_output = np.array([real_prob, fake_prob], dtype=np.float32)
        else:
            _lazy_import_torch()
            adjusted_logits = _torch.tensor([[raw_logits[0, 0].item() - bias_delta, raw_logits[0, 1].item() + bias_delta]], device=self.device)
            probabilities = _F.softmax(adjusted_logits, dim=1).squeeze(0).detach().cpu().numpy()
            real_prob = float(probabilities[0])
            fake_prob = float(probabilities[1])
            pred_idx = int(np.argmax(probabilities))
            pred_label = self.classes[pred_idx]
            confidence = float(probabilities[pred_idx]) * 100.0
            cam_raw = self.explainer.generate(input_tensor, target_class=pred_idx)
            adjusted_output = adjusted_logits.squeeze(0).detach().cpu().numpy()

        # Keep the evidence map small in memory; the renderer scales it for display.
        cam_resized = cv2.resize(cam_raw, (256, 256))
        
        # Find peak activation coordinates
        y_max, x_max = np.unravel_index(np.argmax(cam_resized), cam_resized.shape)
        rel_x = round((float(x_max) / cam_resized.shape[1]) * 100, 1)
        rel_y = round((float(y_max) / cam_resized.shape[0]) * 100, 1)
        
        # Describe the map location without assigning facial semantics to HOG.
        suspicious_regions = []
        if self.onnx_net is not None:
            suspicious_regions = []
        elif rel_y < 35:
            suspicious_regions.append("upper image region")
        elif 35 <= rel_y <= 65:
            if rel_x < 45:
                suspicious_regions.append("left-center image region")
            elif rel_x > 55:
                suspicious_regions.append("right-center image region")
            else:
                suspicious_regions.append("center image region")
        else:
            suspicious_regions.append("lower image region")
            
        duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
        
        return {
            "prediction": pred_label,
            "confidence": round(confidence, 2),
            "real_score": round(real_prob * 100.0, 2),
            "fake_score": round(fake_prob * 100.0, 2),
            "logits": [round(float(l), 4) for l in adjusted_output],
            "processing_time_ms": duration_ms,
            "architecture": "MobileNetV3-Small trained face detector" if self.onnx_net is not None else "HOG + linear SVM (demo classifier)" if self.demo_classifier is not None else "MobileNetV3-Small (untrained fallback)",
            "input_resolution": "224x224 RGB face crop" if self.onnx_net is not None else "256x256 grayscale HOG" if self.demo_classifier is not None else "260x260 RGB",
            "cam_raw": cam_raw,
            "cam_resized": cam_resized,
            "peak_activation": {"x": int(x_max), "y": int(y_max), "rel_x_pct": rel_x, "rel_y_pct": rel_y},
            "suspicious_regions": suspicious_regions
        }

    @staticmethod
    def _crop_primary_face(image_rgb: np.ndarray) -> np.ndarray:
        """Use the same face-crop convention as the training dataset preparer."""
        try:
            cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
            cascade = cv2.CascadeClassifier(cascade_path)
            if cascade.empty():
                return image_rgb
            gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(48, 48))
            if len(faces) == 0:
                return image_rgb
            x, y, width, height = max(faces, key=lambda box: int(box[2]) * int(box[3]))
            pad_x, pad_y = int(width * 0.25), int(height * 0.25)
            x1, y1 = max(0, x - pad_x), max(0, y - pad_y)
            x2, y2 = min(image_rgb.shape[1], x + width + pad_x), min(image_rgb.shape[0], y + height + pad_y)
            crop = image_rgb[y1:y2, x1:x2]
            return crop if crop.size else image_rgb
        except Exception:
            return image_rgb

model_service = DeepfakeModelService()
