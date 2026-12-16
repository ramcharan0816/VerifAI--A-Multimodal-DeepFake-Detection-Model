import os
import time
# Limit native CPU worker pools before importing torch/numpy. On small Render
# instances, their default per-core pools can reserve substantial extra memory.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as transforms
import numpy as np
from PIL import Image
import cv2
from typing import Dict, Any, Tuple, Optional

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    # PyTorch only allows setting inter-op threads before parallel work starts.
    pass
cv2.setNumThreads(1)

WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "weights", "mobilenetv3_deepfake.pth")

class MobileNetV3SmallDetector(nn.Module):
    def __init__(self, num_classes: int = 2):
        super(MobileNetV3SmallDetector, self).__init__()
        self.backbone = models.mobilenet_v3_small(weights=None)
        in_features = self.backbone.classifier[3].in_features
        self.backbone.classifier[3] = nn.Linear(in_features, num_classes)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

class GradCAMExplainer:
    def __init__(self, model: nn.Module, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()
        
    def _register_hooks(self):
        def forward_hook(module, inp, out):
            # Keep the graph only until autograd.grad obtains Grad-CAM weights.
            self.activations = out
            
        self.target_layer.register_forward_hook(forward_hook)
        
    def generate(self, input_tensor: torch.Tensor, target_class: Optional[int] = None) -> np.ndarray:
        self.model.eval()
        
        # Keep only the graph needed for Grad-CAM. The classifier's initial
        # scoring pass runs without gradients in predict().
        with torch.enable_grad():
            output = self.model(input_tensor)
        
        if target_class is None:
            target_class = torch.argmax(output, dim=1).item()
            
        score = output[0, target_class]
        gradients = torch.autograd.grad(score, self.activations, retain_graph=False)[0]
        
        # Global average pooling of gradients: [C, H, W] -> [C]
        pooled_grads = torch.mean(gradients[0].detach(), dim=[1, 2])
        acts = self.activations[0].detach() # [C, H, W]
        
        # Linear combination of activations weighted by gradients
        cam = torch.zeros(acts.shape[1:], dtype=torch.float32)
        for i, w in enumerate(pooled_grads):
            cam += w * acts[i]
            
        # ReLU to keep only features that positively influence the target class
        cam = F.relu(cam).cpu().numpy()
        
        # Normalize between 0 and 1
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max - cam_min > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)
        self.activations = None
        return cam

class DeepfakeModelService:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = MobileNetV3SmallDetector(num_classes=2).to(self.device)
        self.classes = ["REAL", "FAKE"]
        self.metrics = {}
        self.is_loaded = False
        self.load_error = None
        
        # Transform strictly to 260x260 RGB as specified
        self.transform = transforms.Compose([
            transforms.Resize((260, 260)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        self.load_checkpoint()
        
        # Target the final conv layer of MobileNetV3-Small features
        target_layer = self.model.backbone.features[-1]
        self.explainer = GradCAMExplainer(self.model, target_layer)
        
    def load_checkpoint(self):
        self.is_loaded = False
        self.load_error = None
        self.metrics = {}
        if os.path.exists(WEIGHTS_PATH):
            try:
                ckpt = torch.load(WEIGHTS_PATH, map_location=self.device)
                state_dict = ckpt.get("model_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
                if not isinstance(state_dict, dict) or not state_dict:
                    raise ValueError("Checkpoint does not contain a model state dictionary.")
                metrics = ckpt.get("metrics", {}) if isinstance(ckpt, dict) else {}
                if not isinstance(metrics, dict):
                    raise ValueError("Checkpoint metrics must be a dictionary.")
                
                first_key = next(iter(state_dict.keys()))
                if not first_key.startswith("backbone."):
                    self.model.backbone.load_state_dict(state_dict)
                else:
                    self.model.load_state_dict(state_dict)
                self.metrics = metrics
                self.is_loaded = True
                self.load_error = None
                print(f"[ModelService] Loaded MobileNetV3-Small weights from {WEIGHTS_PATH}")
            except Exception as e:
                print(f"[ModelService] Error loading checkpoint: {e}")
                self.load_error = "Trained MobileNetV3 checkpoint could not be loaded."
        else:
            self.load_error = "Trained MobileNetV3 checkpoint not found."
            print(f"[ModelService] {self.load_error} Expected path: {WEIGHTS_PATH}")
            
        self.model.eval()

    def _require_loaded_model(self):
        if not self.is_loaded:
            detail = self.load_error or "A trained MobileNetV3 checkpoint is required."
            raise RuntimeError(detail)

    def predict_frame(self, image_pil: Image.Image) -> Dict[str, float]:
        """Score one video frame with the resident lightweight image model."""
        self._require_loaded_model()
        if image_pil.mode != "RGB":
            image_pil = image_pil.convert("RGB")
        input_tensor = self.transform(image_pil).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probabilities = F.softmax(self.model(input_tensor), dim=1)[0]
        return {
            "real_score": round(float(probabilities[0].item()) * 100.0, 2),
            "fake_score": round(float(probabilities[1].item()) * 100.0, 2),
        }

    def predict(self, image_pil: Image.Image) -> Dict[str, Any]:
        self._require_loaded_model()
        start_time = time.perf_counter()
        
        # Ensure RGB
        if image_pil.mode != "RGB":
            image_pil = image_pil.convert("RGB")
            
        orig_w, orig_h = image_pil.size
        
        # Preprocess to [1, 3, 260, 260] tensor
        input_tensor = self.transform(image_pil).unsqueeze(0).to(self.device)
        
        # The classification pass does not need autograd; Grad-CAM performs
        # its own gradient-enabled forward pass below.
        with torch.no_grad():
            raw_logits = self.model(input_tensor)
        
        probabilities = F.softmax(raw_logits, dim=1).squeeze(0).detach().cpu().numpy()
        
        real_prob = float(probabilities[0])
        fake_prob = float(probabilities[1])
        
        pred_idx = int(np.argmax(probabilities))
        pred_label = self.classes[pred_idx]
        confidence = float(probabilities[pred_idx]) * 100.0
        
        # Generate genuine Grad-CAM on target layer
        cam_raw = self.explainer.generate(input_tensor, target_class=pred_idx)
        
        # Resize Grad-CAM to original image dimensions
        cam_resized = cv2.resize(cam_raw, (orig_w, orig_h))
        
        # Find peak activation coordinates
        y_max, x_max = np.unravel_index(np.argmax(cam_resized), cam_resized.shape)
        rel_x = round((float(x_max) / orig_w) * 100, 1)
        rel_y = round((float(y_max) / orig_h) * 100, 1)
        
        # Identify suspicious focal regions
        suspicious_regions = []
        if rel_y < 35:
            suspicious_regions.append("Forehead & hairline transition blending")
        elif 35 <= rel_y <= 65:
            if rel_x < 45:
                suspicious_regions.append("Left ocular region & peri-orbital textures")
            elif rel_x > 55:
                suspicious_regions.append("Right ocular region & peri-orbital textures")
            else:
                suspicious_regions.append("Nasal bridge & central facial symmetry")
        else:
            suspicious_regions.append("Mouth boundary, lips & mandibular perimeter")
            
        duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
        
        return {
            "prediction": pred_label,
            "confidence": round(confidence, 2),
            "real_score": round(real_prob * 100.0, 2),
            "fake_score": round(fake_prob * 100.0, 2),
            "logits": [round(float(l), 4) for l in raw_logits.squeeze(0).detach().cpu().numpy()],
            "processing_time_ms": duration_ms,
            "architecture": "MobileNetV3-Small (PyTorch)",
            "input_resolution": "260x260 RGB",
            "cam_raw": cam_raw,
            "cam_resized": cam_resized,
            "peak_activation": {"x": int(x_max), "y": int(y_max), "rel_x_pct": rel_x, "rel_y_pct": rel_y},
            "suspicious_regions": suspicious_regions
        }

model_service = DeepfakeModelService()
