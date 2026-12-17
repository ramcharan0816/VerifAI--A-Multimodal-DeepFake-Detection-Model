import os
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

BACKEND_DIR = os.path.join(os.path.dirname(__file__), "backend")
sys.path.insert(0, BACKEND_DIR)

import model
from forensics import fuse_forensic_evidence, generate_gradcam_overlay
from model import DeepfakeModelService


class ModelReadinessTests(unittest.TestCase):
    def make_service(self):
        service = DeepfakeModelService.__new__(DeepfakeModelService)
        service.model = torch.nn.Linear(1, 1)
        service.device = torch.device("cpu")
        service.metrics = {}
        service.is_loaded = True
        service.load_error = None
        return service

    def test_missing_checkpoint_disables_image_and_video_inference(self):
        service = self.make_service()
        with patch.object(model, "WEIGHTS_PATH", "missing-trained-checkpoint.pth"), \
                patch("model.os.path.exists", return_value=False):
            service.load_checkpoint()

        self.assertFalse(service.is_loaded)
        with self.assertRaisesRegex(RuntimeError, "not found"):
            service.predict(Image.new("RGB", (8, 8)))
        with self.assertRaisesRegex(RuntimeError, "not found"):
            service.predict_frame(Image.new("RGB", (8, 8)))

    def test_invalid_checkpoint_is_not_reported_as_loaded(self):
        service = self.make_service()
        with patch.object(model, "WEIGHTS_PATH", "invalid-checkpoint.pth"), \
                patch("model.os.path.exists", return_value=True), \
                patch.object(model.torch, "load", side_effect=ValueError("invalid checkpoint")):
            service.load_checkpoint()

        self.assertFalse(service.is_loaded)
        self.assertIn("could not be loaded", service.load_error)

    def test_metadata_and_image_artifacts_cannot_override_model_verdict(self):
        result = fuse_forensic_evidence(
            {
                "prediction": "REAL",
                "confidence": 90.0,
                "real_score": 90.0,
                "fake_score": 10.0,
                "suspicious_regions": [],
            },
            {"has_exif": False, "metadata_suspicious": True},
            high_freq_ratio=99.0,
            ela_score=100.0,
        )

        self.assertEqual(result["verdict"], "REAL")
        self.assertEqual(result["confidence"], 90.0)
        self.assertIn("not evidence of manipulation", " ".join(result["findings"]))

    def test_gradcam_output_is_heatmap_alpha_not_a_second_composite(self):
        source = Image.new("RGB", (4, 4), (20, 40, 60))
        cam = np.zeros((4, 4), dtype=np.float32)
        cam[1:3, 1:3] = 1.0
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = os.path.join(temp_dir, "gradcam.png")
            generate_gradcam_overlay(source, cam, output_path)
            with Image.open(output_path) as overlay:
                self.assertEqual(overlay.mode, "RGBA")
                self.assertEqual(overlay.getpixel((0, 0))[3], 0)
                self.assertEqual(overlay.getpixel((1, 1))[3], 210)


if __name__ == "__main__":
    unittest.main()
