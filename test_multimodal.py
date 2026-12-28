"""Comprehensive verification for Image, Audio, Video, and error-handling endpoints."""

import io
import os
import sys
import tempfile

import cv2
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

BACKEND_DIR = os.path.join(os.path.dirname(__file__), "backend")
sys.path.insert(0, BACKEND_DIR)

from app import app
from train_multimodal_classifiers import _synthesize_audio_sample, _synthesize_video_sequence


def _cleanup_scan(client: TestClient, analysis_id: str) -> None:
    if analysis_id:
        client.delete(f"/api/history/{analysis_id}")


def run_multimodal_tests() -> None:
    client = TestClient(app)
    client.__enter__()
    rng = np.random.default_rng(12345)
    created_ids = []

    print("[1/7] Checking /api/health multimodal flags ...")
    health = client.get("/api/health").json()
    assert health["status"] == "healthy"
    assert health["model_loaded"] is True
    assert health["audio_model_loaded"] is True
    assert health["video_model_loaded"] is True

    print("[2/7] Checking all 4 bundled image samples ...")
    expected_images = {
        "authentic_portrait_1.jpg": "REAL",
        "authentic_id_photo_2.jpg": "REAL",
        "deepfake_faceswap_1.jpg": "FAKE",
        "synthetic_diffusion_1.jpg": "FAKE",
    }
    for name, expected in expected_images.items():
        res = client.post(f"/api/analyze/sample/{name}")
        assert res.status_code == 200, f"{name} failed: {res.text}"
        data = res.json()
        created_ids.append(data["analysis_id"])
        print(f"  {name}: {data['prediction']} ({data['confidence']}%) [real={data['real_score']}, fake={data['fake_score']}]")
        assert data["prediction"] == expected, f"Expected {expected} for {name}, got {data['prediction']}"
        assert data["gradcam_path"] and data["fft_path"] and data["ela_path"]

    print("[3/7] Checking unsupported uploaded photos suppress the unvalidated demo verdict ...")
    sample_path = os.path.join(os.path.dirname(__file__), "frontend", "assets", "samples", "authentic_id_photo_2.jpg")
    with open(sample_path, "rb") as image_file:
        res = client.post(
            "/api/analyze/image",
            files={"file": ("authentic_id_photo_2.jpg", image_file, "image/jpeg")},
        )
    assert res.status_code == 200, f"Image upload failed: {res.text}"
    upload_result = res.json()
    created_ids.append(upload_result["analysis_id"])
    assert upload_result["prediction"] == "INCONCLUSIVE"
    assert upload_result["confidence"] == 0
    assert "unvalidated_demo_estimate" not in upload_result["forensic_data"]["model_result"]
    assert "unvalidated_demo_estimate" not in upload_result["forensic_data"]["evidence_fusion"]
    assert "not validated for photographs" in upload_result["forensic_data"]["evidence_fusion"]["findings"][0]
    assert upload_result["real_score"] == 0 and upload_result["fake_score"] == 0

    print("[4/7] Checking /api/analyze/media with REAL and FAKE audio (WAV & OGG) ...")
    with tempfile.TemporaryDirectory() as tmpdir:
        for label, ext in [("REAL", "wav"), ("FAKE", "wav"), ("REAL", "ogg")]:
            wav_path = os.path.join(tmpdir, f"sample_{label.lower()}.{ext}")
            audio_sig = _synthesize_audio_sample(rng, label)
            sf.write(wav_path, audio_sig, 16000)
            with open(wav_path, "rb") as f:
                res = client.post("/api/analyze/media", files={"file": (f"sample_{label.lower()}.{ext}", f, f"audio/{ext}")})
            assert res.status_code == 200, f"Audio {label} ({ext}) failed: {res.text}"
            data = res.json()
            created_ids.append(data["analysis_id"])
            print(f"  Audio {label} (.{ext}): {data['prediction']} ({data['confidence']}%)")
            assert data["prediction"] == label, f"Expected audio {label}, got {data['prediction']}"
            assert data["forensic_data"]["media_type"] == "audio"
            assert data["forensic_data"]["detector_status"] == "active"
            assert data["gradcam_path"] and data["fft_path"] and data["ela_path"]

    print("[5/7] Checking /api/analyze/media with REAL and FAKE video (AVI) ...")
    with tempfile.TemporaryDirectory() as tmpdir:
        for label in ("REAL", "FAKE"):
            vid_path = os.path.join(tmpdir, f"video_{label.lower()}.avi")
            seq = _synthesize_video_sequence(rng, label, num_frames=10)
            writer = cv2.VideoWriter(vid_path, cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (256, 256))
            assert writer.isOpened(), "VideoWriter failed to open"
            for frame in seq:
                writer.write(frame)
            writer.release()

            with open(vid_path, "rb") as f:
                res = client.post("/api/analyze/media", files={"file": (f"video_{label.lower()}.avi", f, "video/x-msvideo")})
            assert res.status_code == 200, f"Video {label} failed: {res.text}"
            data = res.json()
            created_ids.append(data["analysis_id"])
            print(f"  Video {label} (.avi): {data['prediction']} ({data['confidence']}%)")
            assert data["prediction"] == label, f"Expected video {label}, got {data['prediction']}"
            assert data["forensic_data"]["media_type"] == "video"
            assert data["forensic_data"]["temporal_analysis"]["frames_sampled"] >= 6
            assert data["gradcam_path"] and data["fft_path"] and data["ela_path"]

    print("[6/7] Checking error handling for corrupted & unsupported files ...")
    bad_img = client.post("/api/analyze/image", files={"file": ("corrupt.jpg", io.BytesIO(b"not-an-image"), "image/jpeg")})
    assert bad_img.status_code == 400
    bad_ext = client.post("/api/analyze/media", files={"file": ("bad.txt", io.BytesIO(b"hello"), "text/plain")})
    assert bad_ext.status_code == 400
    bad_aud = client.post("/api/analyze/media", files={"file": ("corrupt.wav", io.BytesIO(b"not-a-wav"), "audio/wav")})
    assert bad_aud.status_code == 400
    bad_vid = client.post("/api/analyze/media", files={"file": ("corrupt.mp4", io.BytesIO(b"not-an-mp4"), "video/mp4")})
    assert bad_vid.status_code == 400

    print("[7/7] Cleaning up test scan records ...")
    for sid in created_ids:
        _cleanup_scan(client, sid)
    client.__exit__(None, None, None)

    print("ALL MULTIMODAL & ERROR-HANDLING TESTS PASSED!")


if __name__ == "__main__":
    run_multimodal_tests()
