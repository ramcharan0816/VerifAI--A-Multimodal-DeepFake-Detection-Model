"""Optional second-stage evidence analysis, separate from screening models."""
import os
import cv2
import numpy as np
from PIL import Image


def analyze_stored_media(path: str, record: dict, max_image_size: tuple[int, int]) -> dict:
    source = record.get("forensic_data") or {}
    media_type = source.get("media_type", "image")
    if media_type != "image":
        return {"media_type": media_type, "model_result": source.get("model_result", {}), "temporal_analysis": source.get("temporal_analysis", {}), "acoustic_analysis": source.get("acoustic_analysis", {}), "frequency_domain": source.get("frequency_analysis", {}), "compression_analysis": source.get("compression_analysis", {}), "metadata": source.get("metadata", {}), "findings": source.get("evidence_fusion", {}).get("findings", []), "note": "Existing modality screening evidence. No unsupported additional model was run."}
    with Image.open(path) as image:
        image.load()
        image.thumbnail(max_image_size, Image.Resampling.LANCZOS)
        gray = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
    detector = cv2.CascadeClassifier(cascade_path)
    faces = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30)) if not detector.empty() else []
    return {
        "face_localization": {"method": "OpenCV Haar cascade", "faces_detected": len(faces), "boxes_xywh": [[int(v) for v in box] for box in faces], "note": "Face localization only; no facial landmarks are inferred."},
        "frequency_domain": source.get("frequency_analysis", {}),
        "compression_analysis": source.get("compression_analysis", {}),
        "metadata": source.get("metadata", {}),
        "gradcam_url": record.get("gradcam_path"), "fft_url": record.get("fft_path"), "ela_url": record.get("ela_path"), "sha256": record.get("sha256")
    }
