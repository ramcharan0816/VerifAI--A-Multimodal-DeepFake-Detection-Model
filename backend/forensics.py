import os
import hashlib
import io
import numpy as np
from PIL import Image, ImageChops, ImageEnhance
from PIL.ExifTags import TAGS
import cv2
from typing import Dict, Any, Tuple

UPLOADS_DIR = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOADS_DIR, exist_ok=True)

def calculate_sha256(filepath: str) -> str:
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()

def extract_metadata(filepath: str, pil_img: Image.Image) -> Dict[str, Any]:
    file_size = os.path.getsize(filepath)
    width, height = pil_img.size
    format_name = pil_img.format or "JPEG"
    color_mode = pil_img.mode
    
    # EXIF extraction
    exif_data = {}
    has_exif = False
    try:
        raw_exif = pil_img._getexif()
        if raw_exif:
            has_exif = True
            for tag_id, value in raw_exif.items():
                tag_name = TAGS.get(tag_id, tag_id)
                # Keep serializable types
                if isinstance(value, (int, float, str)):
                    exif_data[str(tag_name)] = value
                elif isinstance(value, bytes):
                    exif_data[str(tag_name)] = value.decode("utf-8", errors="ignore")[:50]
    except Exception:
        pass
        
    # Compression estimation
    raw_uncompressed_bytes = width * height * 3
    compression_ratio = round(raw_uncompressed_bytes / max(file_size, 1), 2)
    
    metadata_suspicious = False
    metadata_notes = []
    if not has_exif:
        metadata_notes.append("No camera EXIF metadata found; this is common after exports or web re-encoding and does not establish manipulation.")
    else:
        metadata_notes.append(f"Camera metadata detected ({len(exif_data)} tags present).")
        
    if "Software" in exif_data:
        software = exif_data["Software"].lower()
        if any(tool in software for tool in ["photoshop", "gimp", "stable", "midjourney", "deepface"]):
            metadata_suspicious = True
            metadata_notes.append(f"Image processing tool recorded in metadata: {exif_data['Software']}")
            
    return {
        "file_size_bytes": file_size,
        "file_size_formatted": f"{round(file_size / 1024, 1)} KB",
        "dimensions": f"{width} × {height}",
        "width": width,
        "height": height,
        "aspect_ratio": f"{round(width / max(height, 1), 2)}:1",
        "format": format_name,
        "color_mode": color_mode,
        "has_exif": has_exif,
        "exif_tags": exif_data,
        "compression_ratio": f"{compression_ratio}:1",
        "metadata_notes": metadata_notes,
        "metadata_suspicious": metadata_suspicious
    }

def compute_fft_spectrum(pil_img: Image.Image, output_path: str) -> Tuple[str, float]:
    """
    Computes 2D Fast Fourier Transform magnitude spectrum.
    Detects periodic grid and high-frequency checkerboard artifacts typical of GAN/Diffusion upsamplers.
    """
    gray = np.array(pil_img.convert("L")).astype(np.float32)
    
    # 2D FFT & shift low frequencies to center
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    
    # Log magnitude spectrum
    magnitude_spectrum = 20 * np.log(np.abs(fshift) + 1e-8)
    
    # Normalize for display [0, 255]
    norm_spectrum = cv2.normalize(magnitude_spectrum, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    
    # Apply cybersecurity emerald/mint/dark teal colormap
    # Using COLORMAP_VIRIDIS or customized cyber palette
    colored_fft = cv2.applyColorMap(norm_spectrum, cv2.COLORMAP_VIRIDIS)
    
    cv2.imwrite(output_path, colored_fft)
    
    # Compute high-frequency energy ratio
    h, w = gray.shape
    cy, cx = h // 2, w // 2
    r = min(h, w) // 4
    
    # Mask central low frequencies
    y, x = np.ogrid[:h, :w]
    high_freq_mask = ((x - cx)**2 + (y - cy)**2) > (r**2)
    
    high_freq_energy = np.sum(np.abs(fshift)[high_freq_mask])
    total_energy = np.sum(np.abs(fshift)) + 1e-8
    high_freq_ratio = float(high_freq_energy / total_energy)
    
    return output_path, round(high_freq_ratio * 100, 2)

def compute_error_level_analysis(pil_img: Image.Image, output_path: str, quality: int = 90) -> Tuple[str, float]:
    """
    Performs Error Level Analysis (ELA) by re-saving at known JPEG quality
    and scaling the differential. Inconsistent compression rates indicate splicing.
    """
    try:
        rgb_img = pil_img.convert("RGB")
        with io.BytesIO() as encoded_jpeg:
            rgb_img.save(encoded_jpeg, format="JPEG", quality=quality)
            encoded_jpeg.seek(0)
            with Image.open(encoded_jpeg) as resaved:
                diff = ImageChops.difference(rgb_img, resaved)
        
        # Extrema of differences
        extrema = diff.getextrema()
        max_diff = max([ex[1] for ex in extrema]) if extrema else 1
        scale = 255.0 / max(max_diff, 1)
        
        ela_img = ImageEnhance.Brightness(diff).enhance(scale)
        ela_img.save(output_path)
        
        # Calculate mean error level
        diff_arr = np.array(diff)
        mean_err = float(np.mean(diff_arr))
        
        return output_path, round(mean_err, 2)
    except Exception:
        return "", 0.0

def generate_gradcam_overlay(pil_img: Image.Image, cam_resized: np.ndarray, output_path: str) -> str:
    """
    Save a transparent Grad-CAM heatmap aligned to the original input image.
    """
    cam_resized = np.clip(cam_resized, 0.0, 1.0)
    heatmap = (cam_resized * 255).astype(np.uint8)
    heatmap_colored = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    alpha = (cam_resized * 210).astype(np.uint8)
    overlay = np.dstack((heatmap_colored, alpha))
    Image.fromarray(overlay, mode="RGBA").save(output_path)
    return output_path

def fuse_forensic_evidence(
    model_result: Dict[str, Any],
    metadata: Dict[str, Any],
    high_freq_ratio: float,
    ela_score: float
) -> Dict[str, Any]:
    """
    Keep the classifier verdict separate from unvalidated forensic measurements.
    """
    fake_prob = model_result["fake_score"] / 100.0
    final_verdict = model_result["prediction"]
    final_confidence = model_result["confidence"]
    findings = [
        f"MobileNetV3-Small screening score: {model_result['real_score']}% authentic and {model_result['fake_score']}% manipulated."
    ]
    if model_result.get("suspicious_regions"):
        findings.append(
            f"Grad-CAM peak attention is near {', '.join(model_result['suspicious_regions'])}; this is approximate model attention, not a manipulation mask."
        )
    findings.append(f"Measured high-frequency spectral ratio: {high_freq_ratio}%; this signal does not change the classifier verdict.")
    findings.append(f"Measured mean JPEG error level: {ela_score}; this signal does not change the classifier verdict.")
    if not metadata.get("has_exif"):
        findings.append("No camera EXIF metadata was found; metadata absence alone is not evidence of manipulation.")
    if metadata.get("metadata_suspicious"):
        findings.append("Image software metadata was found; it is provenance context, not proof of manipulation.")
        
    return {
        "verdict": final_verdict,
        "confidence": final_confidence,
        "fusion_score": round(fake_prob, 4),
        "visual_model_weight": 1.0,
        "frequency_weight": 0.0,
        "compression_weight": 0.0,
        "metadata_weight": 0.0,
        "high_freq_ratio": high_freq_ratio,
        "ela_score": ela_score,
        "findings": findings,
        "summary": " ".join(findings[:2])
    }
