import os
import hashlib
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
        metadata_notes.append("No hardware camera EXIF tags found (typical of web-scraped or AI-generated media).")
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
    temp_ela_path = output_path + ".tmp.jpg"
    rgb_img = pil_img.convert("RGB")
    rgb_img.save(temp_ela_path, "JPEG", quality=quality)
    try:
        with Image.open(temp_ela_path) as resaved:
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
    finally:
        if os.path.exists(temp_ela_path):
            try:
                os.remove(temp_ela_path)
            except Exception:
                pass

def generate_gradcam_overlay(pil_img: Image.Image, cam_resized: np.ndarray, output_path: str) -> str:
    """
    Save the model heatmap with per-pixel alpha for compositing in the frontend.
    """
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    rgb = np.array(pil_img.convert("RGB"))
    heatmap = cv2.resize(np.nan_to_num(cam_resized), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    heatmap = np.clip(heatmap, 0.0, 1.0)
    heatmap_u8 = (heatmap * 255).astype(np.uint8)
    heatmap_colored = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    alpha = (heatmap * 210).astype(np.uint8)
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
    Evidence Fusion Engine combining:
    1. Active image classifier prediction
    2. 2D FFT Frequency Analysis
    3. Error Level Compression Analysis
    4. Metadata & EXIF provenance
    """
    fake_prob = model_result["fake_score"] / 100.0
    
    # Frequency anomaly indicator (synthetic generators have distinct high freq ratio)
    freq_anomaly = high_freq_ratio > 38.0
    
    # ELA variance indicator
    ela_anomaly = ela_score > 12.0
    
    # Metadata flag
    metadata_flag = metadata.get("metadata_suspicious", False) or not metadata.get("has_exif", False)
    
    # Keep artifact indicators as context. Compression, resizing and missing
    # camera metadata are common in authentic web images and must not overrule
    # the image classifier on their own.
    artifact_score = (
        (fake_prob * 0.65) +
        ((1.0 if freq_anomaly else 0.1) * 0.15) +
        ((min(ela_score / 25.0, 1.0)) * 0.12) +
        ((0.8 if metadata_flag else 0.1) * 0.08)
    )

    final_verdict = model_result.get("prediction", "FAKE" if fake_prob >= 0.5 else "REAL")
    final_confidence = float(model_result.get("confidence", max(model_result["real_score"], model_result["fake_score"])))
    
    # Technical explanation synthesis
    findings = []
    if final_verdict == "FAKE":
        findings.append(f"{model_result.get('architecture', 'Image classifier')} assigned a FAKE score of {model_result['fake_score']}%.")
        if model_result.get("suspicious_regions"):
            findings.append(f"The model evidence map peaked near: {', '.join(model_result['suspicious_regions'])}.")
        if freq_anomaly:
            findings.append(f"2D FFT Magnitude Spectrum shows elevated high-frequency energy ({high_freq_ratio}%), which can also result from resizing or sharpening.")
        if ela_anomaly:
            findings.append(f"Error Level Analysis shows JPEG compression variance ({ela_score} diff); this alone does not establish manipulation.")
        if not metadata.get("has_exif"):
            findings.append("Camera EXIF metadata is absent; web re-encoding commonly removes metadata, so this is not evidence of manipulation.")
    else:
        findings.append(f"{model_result.get('architecture', 'Image classifier')} assigned a REAL score of {model_result['real_score']}%.")
        findings.append("The model evidence map shows the strongest image features used for this classification.")
        findings.append(f"2D FFT high-frequency energy is {high_freq_ratio}%; this is a supporting image statistic, not proof of authenticity.")
        findings.append(f"Error Level Analysis score is {ela_score}; compression artifacts alone do not determine authenticity.")

    if metadata_flag:
        findings.append("Camera EXIF metadata is absent or incomplete; web re-encoding commonly removes metadata, so this is not evidence of manipulation.")
        
    return {
        "verdict": final_verdict,
        "confidence": final_confidence,
        "fusion_score": round(fake_prob, 4),
        "forensic_artifact_score": round(artifact_score, 4),
        "visual_model_weight": 0.65,
        "frequency_weight": 0.15,
        "compression_weight": 0.12,
        "metadata_weight": 0.08,
        "high_freq_ratio": high_freq_ratio,
        "ela_score": ela_score,
        "findings": findings,
        "summary": " ".join(findings[:2])
    }
