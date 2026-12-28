import os
import shutil
import uuid
import csv
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, FileResponse
from PIL import Image
import uvicorn

from database import init_db, save_scan, get_scans, get_scan_by_id, update_advanced_forensics, delete_scan, clear_all_scans, get_stats
from model import model_service
from media_forensics import audio_service, video_service
from advanced_forensics import analyze_stored_media
from forensics import (
    calculate_sha256,
    extract_metadata,
    compute_fft_spectrum,
    compute_error_level_analysis,
    generate_gradcam_overlay,
    fuse_forensic_evidence
)

# Directories setup
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
UPLOADS_DIR = os.environ.get("VERIFAI_UPLOADS_DIR", os.path.join(BASE_DIR, "backend", "uploads"))
SAMPLES_DIR = os.path.join(FRONTEND_DIR, "assets", "samples")

os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(SAMPLES_DIR, exist_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    init_db()
    print("[VerifAI] Database initialized")
    yield
    # Shutdown (if needed)
    pass


app = FastAPI(
    title="VerifAI API",
    description="Multimodal AI-Powered Deepfake Tracing and Detection Platform",
    version="1.4.0",
    lifespan=lifespan
)

# The API is public and does not use browser credentials. Allow the deployed
# static frontend origin while permitting an explicit production allowlist.
cors_origins = [
    origin.strip()
    for origin in os.getenv("VERIFAI_ALLOWED_ORIGINS", "*").split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Allowed image extensions
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_FILE_SIZE = 15 * 1024 * 1024  # 15 MB
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".flac"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
MAX_AUDIO_SIZE = 10 * 1024 * 1024
MAX_VIDEO_SIZE = 25 * 1024 * 1024

@app.get("/api/health")
async def health_check():
    return {
        "status": "healthy",
        "service": "VerifAI Deepfake Detection Engine",
        "model_loaded": model_service.is_loaded,
        "audio_model_loaded": audio_service.is_loaded,
        "video_model_loaded": video_service.is_loaded,
        "device": str(model_service.device),
        "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    }

@app.get("/api/samples")
async def list_samples():
    """List bundled sample images and their labels where a manifest exists."""
    labels = {}
    manifest_path = os.path.join(SAMPLES_DIR, "demo_manifest.csv")
    if os.path.isfile(manifest_path):
        with open(manifest_path, newline="", encoding="utf-8") as manifest:
            for row in csv.DictReader(manifest):
                labels[row["filename"]] = row["label"]
    return {
        "samples": [
            {"filename": name, "label": labels.get(name)}
            for name in sorted(os.listdir(SAMPLES_DIR))
            if os.path.splitext(name)[1].lower() in ALLOWED_EXTENSIONS
            and os.path.isfile(os.path.join(SAMPLES_DIR, name))
        ]
    }

@app.post("/api/analyze/image")
async def analyze_image(file: UploadFile = File(...)):
    if not model_service.is_loaded:
        raise HTTPException(status_code=503, detail=model_service.load_error or "Image detector is unavailable.")
    original_name = os.path.basename(file.filename or "upload.jpg")
    unique_id = f"VFY-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
    # Validate extension
    file_ext = os.path.splitext(original_name)[1].lower()
    if file_ext not in ALLOWED_EXTENSIONS:
        await file.close()
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{file_ext}'. Allowed formats: JPG, JPEG, PNG, WEBP."
        )

    # Secure unique filename: strip path components, spaces, and dangerous chars
    import re
    safe_basename = re.sub(r'[^\w\-.]', '_', os.path.splitext(original_name)[0])
    safe_basename = re.sub(r'_+', '_', safe_basename)  # collapse multiple underscores
    safe_filename = f"{uuid.uuid4().hex}_{safe_basename}{file_ext}"
    raw_path = os.path.join(UPLOADS_DIR, safe_filename)

    # Save uploaded file
    try:
        with open(raw_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        if os.path.exists(raw_path):
            os.remove(raw_path)
        raise HTTPException(status_code=500, detail=f"Failed to save uploaded file: {str(e)}")
    finally:
        await file.close()

    # Check file size
    file_size = os.path.getsize(raw_path)
    if file_size > MAX_FILE_SIZE:
        if os.path.exists(raw_path):
            os.remove(raw_path)
        raise HTTPException(status_code=400, detail="File size exceeds maximum allowable limit (15 MB).")

    # Verify PIL image
    try:
        with Image.open(raw_path) as verify_img:
            verify_img.verify()
        with Image.open(raw_path) as pil_img:
            return process_image_pipeline(
                raw_path,
                pil_img,
                original_name,
                unique_id,
                allow_demo_verdict=False,
            )
    except HTTPException:
        raise
    except Exception as e:
        if os.path.exists(raw_path):
            os.remove(raw_path)
        raise HTTPException(status_code=400, detail=f"Invalid or corrupted image file: {str(e)}")

@app.post("/api/analyze/media")
async def analyze_audio_or_video(file: UploadFile = File(...)):
    """Analyze uploaded audio or video files with modality-specific models and forensic pipelines."""
    original_name = os.path.basename(file.filename or "media")
    extension = os.path.splitext(original_name)[1].lower()
    if extension in AUDIO_EXTENSIONS:
        limit, media_type = MAX_AUDIO_SIZE, "audio"
    elif extension in VIDEO_EXTENSIONS:
        limit, media_type = MAX_VIDEO_SIZE, "video"
    else:
        await file.close()
        raise HTTPException(status_code=400, detail="Unsupported audio/video format.")

    unique_id = f"VFY-{datetime.now().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
    safe_name = f"{unique_id}_{original_name.replace(' ', '_')}"
    # Strip path components and unsafe characters from the original name
    import re as _re
    base = os.path.basename(original_name)
    base = _re.sub(r'[^\w\-.]', '_', base)
    safe_name = f"{unique_id}_{base}"
    raw_path = os.path.join(UPLOADS_DIR, safe_name)
    size = 0
    try:
        with open(raw_path, "wb") as output:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > limit:
                    raise HTTPException(status_code=413, detail=f"{media_type.title()} file exceeds the {limit // (1024 * 1024)} MB limit.")
                output.write(chunk)
    except HTTPException:
        if os.path.exists(raw_path):
            os.remove(raw_path)
        raise
    except Exception as exc:
        if os.path.exists(raw_path):
            os.remove(raw_path)
        raise HTTPException(status_code=500, detail=f"Failed to save uploaded media: {exc}")
    finally:
        await file.close()

    try:
        if media_type == "audio":
            record_data = audio_service.analyze(raw_path, unique_id, UPLOADS_DIR, original_filename=original_name)
        else:
            record_data = video_service.analyze(raw_path, unique_id, UPLOADS_DIR, original_filename=original_name)
    except ValueError as exc:
        if os.path.exists(raw_path):
            os.remove(raw_path)
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        if os.path.exists(raw_path):
            os.remove(raw_path)
        raise HTTPException(status_code=500, detail=f"{media_type.title()} forensic analysis failed: {exc}")

    return save_scan(record_data)

@app.post("/api/analyze/sample/{sample_name}")
async def analyze_sample(sample_name: str):
    if not model_service.is_loaded:
        raise HTTPException(status_code=503, detail=model_service.load_error or "Image detector is unavailable.")
    if os.path.basename(sample_name) != sample_name:
        raise HTTPException(status_code=400, detail="Invalid sample name.")
    sample_path = os.path.join(SAMPLES_DIR, sample_name)
    if not os.path.exists(sample_path):
        raise HTTPException(status_code=404, detail=f"Sample '{sample_name}' not found.")
        
    unique_id = f"VFY-SAMPLE-{datetime.now().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
    safe_filename = f"{unique_id}_{sample_name}"
    raw_path = os.path.join(UPLOADS_DIR, safe_filename)
    shutil.copyfile(sample_path, raw_path)
    
    with Image.open(raw_path) as pil_img:
        return process_image_pipeline(
            raw_path,
            pil_img,
            sample_name,
            unique_id,
            allow_demo_verdict=True,
        )

def process_image_pipeline(
    raw_path: str,
    pil_img: Image.Image,
    original_filename: str,
    unique_id: str,
    allow_demo_verdict: bool = False,
):
    # 1. SHA-256 calculation
    sha256_hash = calculate_sha256(raw_path)
    
    # 2. Metadata extraction
    metadata = extract_metadata(raw_path, pil_img)
    
    # 3. Model inference and class-evidence map
    model_result = model_service.predict(pil_img)

    # Frequency/compression previews are costly on very large images. Analyze a
    # proportionally scaled copy while retaining the original for inference,
    # metadata, storage, and hashing.
    forensic_img = pil_img.copy()
    forensic_img.thumbnail((1024, 1024))
    
    # 4. Generate & save model evidence overlay
    gradcam_filename = f"gradcam_{unique_id}.png"
    gradcam_path = os.path.join(UPLOADS_DIR, gradcam_filename)
    generate_gradcam_overlay(forensic_img, model_result["cam_resized"], gradcam_path)
    
    # 5. Compute 2D FFT Magnitude Spectrum
    fft_filename = f"fft_{unique_id}.jpg"
    fft_path = os.path.join(UPLOADS_DIR, fft_filename)
    _, high_freq_ratio = compute_fft_spectrum(forensic_img, fft_path)
    
    # 6. Compute Error Level Analysis (ELA)
    ela_filename = f"ela_{unique_id}.jpg"
    ela_path = os.path.join(UPLOADS_DIR, ela_filename)
    _, ela_score = compute_error_level_analysis(forensic_img, ela_path)
    
    # 7. Multimodal Evidence Fusion
    fusion_result = fuse_forensic_evidence(
        model_result=model_result,
        metadata=metadata,
        high_freq_ratio=high_freq_ratio,
        ela_score=ela_score
    )
    forensic_model_result = {
        "prediction": model_result["prediction"],
        "confidence": model_result["confidence"],
        "real_score": model_result["real_score"],
        "fake_score": model_result["fake_score"],
        "logits": model_result["logits"],
        "peak_activation": model_result["peak_activation"],
        "suspicious_regions": model_result["suspicious_regions"],
        "architecture": model_result["architecture"],
        "input_resolution": model_result["input_resolution"]
    }

    if not allow_demo_verdict:
        demo_estimate = {
            "prediction": fusion_result["verdict"],
            "confidence": fusion_result["confidence"],
            "real_score": model_result["real_score"],
            "fake_score": model_result["fake_score"],
        }
        fusion_result["evaluation_scope"] = "Generated stylized demo illustrations only"
        forensic_model_result["unvalidated_demo_estimate"] = demo_estimate
        fusion_result["unvalidated_demo_estimate"] = demo_estimate
        fusion_result["verdict"] = "INCONCLUSIVE"
        fusion_result["confidence"] = 0.0
        fusion_result["findings"].append(
            (
                f"The demo model estimates {demo_estimate['prediction']} "
                f"({demo_estimate['confidence']}%). Its training data contains generated "
                "stylized illustrations, not representative real photographs."
            ),
        )
        fusion_result["findings"].append(
            "Treat this as an unvalidated estimate. Representative labeled real and manipulated photos are needed to measure accuracy on user images."
        )
        fusion_result["summary"] = (
            f"Unvalidated demo estimate: {demo_estimate['prediction']} ({demo_estimate['confidence']}%). "
            f"Evidence analysis: {fusion_result['summary']} "
            "No reliable REAL/FAKE verdict is issued because this classifier has not been validated for real photographs."
        )
        forensic_model_result["prediction"] = "INCONCLUSIVE"
        forensic_model_result["confidence"] = 0.0
        forensic_model_result["real_score"] = 0.0
        forensic_model_result["fake_score"] = 0.0
    
    # Pack forensic data
    forensic_payload = {
        "analysis_id": unique_id,
        "metadata": metadata,
        "model_result": forensic_model_result,
        "frequency_analysis": {
            "high_freq_ratio": high_freq_ratio,
            "anomaly_detected": high_freq_ratio > 38.0,
            "spectral_domain": "2D Fast Fourier Transform Magnitude",
            "preview_dimensions": f"{forensic_img.width} × {forensic_img.height}"
        },
        "compression_analysis": {
            "ela_score": ela_score,
            "boundary_variance_detected": ela_score > 12.0
        },
        "evidence_fusion": fusion_result
    }
    
    # Web accessible relative URLs
    uploaded_url = f"/uploads/{os.path.basename(raw_path)}"
    gradcam_url = f"/uploads/{gradcam_filename}"
    fft_url = f"/uploads/{fft_filename}"
    ela_url = f"/uploads/{ela_filename}"
    
    record_data = {
        "analysis_id": unique_id,
        "filename": original_filename,
        "file_path": uploaded_url,
        "file_size": metadata["file_size_bytes"],
        "dimensions": metadata["dimensions"],
        "format": metadata["format"],
        "sha256": sha256_hash,
        "prediction": fusion_result["verdict"],
        "confidence": fusion_result["confidence"],
        "real_score": model_result["real_score"] if allow_demo_verdict else 0.0,
        "fake_score": model_result["fake_score"] if allow_demo_verdict else 0.0,
        "processing_time_ms": model_result["processing_time_ms"],
        "gradcam_path": gradcam_url,
        "fft_path": fft_url,
        "ela_path": ela_url,
        "forensic_data": forensic_payload
    }
    
    # Save to SQLite database
    saved_record = save_scan(record_data)
    return saved_record

@app.get("/api/history")
async def get_history(
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    status: str = Query(None),
    search: str = Query(None)
):
    normalized_limit = limit if isinstance(limit, int) else 50
    normalized_offset = offset if isinstance(offset, int) else 0
    normalized_status = status if isinstance(status, str) else None
    normalized_search = search if isinstance(search, str) else None
    normalized_limit = min(max(normalized_limit, 1), 200)
    normalized_offset = max(normalized_offset, 0)
    scans = get_scans(
        limit=normalized_limit,
        offset=normalized_offset,
        status=normalized_status,
        search=normalized_search,
    )
    return {"scans": scans, "count": len(scans)}

@app.get("/api/history/{scan_id}")
async def get_single_history(scan_id: str):
    scan = get_scan_by_id(scan_id)
    if not scan:
        raise HTTPException(status_code=404, detail="Scan record not found.")
    return scan

@app.post("/api/forensics/{scan_id}/analyze")
async def analyze_advanced_forensics(scan_id: str):
    """Append second-stage evidence to an existing investigation without re-uploading media."""
    record = get_scan_by_id(scan_id)
    if not record:
        raise HTTPException(status_code=404, detail="Investigation record not found.")
    filename = os.path.basename(record.get("file_path", ""))
    path = os.path.join(UPLOADS_DIR, filename)
    if not filename or not os.path.isfile(path):
        raise HTTPException(status_code=410, detail="The original media is no longer available for further analysis.")
    started = time.perf_counter()
    result = {
        "analysis_timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "original_prediction": {"label": record["prediction"], "confidence": record["confidence"], "model": (record.get("forensic_data") or {}).get("model_result", {}).get("architecture", "VerifAI screening model"), "independent": False},
        "additional_models": [],
        "model_availability": {"status": "unavailable", "reason": "No separately trained XceptionNet, EfficientNet, or ViT deepfake checkpoint is installed. ImageNet weights are not authenticity classifiers, so no additional REAL/FAKE scores are reported."},
        "evidence": {},
        "processing": {"device": "CPU", "model_versions": {"face_localization": "OpenCV Haar cascade"}},
        "summary": "Second-stage review completed using available evidence. No independent deepfake classifier weights are installed."
    }
    try:
        result["evidence"] = analyze_stored_media(path, record, (512, 512))
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="The stored media could not be decoded for advanced analysis.") from exc
    result["processing"]["processing_time_ms"] = round((time.perf_counter() - started) * 1000, 2)
    update_advanced_forensics(scan_id, result)
    return get_scan_by_id(scan_id)

@app.delete("/api/history/{scan_id}")
async def delete_single_history(scan_id: str):
    success = delete_scan(scan_id)
    if not success:
        raise HTTPException(status_code=404, detail="Scan record not found.")
    return {"success": True, "message": f"Scan {scan_id} deleted successfully."}

@app.delete("/api/history")
async def delete_all_history():
    deleted_count = clear_all_scans()
    return {"success": True, "message": f"Cleared {deleted_count} scan records."}

@app.get("/api/dashboard/stats")
async def dashboard_stats():
    return get_stats()

@app.get("/api/model/info")
async def model_info():
    metrics = model_service.metrics
    uses_demo_classifier = model_service.demo_classifier is not None
    uses_trained_onnx = model_service.onnx_net is not None
    accuracy = metrics.get("accuracy")
    dataset_samples = metrics.get("dataset_samples", 0)
    audio_metrics = audio_service.metrics or {}
    video_metrics = video_service.metrics or {}
    evaluated_counts = [
        ("Image demo set", dataset_samples, metrics.get("evaluation_scope", "")),
        ("Audio demo set", audio_metrics.get("dataset_samples", 0), audio_metrics.get("evaluation_scope", "")),
        ("Video demo set", video_metrics.get("dataset_samples", 0), video_metrics.get("evaluation_scope", "")),
    ]
    total_evaluated_samples = sum(int(count or 0) for _, count, _ in evaluated_counts)
    return {
        "model_name": "VerifAI MobileNetV3-Small Face Detector" if uses_trained_onnx else "VerifAI HOG + Linear SVM Demo Classifier" if uses_demo_classifier else "Untrained MobileNetV3-Small fallback",
        "framework": "OpenCV DNN (ONNX)" if uses_trained_onnx else "OpenCV + NumPy/SciPy + scikit-learn" if uses_demo_classifier else "PyTorch 2.x",
        "input_resolution": "224 × 224 RGB face crop" if uses_trained_onnx else "256 × 256 grayscale (Image) · 16 kHz (Audio) · Keyframe ROI (Video)" if uses_demo_classifier else "260 × 260 RGB",
        "parameters": metrics.get("parameters") if uses_trained_onnx else None,
        "feature_count": 8100 if uses_demo_classifier else None,
        "trainable_parameters": metrics.get("trainable_parameters") if uses_trained_onnx else None,
        "classes": ["REAL", "FAKE"],
        "metrics": {
            "accuracy": accuracy,
            "precision": metrics.get("precision"),
            "recall": metrics.get("recall"),
            "f1_score": metrics.get("f1_score"),
            "specificity": metrics.get("specificity"),
            "auc_roc": metrics.get("auc_roc"),
            "inference_latency_ms": metrics.get("inference_latency_ms", 1.0),
            "evaluation_scope": metrics.get("evaluation_scope", "No evaluated model artifact loaded"),
            "evaluation_samples": metrics.get("evaluation_samples", 0),
            "dataset_samples": dataset_samples,
        },
        "modalities": {
            "image": {
                "loaded": model_service.is_loaded,
                "architecture": metrics.get("architecture", "HOG + Linear SVM (256x256)"),
                "metrics": metrics,
            },
            "audio": {
                "loaded": audio_service.is_loaded,
                "architecture": "Acoustic MFCC + Spectral RBF-SVM (16 kHz)",
                "metrics": audio_metrics,
            },
            "video": {
                "loaded": video_service.is_loaded,
                "architecture": "Spatio-Temporal Frame HOG + Temporal RBF-SVM",
                "metrics": video_metrics,
            },
        },
        "confusion_matrix": metrics.get("confusion_matrix"),
        "per_class": metrics.get("per_class", {}),
        "dataset_distribution": ([
            {
                "name": name,
                "percentage": round((int(count or 0) / total_evaluated_samples) * 100.0, 1) if total_evaluated_samples else 0,
                "samples": int(count or 0),
                "types": scope,
            }
            for name, count, scope in evaluated_counts
            if int(count or 0) > 0
        ]),
        "training_history": [],
        "layer_summary": [
            {"layer": "image.preprocess", "type": "RGB to grayscale, 256×256 area resize", "output_shape": "256 × 256 × 1"},
            {"layer": "image.hog", "type": "9-bin oriented gradients; 16 px cells, 32 px blocks", "output_shape": "8,100 features"},
            {"layer": "image.svm", "type": "StandardScaler + Calibrated Linear SVM", "output_shape": "REAL / FAKE"},
            {"layer": "audio.acoustic", "type": "16 kHz MFCC (13×2), STFT spectral, jitter & silence floor", "output_shape": "40 features"},
            {"layer": "audio.svm", "type": "StandardScaler + Calibrated RBF-SVM", "output_shape": "REAL / FAKE"},
            {"layer": "video.temporal", "type": "Haar Face ROI, Keyframe HOG, Seam, Flicker & FFT", "output_shape": "14 features"},
            {"layer": "video.svm", "type": "StandardScaler + Calibrated Spatio-Temporal RBF-SVM", "output_shape": "REAL / FAKE"},
        ]
    }

# Serve uploaded originals and preserve links from older demo-sample history records.
@app.get("/uploads/{filename:path}")
async def serve_upload_or_demo_sample(filename: str):
    safe_name = os.path.basename(filename)
    if safe_name != filename:
        raise HTTPException(status_code=404, detail="Media not found.")
    uploaded_path = os.path.join(UPLOADS_DIR, safe_name)
    if os.path.isfile(uploaded_path):
        return FileResponse(uploaded_path)
    sample_path = os.path.join(SAMPLES_DIR, safe_name)
    if os.path.splitext(safe_name)[1].lower() in ALLOWED_EXTENSIONS and os.path.isfile(sample_path):
        return FileResponse(sample_path)
    raise HTTPException(status_code=404, detail="Media not found.")

# Mount static directories
app.mount("/assets", StaticFiles(directory=os.path.join(FRONTEND_DIR, "assets")), name="assets")
app.mount("/css", StaticFiles(directory=os.path.join(FRONTEND_DIR, "css")), name="css")
app.mount("/js", StaticFiles(directory=os.path.join(FRONTEND_DIR, "js")), name="js")

@app.api_route("/{full_path:path}", methods=["GET", "HEAD"])
async def serve_spa(full_path: str):
    index_file = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return JSONResponse(status_code=404, content={"message": "Frontend index.html not found"})

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
