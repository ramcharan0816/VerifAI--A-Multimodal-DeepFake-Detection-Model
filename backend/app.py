import os
import logging
import shutil
import uuid
import base64
import hashlib
import hmac
import json
import re
import secrets
from datetime import datetime
from urllib.parse import quote
from fastapi import FastAPI, File, UploadFile, HTTPException, Query, Header, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import JSONResponse, FileResponse
from starlette.concurrency import run_in_threadpool
from PIL import Image
import uvicorn

from database import init_db, save_scan, get_scans, get_scan_by_id, delete_scan, clear_all_scans, get_stats, create_user, get_user_by_email, get_user_by_username, get_user_by_id, get_token_secret
from model import model_service
from media_models import analyze_audio as run_audio_model, analyze_video as run_video_model
from forensics import (
    calculate_sha256,
    extract_metadata,
    compute_fft_spectrum,
    compute_error_level_analysis,
    generate_gradcam_overlay,
    fuse_forensic_evidence
)

logger = logging.getLogger("verifai.media_detectors")

# Directories setup
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
UPLOADS_DIR = os.path.join(BASE_DIR, "backend", "uploads")
SAMPLES_DIR = os.path.join(FRONTEND_DIR, "assets", "samples")

os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(SAMPLES_DIR, exist_ok=True)

# Initialize database
init_db()

app = FastAPI(
    title="VerifAI API",
    description="Multimodal AI-Powered Deepfake Tracing and Detection Platform",
    version="1.4.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8000",
        "http://127.0.0.1:8000",
        "https://verifai-a-multimodal-deepfake-detec.vercel.app",
        *[origin.strip() for origin in os.getenv("VERIFAI_FRONTEND_ORIGINS", "").split(",") if origin.strip()],
    ],
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Allowed image extensions
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MAX_FILE_SIZE = 15 * 1024 * 1024  # 15 MB
MAX_IMAGE_PIXELS = 20_000_000
# Bound CPU-heavy forensic transforms independently of the uploaded image size.
# The classifier still receives its fixed 260x260 input, while reducing FFT,
# ELA, and Grad-CAM overlay work substantially on small hosted instances.
MAX_FORENSIC_IMAGE_SIZE = (512, 512)
MAX_AUDIO_SIZE = 10 * 1024 * 1024
MAX_VIDEO_SIZE = 25 * 1024 * 1024


async def save_limited_upload(file: UploadFile, limit: int, prefix: str):
    """Save uploads in bounded chunks and remove partial files on failure."""
    ext = os.path.splitext(file.filename or "")[1].lower()
    name = f"{prefix}_{uuid.uuid4().hex}{ext}"
    path = os.path.join(UPLOADS_DIR, name)
    total = 0
    try:
        with open(path, "wb") as output:
            while chunk := await file.read(1024 * 1024):
                total += len(chunk)
                if total > limit:
                    raise HTTPException(status_code=413, detail=f"File exceeds the {limit // (1024 * 1024)} MB limit.")
                output.write(chunk)
    except Exception:
        if os.path.exists(path):
            os.remove(path)
        raise
    return path, total


def repair_sample_preview(scan):
    """Point old sample scans at their bundled source when their copied upload is gone."""
    if not scan:
        return scan
    stored_path = scan.get("file_path", "")
    filename = os.path.basename(stored_path)
    expected_upload = os.path.join(UPLOADS_DIR, filename)
    sample_path = os.path.join(SAMPLES_DIR, filename)
    if stored_path.startswith("/uploads/") and not os.path.isfile(expected_upload) and os.path.isfile(sample_path):
        scan["file_path"] = f"/assets/samples/{quote(filename)}"
    return scan


def _password_hash(password: str, salt: bytes = None) -> str:
    salt = salt or secrets.token_bytes(16)
    derived = hashlib.scrypt(password.encode("utf-8"), salt=salt, n=2**14, r=8, p=1)
    return f"{salt.hex()}${derived.hex()}"

def _password_matches(password: str, encoded: str) -> bool:
    try:
        salt_hex, expected = encoded.split("$", 1)
        return hmac.compare_digest(_password_hash(password, bytes.fromhex(salt_hex)).split("$", 1)[1], expected)
    except (ValueError, TypeError):
        return False

def _issue_token(user_id: int) -> str:
    payload = base64.urlsafe_b64encode(json.dumps({"sub": user_id, "exp": int(datetime.utcnow().timestamp()) + 60 * 60 * 24 * 14}, separators=(",", ":")).encode()).rstrip(b"=").decode()
    signature = hmac.new(get_token_secret().encode(), payload.encode(), hashlib.sha256).digest()
    return payload + "." + base64.urlsafe_b64encode(signature).rstrip(b"=").decode()

async def require_user(authorization: str = Header(default="")):
    scheme, _, token = authorization.partition(" ")
    if scheme.lower() != "bearer" or not token:
        raise HTTPException(status_code=401, detail="Please sign in to continue.")
    try:
        payload, signature = token.split(".", 1)
        expected = base64.urlsafe_b64encode(hmac.new(get_token_secret().encode(), payload.encode(), hashlib.sha256).digest()).rstrip(b"=").decode()
        if not hmac.compare_digest(signature, expected):
            raise ValueError("signature")
        claims = json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
        if int(claims["exp"]) < int(datetime.utcnow().timestamp()):
            raise ValueError("expired")
        user = get_user_by_id(int(claims["sub"]))
        if not user:
            raise ValueError("missing user")
        return user
    except (ValueError, KeyError, TypeError, json.JSONDecodeError):
        raise HTTPException(status_code=401, detail="Your session expired. Please sign in again.")

@app.post("/api/auth/register")
async def register_account(payload: dict):
    email = str(payload.get("email", "")).strip().lower()
    username = str(payload.get("username", "")).strip().lower()
    password = payload.get("password", "")
    if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email) or len(email) > 254:
        raise HTTPException(status_code=422, detail="Enter a valid email address.")
    if not re.fullmatch(r"[a-z0-9_]{3,24}", username):
        raise HTTPException(status_code=422, detail="Username must be 3–24 characters using letters, numbers, or underscores.")
    if not isinstance(password, str) or len(password) < 8 or len(password) > 128:
        raise HTTPException(status_code=422, detail="Password must be 8 to 128 characters.")
    user_id = create_user(email, username, _password_hash(password))
    if not user_id:
        detail = "An account with this email already exists." if get_user_by_email(email) else "That username is already taken."
        raise HTTPException(status_code=409, detail=detail)
    return {"token": _issue_token(user_id), "user": {"id": user_id, "email": email, "username": username}}

@app.post("/api/auth/login")
async def login_account(payload: dict):
    email = str(payload.get("email", "")).strip().lower()
    password = payload.get("password", "")
    user = get_user_by_email(email)
    if not user or not isinstance(password, str) or not _password_matches(password, user["password_hash"]):
        raise HTTPException(status_code=401, detail="Email or password is incorrect.")
    return {"token": _issue_token(user["id"]), "user": {"id": user["id"], "email": user["email"], "username": user["username"]}}

@app.get("/api/auth/me")
async def current_account(user: dict = Depends(require_user)):
    return {"user": user}

@app.post("/api/analyze/audio")
async def analyze_audio(file: UploadFile = File(...), user: dict = Depends(require_user)):
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in {".wav", ".mp3", ".m4a", ".aac", ".ogg", ".flac"}:
        raise HTTPException(status_code=415, detail="Supported audio formats: WAV, MP3, M4A, AAC, OGG, FLAC.")
    path, size = await save_limited_upload(file, MAX_AUDIO_SIZE, "audio")
    try:
        try:
            result = run_audio_model(path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Audio AI detector failed during decode, model loading, or inference")
            raise HTTPException(status_code=503, detail=f"Audio detector could not start or load its model: {exc}") from exc
        payload = {"analysis_id": f"VFY-AUD-{uuid.uuid4().hex[:10].upper()}", "media_type": "audio", "filename": file.filename, "file_path": f"/uploads/{os.path.basename(path)}", "size_bytes": size, "sha256": calculate_sha256(path), "screening": result["model_family"], "verdict": result["prediction"], "confidence": result["confidence"], "real_score": result["real_score"], "fake_score": result["fake_score"], "duration_seconds": result["duration_seconds"], "segments_analyzed": result["segments"], "segment_results": result["segment_results"], "model": result["model"], "processing_time_ms": result["processing_time_ms"], "signals": result["findings"], "note": "AASIST is an anti-spoofing screening model trained on ASVspoof2019 LA; scores are not proof and may generalize poorly to audio outside that domain."}
        save_scan({"analysis_id": payload["analysis_id"], "user_id": user["id"], "filename": file.filename, "file_path": f"/uploads/{os.path.basename(path)}", "file_size": size, "dimensions": f"{result['duration_seconds']} sec", "format": ext.lstrip('.').upper(), "sha256": payload["sha256"], "prediction": payload["verdict"], "confidence": payload["confidence"], "real_score": payload["real_score"], "fake_score": payload["fake_score"], "processing_time_ms": payload["processing_time_ms"], "forensic_data": {"media_type": "audio", "model": payload["model"], "duration_seconds": payload["duration_seconds"], "segments_analyzed": payload["segments_analyzed"], "segment_results": payload["segment_results"], "signals": payload["signals"], "note": payload["note"]}})
        return payload
    except Exception:
        if os.path.exists(path): os.remove(path)
        raise


@app.post("/api/analyze/video")
async def analyze_video(file: UploadFile = File(...), user: dict = Depends(require_user)):
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in {".mp4", ".mov", ".webm", ".avi", ".mkv"}:
        raise HTTPException(status_code=415, detail="Supported video formats: MP4, MOV, WEBM, AVI, MKV.")
    if not model_service.is_loaded:
        raise HTTPException(status_code=503, detail=f"Video screening is unavailable: {model_service.load_error or 'a trained MobileNetV3 checkpoint is required.'}")
    path, size = await save_limited_upload(file, MAX_VIDEO_SIZE, "video")
    try:
        try:
            result = run_video_model(path)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            logger.exception("Video AI detector failed during decode, model loading, or inference")
            raise HTTPException(status_code=503, detail=f"Video detector could not start or load its model: {exc}") from exc
        payload = {"analysis_id": f"VFY-VID-{uuid.uuid4().hex[:10].upper()}", "media_type": "video", "filename": file.filename, "file_path": f"/uploads/{os.path.basename(path)}", "size_bytes": size, "sha256": calculate_sha256(path), "screening": result["model_family"], "verdict": result["prediction"], "confidence": result["confidence"], "real_score": result["real_score"], "fake_score": result["fake_score"], "duration_seconds": result["duration_seconds"], "frames_analyzed": result["frame_count"], "frame_results": result["frame_results"], "model": result["model"], "processing_time_ms": result["processing_time_ms"], "signals": result["findings"], "note": "This model classifies sampled visual frames. It does not assess audio, motion continuity, or lip-sync; treat its scores as screening estimates, not proof."}
        save_scan({"analysis_id": payload["analysis_id"], "user_id": user["id"], "filename": file.filename, "file_path": f"/uploads/{os.path.basename(path)}", "file_size": size, "dimensions": f"{result['duration_seconds']} sec", "format": ext.lstrip('.').upper(), "sha256": payload["sha256"], "prediction": payload["verdict"], "confidence": payload["confidence"], "real_score": payload["real_score"], "fake_score": payload["fake_score"], "processing_time_ms": payload["processing_time_ms"], "forensic_data": {"media_type": "video", "model": payload["model"], "duration_seconds": payload["duration_seconds"], "frames_analyzed": payload["frames_analyzed"], "frame_results": payload["frame_results"], "signals": payload["signals"], "note": payload["note"]}})
        return payload
    except Exception:
        if os.path.exists(path): os.remove(path)
        raise

@app.get("/api/health")
async def health_check():
    return {
        "status": "healthy",
        "service": "VerifAI Deepfake Detection Engine",
        "model_loaded": model_service.is_loaded,
        "model_error": model_service.load_error,
        "device": str(model_service.device),
        "timestamp": datetime.utcnow().isoformat() + "Z"
    }

@app.post("/api/analyze/image")
async def analyze_image(file: UploadFile = File(...), user: dict = Depends(require_user)):
    if not model_service.is_loaded:
        raise HTTPException(status_code=503, detail=f"Image screening is unavailable: {model_service.load_error or 'a trained MobileNetV3 checkpoint is required.'}")
    # Validate extension
    file_ext = os.path.splitext(file.filename)[1].lower()
    if file_ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file format '{file_ext}'. Allowed formats: JPG, JPEG, PNG, WEBP."
        )

    # Secure unique filename
    unique_id = f"VFY-{datetime.now().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
    safe_filename = f"{unique_id}_{file.filename.replace(' ', '_')}"
    raw_path = os.path.join(UPLOADS_DIR, safe_filename)

    # Save uploaded file
    try:
        with open(raw_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to save uploaded file: {str(e)}")

    # Check file size
    file_size = os.path.getsize(raw_path)
    if file_size > MAX_FILE_SIZE:
        if os.path.exists(raw_path):
            os.remove(raw_path)
        raise HTTPException(status_code=400, detail="File size exceeds maximum allowable limit (15 MB).")

    # Verify PIL image
    try:
        pil_img = Image.open(raw_path)
        pil_img.verify()
        pil_img = Image.open(raw_path)  # Reopen after verify
    except Exception as e:
        if os.path.exists(raw_path):
            os.remove(raw_path)
        raise HTTPException(status_code=400, detail=f"Invalid or corrupted image file: {str(e)}")

    if pil_img.width * pil_img.height > MAX_IMAGE_PIXELS:
        os.remove(raw_path)
        raise HTTPException(
            status_code=413,
            detail=f"Image dimensions exceed the {MAX_IMAGE_PIXELS // 1_000_000}-megapixel limit. Resize the image and try again."
        )

    # The model, Grad-CAM, FFT, and ELA work is CPU-bound. Keep it off the
    # asyncio event loop so health checks and other requests remain responsive.
    try:
        return await run_in_threadpool(process_image_pipeline, raw_path, pil_img, file.filename, unique_id, user["id"])
    except Exception as exc:
        logger.exception("Image analysis failed for %s", unique_id)
        raise HTTPException(status_code=500, detail="Image analysis failed. Please try another image.") from exc

@app.post("/api/analyze/sample/{sample_name}")
async def analyze_sample(sample_name: str, user: dict = Depends(require_user)):
    if not model_service.is_loaded:
        raise HTTPException(status_code=503, detail=f"Sample image analysis is unavailable: {model_service.load_error or 'a trained MobileNetV3 checkpoint is required.'}")
    sample_path = os.path.join(SAMPLES_DIR, sample_name)
    if not os.path.exists(sample_path):
        raise HTTPException(status_code=404, detail=f"Sample '{sample_name}' not found.")
        
    unique_id = f"VFY-SAMPLE-{datetime.now().strftime('%Y%m%d%H%M%S')}-{uuid.uuid4().hex[:6].upper()}"
    safe_filename = f"{unique_id}_{sample_name}"
    raw_path = os.path.join(UPLOADS_DIR, safe_filename)
    shutil.copyfile(sample_path, raw_path)
    
    pil_img = Image.open(raw_path)
    return await run_in_threadpool(process_image_pipeline, raw_path, pil_img, sample_name, unique_id, user["id"])

def process_image_pipeline(raw_path: str, pil_img: Image.Image, original_filename: str, unique_id: str, user_id: int):
    # Keep the forensic buffers bounded. FFT, ELA, and the Grad-CAM overlay
    # allocate several full-frame arrays, which can exhaust small instances.
    # 1. SHA-256 calculation
    sha256_hash = calculate_sha256(raw_path)
    
    # 2. Metadata extraction
    metadata = extract_metadata(raw_path, pil_img)

    # Resize the decoded image in place so the full-resolution pixel buffer
    # can be released before model inference and forensic analysis.
    pil_img.thumbnail(MAX_FORENSIC_IMAGE_SIZE, Image.Resampling.LANCZOS)
    forensic_img = pil_img
    
    # 3. PyTorch MobileNetV3-Small Inference & Grad-CAM calculation
    model_result = model_service.predict(forensic_img)
    
    # 4. Generate & save Grad-CAM overlay image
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
    
    # Pack forensic data
    forensic_payload = {
        "analysis_id": unique_id,
        "metadata": metadata,
        "model_result": {
            "prediction": model_result["prediction"],
            "confidence": model_result["confidence"],
            "real_score": model_result["real_score"],
            "fake_score": model_result["fake_score"],
            "logits": model_result["logits"],
            "peak_activation": model_result["peak_activation"],
            "suspicious_regions": model_result["suspicious_regions"],
            "architecture": model_result["architecture"],
            "input_resolution": model_result["input_resolution"]
        },
        "frequency_analysis": {
            "high_freq_ratio": high_freq_ratio,
            "spectral_domain": "2D Fast Fourier Transform Magnitude"
        },
        "compression_analysis": {
            "ela_score": ela_score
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
        "user_id": user_id,
        "filename": original_filename,
        "file_path": uploaded_url,
        "file_size": metadata["file_size_bytes"],
        "dimensions": metadata["dimensions"],
        "format": metadata["format"],
        "sha256": sha256_hash,
        "prediction": fusion_result["verdict"],
        "confidence": fusion_result["confidence"],
        "real_score": model_result["real_score"],
        "fake_score": model_result["fake_score"],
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
    search: str = Query(None),
    user: dict = Depends(require_user)
):
    scans = [repair_sample_preview(scan) for scan in get_scans(user_id=user["id"], limit=limit, offset=offset, status=status, search=search)]
    return {"scans": scans, "count": len(scans)}

@app.get("/api/history/{scan_id}")
async def get_single_history(scan_id: str, user: dict = Depends(require_user)):
    scan = repair_sample_preview(get_scan_by_id(scan_id, user["id"]))
    if not scan:
        raise HTTPException(status_code=404, detail="Scan record not found.")
    return scan

@app.delete("/api/history/{scan_id}")
async def delete_single_history(scan_id: str, user: dict = Depends(require_user)):
    success = delete_scan(scan_id, user["id"])
    if not success:
        raise HTTPException(status_code=404, detail="Scan record not found.")
    return {"success": True, "message": f"Scan {scan_id} deleted successfully."}

@app.delete("/api/history")
async def delete_all_history(user: dict = Depends(require_user)):
    deleted_count = clear_all_scans(user["id"])
    return {"success": True, "message": f"Cleared {deleted_count} scan records."}

@app.get("/api/dashboard/stats")
async def dashboard_stats(user: dict = Depends(require_user)):
    stats = get_stats(user["id"])
    stats["recent_scans"] = [repair_sample_preview(scan) for scan in stats.get("recent_scans", [])]
    return stats

@app.get("/api/model/info")
async def model_info():
    metrics = model_service.metrics
    return {
        "model_name": "VerifAI MobileNetV3-Small Deepfake Classifier",
        "framework": "PyTorch 2.x",
        "input_resolution": "260 × 260 RGB",
        "model_ready": model_service.is_loaded,
        "model_error": model_service.load_error,
        "parameters": metrics.get("parameters"),
        "trainable_parameters": metrics.get("trainable_parameters"),
        "classes": ["REAL", "FAKE"],
        "metrics": {
            "accuracy": metrics.get("accuracy"),
            "precision": metrics.get("precision"),
            "recall": metrics.get("recall"),
            "f1_score": metrics.get("f1_score"),
            "specificity": metrics.get("specificity"),
            "auc_roc": metrics.get("auc_roc"),
            "inference_latency_ms": metrics.get("inference_latency_ms")
        },
        "confusion_matrix": metrics.get("confusion_matrix"),
        "per_class": metrics.get("per_class", {}),
        "dataset_distribution": metrics.get("dataset_distribution", []),
        "training_history": metrics.get("training_history", []),
        "layer_summary": [
            {"layer": "features[0]", "type": "Conv2d (3 -> 16, 3x3)", "output_shape": "16 x 130 x 130"},
            {"layer": "features[1]", "type": "InvertedResidual Block", "output_shape": "16 x 130 x 130"},
            {"layer": "features[2..3]", "type": "InvertedResidual Blocks (stride 2)", "output_shape": "24 x 65 x 65"},
            {"layer": "features[4..6]", "type": "InvertedResidual SE Blocks (stride 2)", "output_shape": "40 x 33 x 33"},
            {"layer": "features[7..8]", "type": "InvertedResidual SE Blocks", "output_shape": "48 x 33 x 33"},
            {"layer": "features[9..11]", "type": "InvertedResidual SE Blocks (stride 2)", "output_shape": "96 x 17 x 17"},
            {"layer": "features[12]", "type": "Conv2dNormActivation (96 -> 576, 1x1)", "output_shape": "576 x 17 x 17"},
            {"layer": "avgpool", "type": "AdaptiveAvgPool2d(1)", "output_shape": "576 x 1 x 1"},
            {"layer": "classifier[0]", "type": "Linear (576 -> 1024) + HardSwish", "output_shape": "1024"},
            {"layer": "classifier[3]", "type": "Linear (1024 -> 2) [REAL, FAKE]", "output_shape": "2"}
        ]
    }

# Mount static directories
app.mount("/uploads", StaticFiles(directory=UPLOADS_DIR), name="uploads")
app.mount("/assets", StaticFiles(directory=os.path.join(FRONTEND_DIR, "assets")), name="assets")
app.mount("/css", StaticFiles(directory=os.path.join(FRONTEND_DIR, "css")), name="css")
app.mount("/js", StaticFiles(directory=os.path.join(FRONTEND_DIR, "js")), name="js")

@app.get("/{full_path:path}")
async def serve_spa(full_path: str):
    index_file = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return JSONResponse(status_code=404, content={"message": "Frontend index.html not found"})

if __name__ == "__main__":
    # Render provides the listening port through PORT (default 10000).
    # Keep 8000 as the local development default.
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)
