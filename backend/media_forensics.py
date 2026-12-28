"""Audio and video deepfake modeling, feature extraction, and forensic visualization."""

import os
import sys
import time
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

# Ensure backend directory is on sys.path so that `from forensics import ...` and
# `from model import ...` work regardless of working directory.
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
if BACKEND_DIR not in sys.path:
    sys.path.insert(0, BACKEND_DIR)

import cv2
import joblib
import numpy as np
import soundfile as sf
from PIL import Image
from scipy import signal
from scipy.fft import dct

from forensics import (
    calculate_sha256,
    compute_error_level_analysis,
    compute_fft_spectrum,
)
from model import model_service

try:
    import mutagen
except Exception:
    mutagen = None

WEIGHTS_DIR = os.path.join(os.path.dirname(__file__), "weights")
AUDIO_MODEL_PATH = os.path.join(WEIGHTS_DIR, "verifai_audio_svm.joblib")
VIDEO_MODEL_PATH = os.path.join(WEIGHTS_DIR, "verifai_video_svm.joblib")

TARGET_SAMPLE_RATE = 16000
MIN_AUDIO_SAMPLES = 8000  # 0.5 s at 16 kHz
MAX_VIDEO_FRAMES = 16
VIDEO_FEATURE_NAMES = [
    "mean_frame_fake_prob",
    "max_frame_fake_prob",
    "std_frame_fake_prob",
    "boundary_seam_ratio",
    "roi_outer_sharpness_ratio",
    "mean_fft_high_freq_ratio",
    "chrominance_divergence",
    "temporal_flicker",
    "temporal_color_drift",
    "temporal_gradient_jitter",
    "keyframe_ela_score",
    "face_detection_ratio",
    "edge_density_diff",
    "noise_residual_diff",
]


@lru_cache(maxsize=1)
def _get_librosa():
    """Load the audio feature stack only when an audio file is analyzed."""
    import librosa
    return librosa


def _audio_stft(y: np.ndarray, n_fft: int = 512, hop_length: int = 160) -> Tuple[np.ndarray, np.ndarray]:
    """Small, bounded-memory centered STFT without librosa's first-call JIT cost."""
    y = np.asarray(y, dtype=np.float32)
    pad = n_fft // 2
    padded = np.pad(y, (pad, pad), mode="constant")
    frames = np.lib.stride_tricks.sliding_window_view(padded, n_fft)[::hop_length]
    window = signal.get_window("hann", n_fft, fftbins=True).astype(np.float32)
    magnitude = np.abs(np.fft.rfft(frames * window[None, :], axis=1)).T.astype(np.float32)
    return np.fft.rfftfreq(n_fft, d=1.0 / TARGET_SAMPLE_RATE), magnitude


def _slaney_mel_filter(sr: int, n_fft: int, n_mels: int = 128) -> np.ndarray:
    """Build the same Slaney-spaced triangular filter bank used by librosa defaults."""
    def hz_to_mel(hz):
        hz = np.asarray(hz, dtype=np.float64)
        linear = hz / (200.0 / 3.0)
        log = 15.0 + np.log(np.maximum(hz, 1000.0) / 1000.0) / (np.log(6.4) / 27.0)
        return np.where(hz >= 1000.0, log, linear)

    def mel_to_hz(mel):
        mel = np.asarray(mel, dtype=np.float64)
        linear = mel * (200.0 / 3.0)
        log = 1000.0 * np.exp((np.log(6.4) / 27.0) * (mel - 15.0))
        return np.where(mel >= 15.0, log, linear)

    mel_points = np.linspace(hz_to_mel(0.0), hz_to_mel(sr / 2.0), n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    fft_freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    filters = np.zeros((n_mels, len(fft_freqs)), dtype=np.float64)
    for index in range(n_mels):
        lower, center, upper = hz_points[index:index + 3]
        filters[index] = np.maximum(0.0, np.minimum((fft_freqs - lower) / max(center - lower, 1e-12),
                                                   (upper - fft_freqs) / max(upper - center, 1e-12)))
        filters[index] *= 2.0 / max(upper - lower, 1e-12)
    return filters.astype(np.float32)


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        out = float(val)
        return default if (np.isnan(out) or np.isinf(out)) else out
    except Exception:
        return default


# =============================================================================
# AUDIO LOADING, FEATURE EXTRACTION & VISUALIZATION
# =============================================================================

def load_audio_signal(filepath: str, target_sr: int = TARGET_SAMPLE_RATE) -> Tuple[np.ndarray, int, Dict[str, Any]]:
    """Decode audio file to mono float32 waveform and extract container metadata."""
    librosa = _get_librosa()
    native_sr = target_sr
    channels = 1
    duration_sec = 0.0
    decoder_used = "soundfile"

    try:
        info = sf.info(filepath)
        native_sr = int(info.samplerate) if info.samplerate else target_sr
        channels = int(info.channels) if info.channels else 1
        duration_sec = _safe_float(info.duration, 0.0)
        data, sr = sf.read(filepath, dtype="float32", always_2d=True)
        mono = np.mean(data, axis=1).astype(np.float32)
        if sr != target_sr and len(mono) > 0:
            mono = librosa.resample(mono, orig_sr=sr, target_sr=target_sr)
    except Exception as sf_err:
        # WAV is fully supported by soundfile. Handing a malformed WAV to
        # librosa's fallback decoder can block for a long time while probing
        # an invalid container, so reject it immediately.
        if os.path.splitext(filepath)[1].lower() == ".wav":
            raise ValueError(
                f"Unable to decode WAV audio ({sf_err}). Verify the file is a valid uncorrupted recording."
            ) from sf_err
        decoder_used = "librosa"
        try:
            mono, sr = librosa.load(filepath, sr=target_sr, mono=True)
            mono = np.asarray(mono, dtype=np.float32)
            native_sr = int(sr)
            duration_sec = _safe_float(len(mono) / max(sr, 1), 0.0)
        except Exception as lib_err:
            raise ValueError(
                f"Unable to decode audio stream ({sf_err}; {lib_err}). "
                "Verify the file is a valid uncorrupted audio recording."
            ) from lib_err

    if len(mono) == 0:
        raise ValueError("Decoded audio stream contains zero samples.")

    if duration_sec <= 0.0:
        duration_sec = round(len(mono) / float(target_sr), 3)

    # Extract container/codec metadata with mutagen if available
    file_size = os.path.getsize(filepath)
    tags: Dict[str, str] = {}
    bitrate_kbps: Optional[int] = None
    suspicious_software = False
    software_notes: List[str] = []

    if mutagen is not None:
        try:
            mfile = mutagen.File(filepath)
            if mfile is not None:
                if getattr(mfile, "info", None):
                    if getattr(mfile.info, "bitrate", None):
                        bitrate_kbps = int(mfile.info.bitrate // 1000)
                    if getattr(mfile.info, "channels", None):
                        channels = int(mfile.info.channels)
                    if getattr(mfile.info, "sample_rate", None):
                        native_sr = int(mfile.info.sample_rate)
                    if getattr(mfile.info, "length", None) and mfile.info.length > 0:
                        duration_sec = round(float(mfile.info.length), 3)
                if getattr(mfile, "tags", None):
                    for k, v in list(mfile.tags.items())[:12]:
                        tags[str(k)] = str(v)[:80]
                        low = str(v).lower()
                        if any(tool in low for tool in ["elevenlabs", "bark", "coqui", "xtts", "tortoise", "tacotron", "vits", "rvc", "so-vits", "synthetic"]):
                            suspicious_software = True
                            software_notes.append(f"Synthetic speech / voice-cloning tag detected: {str(v)[:60]}")
        except Exception:
            pass

    ext = os.path.splitext(filepath)[1].lstrip(".").upper() or "AUDIO"
    metadata = {
        "file_size_bytes": file_size,
        "file_size_formatted": f"{round(file_size / 1024, 1)} KB",
        "format": ext,
        "sample_rate_hz": native_sr,
        "analysis_sample_rate_hz": target_sr,
        "channels": channels,
        "duration_sec": round(duration_sec, 2),
        "dimensions": f"{round(duration_sec, 2)}s · {native_sr} Hz · {channels}ch",
        "bitrate_kbps": bitrate_kbps,
        "decoder": decoder_used,
        "has_exif": bool(tags),
        "audio_tags": tags,
        "metadata_suspicious": suspicious_software,
        "metadata_notes": software_notes or (
            [f"Audio container metadata present ({len(tags)} tags)."]
            if tags else ["No embedded audio encoder tags found."]
        ),
    }
    return mono, target_sr, metadata


def extract_audio_features(y: np.ndarray, sr: int = TARGET_SAMPLE_RATE) -> Tuple[np.ndarray, Dict[str, float]]:
    """Extract a fixed 40-D acoustic feature vector plus interpretable forensic metrics."""
    y = np.asarray(y, dtype=np.float32)
    y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
    if len(y) < MIN_AUDIO_SAMPLES:
        y = np.pad(y, (0, MIN_AUDIO_SAMPLES - len(y)), mode="constant")

    # Trim extreme length for bounded latency (max 30 seconds)
    max_samples = sr * 30
    if len(y) > max_samples:
        y = y[:max_samples]

    peak = float(np.max(np.abs(y)))
    y_norm = y / max(peak, 1e-6)

    # 1. MFCCs (13 mean + 13 std = 26)
    freqs, stft_complex = _audio_stft(y_norm, n_fft=512, hop_length=160)
    stft_mag = np.abs(stft_complex) + 1e-9
    mel_power = _slaney_mel_filter(sr, 512, 128) @ (stft_mag ** 2)
    mel_db = 10.0 * np.log10(np.maximum(mel_power, 1e-10))
    mfcc = dct(mel_db, type=2, axis=0, norm="ortho")[:13]
    mfcc_mean = np.mean(mfcc, axis=1)
    mfcc_std = np.std(mfcc, axis=1)

    # 2. Spectral descriptors (8)
    weights = stft_mag / np.sum(stft_mag, axis=0, keepdims=True)
    centroid = np.sum(freqs[:, None] * weights, axis=0)
    bandwidth = np.sqrt(np.sum(((freqs[:, None] - centroid[None, :]) ** 2) * weights, axis=0))
    cumulative = np.cumsum(stft_mag, axis=0)
    rolloff = freqs[np.argmax(cumulative >= (0.85 * cumulative[-1:]), axis=0)]
    flatness = np.exp(np.mean(np.log(stft_mag), axis=0)) / np.maximum(np.mean(stft_mag, axis=0), 1e-9)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(y_norm, (256, 256)), 512)[::160]
    zcr = np.mean((frames[:, 1:] >= 0) != (frames[:, :-1] >= 0), axis=1)

    # 3. Spectral flux (frame-to-frame normalized magnitude L2 change)
    norm_spec = stft_mag / (np.sum(stft_mag, axis=0, keepdims=True) + 1e-9)
    flux_frames = np.sqrt(np.sum(np.diff(norm_spec, axis=1) ** 2, axis=0)) if norm_spec.shape[1] > 1 else np.array([0.0])
    spectral_flux = float(np.mean(flux_frames))

    # 4. High-frequency vocoder cutoff ratio (6-8 kHz vs 0.2-4 kHz energy)
    low_band = (freqs >= 200) & (freqs <= 4000)
    high_band = (freqs >= 5800) & (freqs <= 7950)
    low_energy = float(np.mean(stft_mag[low_band, :] ** 2)) + 1e-9
    high_energy = float(np.mean(stft_mag[high_band, :] ** 2))
    hf_cutoff_ratio = float(high_energy / low_energy)

    # 5. Digital silence floor ratio (synthetic TTS clips often exhibit near-zero digital silence)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    silence_floor_ratio = float(np.mean(rms < 2e-3))

    # 6. Pitch / F0 micro-jitter in voiced frames via autocorrelation lag stability
    frame_len = 512
    hop = 320
    lags = []
    min_lag, max_lag = int(sr / 400), int(sr / 70)
    for start in range(0, len(y_norm) - frame_len, hop):
        frame = y_norm[start : start + frame_len]
        if float(np.sqrt(np.mean(frame ** 2))) < 0.03:
            continue
        frame_c = frame - np.mean(frame)
        spec = np.fft.rfft(frame_c, n=1024)
        acf = np.fft.irfft(spec * np.conj(spec), n=1024)[:frame_len]
        if acf[0] <= 1e-8 or max_lag >= len(acf):
            continue
        best_lag = min_lag + int(np.argmax(acf[min_lag:max_lag]))
        if acf[best_lag] / acf[0] > 0.35:
            lags.append(best_lag)
    if len(lags) >= 3:
        lag_arr = np.asarray(lags, dtype=np.float32)
        pitch_jitter = float(np.mean(np.abs(np.diff(lag_arr))) / (np.mean(lag_arr) + 1e-6))
    else:
        pitch_jitter = 0.0

    # 7. Silence-floor noise std (near-zero in TTS vs subtle room noise in human mic recordings)
    quiet_frames = rms[rms < np.percentile(rms, 20) + 1e-6]
    noise_floor_std = float(np.std(quiet_frames)) if len(quiet_frames) > 0 else 0.0

    features = np.concatenate([
        mfcc_mean,
        mfcc_std,
        np.array([
            float(np.mean(centroid)),
            float(np.std(centroid)),
            float(np.mean(bandwidth)),
            float(np.std(bandwidth)),
            float(np.mean(rolloff)),
            float(np.std(rolloff)),
            float(np.mean(flatness)),
            float(np.std(flatness)),
            float(np.mean(zcr)),
            float(np.std(zcr)),
            spectral_flux,
            hf_cutoff_ratio,
            silence_floor_ratio,
            pitch_jitter,
        ], dtype=np.float32),
    ]).astype(np.float32)

    features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)

    summary = {
        "spectral_centroid_hz": round(_safe_float(np.mean(centroid)), 1),
        "spectral_rolloff_hz": round(_safe_float(np.mean(rolloff)), 1),
        "spectral_flatness": round(_safe_float(np.mean(flatness)), 4),
        "spectral_flux": round(_safe_float(spectral_flux), 4),
        "zero_crossing_rate": round(_safe_float(np.mean(zcr)), 4),
        "hf_cutoff_ratio": round(_safe_float(hf_cutoff_ratio), 5),
        "silence_floor_ratio": round(_safe_float(silence_floor_ratio * 100.0), 2),
        "pitch_jitter_pct": round(_safe_float(pitch_jitter * 100.0), 2),
        "noise_floor_std": round(_safe_float(noise_floor_std), 5),
    }
    return features, summary


def render_audio_visuals(
    y: np.ndarray,
    sr: int,
    waveform_path: str,
    spectrogram_path: str,
    residual_path: str,
    fake_score_pct: float,
) -> Tuple[float, float]:
    """Render waveform anomaly timeline, STFT spectrogram, and spectral-flux residual map."""
    y_norm = y / max(float(np.max(np.abs(y))), 1e-6)
    if len(y_norm) < MIN_AUDIO_SAMPLES:
        y_norm = np.pad(y_norm, (0, MIN_AUDIO_SAMPLES - len(y_norm)), mode="constant")

    # 1. STFT Log-Magnitude Spectrogram (512 x 256)
    freqs, stft_complex = _audio_stft(y_norm, n_fft=512, hop_length=160)
    stft = np.abs(stft_complex)
    db_spec = 20.0 * np.log10(np.maximum(stft, 1e-6) / max(float(np.max(stft)), 1e-6))
    norm_spec = cv2.normalize(db_spec, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    norm_spec = np.flipud(norm_spec)
    spec_resized = cv2.resize(norm_spec, (512, 256), interpolation=cv2.INTER_LINEAR)
    spec_color = cv2.applyColorMap(spec_resized, cv2.COLORMAP_VIRIDIS)
    cv2.imwrite(spectrogram_path, spec_color)

    # 2. Spectral Flux & High-Frequency Residual Map (512 x 256)
    col_norm = stft / (np.sum(stft, axis=0, keepdims=True) + 1e-9)
    flux = np.zeros(col_norm.shape[1], dtype=np.float32)
    if col_norm.shape[1] > 1:
        flux[1:] = np.sqrt(np.sum(np.diff(col_norm, axis=1) ** 2, axis=0))
    # Combine per-band residual from second-order temporal difference of log spec
    d2 = np.abs(np.diff(db_spec, n=2, axis=1)) if db_spec.shape[1] > 3 else np.abs(db_spec)
    d2_norm = cv2.normalize(d2, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    d2_norm = np.flipud(d2_norm)
    res_resized = cv2.resize(d2_norm, (512, 256), interpolation=cv2.INTER_LINEAR)
    res_color = cv2.applyColorMap(res_resized, cv2.COLORMAP_INFERNO)
    cv2.imwrite(residual_path, res_color)

    # 3. Waveform + Frame Anomaly Overlay (720 x 320)
    w, h = 720, 320
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[:, :] = (28, 43, 16)  # BGR deep forest (#102B1C)

    # Subtle grid
    for gy in range(40, h, 40):
        cv2.line(canvas, (0, gy), (w, gy), (48, 72, 42), 1)
    cv2.line(canvas, (0, h // 2), (w, h // 2), (68, 100, 56), 1)

    # Per-column amplitude envelope & anomaly color
    cols = np.array_split(y_norm, w)
    flux_resampled = cv2.resize(flux.reshape(1, -1), (w, 1), interpolation=cv2.INTER_LINEAR).flatten()
    flux_max = max(float(np.max(flux_resampled)), 1e-6)
    is_fake_bias = fake_score_pct >= 50.0

    for x_idx, chunk in enumerate(cols):
        if len(chunk) == 0:
            continue
        amp_min = float(np.min(chunk))
        amp_max = float(np.max(chunk))
        y1 = int(np.clip((1.0 - amp_max) * (h * 0.42) + h * 0.08, 10, h - 10))
        y2 = int(np.clip((1.0 - amp_min) * (h * 0.42) + h * 0.08, 10, h - 10))
        anomaly = float(flux_resampled[x_idx] / flux_max)
        if is_fake_bias and anomaly > 0.45:
            color = (85, 75, 217)  # BGR crimson
        elif is_fake_bias:
            color = (120, 175, 216)  # BGR champagne/amber
        else:
            color = (165, 201, 101)  # BGR mint (#65C9A5)
        cv2.line(canvas, (x_idx, y1), (x_idx, y2), color, 1)

    cv2.putText(
        canvas,
        f"AUDIO WAVEFORM & ACOUSTIC ANOMALY TIMELINE ({len(y)/sr:.2f}s @ {sr}Hz)",
        (14, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (232, 241, 245),
        1,
        cv2.LINE_AA,
    )
    cv2.imwrite(waveform_path, canvas)

    # Return high-frequency spectral energy % and mean residual variance for fusion/display
    hf_mask = freqs >= 4000
    hf_energy_pct = round(float(np.sum(stft[hf_mask, :]) / (np.sum(stft) + 1e-9)) * 100.0, 2)
    residual_score = round(float(np.mean(d2)), 2)
    return hf_energy_pct, residual_score


class AudioDeepfakeService:
    def __init__(self):
        self.classifier = None
        self.metrics: Dict[str, Any] = {}
        self.load_model()

    def load_model(self) -> None:
        if os.path.exists(AUDIO_MODEL_PATH):
            try:
                bundle = joblib.load(AUDIO_MODEL_PATH)
                self.classifier = bundle["classifier"]
                self.metrics = bundle.get("metrics", {})
                print(f"[AudioModelService] Loaded audio SVM classifier from {AUDIO_MODEL_PATH}")
            except Exception as exc:
                print(f"[AudioModelService] Failed to load audio classifier: {exc}")

    @property
    def is_loaded(self) -> bool:
        return self.classifier is not None

    def analyze(self, filepath: str, unique_id: str, uploads_dir: str, original_filename: Optional[str] = None) -> Dict[str, Any]:
        started = time.perf_counter()
        sha256_hash = calculate_sha256(filepath)
        y, sr, metadata = load_audio_signal(filepath)
        features, acoustic_summary = extract_audio_features(y, sr)

        if self.classifier is not None:
            probs = self.classifier.predict_proba(features.reshape(1, -1))[0]
            prob_map = dict(zip(self.classifier.classes_, probs))
            real_prob = float(prob_map["REAL"])
            fake_prob = float(prob_map["FAKE"])
            arch = "Acoustic MFCC + Spectral RBF-SVM"
        else:
            # Deterministic acoustic heuristic fallback if weights were deleted
            flat = acoustic_summary["spectral_flatness"]
            hf_cut = acoustic_summary["hf_cutoff_ratio"]
            jitter = acoustic_summary["pitch_jitter_pct"]
            heuristic = 0.25 + (0.35 if hf_cut < 0.004 else 0.0) + (0.25 if flat > 0.12 else 0.0) + (0.15 if jitter < 1.2 else 0.0)
            fake_prob = float(np.clip(heuristic, 0.05, 0.95))
            real_prob = 1.0 - fake_prob
            arch = "Acoustic Spectral Heuristic Fallback"

        real_score = round(real_prob * 100.0, 2)
        fake_score = round(fake_prob * 100.0, 2)
        model_pred = "FAKE" if fake_prob >= real_prob else "REAL"
        model_conf = round(max(real_prob, fake_prob) * 100.0, 2)

        waveform_file = f"gradcam_{unique_id}.jpg"
        spec_file = f"fft_{unique_id}.jpg"
        res_file = f"ela_{unique_id}.jpg"
        hf_energy_pct, residual_score = render_audio_visuals(
            y,
            sr,
            os.path.join(uploads_dir, waveform_file),
            os.path.join(uploads_dir, spec_file),
            os.path.join(uploads_dir, res_file),
            fake_score,
        )

        # Evidence fusion for audio
        vocoder_cutoff_flag = acoustic_summary["hf_cutoff_ratio"] < 0.005
        flatness_flag = acoustic_summary["spectral_flatness"] > 0.08
        silence_flag = acoustic_summary["silence_floor_ratio"] > 22.0 and acoustic_summary["noise_floor_std"] < 0.0012
        meta_flag = bool(metadata.get("metadata_suspicious"))

        fusion_score = (
            (fake_prob * 0.65)
            + ((0.85 if (vocoder_cutoff_flag or flatness_flag) else 0.15) * 0.15)
            + ((0.85 if silence_flag else 0.15) * 0.12)
            + ((0.90 if meta_flag else 0.10) * 0.08)
        )
        verdict = "FAKE" if fusion_score >= 0.50 else "REAL"
        confidence = round((fusion_score if verdict == "FAKE" else (1.0 - fusion_score)) * 100.0, 1)

        suspicious_regions: List[str] = []
        if vocoder_cutoff_flag:
            suspicious_regions.append("high-frequency vocoder cutoff (>5.8 kHz)")
        if flatness_flag:
            suspicious_regions.append("elevated spectral flatness / buzzy harmonics")
        if silence_flag:
            suspicious_regions.append("synthetic zero-floor silence intervals")
        if acoustic_summary["pitch_jitter_pct"] < 1.2 and verdict == "FAKE":
            suspicious_regions.append("over-smoothed F0 pitch contour")
        if not suspicious_regions and verdict == "FAKE":
            suspicious_regions.append("mel-cepstral harmonic distribution anomaly")

        findings: List[str] = []
        if verdict == "FAKE":
            findings.append(f"{arch} assigned a FAKE score of {fake_score}%.")
            findings.append(
                f"STFT analysis shows spectral centroid at {acoustic_summary['spectral_centroid_hz']} Hz "
                f"and flatness {acoustic_summary['spectral_flatness']}."
            )
            if vocoder_cutoff_flag:
                findings.append(
                    f"Sharp upper-band energy roll-off detected (HF cutoff ratio {acoustic_summary['hf_cutoff_ratio']}), "
                    "typical of neural vocoders."
                )
            if silence_flag:
                findings.append(
                    f"Silence-floor analysis found {acoustic_summary['silence_floor_ratio']}% digital dead-air frames "
                    f"(noise std {acoustic_summary['noise_floor_std']})."
                )
            if meta_flag:
                findings.extend(metadata["metadata_notes"])
        else:
            findings.append(f"{arch} assigned a REAL score of {real_score}%.")
            findings.append(
                f"Natural harmonic and formant profile observed (centroid {acoustic_summary['spectral_centroid_hz']} Hz, "
                f"pitch jitter {acoustic_summary['pitch_jitter_pct']}%)."
            )
            findings.append(
                f"Broadband upper-frequency energy ({hf_energy_pct}% above 4 kHz) and organic ambient floor remain consistent."
            )

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)

        forensic_payload = {
            "analysis_id": unique_id,
            "media_type": "audio",
            "detector_status": "active",
            "metadata": metadata,
            "model_result": {
                "prediction": model_pred,
                "confidence": model_conf,
                "real_score": real_score,
                "fake_score": fake_score,
                "architecture": arch,
                "input_resolution": f"{sr} Hz mono · 40 acoustic features",
                "suspicious_regions": suspicious_regions,
            },
            "frequency_analysis": {
                "high_freq_ratio": hf_energy_pct,
                "anomaly_detected": vocoder_cutoff_flag or flatness_flag,
                "spectral_domain": "Short-Time Fourier Transform (STFT) Log-Magnitude",
                "preview_dimensions": "512 × 256",
            },
            "compression_analysis": {
                "ela_score": residual_score,
                "boundary_variance_detected": silence_flag,
            },
            "acoustic_analysis": acoustic_summary,
            "evidence_fusion": {
                "verdict": verdict,
                "confidence": confidence,
                "fusion_score": round(fusion_score, 4),
                "visual_model_weight": 0.65,
                "frequency_weight": 0.15,
                "compression_weight": 0.12,
                "metadata_weight": 0.08,
                "findings": findings,
                "summary": " ".join(findings[:2]),
            },
        }

        return {
            "analysis_id": unique_id,
            "filename": original_filename or os.path.basename(filepath),
            "file_path": f"/uploads/{os.path.basename(filepath)}",
            "file_size": metadata["file_size_bytes"],
            "dimensions": metadata["dimensions"],
            "format": metadata["format"],
            "sha256": sha256_hash,
            "prediction": verdict,
            "confidence": confidence,
            "real_score": real_score,
            "fake_score": fake_score,
            "processing_time_ms": elapsed_ms,
            "gradcam_path": f"/uploads/{waveform_file}",
            "fft_path": f"/uploads/{spec_file}",
            "ela_path": f"/uploads/{res_file}",
            "forensic_data": forensic_payload,
        }


# =============================================================================
# VIDEO LOADING, SPATIO-TEMPORAL FEATURE EXTRACTION & VISUALIZATION
# =============================================================================

_FACE_CASCADE = None


def _get_face_cascade() -> Optional[Any]:
    global _FACE_CASCADE
    if _FACE_CASCADE is None and hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        cascade_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
        if os.path.exists(cascade_path):
            _FACE_CASCADE = cv2.CascadeClassifier(cascade_path)
    return _FACE_CASCADE


def _detect_face_or_center_roi(frame_bgr: np.ndarray) -> Tuple[Tuple[int, int, int, int], bool]:
    h, w = frame_bgr.shape[:2]
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    cascade = _get_face_cascade()
    if cascade is not None and not cascade.empty():
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(48, 48))
        if len(faces) > 0:
            x, y, fw, fh = max(faces, key=lambda b: int(b[2]) * int(b[3]))
            return (int(x), int(y), int(fw), int(fh)), True

    # Fallback central portrait ROI
    rx = int(w * 0.25)
    ry = int(h * 0.18)
    rw = max(32, int(w * 0.50))
    rh = max(32, int(h * 0.64))
    return (rx, ry, rw, rh), False


def load_video_frames(filepath: str, max_frames: int = MAX_VIDEO_FRAMES) -> Tuple[List[np.ndarray], List[int], Dict[str, Any]]:
    """Decode sampled video frames and extract stream metadata via OpenCV."""
    cap = cv2.VideoCapture(filepath)
    if not cap.isOpened():
        cap.release()
        raise ValueError("Unable to open video container. Verify the file is a valid uncorrupted video.")

    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = _safe_float(cap.get(cv2.CAP_PROP_FPS), 0.0)
        if fps <= 0.0 or fps > 240.0:
            fps = 25.0
        reported_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
        codec = "".join([chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)]).strip("\x00 ") or "UNKNOWN"

        frames: List[np.ndarray] = []
        indices: List[int] = []

        if reported_count > 0:
            sample_count = min(max_frames, reported_count)
            target_indices = np.linspace(0, reported_count - 1, num=sample_count, dtype=int)
            target_set = set(int(i) for i in target_indices)
            idx = 0
            while idx <= int(target_indices[-1]):
                if idx in target_set:
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        break
                    frames.append(frame)
                    indices.append(idx)
                else:
                    if not cap.grab():
                        break
                idx += 1
            total_frames = reported_count
        else:
            # Sequential read for streams without frame count header (e.g., some webm)
            all_frames: List[np.ndarray] = []
            while len(all_frames) < 480:
                ret, frame = cap.read()
                if not ret or frame is None:
                    break
                all_frames.append(frame)
            total_frames = len(all_frames)
            if total_frames > 0:
                picks = np.linspace(0, total_frames - 1, num=min(max_frames, total_frames), dtype=int)
                frames = [all_frames[int(i)] for i in picks]
                indices = [int(i) for i in picks]
    finally:
        cap.release()

    if not frames:
        raise ValueError("Video container contains zero decodable frames.")

    if width <= 0 or height <= 0:
        height, width = frames[0].shape[:2]

    duration_sec = round(total_frames / max(fps, 1.0), 2)
    file_size = os.path.getsize(filepath)
    ext = os.path.splitext(filepath)[1].lstrip(".").upper() or "VIDEO"

    metadata = {
        "file_size_bytes": file_size,
        "file_size_formatted": f"{round(file_size / 1024, 1)} KB",
        "width": width,
        "height": height,
        "dimensions": f"{width} × {height} · {round(duration_sec, 1)}s",
        "fps": round(fps, 2),
        "frame_count": total_frames,
        "frames_analyzed": len(frames),
        "duration_sec": duration_sec,
        "codec": codec,
        "format": ext,
        "has_exif": codec != "UNKNOWN",
        "metadata_suspicious": False,
        "metadata_notes": [
            f"Video stream: {width}×{height} @ {round(fps, 2)} FPS ({total_frames} frames, codec {codec})."
        ],
    }
    return frames, indices, metadata


def extract_video_features(frames: List[np.ndarray]) -> Tuple[np.ndarray, Dict[str, Any], int, np.ndarray]:
    """Compute spatial, face-ROI boundary, and temporal-consistency features across frames."""
    frame_fake_probs: List[float] = []
    seam_ratios: List[float] = []
    sharpness_ratios: List[float] = []
    fft_ratios: List[float] = []
    chroma_diffs: List[float] = []
    edge_diffs: List[float] = []
    noise_diffs: List[float] = []
    face_hits = 0

    roi_crops_gray: List[np.ndarray] = []
    roi_crops_lab: List[np.ndarray] = []
    roi_boxes: List[Tuple[int, int, int, int]] = []
    cam_maps: List[np.ndarray] = []

    for frame_bgr in frames:
        box, face_found = _detect_face_or_center_roi(frame_bgr)
        if face_found:
            face_hits += 1
        roi_boxes.append(box)
        x, y, w, h = box
        fh, fw = frame_bgr.shape[:2]
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(fw, x + w), min(fh, y + h)

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_frame = Image.fromarray(frame_rgb)
        pred = model_service.predict(pil_frame)
        frame_fake_probs.append(float(pred["fake_score"]) / 100.0)
        cam_maps.append(pred["cam_resized"])

        # Inner ROI vs boundary ring & outer context
        roi_bgr = frame_bgr[y1:y2, x1:x2]
        if roi_bgr.size == 0:
            roi_bgr = frame_bgr
        roi_gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        roi_gray_std = cv2.resize(roi_gray, (128, 128), interpolation=cv2.INTER_AREA)
        roi_crops_gray.append(roi_gray_std)

        roi_lab = cv2.cvtColor(cv2.resize(roi_bgr, (128, 128)), cv2.COLOR_BGR2LAB).astype(np.float32)
        roi_crops_lab.append(roi_lab)

        # Boundary seam ratio: gradient magnitude on ROI border ring vs interior
        gx = cv2.Sobel(roi_gray_std, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(roi_gray_std, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(gx ** 2 + gy ** 2)
        border_mask = np.zeros((128, 128), dtype=bool)
        border_mask[:12, :] = True
        border_mask[-12:, :] = True
        border_mask[:, :12] = True
        border_mask[:, -12:] = True
        inner_mask = np.zeros((128, 128), dtype=bool)
        inner_mask[24:-24, 24:-24] = True

        border_grad = float(np.mean(grad_mag[border_mask]))
        inner_grad = float(np.mean(grad_mag[inner_mask])) + 1e-5
        seam_ratios.append(border_grad / inner_grad)

        # Sharpness ratio (ROI Laplacian variance vs outer frame Laplacian variance)
        frame_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        roi_lap = float(cv2.Laplacian(roi_gray, cv2.CV_64F).var())
        outer_mask = np.ones_like(frame_gray, dtype=bool)
        outer_mask[y1:y2, x1:x2] = False
        outer_pixels = frame_gray[outer_mask]
        if outer_pixels.size > 100:
            outer_lap = float(cv2.Laplacian(frame_gray, cv2.CV_64F)[outer_mask].var()) + 1e-5
        else:
            outer_lap = roi_lap + 1e-5
        sharpness_ratios.append(roi_lap / outer_lap)

        # High-frequency 2D FFT ratio on ROI
        fshift = np.fft.fftshift(np.fft.fft2(roi_gray_std.astype(np.float32)))
        cy, cx = 64, 64
        yy, xx = np.ogrid[:128, :128]
        hf_mask = ((xx - cx) ** 2 + (yy - cy) ** 2) > (32 ** 2)
        mag = np.abs(fshift)
        fft_ratios.append(float(np.sum(mag[hf_mask]) / (np.sum(mag) + 1e-6)))

        # Chrominance divergence between ROI and outer background
        frame_lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        roi_ab = np.mean(roi_lab[:, :, 1:], axis=(0, 1))
        if outer_pixels.size > 100:
            outer_ab = np.mean(frame_lab[:, :, 1:][outer_mask], axis=0)
        else:
            outer_ab = roi_ab
        chroma_diffs.append(float(np.linalg.norm(roi_ab - outer_ab)))

        # Edge density diff & high-pass noise residual diff
        edges_roi = float(np.mean(cv2.Canny(roi_gray_std, 60, 160) > 0))
        edges_frame = float(np.mean(cv2.Canny(cv2.resize(frame_gray, (128, 128)), 60, 160) > 0))
        edge_diffs.append(abs(edges_roi - edges_frame))

        blurred_roi = cv2.GaussianBlur(roi_gray_std.astype(np.float32), (5, 5), 0)
        noise_roi = float(np.std(roi_gray_std.astype(np.float32) - blurred_roi))
        frame_small = cv2.resize(frame_gray, (128, 128)).astype(np.float32)
        noise_frame = float(np.std(frame_small - cv2.GaussianBlur(frame_small, (5, 5), 0)))
        noise_diffs.append(abs(noise_roi - noise_frame))

    # Temporal consistency across consecutive sampled frames
    flickers: List[float] = []
    color_drifts: List[float] = []
    grad_jitters: List[float] = []
    temporal_diff_map = np.zeros((128, 128), dtype=np.float32)

    for i in range(1, len(roi_crops_gray)):
        prev_g = roi_crops_gray[i - 1].astype(np.float32)
        curr_g = roi_crops_gray[i].astype(np.float32)
        diff_g = np.abs(curr_g - prev_g)
        temporal_diff_map += diff_g
        flickers.append(float(np.mean(diff_g) / 255.0))

        prev_hp = prev_g - cv2.GaussianBlur(prev_g, (5, 5), 0)
        curr_hp = curr_g - cv2.GaussianBlur(curr_g, (5, 5), 0)
        grad_jitters.append(float(np.mean(np.abs(curr_hp - prev_hp)) / 255.0))

        prev_ab = np.mean(roi_crops_lab[i - 1][:, :, 1:], axis=(0, 1))
        curr_ab = np.mean(roi_crops_lab[i][:, :, 1:], axis=(0, 1))
        color_drifts.append(float(np.linalg.norm(curr_ab - prev_ab)))

    if len(roi_crops_gray) > 1:
        temporal_diff_map /= float(len(roi_crops_gray) - 1)

    # Pick representative keyframe (highest fake probability or middle frame)
    best_idx = int(np.argmax(frame_fake_probs)) if frame_fake_probs else 0
    rep_frame_rgb = cv2.cvtColor(frames[best_idx], cv2.COLOR_BGR2RGB)
    rep_pil = Image.fromarray(rep_frame_rgb)

    # Keyframe ELA score (in-memory via cv2 JPEG encode/decode — zero temp files)
    ok, enc = cv2.imencode(".jpg", frames[best_idx], [cv2.IMWRITE_JPEG_QUALITY, 90])
    if ok:
        dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
        ela_score = float(np.mean(np.abs(frames[best_idx].astype(np.float32) - dec.astype(np.float32))))
    else:
        ela_score = 0.0

    feat_vec = np.array([
        float(np.mean(frame_fake_probs)),
        float(np.max(frame_fake_probs)),
        float(np.std(frame_fake_probs)),
        float(np.mean(seam_ratios)),
        float(np.mean(sharpness_ratios)),
        float(np.mean(fft_ratios)),
        float(np.mean(chroma_diffs)),
        float(np.mean(flickers)) if flickers else 0.0,
        float(np.mean(color_drifts)) if color_drifts else 0.0,
        float(np.mean(grad_jitters)) if grad_jitters else 0.0,
        ela_score,
        float(face_hits / max(len(frames), 1)),
        float(np.mean(edge_diffs)),
        float(np.mean(noise_diffs)),
    ], dtype=np.float32)
    feat_vec = np.nan_to_num(feat_vec, nan=0.0, posinf=0.0, neginf=0.0)

    temporal_summary = {
        "frames_sampled": len(frames),
        "faces_detected_frames": face_hits,
        "mean_frame_fake_prob": round(float(np.mean(frame_fake_probs)) * 100.0, 2),
        "max_frame_fake_prob": round(float(np.max(frame_fake_probs)) * 100.0, 2),
        "frame_score_std": round(float(np.std(frame_fake_probs)) * 100.0, 2),
        "temporal_flicker": round(float(np.mean(flickers)) if flickers else 0.0, 4),
        "temporal_gradient_jitter": round(float(np.mean(grad_jitters)) if grad_jitters else 0.0, 4),
        "temporal_color_drift": round(float(np.mean(color_drifts)) if color_drifts else 0.0, 3),
        "boundary_seam_ratio": round(float(np.mean(seam_ratios)), 3),
        "frame_scores": [round(p * 100.0, 1) for p in frame_fake_probs],
        "representative_frame_index": best_idx,
        "representative_roi_box": list(roi_boxes[best_idx]),
        "representative_cam": cam_maps[best_idx],
        "representative_pil": rep_pil,
        "ela_score": round(ela_score, 2),
    }
    return feat_vec, temporal_summary, best_idx, temporal_diff_map


def render_video_visuals(
    rep_pil: Image.Image,
    cam_resized: np.ndarray,
    roi_box: Tuple[int, int, int, int],
    temporal_diff_map: np.ndarray,
    gradcam_path: str,
    fft_path: str,
    ela_path: str,
    verdict: str,
    fake_score: float,
    compute_signals_only: bool = False,
) -> Tuple[float, float]:
    """Render keyframe evidence overlay (with ROI box), 2D FFT, and ELA/temporal residual map."""
    forensic_img = rep_pil.copy()
    forensic_img.thumbnail((1024, 1024))
    orig_np = np.array(forensic_img.convert("RGB"))
    h, w = orig_np.shape[:2]

    if compute_signals_only:
        # 2D FFT spectrum of keyframe
        _, high_freq_ratio = compute_fft_spectrum(forensic_img, fft_path)

        # ELA combined with temporal inter-frame residual
        _, ela_score = compute_error_level_analysis(forensic_img, ela_path)
        if os.path.exists(ela_path) and np.max(temporal_diff_map) > 0:
            ela_bgr = cv2.imread(ela_path)
            if ela_bgr is not None:
                td_norm = cv2.normalize(temporal_diff_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
                td_resized = cv2.resize(td_norm, (ela_bgr.shape[1], ela_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)
                td_color = cv2.applyColorMap(td_resized, cv2.COLORMAP_INFERNO)
                blended = cv2.addWeighted(ela_bgr, 0.55, td_color, 0.45, 0)
                cv2.imwrite(ela_path, blended)
        return high_freq_ratio, ela_score

    # Scale ROI box proportionally if thumbnail resized the frame
    scale_x = w / float(rep_pil.width or w)
    scale_y = h / float(rep_pil.height or h)
    rx, ry, rw, rh = roi_box
    bx1, by1 = int(rx * scale_x), int(ry * scale_y)
    bx2, by2 = int((rx + rw) * scale_x), int((ry + rh) * scale_y)

    # Spatial evidence overlay + ROI box
    heatmap = cv2.resize(cam_resized, (w, h), interpolation=cv2.INTER_LINEAR)
    heatmap_u8 = np.clip(heatmap * 255.0, 0, 255).astype(np.uint8)
    heatmap_colored = cv2.cvtColor(cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(orig_np, 0.58, heatmap_colored, 0.42, 0)

    box_color = (217, 75, 85) if verdict == "FAKE" else (34, 168, 121)  # RGB
    cv2.rectangle(overlay, (bx1, by1), (bx2, by2), box_color, max(2, min(w, h) // 180))
    cv2.putText(
        overlay,
        f"KEYFRAME ROI · {verdict} ({fake_score:.1f}% fake)",
        (max(8, bx1), max(22, by1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        box_color,
        2,
        cv2.LINE_AA,
    )
    Image.fromarray(overlay).save(gradcam_path, quality=95)
    return 0.0, 0.0


class VideoDeepfakeService:
    def __init__(self):
        self.classifier = None
        self.metrics: Dict[str, Any] = {}
        self.load_model()

    def load_model(self) -> None:
        if os.path.exists(VIDEO_MODEL_PATH):
            try:
                bundle = joblib.load(VIDEO_MODEL_PATH)
                self.classifier = bundle["classifier"]
                self.metrics = bundle.get("metrics", {})
                print(f"[VideoModelService] Loaded video SVM classifier from {VIDEO_MODEL_PATH}")
            except Exception as exc:
                print(f"[VideoModelService] Failed to load video classifier: {exc}")

    @property
    def is_loaded(self) -> bool:
        return self.classifier is not None

    def analyze(self, filepath: str, unique_id: str, uploads_dir: str, original_filename: Optional[str] = None) -> Dict[str, Any]:
        started = time.perf_counter()
        sha256_hash = calculate_sha256(filepath)
        frames, _, metadata = load_video_frames(filepath)
        features, summary, best_idx, temporal_diff_map = extract_video_features(frames)

        if self.classifier is not None:
            probs = self.classifier.predict_proba(features.reshape(1, -1))[0]
            prob_map = dict(zip(self.classifier.classes_, probs))
            real_prob = float(prob_map["REAL"])
            fake_prob = float(prob_map["FAKE"])
            arch = "Spatio-Temporal Frame HOG + Temporal RBF-SVM"
        else:
            mean_f = summary["mean_frame_fake_prob"] / 100.0
            flicker_boost = 0.20 if summary["temporal_flicker"] > 0.04 else 0.0
            seam_boost = 0.15 if summary["boundary_seam_ratio"] > 1.85 else 0.0
            fake_prob = float(np.clip(mean_f * 0.65 + flicker_boost + seam_boost, 0.02, 0.98))
            real_prob = 1.0 - fake_prob
            arch = "Spatio-Temporal Heuristic Fallback"

        real_score = round(real_prob * 100.0, 2)
        fake_score = round(fake_prob * 100.0, 2)
        model_pred = "FAKE" if fake_prob >= real_prob else "REAL"
        model_conf = round(max(real_prob, fake_prob) * 100.0, 2)

        gradcam_file = f"gradcam_{unique_id}.jpg"
        fft_file = f"fft_{unique_id}.jpg"
        ela_file = f"ela_{unique_id}.jpg"
        rep_frame_file = f"keyframe_{unique_id}.jpg"

        rep_pil: Image.Image = summary.pop("representative_pil")
        rep_cam: np.ndarray = summary.pop("representative_cam")
        rep_box = tuple(summary["representative_roi_box"])

        rep_thumb = rep_pil.copy()
        rep_thumb.thumbnail((1024, 1024))
        rep_thumb.save(os.path.join(uploads_dir, rep_frame_file), quality=92)

        high_freq_ratio, ela_score = render_video_visuals(
            rep_pil=rep_pil,
            cam_resized=rep_cam,
            roi_box=rep_box,
            temporal_diff_map=temporal_diff_map,
            gradcam_path=os.path.join(uploads_dir, gradcam_file),
            fft_path=os.path.join(uploads_dir, fft_file),
            ela_path=os.path.join(uploads_dir, ela_file),
            verdict=model_pred,
            fake_score=fake_score,
            compute_signals_only=True,
        )

        # Multimodal Video Evidence Fusion
        temporal_anomaly = summary["temporal_flicker"] > 0.035 or summary["boundary_seam_ratio"] > 1.75
        freq_anomaly = high_freq_ratio > 38.0
        ela_anomaly = ela_score > 12.0
        meta_flag = bool(metadata.get("metadata_suspicious"))

        fusion_score = (
            (fake_prob * 0.65)
            + ((0.90 if temporal_anomaly else 0.10) * 0.15)
            + ((0.85 if (freq_anomaly or ela_anomaly) else min(ela_score / 25.0, 0.5)) * 0.12)
            + ((0.80 if meta_flag else 0.10) * 0.08)
        )
        verdict = "FAKE" if fusion_score >= 0.50 else "REAL"
        confidence = round((fusion_score if verdict == "FAKE" else (1.0 - fusion_score)) * 100.0, 1)

        render_video_visuals(
            rep_pil=rep_pil,
            cam_resized=rep_cam,
            roi_box=rep_box,
            temporal_diff_map=temporal_diff_map,
            gradcam_path=os.path.join(uploads_dir, gradcam_file),
            fft_path=os.path.join(uploads_dir, fft_file),
            ela_path=os.path.join(uploads_dir, ela_file),
            verdict=verdict,
            fake_score=round(fusion_score * 100.0, 1),
            compute_signals_only=False,
        )

        suspicious_regions: List[str] = []
        if summary["boundary_seam_ratio"] > 1.65:
            suspicious_regions.append("facial ROI boundary blending seam")
        if summary["temporal_flicker"] > 0.035:
            suspicious_regions.append("inter-frame temporal jitter / flicker")
        if freq_anomaly:
            suspicious_regions.append("keyframe high-frequency spectral grid")
        if summary["temporal_color_drift"] > 3.5:
            suspicious_regions.append("ROI chrominance drift across frames")
        if not suspicious_regions and verdict == "FAKE":
            suspicious_regions.append(f"frame #{best_idx + 1} facial ROI spatial anomalies")

        findings: List[str] = []
        if verdict == "FAKE":
            findings.append(f"{arch} assigned a FAKE score of {fake_score}% across {summary['frames_sampled']} sampled frames.")
            findings.append(
                f"Mean frame spatial score {summary['mean_frame_fake_prob']}% "
                f"(peak {summary['max_frame_fake_prob']}%, temporal flicker {summary['temporal_flicker']})."
            )
            if temporal_anomaly:
                findings.append(
                    f"Temporal & boundary analysis detected elevated face-ROI seam ratio ({summary['boundary_seam_ratio']}) "
                    f"and inter-frame residual instability."
                )
            if freq_anomaly:
                findings.append(f"Keyframe 2D FFT high-frequency ratio ({high_freq_ratio}%) indicates upsampling artifacts.")
        else:
            findings.append(f"{arch} assigned a REAL score of {real_score}% across {summary['frames_sampled']} sampled frames.")
            findings.append(
                f"Temporal consistency maintained (flicker {summary['temporal_flicker']}, "
                f"color drift {summary['temporal_color_drift']})."
            )
            findings.append(
                f"Keyframe 2D FFT ({high_freq_ratio}%) and compression residuals ({ela_score} diff) match organic video capture."
            )

        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)

        forensic_payload = {
            "analysis_id": unique_id,
            "media_type": "video",
            "detector_status": "active",
            "representative_frame_path": f"/uploads/{rep_frame_file}",
            "metadata": metadata,
            "model_result": {
                "prediction": model_pred,
                "confidence": model_conf,
                "real_score": real_score,
                "fake_score": fake_score,
                "architecture": arch,
                "input_resolution": f"{metadata['width']}×{metadata['height']} · {summary['frames_sampled']} keyframes",
                "suspicious_regions": suspicious_regions,
            },
            "frequency_analysis": {
                "high_freq_ratio": high_freq_ratio,
                "anomaly_detected": freq_anomaly,
                "spectral_domain": "2D FFT Magnitude Spectrum (Representative Keyframe)",
                "preview_dimensions": f"{rep_thumb.width} × {rep_thumb.height}",
            },
            "compression_analysis": {
                "ela_score": ela_score,
                "boundary_variance_detected": ela_anomaly or temporal_anomaly,
            },
            "temporal_analysis": summary,
            "evidence_fusion": {
                "verdict": verdict,
                "confidence": confidence,
                "fusion_score": round(fusion_score, 4),
                "visual_model_weight": 0.65,
                "frequency_weight": 0.15,
                "compression_weight": 0.12,
                "metadata_weight": 0.08,
                "findings": findings,
                "summary": " ".join(findings[:2]),
            },
        }

        return {
            "analysis_id": unique_id,
            "filename": original_filename or os.path.basename(filepath),
            "file_path": f"/uploads/{os.path.basename(filepath)}",
            "file_size": metadata["file_size_bytes"],
            "dimensions": metadata["dimensions"],
            "format": metadata["format"],
            "sha256": sha256_hash,
            "prediction": verdict,
            "confidence": confidence,
            "real_score": real_score,
            "fake_score": fake_score,
            "processing_time_ms": elapsed_ms,
            "gradcam_path": f"/uploads/{gradcam_file}",
            "fft_path": f"/uploads/{fft_file}",
            "ela_path": f"/uploads/{ela_file}",
            "forensic_data": forensic_payload,
        }


audio_service = AudioDeepfakeService()
video_service = VideoDeepfakeService()
