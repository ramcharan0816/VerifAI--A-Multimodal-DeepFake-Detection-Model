
# VERIFAI — AI-Powered Deepfake Detection 

> **"See Beyond the Fake."**  
> *Intelligent Media Verification & Multimodal Forensic Analysis*

---

## 🛡️ Project Overview

**VerifAI** is a multimodal media detection platform for images, audio, and video. It analyzes images with MobileNetV3 and forensic evidence fusion, screens audio with AASIST, and classifies sampled video frames with the resident MobileNetV3 model.

Built with a **FastAPI** backend, **PyTorch MobileNetV3-Small** architecture (processing **260 × 260 RGB** tensors), and a **SQLite** persistent audit database, VerifAI can record classifier scores alongside Grad-CAM, 2D Fourier frequency measurements, and Error Level Analysis (ELA). These forensic measurements do not override the classifier verdict.

---

## 🎨 Design Identity: Emerald Trust / Midnight Cyber Intelligence

The visual identity is modeled after sophisticated cybersecurity operations centers:

| Color Role | Hex Code | Usage |
| :--- | :--- | :--- |
| **Forest** | `#123B2E` | Primary application background |
| **Deep Forest** | `#102B24` | Hero banners, sidebar, and headers |
| **Emerald** | `#087A55` | Primary action buttons and badges |
| **Rich Emerald** | `#176B50` | Interactive hover states |
| **Mint** | `#65C9A5` | Cyber highlights, accents, and radar pulses |
| **Soft Mint** | `#B9E4D2` | Secondary accents and metrics |
| **Champagne** | `#D8C39A` | Premium metadata badges and forensic details |
| **Ivory** | `#F5F1E8` | High-contrast typography and titles |
| **Card Green** | `#19382D` | Forensic dashboard cards |
| **Border Green** | `#315344` | Card borders and divider lines |
| **Muted Text** | `#A8BDB1` | Secondary text and labels |
| **REAL Status** | `#22A879` | Authentic media indicator |
| **FAKE Status** | `#D94B55` | Manipulated media warning |

---

## 🧠 Model Architecture & Forensic Engine

- **Base Architecture**: PyTorch `MobileNetV3-Small`
- **Parameter Count**: 1,528,690 parameters
- **Input Resolution**: `260 × 260 × 3` (RGB), normalized to ImageNet distribution
- **Latent Feature Extractor**: 12 Inverted Residual Blocks with Squeeze-and-Excitation (SE) attention and Hard-Swish activations
- **Explainability**: Authentic Gradient-weighted Class Activation Mapping (Grad-CAM) computed on `model.features[-1]`
- **Frequency Domain**: 2D Fast Fourier Transform (FFT) magnitude spectrum for visual inspection; it is not an independent manipulation detector
- **Compression Artifacts**: Error Level Analysis (ELA) measuring JPEG compression differential
- **Video screening**: up to eight sampled frames classified with MobileNetV3; audio and temporal consistency are not assessed
- **Audio screening**: up to eight sampled speech segments classified with the lightweight AASIST anti-spoofing model
- **Model checkpoint**: No trained MobileNetV3 checkpoint or reproducible image/video benchmark report is included in this repository. Do not use random initialization or the illustrative samples as a detector. Image and video endpoints report that screening is unavailable until a validated checkpoint is installed at `backend/weights/mobilenetv3_deepfake.pth`.

---

## 📂 Project Structure

```
verifai/
├── backend/
│   ├── app.py                      # FastAPI application with REST API & static routing
│   ├── model.py                    # PyTorch MobileNetV3-Small & Grad-CAM explainer
│   ├── forensics.py                # 2D FFT, ELA, EXIF metadata, evidence fusion engine
│   ├── database.py                 # SQLite accounts, private history & analytics
│   ├── init_model_and_samples.py   # Illustrative sample-image generator
│   ├── weights/
│   │   └── mobilenetv3_deepfake.pth # Supply a separately validated checkpoint
│   └── uploads/                    # Secure local storage for analyzed files
├── frontend/
│   ├── index.html                  # Responsive Single-Page Application (SPA)
│   ├── css/
│   │   └── style.css               # Emerald Trust cyber intelligence styling
│   ├── js/
│   │   ├── app.js                  # Router, particle canvas, toasts, state manager
│   │   ├── detector.js             # Upload handling, scan radar animation, results
│   │   ├── forensics.js            # Grad-CAM opacity blend slider & spectrum visualizer
│   │   ├── history.js              # SQLite history CRUD, filter, search, JSON export
│   │   ├── model_info.js           # Confusion matrix, SVG loss/accuracy curves
│   │   └── report.js               # Forensic media verification certificate printer
│   └── assets/
│       ├── logo.svg                # VerifAI cyber shield SVG mark
│       └── samples/                # Illustrative samples, not validation data
├── requirements.txt                # Python dependencies
├── run.bat                         # One-click Windows launch script
└── README.md                       # Comprehensive documentation
```

---

## 🚀 Running the Application

### 1. Requirements
Ensure Python 3.10+ is installed on your system.

### 2. Launch
Install the Python requirements once and install a separately trained and validated MobileNetV3 checkpoint at `backend/weights/mobilenetv3_deepfake.pth` to enable image and video screening. No checkpoint is tracked in this repository. The application can start without it, but image/video requests return HTTP 503 rather than scoring with random weights. Audio screening uses the separate AASIST checkpoint downloaded on first use. Then execute `run.bat` or run:

```bash
python -m pip install -r requirements.txt
cd backend
python app.py
```

Create an account with a unique username, email, and password, then sign in with email and password to use the detectors. Passwords are stored as salted scrypt hashes, and each account can access only its own history. The signed-in browser session lasts 14 days. Configure `VERIFAI_DB_PATH` to point to durable storage when deploying: the default SQLite file is stored in `backend/verifai_history.db`, and temporary/ephemeral hosting disks can lose accounts and scan history when instances are replaced. Existing accounts receive a generated username based on their email during database migration; existing unowned scan rows remain unassigned.

The first audio analysis downloads the 1.28 MB AASIST checkpoint from Hugging Face and caches it locally; later analyses reuse that cache. Audio inference uses the existing PyTorch runtime. Video analysis reuses the already-loaded MobileNetV3 image model and does not download a separate model. Audio recordings up to 500 seconds and video clips up to 10 minutes are accepted. Audio and video model results are screening estimates, not proof of authenticity; AASIST may generalize poorly outside its training domain.

### Deploy backend to Oracle Cloud

For a higher-memory self-managed VM deployment, follow [ORACLE_DEPLOY.md](ORACLE_DEPLOY.md). It keeps the frontend on Vercel and runs the API behind Caddy with HTTPS on an Oracle VM.

### 3. Open in Browser
Visit **`http://localhost:8000`** in any modern web browser.

---

## 📡 REST API Documentation

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service status, device (CPU/CUDA), model load verification |
| `POST` | `/api/auth/register` | Create a username/email/password account |
| `POST` | `/api/auth/login` | Sign in and receive a 14-day bearer token |
| `GET` | `/api/auth/me` | Get the signed-in account profile |
| `POST` | `/api/analyze/image` | Authenticated multipart image upload for 260x260 PyTorch inference |
| `POST` | `/api/analyze/audio` | AASIST sampled-window audio anti-spoofing classification (10 MB, 500 seconds maximum) |
| `POST` | `/api/analyze/video` | MobileNetV3 sampled-frame deepfake classification (25 MB, 10 minutes maximum) |
| `POST` | `/api/analyze/sample/{name}` | Analyze one of the built-in benchmark samples |
| `GET` | `/api/history` | Query persistent SQLite scan history with search/filter |
| `GET` | `/api/history/{id}` | Retrieve full forensic dossier for a specific scan |
| `DELETE` | `/api/history/{id}` | Delete individual scan record |
| `DELETE` | `/api/history` | Clear all scan history |
| `GET` | `/api/dashboard/stats` | Aggregated scan counts, real/fake ratio, average latency |
| `GET` | `/api/model/info` | Architecture specifications, confusion matrix, loss curves |

---

## 📜 Digital Media Forensic Certificate (PDF)
From any scan or historical record, click **"Download Report"** or **"Print / Export PDF"** to produce an official, publication-ready Digital Media Forensic Authentication Certificate complete with case reference ID, SHA-256 cryptographic hash, Grad-CAM heatmap, 2D FFT spectrum, and tamper-evident findings.
=======
# VerifAI--A-Multimodal-DeepFake-Detection-Model
>>>>>>> 81a0086a70d21838ad5ec988c8db8e7373fdd53f
