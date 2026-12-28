# VERIFAI — AI-Powered Deepfake Detection & Digital Media Verification

> **"See Beyond the Fake."**  
> *Intelligent Media Verification & Multimodal Forensic Analysis*

---

## 🛡️ Project Overview

**VerifAI** is a high-performance, multimodal deepfake tracing and detection platform engineered to identify, analyze, and explain manipulated digital media—including synthetic facial swaps, diffusion-generated portraits, and altered image artifacts.

Built with a **FastAPI** backend and a **SQLite** audit database. The bundled demo classifier uses OpenCV HOG features and a scikit-learn linear SVM; the MobileNetV3 checkpoint in this project is an untrained prototype and is not used when the demo classifier is available.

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

- **Demo Classifier**: OpenCV HOG features + scikit-learn linear SVM
- **Uploaded Images**: The bundled HOG/SVM returns a clearly labeled, unvalidated demo estimate. It was trained on generated stylized illustrations and is not reliable for real photographs. Use the DFDC/FaceForensics training workflow in `FACE_MODEL_TRAINING.md` before treating predictions as useful on real face images.
- **Input Resolution**: `256 × 256` grayscale
- **Evaluation**: 99.5% accuracy, 100% precision, 99% recall, 99.5% F1, 100% specificity, and 1.0 ROC-AUC on a fixed 201-image stratified held-out split (80/20, seed 42) from the generated demo illustration set
- **Evaluation Scope**: Generated stylized illustrations only; this score does not estimate performance on real photos, videos, or deepfakes
- **Evidence Map**: Approximate spatial HOG block contributions, not a pixel-precise explanation
- **Frequency Domain**: 2D Fast Fourier Transform (FFT) magnitude spectrum highlighting checkerboard upsampler grids
- **Compression Artifacts**: Error Level Analysis (ELA) measuring JPEG compression differential
- **Model Training**: `python backend/train_demo_classifier.py` reproduces only the generated illustration demo. For face manipulation, prepare labeled face crops with `backend/prepare_face_dataset.py` and train/evaluate with `backend/train_face_detector.py`; see `FACE_MODEL_TRAINING.md` for DFDC and FaceForensics++ access and cross-dataset evaluation steps.

---

## 📂 Project Structure

```
verifai/
├── backend/
│   ├── app.py                      # FastAPI application with REST API & static routing
│   ├── model.py                    # HOG-SVM demo classifier and model service
│   ├── train_demo_classifier.py    # Reproducible illustration demo training
│   ├── prepare_face_dataset.py     # Extract grouped face crops from DFDC/FF++ videos
│   ├── merge_face_manifests.py     # Merge crops without losing source IDs
│   ├── train_face_detector.py      # Train and cross-dataset evaluate MobileNetV3-Small
│   ├── forensics.py                # 2D FFT, ELA, EXIF metadata, evidence fusion engine
│   ├── database.py                 # SQLite persistent history & analytics
│   ├── init_model_and_samples.py   # Checkpoint initializer & sample generator
│   ├── weights/
│   │   ├── mobilenetv3_deepfake.pth # Untrained PyTorch prototype checkpoint
│   │   ├── verifai_demo_hog_svm.joblib # Trained demo classifier
│   │   └── verifai_demo_metrics.json # Held-out split metrics
│   └── uploads/                    # Secure local storage for analyzed files
├── frontend/
│   ├── index.html                  # Responsive Single-Page Application (SPA)
│   ├── css/
│   │   └── style.css               # Emerald Trust cyber intelligence styling
│   ├── js/
│   │   ├── app.js                  # Router, particle canvas, toasts, state manager
│   │   ├── detector.js             # Upload handling, scan radar animation, results
│   │   ├── forensics.js            # Evidence-map opacity slider & spectrum visualizer
│   │   ├── history.js              # SQLite history CRUD, filter, search, JSON export
│   │   ├── model_info.js           # Confusion matrix, SVG loss/accuracy curves
│   │   └── report.js               # Forensic media verification certificate printer
│   └── assets/
│       ├── logo.svg                # VerifAI cyber shield SVG mark
│       └── samples/                # Built-in and generated demo images
├── requirements.txt                # Python dependencies
├── run.bat                         # One-click Windows launch script
└── README.md                       # Comprehensive documentation
```

---

## 🚀 Running the Application

### 1. Requirements
Ensure Python 3.10+ is installed on your system.

### 2. Launch
Execute `run.bat` or run:

```bash
cd backend
python app.py
```

### 3. Open in Browser
Visit **`http://localhost:8000`** in any modern web browser.

---

## 📡 REST API Documentation

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service status, device (CPU/CUDA), model load verification |
| `GET` | `/api/samples` | List bundled demo images and available ground-truth labels |
| `POST` | `/api/analyze/image` | Analyze an uploaded image; returns a model estimate plus image-forensic findings, with the demo model's validation limits clearly identified |
| `POST` | `/api/analyze/media` | Accept audio (10 MB) or video (25 MB); runs modality-specific audio/video classifiers |
| `POST` | `/api/analyze/sample/{name}` | Analyze one of the bundled demo samples |
| `GET` | `/api/history` | Query persistent SQLite scan history with search/filter |
| `GET` | `/api/history/{id}` | Retrieve full forensic dossier for a specific scan |
| `DELETE` | `/api/history/{id}` | Delete individual scan record |
| `DELETE` | `/api/history` | Clear all scan history |
| `GET` | `/api/dashboard/stats` | Aggregated scan counts, real/fake ratio, average latency |
| `GET` | `/api/model/info` | Classifier details and held-out demo-set metrics |

### Generated demo image collection

The detector view includes a demo library with 1,000 reproducibly generated, stylized portrait images (500 labeled REAL and 500 labeled FAKE). The deliberately visible artifacts and illustrated faces make this a toy classification set, not a real-media benchmark. Ground-truth labels are in `frontend/assets/samples/demo_manifest.csv`. Regenerate them with `python backend/generate_demo_dataset.py`.

Audio and video uploads are stored and hashed for audit history. Modality-specific RBF-SVM classifiers are bundled for the generated demo-media pipeline. These scores are not validated substitutes for real-world forensic evidence.

---

## 📜 Digital Media Forensic Certificate (PDF)
From any scan or historical record, click **"Download Report"** or **"Print / Export PDF"** to produce a report with a case reference ID, SHA-256 hash, approximate classifier evidence map, 2D FFT spectrum, and analysis findings. The demo classifier is not validated for forensic use.
