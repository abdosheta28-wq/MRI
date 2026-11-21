# NeuroScan AI — Brain Tumor MRI Classification & Explainability

Research and decision-support platform for multi-class **Brain Tumor MRI Classification** powered by **EfficientNetB1** transfer learning, **Grad-CAM** visual explainability, an out-of-distribution (**OOD**) input **Safety Gate**, and a containerized **FastAPI + PostgreSQL + Nginx** workspace with bilingual (**English / Arabic**) UI support.

> **Research & Decision-Support Notice:** NeuroScan AI is an academic research prototype and decision-support tool. It is **not** a certified diagnostic device, has **not** undergone clinical validation, and must never be used as the sole basis for medical diagnosis or treatment.

---

## System Architecture

```mermaid
flowchart LR
    U[Clinician / Researcher Browser] -->|HTTP :5173| WEB[web: Nginx Static UI]
    WEB -->|/api/* & /health| API[api: FastAPI Control Plane :8000]
    API -->|SQLAlchemy / Alembic| DB[(db: PostgreSQL 16)]
    API -->|Private Storage| FS[(private-data volume)]
    API -->|POST /infer| INF[inference: Isolated TF Service :8100]
    INF -->|1. Format & Geometry Check| SG[OOD Safety Gate]
    SG -->|2. Cranial Contour Crop 240x240| EFF[EfficientNetB1 + Grad-CAM]
```

### Key Architectural Highlights
- **Isolated Inference Process (`backend/app/inference_service.py`)**: TensorFlow runs in an internal-only service (`inference:8100`) never exposed directly by the public Nginx proxy.
- **Post-Hoc OOD Safety Gate (`backend/app/safety.py`)**: Validates JPEG slice encoding, image geometry (`min >= 96px`, aspect ratio `<= 2.0`), and cosine similarity in both deep feature space (`global_max_pooling2d`) and downsampled `40×40` grayscale pixel space against `backend/models/safety_profile.npz`, withholding predictions on out-of-distribution or synthetic inputs without altering classifier weights.
- **Role-Based Access & Audit Trail (`backend/app/security.py`, `backend/app/main.py`)**: JWT authentication (`admin` and `clinician` roles), non-public private scan storage, and persistent `AuditLog` records for security-relevant actions.
- **Bilingual Clinical Workspace (`frontend/`)**: Responsive dark UI with live confidence donut visualization, per-class probability bars, and instant English / Arabic (`LTR` / `RTL`) switching.

---

## Repository Structure

```text
.
├── .github/workflows/ci.yml        # CI: Compose config validation & FastAPI health tests
├── .env.example                    # Environment configuration template
├── .gitignore
├── docker-compose.yml              # 4-service stack: db, inference, api, web
├── README.md
│
├── backend/
│   ├── Dockerfile
│   ├── README.md                   # Backend operational notes & RBAC roles
│   ├── alembic.ini                 # Alembic DB migration configuration
│   ├── pytest.ini
│   ├── requirements.txt
│   ├── alembic/                    # Initial schema migration
│   ├── app/
│   │   ├── config.py               # Pydantic settings (.env)
│   │   ├── db.py                   # SQLAlchemy engine & session dependency
│   │   ├── models.py               # User, Patient, Scan, Analysis, AuditLog ORM models
│   │   ├── security.py             # Bcrypt hashing & HS256 JWT auth guards
│   │   ├── storage.py              # Private upload validation & storage
│   │   ├── safety.py               # Post-hoc OOD Safety Gate
│   │   ├── inference.py            # Cranial contour crop + EfficientNetB1 + Grad-CAM
│   │   ├── inference_service.py    # Internal TensorFlow inference FastAPI app
│   │   └── main.py                 # Public control-plane API & background task dispatch
│   ├── models/
│   │   ├── README.md               # Instructions for placing trained model.keras
│   │   └── safety_profile.npz      # Precomputed OOD reference profile
│   ├── scripts/
│   │   └── build_safety_profile.py # Generates safety_profile.npz from dataset + model
│   └── tests/
│       └── test_health.py          # API /health smoke test
│
├── frontend/
│   ├── Dockerfile                  # Nginx 1.27 Alpine image
│   ├── nginx.conf                  # Static serving + /api & /health reverse proxy
│   ├── index.html
│   ├── styles.css
│   └── app.js
│
├── notebooks/
│   └── final_project_machine_learning.ipynb  # Training, evaluation & Grad-CAM notebook
│
├── docs/
│   ├── MODEL_VALIDATION.md         # Model contract & validation boundary record
│   ├── NeuroScan_AI_Technical_Report.pdf
│   └── Brain_Tumor_MRI_Classification_Presentation.pptx
│
└── samples/                        # Curated JPEG MRIs & synthetic OOD PNG test cases
    └── README.md
```

---

## Model Contract & Benchmark Results

Extracted from [`notebooks/final_project_machine_learning.ipynb`](notebooks/final_project_machine_learning.ipynb) and documented in [`docs/NeuroScan_AI_Technical_Report.pdf`](docs/NeuroScan_AI_Technical_Report.pdf):

- **Backbone & Head**: `EfficientNetB1` (`weights="imagenet"`, `include_top=False`, input `240×240×3`) → `GlobalMaxPooling2D` → `Dropout(0.5)` → `Dense(4, softmax)` (**6,580,363** total parameters).
- **Target Classes**: `0: glioma` · `1: meningioma` · `2: notumor` · `3: pituitary`.
- **Preprocessing (`crop_image()` / `MRIClassifier._image()`)**: Grayscale conversion → `5×5` Gaussian blur → binary threshold (`> 45`) → 2× erode + 2× dilate → largest external contour bounding box crop → resize to `240×240×3` RGB.
- **Training Configuration**: Adam (`1e-4`), categorical cross-entropy, batch size `32`, augmentation (`rotation_range=10`, `height_shift_range=0.2`, `horizontal_flip=True`, `validation_split=0.2`), `ModelCheckpoint`, `ReduceLROnPlateau`, and `EarlyStopping` (peaked at Epoch 10 with **98.39%** validation accuracy and `0.0549` validation loss; early stopped at Epoch 15).

### Evaluation on 1,600 Unseen Kaggle Test Scans (400 per class)

| Class | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| `0` — Glioma | 0.99 | 0.82 | 0.90 | 400 |
| `1` — Meningioma | 0.91 | 0.98 | 0.94 | 400 |
| `2` — No Tumor | 0.92 | 1.00 | 0.96 | 400 |
| `3` — Pituitary | 0.99 | 0.99 | 0.99 | 400 |
| **Overall / Macro Avg** | **0.95** | **0.95** | **0.95** | **1,600** |

- **Contour-cropped test accuracy**: **94.81%**
- **Uncropped raw scan test accuracy**: **94.31%**

---

## Quick Start

### 1. Add Trained Model Weights

`*.keras` model checkpoints (~76 MB) are excluded from Git. Export `model.keras` from [`notebooks/final_project_machine_learning.ipynb`](notebooks/final_project_machine_learning.ipynb) and place it at:

```text
backend/models/model.keras
```

*(See [`backend/models/README.md`](backend/models/README.md) for details and instructions to rebuild `safety_profile.npz` if needed.)*

### 2. Run with Docker Compose

```bash
cp .env.example .env
# Edit .env and set a strong random JWT_SECRET before deploying
docker compose up --build
```

- **Web Workspace**: `http://localhost:5173`
- **API Swagger Docs**: `http://localhost:8000/docs`
- **First Admin Account**: Register via the UI (*Create initial account*) or `POST /api/auth/register` while `ALLOW_BOOTSTRAP_REGISTRATION=true`, then set `ALLOW_BOOTSTRAP_REGISTRATION=false` in `.env`.
- **Sample Scans**: Test classification and Safety Gate rejection using the files in [`samples/`](samples/README.md).

### 3. Local Development (Without Containers)

```bash
# Terminal 1 — Inference service
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.inference_service:app --port 8100

# Terminal 2 — Control-plane API (defaults to local SQLite if DATABASE_URL is unset)
cd backend
uvicorn app.main:app --reload --port 8000

# Terminal 3 — Frontend (serve frontend/ behind Nginx or any static server proxying /api & /health to :8000)
# Using Docker Compose (`docker compose up --build`) is the recommended way to run the full stack.
```

---

## API Overview

| Method & Path | Description | Auth / Role |
|---|---|---|
| `GET /health` | API health & inference URL | Public |
| `POST /api/auth/register` | Bootstrap initial account | Public while `ALLOW_BOOTSTRAP_REGISTRATION=true` |
| `POST /api/auth/login` | Authenticate and obtain JWT | Public |
| `GET /api/me` | Current user profile | Authenticated |
| `GET /api/patients` | List patients | Authenticated |
| `POST /api/patients` | Create non-identifying patient record | `admin` or `clinician` |
| `POST /api/patients/{patient_id}/scans` | Upload JPEG MRI scan to private storage | `admin` or `clinician` |
| `GET /api/scans/{scan_id}/file` | Retrieve authorized scan file | Authenticated |
| `POST /api/scans/{scan_id}/analyses` | Queue asynchronous MRI inference job | `admin` or `clinician` |
| `GET /api/analyses/{analysis_id}` | Poll analysis status, probabilities, or Safety Gate rejection | Authenticated |
| `GET /api/analyses/{analysis_id}/report` | Structured decision-support summary + disclaimer | Authenticated |
| `GET /api/admin/audit` | Query security audit log | `admin` |

---

## Testing

```bash
cd backend
pytest
```

For production deployments, use a long random `JWT_SECRET`, disable `ALLOW_BOOTSTRAP_REGISTRATION`, place the stack behind TLS, use managed PostgreSQL and encrypted object storage, and replace the development `BackgroundTasks` adapter with a durable worker queue (e.g., Celery or RQ).

---

**Author:** Abdelrazek Mohamed Sheta · **Supervisor:** Dr. Asmaa Mahfouz
