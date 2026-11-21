# Model & Validation Record

This repository implements **NeuroScan AI v1.0** from [`notebooks/final_project_machine_learning.ipynb`](../notebooks/final_project_machine_learning.ipynb) and [`docs/NeuroScan_AI_Technical_Report.pdf`](./NeuroScan_AI_Technical_Report.pdf).

## Notebook & Inference Contract

| Item | Specification |
|---|---|
| Backbone & Head | `EfficientNetB1` (`weights="imagenet"`, `include_top=False`) → `GlobalMaxPooling2D` → `Dropout(0.5)` → `Dense(4, softmax)` (6,580,363 total parameters) |
| Preprocessing | OpenCV largest-contour cranial crop (`crop_image()` / `MRIClassifier._image()`), resized to `240×240×3` RGB (`float32`, no external rescaling) |
| Class Mapping | `0: glioma`, `1: meningioma`, `2: notumor`, `3: pituitary` |
| Training Setup | Adam (`1e-4`), categorical cross-entropy, batch size 32, up to 30 epochs with `ModelCheckpoint`, `ReduceLROnPlateau`, and `EarlyStopping` |
| Augmentation | Rotation `±10°`, height shift `0.2`, horizontal flip, `0.2` validation split |
| Explainability | Grad-CAM over the final top-level `Conv2D` layer (`top_conv`), ReLU + min-max normalization |
| Post-hoc Safety Gate | Enforces JPEG input, geometry bounds (`min >= 96px`, aspect ratio `<= 2.0`), and cosine similarity thresholds against `backend/models/safety_profile.npz` |

## Benchmark Evaluation (Kaggle Dataset)

Evaluated in the training notebook on **1,600 unseen Kaggle test scans** (400 per class):
- **Contour-cropped test accuracy**: `94.81%` (`94.31%` on uncropped raw scans)
- **Peak validation accuracy**: `98.39%` at Epoch 10 (`0.0549` validation loss; early stopped at Epoch 15)

## Clinical Boundary

Benchmark accuracy on a public Kaggle dataset does **not** constitute clinical validation. Before any clinical or diagnostic deployment, conduct prospective multi-site external validation, demographic/scanner bias studies, privacy/HIPAA/GDPR compliance reviews, and applicable medical-device regulatory clearance.
