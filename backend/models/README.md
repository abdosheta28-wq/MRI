# Model Artifacts

Place the trained TensorFlow/Keras weights exported from `notebooks/final_project_machine_learning.ipynb` here as:

```text
backend/models/model.keras
```

- `*.keras` checkpoints are excluded from Git (see `.gitignore`) due to file size (~76 MB).
- `safety_profile.npz` (committed) stores the out-of-distribution (OOD) feature and pixel reference profile used by `backend/app/safety.py`. To regenerate it against your local dataset:

```bash
cd backend
python -m scripts.build_safety_profile --dataset "../Brain Tumor Classification (MRI)"
```

The inference service refuses to emit predictions if `model.keras` or `safety_profile.npz` is missing.
