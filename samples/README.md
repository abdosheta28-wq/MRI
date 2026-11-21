# Sample & Safety Gate Test Images

Curated test inputs for exercising both classification and the post-hoc OOD Safety Gate:

| File | Category | Expected Behavior |
|---|---|---|
| `01-glioma.jpg`, `05-glioma.jpg`, `glioma.jpeg` | Glioma (JPEG) | Passes Safety Gate → classified |
| `02-meningioma.jpg`, `06-meningioma.jpg` | Meningioma (JPEG) | Passes Safety Gate → classified |
| `03-no-tumor.jpg`, `07-no-tumor.jpg` | No Tumor (JPEG) | Passes Safety Gate → classified |
| `04-pituitary.jpg`, `08-pituitary.jpg` | Pituitary (JPEG) | Passes Safety Gate → classified |
| `09-synthetic-two-regions-test.png` | Synthetic (PNG) | Rejected / withheld by Safety Gate |
| `10-synthetic-ood-phantom.png` | Synthetic OOD phantom (PNG) | Rejected / withheld by Safety Gate |
| `11-hard-ood-artifact-challenge.png` | Hard OOD artifact (PNG) | Rejected / withheld by Safety Gate |
