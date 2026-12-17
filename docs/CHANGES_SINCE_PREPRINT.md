# ATI_Box: changes since the bioRxiv preprint

- **Preprint:** doi 10.64898/2026.05.29.728143, posted 2 June 2026
- **Compared version:** `main` at commit 4589976 (17 December 2026), plus the two fixes described below
- **Baseline:** commit 62f3f78 (26 May 2026), the last code commit before the preprint was posted

**The infrastructure changed, but the method is almost the same.** Model architecture, loss, augmentation, training settings, metric calculations and batch quantification have the same code as before. Two fixes change which images a model is evaluated on and make sure corrected brush annotations are used. Library versions did change, and the paper's experiments have not been re-run, so the exact numbers may shift.

## To do before publishing: push the new Docker image

`ghcr.io/przygodzkitom/semseg-app:latest` was built on 8 May 2026 and still expects MinIO at `http://minio:9000`. The current compose file pulls that image but starts a storage service called `s3`. A new user following [INSTALL.md](../INSTALL.md) should therefore hit storage errors on upload. The newer local build `semseg-app:dev` (16 December 2026) has the new storage code but has not been published and does not contain the two fixes below. Build a new image from the final code before pushing.

## Fixes that can affect results

**1. Test set kept between trainings.** Previously a new random 10% was drawn and overwritten at every training run, although the paper describes the set as "persistently stored to ensure consistency across runs". Evaluating an older model after a newer training could therefore include images it was trained on, which inflates its scores. Now:

- The test images are kept between training runs. When annotations are added, the set is topped up to 10% from the newly added images only.
- Each model's config file records its own test images, and evaluation uses exactly those.
- Models trained before this fix have no such record. They are evaluated on the current test set.

**2. Corrected brush annotations are used.** Previously masks were cached by image name only, so re-annotating an image and retraining in the same container reused the old mask. Now a mask is rebuilt whenever its annotation or the class list changes. Polygon training was not affected.

**Effect on the paper's results:** scores of a model are affected by problem 1 only if another model was trained in the same project before it was evaluated. Problem 2 applies only to brush projects where annotations or classes were changed and the model was retrained in the same container.

Code: [test_split.py](../models/utils/test_split.py), [training_service.py](../models/training_service.py), [inference_batch.py](../models/inference_batch.py), [brush_dataloader.py](../models/utils/brush_dataloader.py).

## What changed

| Topic | Paper | Current repo |
|---|---|---|
| **Storage** | MinIO (AGPL v3), `minio-data/` | Versity S3 Gateway v1.12.0 (Apache 2.0), `s3-data/`, with images kept as plain files. There is no web console on port 9001. |
| **Credentials** | Hardcoded in Docker Compose | Random Label Studio password and S3 key written to `.env` by the start scripts. Public defaults remain if compose is run without `.env`. |
| **Existing installs** | – | The start scripts keep the old Label Studio password. There is no guide for moving `minio-data/` to the new storage. |
| **Startup** | Scripts create the folders | They also test GPU access directly. Services wait for healthy storage, and folder permissions are fixed automatically. |
| **Software** | CUDA 11.8 (screenshots) | Python 3.10 → 3.12, Streamlit 1.22 → 1.68, PyTorch 2.14.1 with CUDA 12.6, all direct dependencies pinned. Needs NVIDIA driver 525 or newer. |
| **Large datasets** | Not mentioned | File listing no longer stops at 1,000 objects. |
| **License** | Apache 2.0 | Still Apache 2.0. `LICENSE` and `NOTICE` were added, and the README no longer says MIT. |
| **Code cleanup** | – | Unused Google Cloud code removed, S3 access centralised in [s3_client.py](../models/utils/s3_client.py), docs and scripts reorganised. |

## Paper text to update

- **Abstract, sections 2.2.1, 2.2.2, 2.2.6 and Figure 1:** MinIO and `minio-data`
- **Discussion:** the passage on hardcoded credentials
- **Acknowledgements:** the MinIO/AGPL statement
- **Sections 2.2.4 and 2.2.5 (test set):** "fixed" and "persistently stored" now hold, but add that the set grows when annotations are added and that each model is evaluated on its own recorded test images
- **Figures 2–4 and 6:** the screenshots show CUDA 11.8

## Where the paper still doesn't match the code

These are not new changes, but they matter for a revision.

1. **Gradient checkpointing has no effect.** The code sets a `use_checkpoint` flag that the segmentation library never reads.
2. **Brush batch size is capped at 2**, even on large GPUs. Only polygon training scales up to 8.
3. **CPU training starts from random weights**, while GPU training uses ImageNet weights. The paper doesn't mention this difference.
4. **The `.pth` warning is overstated for the current code.** Models are loaded with `weights_only=True` (since 20 May 2026), which blocks most arbitrary code execution. The published Docker image predates this fix.
