# ATI_Box: changes since the bioRxiv preprint

- **Preprint:** doi 10.64898/2026.05.29.728143, posted 2 June 2026
- **Compared version:** `main` at commit 4530c4e (18 December 2026), app image `ghcr.io/przygodzkitom/semseg-app:2026.12.18`
- **Baseline:** commit 62f3f78 (26 May 2026), the last code commit before the preprint was posted

**The infrastructure changed, but the method is almost the same.** Model architecture, loss, augmentation, training settings, metric calculations and batch quantification have the same code as before. Three changes can affect results: which images a model is evaluated on, that corrected brush annotations are used, and that CPU training now starts from pretrained weights. Library versions changed as well, and the paper's experiments have not been re-run, so the exact numbers may shift.

## To do before publishing: push the app image

`docker-compose.yml` now names the app image `ghcr.io/przygodzkitom/semseg-app:2026.12.18`. It has been built but not yet pushed to the GitHub Container Registry, so a new installation following [INSTALL.md](../INSTALL.md) fails when Docker tries to download it. Push it with:

```bash
docker push ghcr.io/przygodzkitom/semseg-app:2026.12.18
```

The image published before this release (`latest`, built 8 May 2026) still expects MinIO and does not work with the current compose file.

## Changes that can affect results

**1. Test set kept between trainings.** Previously a new random 10% was drawn and overwritten at every training run, although the paper describes the set as "persistently stored to ensure consistency across runs". Evaluating an older model after a newer training could therefore include images it was trained on, which inflates its scores. Now:

- The test images are kept between training runs. When annotations are added, the set is topped up to 10% from the newly added images only.
- Each model's config file records its own test images, and evaluation uses exactly those.
- Models trained before this change have no such record. They are evaluated on the current test set.

**2. Corrected brush annotations are used.** Previously masks were cached by image name only, so re-annotating an image and retraining in the same container reused the old mask. Now a mask is rebuilt whenever its annotation or the class list changes. Polygon training was not affected.

**3. CPU training starts from pretrained weights.** Previously only GPU training started from ImageNet-pretrained encoder weights, and CPU training started from random weights. Both now use ImageNet weights, which are included in the app image, so training needs no internet access.

**Effect on the paper's results:** scores of a model are affected by change 1 only if another model was trained in the same project before it was evaluated. Change 2 applies only to brush projects where annotations or classes were changed and the model was retrained in the same container. Change 3 does not affect models trained on a GPU.

Code: [test_split.py](../models/utils/test_split.py), [training_service.py](../models/training_service.py), [inference_batch.py](../models/inference_batch.py), [brush_dataloader.py](../models/utils/brush_dataloader.py), [gpu_detector.py](../models/utils/gpu_detector.py).

## What changed

| Topic | Paper | Current repo |
|---|---|---|
| **Storage** | MinIO (AGPL v3), `minio-data/` | Versity S3 Gateway v1.12.0 (Apache 2.0), `s3-data/`, with images kept as plain files. There is no web console on port 9001. |
| **Credentials** | Hardcoded in Docker Compose | Random Label Studio password and S3 key written to `.env` by the start scripts. Public defaults remain if compose is run without `.env`. |
| **Existing installs** | – | The start scripts keep the old Label Studio password. There is no guide for moving `minio-data/` to the new storage. |
| **App image** | – | Pinned to a dated tag (`2026.12.18`) instead of `latest`, so pulling a newer image never changes an existing installation. Pretrained ResNet50 and ResNet101 weights are included, so the platform works without internet access. |
| **Startup** | Scripts create the folders | They also test GPU access directly. Services wait for healthy storage, and folder permissions are fixed automatically. |
| **Software** | CUDA 11.8 (screenshots) | Python 3.10 → 3.12, Streamlit 1.22 → 1.68, PyTorch 2.14.1 with CUDA 12.6, all direct dependencies pinned. Needs NVIDIA driver 525 or newer. |
| **Large datasets** | Not mentioned | File listing no longer stops at 1,000 objects. |
| **Reset for testing** | – | [scripts/comprehensive_cleanup.py](../scripts/comprehensive_cleanup.py) returns the platform to a fresh installation without `sudo` (see [CLEANUP_ANALYSIS.md](CLEANUP_ANALYSIS.md)). |
| **License** | Apache 2.0 | Still Apache 2.0. `LICENSE` and `NOTICE` were added, and the README no longer says MIT. |
| **Code cleanup** | – | Unused Google Cloud code removed, S3 access centralised in [s3_client.py](../models/utils/s3_client.py), docs and scripts reorganised. |

## Paper text to update

- **Abstract, sections 2.2.1, 2.2.2, 2.2.6 and Figure 1:** MinIO and `minio-data`
- **Section 2.2.4 (training):** optionally state that the encoder starts from ImageNet-pretrained weights on both GPU and CPU
- **Sections 2.2.4 and 2.2.5 (test set):** "fixed" and "persistently stored" now hold, but add that the set grows when annotations are added and that each model is evaluated on its own recorded test images
- **Discussion:** the passage on hardcoded credentials
- **Code availability:** name the image version, `ghcr.io/przygodzkitom/semseg-app:2026.12.18`
- **Acknowledgements:** the MinIO/AGPL statement
- **Figures 2–4 and 6:** the screenshots show CUDA 11.8

## Where the paper still doesn't match the code

These are not new changes, but they matter for a revision.

1. **Gradient checkpointing has no effect.** The code sets a `use_checkpoint` flag that the segmentation library never reads.
2. **Brush batch size is capped at 2**, even on large GPUs. Only polygon training scales up to 8.
3. **The `.pth` warning is overstated for the current code.** Models are loaded with `weights_only=True` (since 20 May 2026), which blocks most arbitrary code execution.
