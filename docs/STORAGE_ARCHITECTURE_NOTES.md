# Why S3 Storage Is Not Redundant in This Pipeline

## The Wrong Assumption

An S3 storage service looks redundant at first glance, because Label Studio can serve images from local files and stores annotations in its own SQLite database. It seems like adding an extra storage layer for no reason.

This assumption is wrong.

---

## What the S3 Storage Actually Does

The S3 storage service is not just storage. It is the **decoupling layer** between Label Studio (annotation tool) and the training pipeline (Python dataloaders).

```
User uploads image
        │
        ▼
   Streamlit UI ──────────────────► S3 bucket (service "s3")
                                         │
                                    images/
                                    annotations/   ◄── Label Studio writes here
                                         │              on every annotation submit
                                         ▼
                                   Dataloader
                                   (training_brush.py /
                                    training_polygon.py)
```

### Label Studio side
When a user submits an annotation in Label Studio, the **export storage** (configured as S3) automatically writes a JSON file to the bucket. This happens without any extra code: it is built into Label Studio's storage API.

### Training pipeline side
The dataloaders (`BrushDataset`, `LabelStudioS3DatasetNumeric`) list annotation files in the bucket, download the JSON, and download the corresponding image. They have no knowledge of Label Studio at all.

### The key property
Neither side knows about the other. Label Studio pushes; the dataloader pulls. The S3 storage is the neutral intermediary.

---

## What Happens Without It

Removing the S3 storage removes the automatic export mechanism. Annotations then only exist inside Label Studio's SQLite database. The training pipeline has no way to read them without one of these workarounds:

| Option | Description | Downside |
|---|---|---|
| LS API in dataloader | Dataloader calls Label Studio export API directly | Couples training code to Label Studio internals |
| Pre-training export step | Export annotations to local JSON files before training starts | Extra step, requires coordination |
| Local file export storage | Configure Label Studio to write annotation files to a local folder | `/api/storages/export/localfiles/` endpoint returned 404 in LS 1.20 |

All three options add complexity that the S3 storage absorbs invisibly.

---

## Which S3 Server

The platform originally used MinIO. The MinIO community edition stopped being maintained as an open-source project, so the storage service was replaced with the [Versity S3 Gateway](https://github.com/versity/versitygw) (Apache 2.0) using its POSIX backend.

Nothing in the code depends on a particular S3 server. All access goes through boto3 using the S3 API. Label Studio uses its built-in S3 storage, so any S3-compatible server works. The connection settings live in one place, [models/utils/s3_client.py](../models/utils/s3_client.py), and are configured via `S3_ENDPOINT`, `S3_ACCESS_KEY`, `S3_SECRET_KEY` and `S3_BUCKET`.

Why the Versity S3 Gateway:

- **Plain files on disk.** An object `images/foo.png` in bucket `segmentation-platform` is the file `s3-data/buckets/segmentation-platform/images/foo.png`. Users can browse and back up their data without any S3 tooling.
- **Portable metadata.** S3 metadata (ETags, content types, ACLs) is stored in a sidecar directory (`s3-data/meta`) instead of filesystem extended attributes, which bind mounts on Docker Desktop (Windows/macOS) may not support.
- **Single container, no init step.** Credentials come from environment variables and the app creates the bucket itself.
- It supports path-style addressing, which Label Studio's export storage needs (`force_path_style: true`).

---

## The Architectural Lesson

> The value of the S3 storage is not that it stores files. It lets two components (Label Studio and the training pipeline) evolve independently without knowing about each other.

This is the same pattern as a message queue: the producer (Label Studio) and the consumer (dataloader) are decoupled. An S3-compatible API that both Label Studio and boto3 speak natively makes this simple and reliable. It also means the storage server itself can be swapped without touching either side, which is exactly what happened with the move away from MinIO.

The "redundancy" was the point.
