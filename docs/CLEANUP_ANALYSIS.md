# 🧹 Comprehensive Cleanup Script Documentation

## Overview

`scripts/comprehensive_cleanup.py` provides a complete system reset for fresh project starts. It removes all user data, annotations, images, and model checpoints.

## Usage

```bash
python3 scripts/comprehensive_cleanup.py
```

You will be prompted to confirm before any data is deleted.

## What It Does

### Cleanup Steps (in order)

1. **Stop containers** — runs `docker compose down` before touching any data
2. **Clear Docker volumes** — attempts to remove named Docker volumes (`semsegplat-full_local_version_label-studio-data`, `_s3-data`). This step is a no-op with the current bind-mount setup but is harmless.
3. **Clear Label Studio data** — completely removes and recreates `label-studio-data/` with empty `export/`, `media/`, `backup/` subdirectories
4. **Clear S3 storage data** — completely removes `s3-data/` (stored files and S3 metadata) and recreates empty `s3-data/buckets/` and `s3-data/meta/`; the app recreates the bucket on its next start
5. **Clear model data** — clears `models/checkpoints/`, `models/saved_models/`, and `models/brush_cache/`
6. **Clear config files** — removes `*_config.json`, `class_config.json`, `project_config.json`, `label_studio_config.json`, and `test_annotation.json` from the project root
7. **Clear debug files** — removes `debug_*.png/jpg/jpeg`, `temp_*`, `*.tmp`, `.cleanup_completed`
8. **Restart containers** — runs `docker compose up -d` and waits 15 seconds for services to be ready
9. **Verify cleanup** — checks that Label Studio database is empty, the S3 storage image/annotation directories are empty, and no unexpected image files remain outside known locations

### What Is Always Preserved

- Application code (`app/`, `models/` source files)
- Docker and compose configuration files

## Notes

- **True clean slate**: because `label-studio-data/` and `s3-data/` are fully removed and recreated, Label Studio and the storage service start from scratch on next startup. On Linux the storage files are owned by root, so the script may need to run with `sudo`
- **Bind mounts**: data lives in `./label-studio-data` and `./s3-data` on the host; the Docker volume removal step (step 2) is retained for safety but has no effect with the current compose setup
