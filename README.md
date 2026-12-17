# Semantic Segmentation Platform

A platform for semantic segmentation: annotate images in Label Studio, store data in S3-compatible storage, train U-Net models with PyTorch, and run inference — all through a Streamlit UI.

## Overview

| Service | Purpose | Port |
|---|---|---|
| Streamlit | UI, training, inference | 8501 |
| Label Studio | Image annotation | 8080 |
| S3 storage ([Versity S3 Gateway](https://github.com/versity/versitygw)) | S3-compatible storage | 9000 |

## Getting Started

See [INSTALL.md](INSTALL.md) for the full guide. You do **not** need to clone this repository — the platform runs from pre-built Docker images. The short version:

1. Install Docker ([Linux](https://docs.docker.com/engine/install/), [macOS](https://docs.docker.com/desktop/install/mac-install/), [Windows](https://docs.docker.com/desktop/install/windows-install/))
2. Download the startup files into a new folder:

   **Linux / macOS**
   ```bash
   mkdir semseg-platform && cd semseg-platform
   curl -O https://raw.githubusercontent.com/Przygodzkitom/semsegplat-local-full/main/docker-compose.yml
   curl -O https://raw.githubusercontent.com/Przygodzkitom/semsegplat-local-full/main/docker-compose.gpu.yml
   curl -O https://raw.githubusercontent.com/Przygodzkitom/semsegplat-local-full/main/start.sh
   chmod +x start.sh
   ```

   **Windows (PowerShell)**
   ```powershell
   mkdir semseg-platform; cd semseg-platform
   Invoke-WebRequest -Uri https://raw.githubusercontent.com/Przygodzkitom/semsegplat-local-full/main/docker-compose.yml -OutFile docker-compose.yml
   Invoke-WebRequest -Uri https://raw.githubusercontent.com/Przygodzkitom/semsegplat-local-full/main/docker-compose.gpu.yml -OutFile docker-compose.gpu.yml
   Invoke-WebRequest -Uri https://raw.githubusercontent.com/Przygodzkitom/semsegplat-local-full/main/start.bat -OutFile start.bat
   ```

3. Start the platform:

   > **Before running:** Make sure Docker is running. On Windows and macOS, open Docker Desktop and wait for the whale icon in the taskbar/menu bar to stop animating. On Linux, verify with `docker ps` — if it errors, run `sudo systemctl start docker`.

   ```bash
   ./start.sh      # Linux / macOS
   .\start.bat     # Windows (PowerShell — note the .\)
   ```

On the first run Docker pulls all images (~5–7 GB, one time only).

### Access the applications

| Application | URL | Login |
|---|---|---|
| Streamlit | http://localhost:8501 | none |
| Label Studio | http://localhost:8080 | `admin@example.com` + password from `.env` |

On the first run the start script creates a `.env` file next to `docker-compose.yml` with a random Label Studio password and S3 storage key, and prints the Label Studio login. The Streamlit UI also shows it on the Annotate page.

## Usage

### 1. Upload Images

Use the Streamlit UI at http://localhost:8501. Images are stored in the S3 bucket under the `images/` prefix — on disk they appear as plain files in `./s3-data/buckets/segmentation-platform/images/`.

### 2. Annotate Images

Open Label Studio from the Streamlit sidebar. Create polygon or brush segmentation masks. Annotations are saved automatically to S3 storage (`annotations/` in the bucket).

### 3. Train a Model

Go to the Training section in Streamlit. Classes are detected automatically from your annotations. Training runs in the background with real-time progress. GPU training takes 15–30 min; CPU takes 2–4 hours.

### 4. Run Inference

Select a trained model checkpoint, upload an image, and view the segmentation result. Adjust the threshold as needed.

## Data Persistence

All data lives on your machine via Docker bind mounts and survives container restarts and image updates.

| Data | Host path | Contents |
|---|---|---|
| Label Studio | `./label-studio-data/` | database, project config, user settings |
| S3 storage | `./s3-data/` | images and annotations as plain files (`buckets/`), plus S3 metadata (`meta/`) |
| Model checkpoints | `./models/checkpoints/` | trained `.pth` files and configs |

### Backup

```bash
tar -czf semseg-backup-$(date +%Y%m%d).tar.gz \
  s3-data/ \
  label-studio-data/ \
  models/checkpoints/
```

Restore by extracting the archive into your `semseg-platform/` folder before running `docker compose up`.

## Troubleshooting

### Label Studio — "S3 endpoint domain: ." error

**Cause**: Trailing slash in the export storage prefix.  
**Fix**: Change `annotations/` to `annotations` (no trailing slash) in the export storage configuration.  
See [docs/CRITICAL_FIX_DOCUMENTATION.md](docs/CRITICAL_FIX_DOCUMENTATION.md) for full details.

### Label Studio Setup

1. Access Label Studio at http://localhost:8080
2. Log in with `admin@example.com` and the `LABEL_STUDIO_PASSWORD` from `.env`
3. Create a new project and configure storage

**Export Storage Prefix**: must be `annotations` (no trailing slash)  
**Source Storage Prefix**: `images/` (trailing slash is fine here)

### Common issues

| Issue | Fix |
|---|---|
| Label Studio projects not persisting | Verify `label-studio-data/` exists and is writable |
| Label Studio blank page or 502 | Database still initialising — wait 60 s and refresh |
| Storage connection error | Check `docker compose ps` shows `s3` as healthy; see `docker compose logs s3` |
| Model loading error | Verify checkpoint exists; check class config matches training |
| Training failure | Check GPU availability and annotation format |
| Port conflict | Edit the left-hand port in `docker-compose.yml` (e.g. `"8502:8501"`) |
| Out of memory | Close other apps; increase Docker memory limit in Docker Desktop Settings → Resources |

### Logs

```bash
docker compose ps                    # check service status
docker compose logs semseg-app      # Streamlit + training
docker compose logs label-studio    # annotation tool
docker compose logs s3              # storage
```

### Reset options

```bash
# Reset only Label Studio (preserves S3 storage and model data)
docker compose stop label-studio
docker compose rm -f label-studio
docker compose up -d label-studio

# Restart only the storage service (data in ./s3-data is kept)
docker compose restart s3
```

## Documentation

- [INSTALL.md](INSTALL.md) — full installation guide (start here)
- [MANAGING_MULTIPLE_PROJECTS.md](MANAGING_MULTIPLE_PROJECTS.md) — running multiple projects
- [docs/DOCKER_SETUP.md](docs/DOCKER_SETUP.md) — Docker, GPU and image build details
- [docs/CRITICAL_FIX_DOCUMENTATION.md](docs/CRITICAL_FIX_DOCUMENTATION.md) — Label Studio storage fix
- [docs/STORAGE_ARCHITECTURE_NOTES.md](docs/STORAGE_ARCHITECTURE_NOTES.md) — why the platform uses S3 storage
- [docs/ANNOTATION_TYPE_SOLUTION.md](docs/ANNOTATION_TYPE_SOLUTION.md) — polygon vs brush training
- [docs/CLEANUP_ANALYSIS.md](docs/CLEANUP_ANALYSIS.md) — full reset script

## Development

This section is for contributors who have cloned the repository.

### Repository structure

```
semsegplat-local-full/
├── app/                          # Streamlit application
│   ├── main.py                   # main interface
│   ├── storage_manager.py        # image upload/listing on S3 storage
│   ├── image_utils.py            # image format conversion
│   └── label_studio/
│       └── auto_config.py        # Label Studio project + storage setup
├── models/                       # training, inference, evaluation
│   ├── training_service.py       # runs training in a background process
│   ├── training_brush.py         # training for brush annotations
│   ├── training_polygon.py       # training for polygon annotations
│   ├── inference_single.py       # single-image inference
│   ├── inference_batch.py        # batch evaluation against annotations
│   ├── batch_analysis.py         # object counting / analysis
│   └── utils/
│       ├── s3_client.py          # shared S3 settings and client
│       ├── brush_dataloader.py   # brush dataset
│       ├── labelstudio_dataloader.py  # polygon dataset
│       └── ...                   # class/annotation-type detection, GPU detection
├── scripts/                      # maintenance helpers (full reset, training diagnostics)
├── docs/                         # developer documentation
├── docker/Dockerfile
├── docker-compose.yml            # all services (CPU, GPU auto-detected at runtime)
├── docker-compose.gpu.yml        # GPU overlay
├── docker-compose.build.yml      # build the app image locally, mount source code
├── start.sh / start.bat          # startup scripts
└── requirements.txt
```

### Development setup

The app expects to run inside its container (it uses paths under `/app`), so develop with the build overlay. It builds the image from your checkout and mounts `app/` and `models/` into the container, so code changes are picked up when you reload the page:

```bash
docker compose -f docker-compose.yml -f docker-compose.build.yml up --build
```

### Docker development

```bash
# CPU (or auto-detect GPU at runtime)
docker compose up -d

# GPU
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d

# Logs
docker compose logs -f semseg-app

# Shell access
docker compose exec semseg-app bash
```

### Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes and add tests if applicable
4. Submit a pull request

## Security considerations for hosting

This platform is designed for **local use only**. If you intend to host it on a server or expose it to a network beyond your own machine, be aware of the following before doing so:

### Credentials

`start.sh` / `start.bat` create a `.env` file on first run with a random Label Studio password and S3 secret key. Keep it private and don't change the values after the first start: Label Studio stores its admin password and the storage keys in its database (`label-studio-data/`).

If you start with `docker compose up` and no `.env` exists, the public defaults from `docker-compose.yml` are used:

| Service | Default username | Default password |
|---|---|---|
| S3 storage | `s3admin` | `s3admin-secret` |
| Label Studio | `admin@example.com` | `admin` |

Anyone who has read this repository knows these values. Always use a `.env` with your own values before exposing the platform to a network. Also note that the Streamlit UI displays the Label Studio password, so Streamlit must never be reachable by others:

```
LABEL_STUDIO_USERNAME=admin@example.com
LABEL_STUDIO_PASSWORD=<your password>
S3_ACCESS_KEY=<your access key>
S3_SECRET_KEY=<your secret key>
```

### Port binding

All ports are bound to `127.0.0.1` (localhost only), meaning they are reachable only from the machine running the platform — not from other devices on the same network. This protects you on public or shared wifi where other devices could otherwise reach your data.

If you ever need to expose the platform to other devices on your local network, you would need to change the port bindings in `docker-compose.yml` from `127.0.0.1:8501:8501` to `8501:8501` — but be aware of the security implications of doing so.

### Ports to protect if hosting on a server

If hosted on a server, the following ports must be firewalled or placed behind authentication:

| Port | Service |
|---|---|
| 8501 | Streamlit UI |
| 8080 | Label Studio |
| 9000 | S3 storage API |

### Model checkpoints from untrusted sources

PyTorch model files (`.pth`) can execute arbitrary code when loaded. Only load checkpoints from sources you trust.

## License

Apache License 2.0 — see [LICENSE](LICENSE) for the full text and [NOTICE](NOTICE) for the copyright notice. Third-party components and their licenses are listed in [LICENSE.md](LICENSE.md).

## Acknowledgments

- [Label Studio](https://labelstud.io/) — annotation
- [Versity S3 Gateway](https://github.com/versity/versitygw) — S3-compatible object storage
- [PyTorch](https://pytorch.org/) — deep learning
- [Streamlit](https://streamlit.io/) — web interface
- [U-Net](https://arxiv.org/abs/1505.04597) — model architecture
