# Docker Setup

How the platform's containers fit together, how GPU support works, and how to build the app image yourself.

## Services

| Service | Image | Purpose | Host port |
|---|---|---|---|
| `semseg-app` | `ghcr.io/przygodzkitom/semseg-app` (built from `docker/Dockerfile`) | Streamlit UI, training, inference | 8501 |
| `label-studio` | `heartexlabs/label-studio:1.20.0` | Annotation tool | 8080 |
| `s3` | `versity/versitygw:v1.12.0` | S3-compatible storage for images and annotations | 9000 |
| `init-permissions` | `busybox:1.37` | One-off: makes `label-studio-data/` writable for Label Studio, then exits | – |

All ports are bound to `127.0.0.1`. Start order is enforced: `s3` must be healthy and `init-permissions` finished before Label Studio starts; the app waits for `s3`.

## Compose files

| File | Use |
|---|---|
| `docker-compose.yml` | All services. The app runs on CPU. |
| `docker-compose.gpu.yml` | Overlay that gives `semseg-app` access to all NVIDIA GPUs. |
| `docker-compose.build.yml` | Overlay for development: builds the app image from your checkout and mounts `app/` and `models/` into the container. |

Overlays are combined with `-f`:

```bash
docker compose up                                                          # CPU
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up         # GPU
docker compose -f docker-compose.yml -f docker-compose.build.yml up --build   # development (add -f docker-compose.gpu.yml for GPU)
```

`start.sh` / `start.bat` choose between the first two for you.

## GPU support

The app image contains PyTorch built for CUDA 12.6. The same image runs on CPU and GPU; `models/utils/gpu_detector.py` checks at runtime whether CUDA is available and picks the model and batch size accordingly (ResNet101 encoder on GPU, ResNet50 on CPU).

The container only sees a GPU when it is started with `docker-compose.gpu.yml`. A plain `docker compose up` always runs on CPU, even on a GPU machine.

Requirements for GPU use:

- An NVIDIA GPU and a driver supporting CUDA 12 (driver 525 or newer).
- **Linux:** the NVIDIA Container Toolkit (see INSTALL.md, Step 2).
- **Windows:** Docker Desktop with the WSL 2 backend and a current NVIDIA Windows driver.
- **macOS:** not supported; the app runs on CPU.

The start scripts test GPU access directly with:

```bash
docker run --rm --gpus all busybox:1.37 true
```

If that succeeds they add the GPU overlay; otherwise they start in CPU mode.

### Checking which device is used

```bash
docker compose logs semseg-app | grep -i -E "gpu|cuda|cpu"
docker compose exec semseg-app python -c "import torch; print(torch.cuda.is_available())"
```

### Troubleshooting

- **`could not select device driver "nvidia"`**: the GPU overlay was used on a machine where Docker cannot access a GPU. Use the CPU command or the start script.
- **GPU on the host but `torch.cuda.is_available()` is `False`**: check `docker run --rm --gpus all nvidia/cuda:12.1.0-base-ubuntu22.04 nvidia-smi`. If that fails, the Container Toolkit or driver is the problem. On Linux, restart Docker after installing the toolkit (`sudo systemctl restart docker`).

## Building the app image

```bash
docker build -f docker/Dockerfile -t semseg-app:latest .
```

- Base image: `python:3.12-slim`. All Python packages install from prebuilt wheels, so no compilers are needed.
- `torch`/`torchvision` come from the PyTorch CUDA 12.6 index. That build supports NVIDIA GPU architectures sm_50 to sm_90 (Maxwell/GTX 900 through Hopper), but **not Blackwell (RTX 50-series)**. For those cards, build from the CUDA 13.0 index, which has the same torch version (it needs a newer driver, and its supported architecture list has not been checked for this project):

  ```bash
  docker build -f docker/Dockerfile --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu130 -t semseg-app:latest .
  ```

  Any other index works too, as long as it has the torch/torchvision versions pinned in `requirements.txt`.
- All direct dependencies are pinned in `requirements.txt`. Upgrade them together and re-test.
- `.dockerignore` keeps user data (`s3-data/`, `label-studio-data/`, checkpoints), `.env` and `.git` out of the image.

To publish a new image for users who run the pre-built version, tag it with the release date and push it:

```bash
docker tag semseg-app:latest ghcr.io/przygodzkitom/semseg-app:YYYY.MM.DD
docker push ghcr.io/przygodzkitom/semseg-app:YYYY.MM.DD
docker tag semseg-app:latest ghcr.io/przygodzkitom/semseg-app:latest
docker push ghcr.io/przygodzkitom/semseg-app:latest
```

`docker-compose.yml` names the dated tag, not `latest`, so every installation runs exactly the image its compose file was written for. A new release must therefore also update the `image:` line of the `semseg-app` service to the new date. Because each release has its own name, loading a new image never replaces an older one that existing containers still use.

## Performance expectations

| Device | Training time (50 epochs, typical dataset) |
|---|---|
| NVIDIA GPU | 15–30 minutes |
| CPU | 2–4 hours |
