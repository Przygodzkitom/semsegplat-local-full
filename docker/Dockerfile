FROM python:3.12-slim

WORKDIR /app
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONPATH=/app \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Runtime libraries only: every Python dependency installs from prebuilt wheels.
# libglib2.0-0 is needed by OpenCV; curl is handy for health checks and debugging.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        curl \
    && rm -rf /var/lib/apt/lists/*

# PyTorch built with CUDA 12.6. It uses an NVIDIA GPU when the container is
# started with one (docker-compose.gpu.yml) and falls back to CPU otherwise.
# GPU use needs an NVIDIA driver supporting CUDA 12 (version 525 or newer).
# Versions must match requirements.txt.
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126
RUN pip install "torch==2.14.1" "torchvision==0.29.1" --index-url "${TORCH_INDEX_URL}"

COPY requirements.txt .
RUN pip install -r requirements.txt

# Pretrained ImageNet encoder weights (ResNet50 and ResNet101, ~270 MB) are
# downloaded from Hugging Face at build time, so training and inference never
# need internet access. segmentation-models-pytorch pins each download to an
# exact revision, so these cached files are used without contacting the Hub.
ENV HF_HOME=/opt/huggingface
RUN python -c "import segmentation_models_pytorch as smp; [smp.Unet(e, encoder_weights='imagenet') for e in ('resnet50', 'resnet101')]"

COPY . .
EXPOSE 8501

# GPU availability is detected at runtime (models/utils/gpu_detector.py).
ENTRYPOINT ["streamlit", "run", "app/main.py", "--server.port=8501", "--server.address=0.0.0.0", "--browser.gatherUsageStats=false"]
