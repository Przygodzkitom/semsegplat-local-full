#!/bin/bash

# Semantic Segmentation Platform - startup script (Linux / macOS)
# - creates the data folders
# - on first run, creates .env with random credentials
# - starts with GPU support if Docker can use an NVIDIA GPU, otherwise CPU

cd "$(dirname "$0")" || exit 1

echo "🚀 Semantic Segmentation Platform"
echo "=================================="

# --- Data folders --------------------------------------------------------------
echo "📁 Ensuring directory structure..."
mkdir -p label-studio-data s3-data/buckets s3-data/meta models/checkpoints

# Label Studio runs as UID 1001 inside its container and must be able to write
# its data folder (docker-compose also fixes this via the init-permissions service).
if [[ "$(uname -s)" == "Linux" ]]; then
    chmod a+rwX label-studio-data
fi
echo "✅ Directory structure ready"
echo ""

# --- Credentials ----------------------------------------------------------------
random_string() {
    # $1 = length; hex characters only, so values are safe in .env and on the command line
    head -c 64 /dev/urandom | od -An -tx1 | tr -d ' \n' | head -c "$1"
}

if [[ ! -f .env ]]; then
    if [[ -f label-studio-data/label_studio.sqlite3 ]]; then
        # Existing installation without .env: Label Studio's admin user and its
        # storage connections already use the old defaults, so keep them.
        ls_password="admin"
        s3_secret="s3admin-secret"
        note="# Existing data found: kept the previous default credentials."
    else
        ls_password="$(random_string 20)"
        s3_secret="$(random_string 40)"
        note="# Random credentials generated on first run."
    fi
    (
        umask 077
        cat > .env <<EOF
# Credentials for the Semantic Segmentation Platform, read by docker compose.
# Created by start.sh on $(date '+%Y-%m-%d %H:%M:%S'). Keep this file private.
$note
# Do not change these after the first start: Label Studio stores the admin
# password and the storage keys in its database (label-studio-data/).
LABEL_STUDIO_USERNAME=admin@example.com
LABEL_STUDIO_PASSWORD=$ls_password
S3_ACCESS_KEY=s3admin
S3_SECRET_KEY=$s3_secret
EOF
    )
    echo "🔑 Created .env with your credentials"
fi

ls_user="$(grep -E '^LABEL_STUDIO_USERNAME=' .env | cut -d= -f2-)"
ls_pass="$(grep -E '^LABEL_STUDIO_PASSWORD=' .env | cut -d= -f2-)"
echo "🔑 Label Studio login: ${ls_user:-admin@example.com} / ${ls_pass:-admin}  (stored in .env)"
echo ""

# --- Docker Compose -------------------------------------------------------------
if ! command -v docker &> /dev/null; then
    echo "❌ Error: Docker not found"
    exit 1
fi
if docker compose version &> /dev/null; then
    DOCKER_COMPOSE="docker compose"
elif command -v docker-compose &> /dev/null; then
    DOCKER_COMPOSE="docker-compose"
else
    echo "❌ Error: Neither 'docker compose' nor 'docker-compose' found"
    exit 1
fi
echo "✅ Using: $DOCKER_COMPOSE"

# --- GPU detection --------------------------------------------------------------
# Ask Docker directly whether it can hand a GPU to a container.
echo "🔍 Checking whether Docker can use an NVIDIA GPU..."
if docker run --rm --gpus all busybox:1.37 true &> /dev/null; then
    echo "✅ GPU available - starting with GPU acceleration"
    echo ""
    $DOCKER_COMPOSE -f docker-compose.yml -f docker-compose.gpu.yml up
else
    echo "ℹ️  No GPU available to Docker - starting in CPU mode"
    echo ""
    $DOCKER_COMPOSE up
fi
