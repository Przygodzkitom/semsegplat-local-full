@echo off
REM Semantic Segmentation Platform - startup script (Windows)
REM - creates the data folders
REM - on first run, creates .env with random credentials
REM - starts with GPU support if Docker can use an NVIDIA GPU, otherwise CPU

setlocal EnableDelayedExpansion
chcp 65001 >nul
cd /d "%~dp0"

echo 🚀 Semantic Segmentation Platform
echo ==================================

REM --- Data folders ---------------------------------------------------------
echo 📁 Ensuring directory structure...
if not exist "label-studio-data" mkdir label-studio-data
if not exist "s3-data\buckets" mkdir s3-data\buckets
if not exist "s3-data\meta" mkdir s3-data\meta
if not exist "models\checkpoints" mkdir models\checkpoints
echo ✅ Directory structure ready
echo.

REM --- Credentials ----------------------------------------------------------
if not exist ".env" (
    if exist "label-studio-data\label_studio.sqlite3" (
        REM Existing installation without .env: keep the previous default credentials,
        REM which Label Studio already stores in its database.
        set "LS_PASSWORD=admin"
        set "S3_SECRET=s3admin-secret"
        set "NOTE=# Existing data found: kept the previous default credentials."
    ) else (
        for /f %%i in ('powershell -NoProfile -Command "[guid]::NewGuid().ToString('N').Substring(0,20)"') do set "LS_PASSWORD=%%i"
        for /f %%i in ('powershell -NoProfile -Command "([guid]::NewGuid().ToString('N') + [guid]::NewGuid().ToString('N')).Substring(0,40)"') do set "S3_SECRET=%%i"
        set "NOTE=# Random credentials generated on first run."
    )
    >.env echo # Credentials for the Semantic Segmentation Platform, read by docker compose.
    >>.env echo # Created by start.bat on %DATE% %TIME%. Keep this file private.
    >>.env echo !NOTE!
    >>.env echo # Do not change these after the first start: Label Studio stores the admin
    >>.env echo # password and the storage keys in its database in label-studio-data.
    >>.env echo LABEL_STUDIO_USERNAME=admin@example.com
    >>.env echo LABEL_STUDIO_PASSWORD=!LS_PASSWORD!
    >>.env echo S3_ACCESS_KEY=s3admin
    >>.env echo S3_SECRET_KEY=!S3_SECRET!
    echo 🔑 Created .env with your credentials
)

set "LS_USER=admin@example.com"
set "LS_PASS=admin"
for /f "usebackq tokens=1,* delims==" %%a in (".env") do (
    if "%%a"=="LABEL_STUDIO_USERNAME" set "LS_USER=%%b"
    if "%%a"=="LABEL_STUDIO_PASSWORD" set "LS_PASS=%%b"
)
echo 🔑 Label Studio login: !LS_USER! / !LS_PASS!  (stored in .env)
echo.

REM --- Docker Compose -------------------------------------------------------
set "DOCKER_COMPOSE=docker compose"
docker compose version >nul 2>&1
if errorlevel 1 (
    docker-compose --version >nul 2>&1
    if errorlevel 1 (
        echo ❌ Error: Neither 'docker compose' nor 'docker-compose' found. Is Docker Desktop running?
        exit /b 1
    )
    set "DOCKER_COMPOSE=docker-compose"
)
echo ✅ Using: !DOCKER_COMPOSE!

REM --- GPU detection --------------------------------------------------------
REM Ask Docker directly whether it can hand a GPU to a container.
echo 🔍 Checking whether Docker can use an NVIDIA GPU...
docker run --rm --gpus all busybox:1.37 true >nul 2>&1
if errorlevel 1 (
    echo ℹ️  No GPU available to Docker - starting in CPU mode
    echo.
    !DOCKER_COMPOSE! up
) else (
    echo ✅ GPU available - starting with GPU acceleration
    echo.
    !DOCKER_COMPOSE! -f docker-compose.yml -f docker-compose.gpu.yml up
)
