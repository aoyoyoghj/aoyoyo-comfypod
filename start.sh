#!/usr/bin/env bash
# ==============================================================================
# Aoyoyo ComfyPod — Zero-Volume RunPod Startup Script
# Services:
#   - SSH (:22) if PUBLIC_KEY is provided
#   - FileBrowser (:8080)
#   - JupyterLab (:8888)
#   - Aoyoyo Studio Dashboard (:8189)
#   - ComfyUI (:8188)
#   - Zero-Volume Model Downloader (MODELS=h3core,aoyoyoh3,h3,h3upscaler,qwen-image,moss-image,z-image-turbo)
# ==============================================================================
set -uo pipefail

export PATH="/opt/venv/bin:${PATH}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"
export HF_HOME="/workspace/.cache/huggingface"

COMFY_DIR="${COMFY_DIR:-/workspace/ComfyUI}"
OPT_COMFY="/opt/ComfyUI"
APP_DIR="${APP_DIR:-/opt/aoyoyo}"
LOG_DIR="/tmp/aoyoyo_logs"
mkdir -p "${LOG_DIR}" /workspace "${HF_HOME}"

MODELS="${MODELS:-h3core,aoyoyoh3,h3upscaler}"
if [ "${AUTO_INCLUDE_UPSCALER:-true}" = "true" ] && [ "${MODELS}" != "none" ]; then
    case ",${MODELS}," in
        *,h3upscaler,*) ;;
        *,aoyoyoh3,*|*,h3,*) MODELS="${MODELS},h3upscaler" ;;
    esac
fi
export MODELS

echo "============================================================"
echo "  Aoyoyo GHJ — ComfyPod Zero-Volume Boot"
echo "  MODELS=${MODELS:-none}"
echo "  WAIT_FOR_MODELS=${WAIT_FOR_MODELS:-false}"
echo "============================================================"

# 1. Setup SSH if PUBLIC_KEY is set (RunPod standard)
if [ -n "${PUBLIC_KEY:-}" ]; then
    mkdir -p /root/.ssh
    chmod 700 /root/.ssh
    echo "${PUBLIC_KEY}" >> /root/.ssh/authorized_keys
    chmod 600 /root/.ssh/authorized_keys
    service ssh start >/dev/null 2>&1 || /usr/sbin/sshd || true
    echo "[boot] SSH server started on :22"
fi

# 2. Zero-Volume ComfyUI setup:
#    CRITICAL: /opt/ComfyUI lives on the 30 GB Container Disk, while /workspace is the
#    100 GB Pod Volume Disk. Keep heavy dirs (models, input, output) on /workspace
#    and symlink them into /opt/ComfyUI so 40+ GB models never exhaust Container Disk!
for d in models input output; do
    mkdir -p "/workspace/${d}"
    if [ -d "${OPT_COMFY}/${d}" ] && [ ! -L "${OPT_COMFY}/${d}" ]; then
        cp -rn "${OPT_COMFY}/${d}/." "/workspace/${d}/" 2>/dev/null || true
        rm -rf "${OPT_COMFY}/${d}"
    fi
    if [ ! -L "${OPT_COMFY}/${d}" ]; then
        ln -s "/workspace/${d}" "${OPT_COMFY}/${d}"
    fi
done
echo "[boot] Linked heavy ComfyUI dirs (models/input/output) -> /workspace (Volume Disk)"

if [ ! -e "${COMFY_DIR}" ]; then
    ln -s "${OPT_COMFY}" "${COMFY_DIR}"
    echo "[boot] Linked ${OPT_COMFY} -> ${COMFY_DIR}"
fi

# Ensure all model subdirectories exist
mkdir -p \
    "${COMFY_DIR}/models/diffusion_models" \
    "${COMFY_DIR}/models/text_encoders" \
    "${COMFY_DIR}/models/vae" \
    "${COMFY_DIR}/models/loras" \
    "${COMFY_DIR}/models/latent_upscale_models" \
    "${COMFY_DIR}/models/model_patches" \
    "${COMFY_DIR}/models/latentsync/whisper" \
    "${COMFY_DIR}/input" \
    "${COMFY_DIR}/input/voice" \
    "${COMFY_DIR}/output" \
    "${COMFY_DIR}/user/default/workflows"

# Link LatentSync checkpoints dir onto /workspace (100 GB Volume Disk)
if [ -d "/opt/LatentSync" ]; then
    if [ -d "/opt/LatentSync/checkpoints" ] && [ ! -L "/opt/LatentSync/checkpoints" ]; then
        cp -rn "/opt/LatentSync/checkpoints/." "${COMFY_DIR}/models/latentsync/" 2>/dev/null || true
        rm -rf "/opt/LatentSync/checkpoints"
    fi
    if [ ! -L "/opt/LatentSync/checkpoints" ]; then
        ln -s "${COMFY_DIR}/models/latentsync" "/opt/LatentSync/checkpoints"
    fi
    echo "[boot] Linked /opt/LatentSync/checkpoints -> ${COMFY_DIR}/models/latentsync"
fi

# Copy bundled preset workflows if not present
cp -n "${OPT_COMFY}/user/default/workflows/"*.json "${COMFY_DIR}/user/default/workflows/" 2>/dev/null || true

# 3. Start FileBrowser on :8080
FB_DB="/tmp/filebrowser.db"
if [ ! -f "${FB_DB}" ]; then
    filebrowser config init -d "${FB_DB}" >/dev/null 2>&1
    filebrowser config set -d "${FB_DB}" \
        --address 0.0.0.0 \
        --port 8080 \
        --root /workspace \
        --auth.method=json >/dev/null 2>&1
    filebrowser users add "${FILEBROWSER_USER:-admin}" "${FILEBROWSER_PASS:-aoyoyo1234}" \
        --perm.admin -d "${FB_DB}" >/dev/null 2>&1 || true
fi
filebrowser -d "${FB_DB}" > "${LOG_DIR}/filebrowser.log" 2>&1 &
echo "[boot] FileBrowser started on :8080 (user=${FILEBROWSER_USER:-admin})"

# 4. Start JupyterLab on :8888
JUPYTER_ARGS="--ip=0.0.0.0 --port=8888 --no-browser --allow-root --ServerApp.root_dir=/workspace --ServerApp.allow_origin=*"
if [ -n "${JUPYTER_PASSWORD:-}" ]; then
    JUPYTER_ARGS="${JUPYTER_ARGS} --IdentityProvider.token=${JUPYTER_PASSWORD}"
else
    JUPYTER_ARGS="${JUPYTER_ARGS} --IdentityProvider.token='' --ServerApp.password=''"
fi
jupyter lab ${JUPYTER_ARGS} > "${LOG_DIR}/jupyter.log" 2>&1 &
echo "[boot] JupyterLab started on :8888"

# 5. Start Aoyoyo Studio Dashboard on :8189
uvicorn app:app --app-dir "${APP_DIR}/dashboard" --host 0.0.0.0 --port 8189 \
    > "${LOG_DIR}/dashboard.log" 2>&1 &
echo "[boot] Aoyoyo Studio Dashboard started on :8189"

# 6. Zero-Volume Model Downloader (atomic downloads -> never truncated!)
if [ -n "${MODELS:-}" ] && [ "${MODELS}" != "none" ]; then
    if [ "${WAIT_FOR_MODELS:-false}" = "true" ]; then
        echo "[boot] Downloading MODELS=${MODELS} synchronously (WAIT_FOR_MODELS=true)..."
        python3 "${APP_DIR}/scripts/download_models.py" --models "${MODELS}" --comfy-dir "${COMFY_DIR}"
    else
        echo "[boot] Downloading MODELS=${MODELS} in background (check :8189 Dashboard for progress)..."
        python3 "${APP_DIR}/scripts/download_models.py" --models "${MODELS}" --comfy-dir "${COMFY_DIR}" \
            > "${LOG_DIR}/models.log" 2>&1 &
    fi
else
    echo "[boot] No startup MODELS specified (you can trigger downloads anytime from :8189 Dashboard)."
fi

# 7. Launch ComfyUI on :8188 (foreground, tee to comfyui.log for Studio Dashboard)
echo "[boot] Starting ComfyUI on :8188..."
cd "${COMFY_DIR}"
python3 main.py \
    --listen 0.0.0.0 \
    --port 8188 \
    --enable-cors-header \
    --preview-method auto \
    ${COMFYUI_EXTRA_ARGS:-} 2>&1 | tee -a "${LOG_DIR}/comfyui.log"
