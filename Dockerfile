# ==============================================================================
# Aoyoyo GHJ — RunPod ComfyUI Template (Zero-Volume, Blackwell sm_120 Ready)
# Ports:
#   8188 : ComfyUI
#   8189 : Aoyoyo Studio Dashboard
#   8080 : FileBrowser
#   8888 : JupyterLab
#   22   : SSH (RunPod standard)
# ==============================================================================
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04

LABEL org.opencontainers.image.title="Aoyoyo ComfyPod"
LABEL org.opencontainers.image.description="Zero-Volume ComfyUI + Studio Dashboard + FileBrowser + JupyterLab for RunPod (Blackwell RTX PRO 4500 Ready)"
LABEL org.opencontainers.image.authors="Aoyoyo GHJ"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    COMFY_DIR=/workspace/ComfyUI \
    APP_DIR=/opt/aoyoyo \
    MODELS="h3core,aoyoyoh3" \
    WAIT_FOR_MODELS="false" \
    JUPYTER_PASSWORD="" \
    FILEBROWSER_USER="admin" \
    FILEBROWSER_PASS="aoyoyo1234" \
    COMFYUI_EXTRA_ARGS=""

# 1. System packages + Python 3.12 + ffmpeg + aria2 + openssh
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-venv python3-dev \
    git git-lfs curl wget aria2 unzip jq ca-certificates \
    ffmpeg libgl1 libglib2.0-0 libsm6 libxext6 libxrender1 \
    openssh-server tini procps htop nvtop \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /var/run/sshd

# Create virtual environment at /opt/venv (clean, isolated from system Python)
RUN python3 -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

# 2. PyTorch CUDA 12.8 (supports RTX 40xx Ada + RTX 50xx / RTX PRO 4500 Blackwell sm_120)
RUN pip install --upgrade pip wheel setuptools && \
    pip install --index-url https://download.pytorch.org/whl/cu128 \
        torch torchvision torchaudio

# 3. Core runtime tools (HF fast transfer, Studio Dashboard, JupyterLab, SageAttention/Comfy Kitchen deps)
RUN pip install \
    huggingface_hub hf_transfer \
    fastapi uvicorn[standard] python-multipart psutil \
    jupyterlab notebook \
    opencv-python-headless pillow numpy scipy einops safetensors \
    comfy-kitchen || true

# 4. Install FileBrowser binary (port 8080)
RUN curl -fsSL https://raw.githubusercontent.com/filebrowser/get/master/get.sh | bash

# 5. Install ComfyUI at /opt/ComfyUI (symlinked/mirrored into /workspace/ComfyUI on boot)
RUN git clone --depth 1 https://github.com/comfyanonymous/ComfyUI.git /opt/ComfyUI && \
    pip install -r /opt/ComfyUI/requirements.txt

# 6. Pre-install essential Custom Nodes
WORKDIR /opt/ComfyUI/custom_nodes
RUN git clone --depth 1 https://github.com/ltdrdata/ComfyUI-Manager.git && \
    git clone --depth 1 https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git && \
    git clone --depth 1 https://github.com/kijai/ComfyUI-KJNodes.git && \
    git clone --depth 1 https://github.com/LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler.git && \
    for req in */requirements.txt; do \
        [ -f "$req" ] && pip install -r "$req" || true; \
    done

# 7. Copy Aoyoyo GHJ scripts, Studio Dashboard, and preset Workflows
WORKDIR ${APP_DIR}
COPY scripts/ ${APP_DIR}/scripts/
COPY dashboard/ ${APP_DIR}/dashboard/
COPY workflows/ /opt/ComfyUI/user/default/workflows/
COPY start.sh /start.sh

RUN chmod +x /start.sh ${APP_DIR}/scripts/download_models.py && \
    sed -i 's/\r$//' /start.sh ${APP_DIR}/scripts/download_models.py

WORKDIR /workspace

EXPOSE 8188 8189 8080 8888 22

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["/start.sh"]
