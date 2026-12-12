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

# 6b. Install F5-TTS-THAI + ByteDance LatentSync 1.6 (GPU Thai TTS + Lip-Sync)
RUN apt-get update && apt-get install -y --no-install-recommends build-essential && \
    git clone --depth 1 https://github.com/bytedance/LatentSync.git /opt/LatentSync && \
    sed -i 's/providers=\["CUDAExecutionProvider"\]/providers=["CUDAExecutionProvider", "CPUExecutionProvider"]/g' \
        /opt/LatentSync/latentsync/utils/face_detector.py && \
    pip install --no-cache-dir \
        "diffusers>=0.36.0" "accelerate>=0.26.1" "omegaconf>=2.3.0" \
        "decord==0.6.0" "ffmpeg-python>=0.2.0" "imageio>=2.31.1" "imageio-ffmpeg>=0.5.1" \
        "kornia>=0.8.0" "lpips>=0.1.4" "face-alignment>=1.4.1" "scenedetect>=0.6.1" \
        "python_speech_features>=0.6" "DeepCache==0.1.1" \
        "cython" "onnxruntime-gpu>=1.21.0" "insightface==0.7.3" \
        "cached_path" "jieba" "librosa" "matplotlib" "pydub" "pypinyin" \
        "soundfile" "torchdiffeq" "vocos" "x_transformers>=1.31.14" \
        "pythainlp" "python-crfsuite" "ssg" && \
    pip install --no-cache-dir --no-deps f5-tts-th && \
    apt-get purge -y build-essential && apt-get autoremove -y && \
    rm -rf /var/lib/apt/lists/* /root/.cache /tmp/* && \
    python3 -c "import sys; sys.path.insert(0, '/opt/LatentSync'); import f5_tts_th.tts, diffusers, insightface, decord, DeepCache, omegaconf, pythainlp, vocos, soundfile, librosa; from latentsync.pipelines.lipsync_pipeline import LipsyncPipeline; print('F5-TTS-THAI + LatentSync 1.6 imports OK')"

# 7. Copy Aoyoyo GHJ scripts, Studio Dashboard, and preset Workflows
WORKDIR ${APP_DIR}
COPY scripts/ ${APP_DIR}/scripts/
COPY dashboard/ ${APP_DIR}/dashboard/
COPY workflows/ /opt/ComfyUI/user/default/workflows/
COPY start.sh /start.sh

RUN chmod +x /start.sh ${APP_DIR}/scripts/download_models.py ${APP_DIR}/scripts/thai_dub.py && \
    sed -i 's/\r$//' /start.sh ${APP_DIR}/scripts/download_models.py ${APP_DIR}/scripts/thai_dub.py

WORKDIR /workspace

EXPOSE 8188 8189 8080 8888 22

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["/start.sh"]
