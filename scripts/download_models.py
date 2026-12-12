#!/usr/bin/env python3
"""
Aoyoyo ComfyPod — Zero-Volume Atomic Model Downloader
Downloads open-source ComfyUI models from Hugging Face into ComfyUI/models/
using temporary *.downloading files + atomic rename so ComfyUI never reads
half-downloaded / truncated safetensors files.

Supported MODELS packs:
  - h3core         : MiniMax H3 Text Encoder (Qwen3-VL 32B NVFP4) + Video VAE + Audio VAE
  - aoyoyoh3       : Aoyoyo H3 v2 Realistic Fine-Tune INT8 (auto-includes h3core)
  - h3             : MiniMax H3 Ref2VA Pruned INT8 + 4-step Turbo LoRA (auto-includes h3core)
  - h3-fl2v        : MiniMax H3 First/Last Frame Pruned INT8 + 4-step Turbo LoRA (auto-includes h3core)
  - h3upscaler     : MiniMax H3 3D Conv Latent Upscaler FP16 + Refiner INT8 LoRA
  - qwen-image     : Qwen-Image 2.1 Turbo INT8 + Qwen3-VL 8B INT8 + VAE + Turbo LoRA
  - moss-image     : MOSS-Image SFT INT8 + Qwen3.5 9B INT8 + FLUX2 VAE + Edit LoRA
  - z-image-turbo  : Z-Image-Turbo BF16 + Qwen3 4B + AE VAE
"""
import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

STATUS_FILE = pathlib.Path("/tmp/aoyoyo_models_status.json")

# Verified Hugging Face repositories & exact file paths (Comfy-Org / open-source)
MODEL_PACKS = {
    "h3core": {
        "label": "MiniMax H3 Core (Text Encoder + Video/Audio VAE)",
        "size_gb": 20.0,
        "requires": [],
        "files": [
            (
                "Comfy-Org/MiniMax-H3",
                "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
            ),
            (
                "Comfy-Org/MiniMax-H3",
                "vae/minimax_h3_video_vae_fp16.safetensors",
                "vae/minimax_h3_video_vae_fp16.safetensors",
            ),
            (
                "Comfy-Org/MiniMax-H3",
                "vae/minimax_h3_audio_vae_fp32.safetensors",
                "vae/minimax_h3_audio_vae_fp32.safetensors",
            ),
        ],
    },
    "aoyoyoh3": {
        "label": "Aoyoyo H3 v2 (Realistic Fine-Tune INT8 · Recommended)",
        "size_gb": 19.5,
        "requires": ["h3core"],
        "files": [
            (
                "AiAngelGallery/AiAngelH3",
                "AiAngelH3-v2-int8.safetensors",
                "diffusion_models/aoyoyo_h3_v2_int8.safetensors",
            ),
        ],
    },
    "h3": {
        "label": "MiniMax H3 Ref2V Video (Pruned INT8 + 4-Step Turbo LoRA)",
        "size_gb": 21.4,
        "requires": ["h3core"],
        "files": [
            (
                "Comfy-Org/MiniMax-H3",
                "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
                "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors",
            ),
            (
                "Comfy-Org/MiniMax-H3",
                "loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
                "loras/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors",
            ),
        ],
    },
    "h3-fl2v": {
        "label": "MiniMax H3 First/Last Frame (Pruned INT8 + 4-Step Turbo LoRA)",
        "size_gb": 21.4,
        "requires": ["h3core"],
        "files": [
            (
                "Comfy-Org/MiniMax-H3",
                "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
            ),
            (
                "Comfy-Org/MiniMax-H3",
                "loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
                "loras/minimax_h3_fl2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
            ),
        ],
    },
    "h3upscaler": {
        "label": "MiniMax H3 Latent Upscaler (3D Conv FP16 + Refiner LoRA)",
        "size_gb": 2.4,
        "requires": [],
        "files": [
            (
                "SOLRICKS/MiniMax-H3-Upscaler",
                "minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors",
                "latent_upscale_models/minimax_h3_latent_upscaler_3d_conv_v1_fp16.safetensors",
            ),
            (
                "SOLRICKS/MiniMax-H3-Upscaler",
                "h3_upscale_refiner_int8.safetensors",
                "loras/h3_upscale_refiner_int8.safetensors",
            ),
        ],
    },
    "qwen-image": {
        "label": "Qwen-Image 2.1 Turbo (INT8 + Qwen3-VL 8B + VAE + LoRA)",
        "size_gb": 17.0,
        "requires": [],
        "files": [
            (
                "Comfy-Org/Qwen-Image-2.1",
                "diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors",
                "diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors",
            ),
            (
                "Comfy-Org/Qwen-Image-2.1",
                "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
                "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
            ),
            (
                "Comfy-Org/Qwen-Image-2.1",
                "vae/qwen_image_2.1_vae_bf16.safetensors",
                "vae/qwen_image_2.1_vae_bf16.safetensors",
            ),
            (
                "Comfy-Org/Qwen-Image-2.1",
                "loras/qwen_image_2.1_turbo_lora_avg_rank_178_bf16.safetensors",
                "loras/qwen_image_2.1_turbo_lora_avg_rank_178_bf16.safetensors",
            ),
        ],
    },
    "moss-image": {
        "label": "MOSS-Image SFT (INT8 + Qwen3.5 9B + FLUX2 VAE + Edit LoRA)",
        "size_gb": 14.7,
        "requires": [],
        "files": [
            (
                "Comfy-Org/MOSS-Image",
                "diffusion_models/moss_image_sft_int8_convrot.safetensors",
                "diffusion_models/moss_image_sft_int8_convrot.safetensors",
            ),
            (
                "Comfy-Org/MOSS-Image",
                "text_encoders/qwen3.5_9b_int8_convrot.safetensors",
                "text_encoders/qwen3.5_9b_int8_convrot.safetensors",
            ),
            (
                "Comfy-Org/MOSS-Image",
                "vae/flux2-vae.safetensors",
                "vae/flux2-vae.safetensors",
            ),
            (
                "Comfy-Org/MOSS-Image",
                "loras/moss_image_edit_lora_rank_64_bf16.safetensors",
                "loras/moss_image_edit_lora_rank_64_bf16.safetensors",
            ),
        ],
    },
    "z-image-turbo": {
        "label": "Z-Image-Turbo (BF16 + Qwen3 4B + AE VAE)",
        "size_gb": 19.3,
        "requires": [],
        "files": [
            (
                "Comfy-Org/z_image_turbo",
                "split_files/diffusion_models/z_image_turbo_bf16.safetensors",
                "diffusion_models/z_image_turbo_bf16.safetensors",
            ),
            (
                "Comfy-Org/z_image_turbo",
                "split_files/text_encoders/qwen_3_4b.safetensors",
                "text_encoders/qwen_3_4b.safetensors",
            ),
            (
                "Comfy-Org/z_image_turbo",
                "split_files/vae/ae.safetensors",
                "vae/ae.safetensors",
            ),
        ],
    },
    "thai-lipsync": {
        "label": "LatentSync 1.6 Lip-Sync (UNet 512px + Whisper Tiny)",
        "size_gb": 3.5,
        "requires": [],
        "files": [
            (
                "ByteDance/LatentSync-1.6",
                "latentsync_unet.pt",
                "latentsync/latentsync_unet.pt",
            ),
            (
                "ByteDance/LatentSync-1.6",
                "whisper/tiny.pt",
                "latentsync/whisper/tiny.pt",
            ),
            (
                "ByteDance/LatentSync-1.6",
                "config.json",
                "latentsync/config.json",
            ),
        ],
    },
}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_status(state: dict) -> None:
    tmp = STATUS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(STATUS_FILE)


def expand_packs(raw_models: str) -> list[str]:
    requested = [m.strip().lower() for m in raw_models.split(",") if m.strip()]
    ordered: list[str] = []

    def add_pack(name: str) -> None:
        if name not in MODEL_PACKS:
            print(f"[models] WARN: unknown pack '{name}' (skipped)", flush=True)
            return
        for dep in MODEL_PACKS[name].get("requires", []):
            add_pack(dep)
        if name not in ordered:
            ordered.append(name)

    for item in requested:
        if item == "all":
            for k in MODEL_PACKS:
                add_pack(k)
        else:
            add_pack(item)
    return ordered


def download_hf_file(repo_id: str, remote_path: str, dest: pathlib.Path) -> None:
    """Atomic download via aria2c (fast multi-connection) with hf_hub fallback."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1024 * 1024:
        print(f"[models] SKIP (exists): {dest.name}", flush=True)
        return

    tmp_dest = dest.with_suffix(dest.suffix + ".downloading")
    if tmp_dest.exists():
        tmp_dest.unlink()

    url = f"https://huggingface.co/{repo_id}/resolve/main/{remote_path}"
    hf_token = os.environ.get("HF_TOKEN", "").strip()

    # Primary: aria2c 16-connection parallel download
    aria2 = shutil.which("aria2c")
    if aria2:
        cmd = [
            aria2,
            "--console-log-level=warn",
            "--summary-interval=15",
            "-x", "16",
            "-s", "16",
            "-k", "1M",
            "--file-allocation=none",
            "--auto-file-renaming=false",
            "--allow-overwrite=true",
            "--max-tries=5",
            "--retry-wait=3",
            "-d", str(tmp_dest.parent),
            "-o", tmp_dest.name,
        ]
        if hf_token:
            cmd.extend(["--header", f"Authorization: Bearer {hf_token}"])
        cmd.append(url)
        print(f"[models] GET {repo_id}/{remote_path} -> {dest}", flush=True)
        rc = subprocess.run(cmd).returncode
        if rc == 0 and tmp_dest.exists() and tmp_dest.stat().st_size > 0:
            tmp_dest.replace(dest)
            print(f"[models] READY: {dest.name} ({dest.stat().st_size / 1e9:.2f} GB)", flush=True)
            return
        print(f"[models] WARN: aria2c exited {rc}, falling back to huggingface_hub...", flush=True)

    # Fallback: huggingface_hub (with hf_transfer if enabled)
    from huggingface_hub import hf_hub_download

    cached = hf_hub_download(
        repo_id=repo_id,
        filename=remote_path,
        token=hf_token or None,
        local_dir=str(tmp_dest.parent / ".hf_stage"),
    )
    shutil.move(cached, str(tmp_dest))
    tmp_dest.replace(dest)
    print(f"[models] READY (hf_hub): {dest.name} ({dest.stat().st_size / 1e9:.2f} GB)", flush=True)


def download_extra_models(comfy_models_dir: pathlib.Path) -> list[str]:
    """Optional EXTRA_MODELS env: comma-separated 'url|subdir/filename'."""
    raw = os.environ.get("EXTRA_MODELS", "").strip()
    if not raw:
        return []
    errors = []
    for entry in raw.split(","):
        entry = entry.strip()
        if "|" not in entry:
            continue
        url, rel = entry.split("|", 1)
        dest = comfy_models_dir / rel.strip()
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.stat().st_size > 1024:
            continue
        tmp = dest.with_suffix(dest.suffix + ".downloading")
        cmd = ["aria2c", "-x", "16", "-s", "16", "-k", "1M", "--allow-overwrite=true",
               "-d", str(tmp.parent), "-o", tmp.name, url.strip()]
        rc = subprocess.run(cmd).returncode
        if rc == 0 and tmp.exists():
            tmp.replace(dest)
        else:
            errors.append(f"EXTRA_MODELS failed: {rel}")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Aoyoyo ComfyPod Atomic Model Downloader")
    parser.add_argument("--models", default=os.environ.get("MODELS", ""), help="Comma-separated model packs")
    parser.add_argument("--comfy-dir", default=os.environ.get("COMFY_DIR", "/workspace/ComfyUI"))
    parser.add_argument("--list", action="store_true", help="List available packs as JSON and exit")
    args = parser.parse_args()

    if args.list:
        print(json.dumps(MODEL_PACKS, indent=2))
        return 0

    packs = expand_packs(args.models)
    models_root = pathlib.Path(args.comfy_dir) / "models"

    queue: list[tuple[str, str, str, str]] = []
    seen_dest: set[str] = set()
    for p in packs:
        for repo, remote, rel_dest in MODEL_PACKS[p]["files"]:
            if rel_dest not in seen_dest:
                seen_dest.add(rel_dest)
                queue.append((p, repo, remote, rel_dest))

    state = {
        "status": "downloading" if queue else "ready",
        "packs": packs,
        "started_at": now_iso(),
        "updated_at": now_iso(),
        "total_files": len(queue),
        "completed_files": 0,
        "current_file": None,
        "files": [
            {"pack": p, "repo": r, "dest": d, "status": "pending"}
            for p, r, _, d in queue
        ],
        "errors": [],
    }
    write_status(state)

    t0 = time.time()
    for idx, (pack, repo, remote, rel_dest) in enumerate(queue):
        state["current_file"] = rel_dest
        state["files"][idx]["status"] = "downloading"
        state["updated_at"] = now_iso()
        write_status(state)
        try:
            download_hf_file(repo, remote, models_root / rel_dest)
            state["files"][idx]["status"] = "ready"
            state["completed_files"] += 1
        except Exception as exc:
            err_msg = f"{repo}/{remote}: {exc}"
            print(f"[models] ERROR: {err_msg}", flush=True)
            state["files"][idx]["status"] = "error"
            state["errors"].append(err_msg)
        state["updated_at"] = now_iso()
        write_status(state)

    extra_errs = download_extra_models(models_root)
    if extra_errs:
        state["errors"].extend(extra_errs)

    state["current_file"] = None
    state["status"] = "error" if state["errors"] else "ready"
    state["elapsed_sec"] = round(time.time() - t0, 1)
    state["updated_at"] = now_iso()
    write_status(state)

    print(f"[models] Done ({state['status']}) in {state['elapsed_sec']}s", flush=True)
    return 1 if state["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
