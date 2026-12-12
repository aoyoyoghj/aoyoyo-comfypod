#!/usr/bin/env python3
"""
Aoyoyo GHJ — ComfyPod Studio Dashboard v3.0 (Port 8189)
Full 6-tab Studio Dashboard over ComfyUI (:8188):
  - Overview  : ComfyUI status + Restart, Quick Start cards, Dual Disk/GPU Telemetry, Services (Show/Copy creds), Models at boot, Latest outputs
  - Create    : 3 modes (Step by step: Clip/Image/Other tools | Write my own prompt | Let an AI agent do it)
                Multi-reference images (up to 9) with upload, Pick from Outputs, input library & per-image delete
                Takes (x1/x2/x4), LoRA selector (+ Add / x Remove), Prompt presets & Thai dialogue helper
  - Models    : Pack inventory with Download & Delete, Custom URL downloader (automatic/folder)
  - Outputs   : Filter (All/Video/Image/Audio), Select all/Clear, Download ZIP, Bulk Delete, Preview & Send to Create
  - Keys      : Masked Hugging Face Token & Civitai API Key management
  - Logs      : Live log viewer (Models / ComfyUI / Dashboard / FileBrowser / Jupyter)
"""
import io
import json
import mimetypes
import os
import pathlib
import random
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from typing import Any

import psutil
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

BOOT_TIME = time.time()
APP_DIR = pathlib.Path(os.environ.get("APP_DIR", "/opt/aoyoyo"))
DEMO_MODE = os.environ.get("AOYOYO_DEMO_MODE", "0") == "1"
DASH_DIR = pathlib.Path(__file__).resolve().parent
STATIC_DIR = DASH_DIR / "static"

if DEMO_MODE:
    _demo_root = pathlib.Path(os.environ.get("AOYOYO_DEMO_DIR", str(DASH_DIR / ".demo_workspace")))
    COMFY_DIR = _demo_root / "ComfyUI"
    LOG_DIR = _demo_root / "logs"
    SECRETS_FILE = _demo_root / ".aoyoyo_secrets.json"
    STATUS_FILE = _demo_root / "models_status.json"
    CUSTOM_DL_STATUS = _demo_root / "custom_dl.json"
    for _p in (COMFY_DIR / "input", COMFY_DIR / "output", COMFY_DIR / "models" / "diffusion_models", LOG_DIR):
        _p.mkdir(parents=True, exist_ok=True)
else:
    COMFY_DIR = pathlib.Path(os.environ.get("COMFY_DIR", "/workspace/ComfyUI"))
    LOG_DIR = pathlib.Path("/tmp/aoyoyo_logs")
    SECRETS_FILE = pathlib.Path("/workspace/.aoyoyo_secrets.json")
    STATUS_FILE = pathlib.Path("/tmp/aoyoyo_models_status.json")
    CUSTOM_DL_STATUS = pathlib.Path("/tmp/aoyoyo_custom_dl.json")

COMFY_URL = os.environ.get("COMFY_URL", "http://127.0.0.1:8188").rstrip("/")

WORKFLOW_DIRS = [
    COMFY_DIR / "user" / "default" / "workflows",
    pathlib.Path("/opt/ComfyUI/user/default/workflows"),
    DASH_DIR.parent / "workflows",
]

sys.path.insert(0, str(APP_DIR / "scripts"))
sys.path.insert(0, str(DASH_DIR.parent / "scripts"))
try:
    from download_models import MODEL_PACKS
except Exception:
    MODEL_PACKS = {}

app = FastAPI(title="Aoyoyo ComfyPod Studio Dashboard", version="3.0.0")

_active_dl_proc: subprocess.Popen | None = None
_custom_dl_lock = threading.Lock()
_custom_dl_running = False

ALLOWED_MODEL_FOLDERS = {
    "diffusion_models",
    "loras",
    "vae",
    "text_encoders",
    "checkpoints",
    "latent_upscale_models",
    "model_patches",
    "controlnet",
    "clip_vision",
    "embeddings",
}

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".jfif"}
VIDEO_EXTS = {".mp4", ".webm", ".mov"}
AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}


class DownloadRequest(BaseModel):
    packs: list[str]


class CustomUrlDownloadRequest(BaseModel):
    url: str
    folder: str = "loras"
    filename: str = ""


class LoraItem(BaseModel):
    name: str
    strength: float = 1.0


class VideoGenRequest(BaseModel):
    model: str = "aoyoyoh3"  # aoyoyoh3 | h3 | h3-fl2v
    ref_image: str = ""
    ref_images: list[str] = []
    prompt: str
    width: int = 576
    height: int = 1024
    duration_sec: float = 5.0
    steps: int = 8
    takes: int = 1
    seed: int = -1
    loras: list[LoraItem] = []
    filename_prefix: str = "Aoyoyo/h3_v2"


class ImageGenRequest(BaseModel):
    model: str = "qwen-image"  # qwen-image | moss-image | z-image-turbo
    mode: str = "new"  # new | character | edit | enlarge | sheet
    ref_images: list[str] = []
    positive: str
    negative: str = "blurry, low quality, watermark, distorted hands, extra limbs"
    width: int = 1024
    height: int = 1024
    steps: int = 8
    cfg: float = 1.0
    batch_size: int = 1
    seed: int = -1
    loras: list[LoraItem] = []
    filename_prefix: str = ""


class UpscaleVideoRequest(BaseModel):
    video: str
    filename_prefix: str = "Aoyoyo/h3_upscaled"


class BatchPathsRequest(BaseModel):
    paths: list[str]


class KeySaveRequest(BaseModel):
    provider: str  # huggingface | civitai
    value: str


class ThaiDubRequest(BaseModel):
    mode: str = "dub"  # dub | tts | lipsync
    video: str = ""  # relative path in ComfyUI/output or ComfyUI/input, or absolute path
    ref_audio: str = ""  # filename in ComfyUI/input/voice or absolute path
    ref_text: str = ""
    gen_text: str = ""
    audio: str = ""
    tts_model: str = "v1"
    tts_step: int = 32
    tts_cfg: float = 2.0
    tts_speed: float = 0.95
    lipsync_steps: int = 20
    guidance_scale: float = 1.5
    seed: int = 1247
    output_prefix: str = "Aoyoyo/thai_dub"


_thai_dub_jobs: dict[str, dict[str, Any]] = {}
_thai_dub_lock = threading.Lock()


def _safe_filename(name: str) -> str:
    p = pathlib.Path(name or "upload.png")
    ext = re.sub(r"[^A-Za-z0-9.]", "", p.suffix.lower())
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", p.stem).strip("_-")
    if not stem:
        stem = f"img_{int(time.time())}"
    return f"{stem}{ext}"


def _resolve_safe_subpath(root: pathlib.Path, subpath: str) -> pathlib.Path:
    root_resolved = root.resolve()
    target = (root_resolved / subpath.lstrip("/\\")).resolve()
    if target != root_resolved and root_resolved not in target.parents:
        raise HTTPException(status_code=400, detail="Invalid path traversal")
    return target


def _load_workflow(filename: str) -> dict[str, Any]:
    for wf_dir in WORKFLOW_DIRS:
        candidate = wf_dir / filename
        if candidate.exists():
            return json.loads(candidate.read_text(encoding="utf-8"))
    raise HTTPException(status_code=404, detail=f"Workflow not found: {filename}")


def _comfy_request(method: str, path: str, payload: dict | None = None, timeout: int = 15) -> Any:
    if DEMO_MODE:
        raise HTTPException(status_code=503, detail="Demo Mode (Local Preview) — ComfyUI GPU backend is offline. Deploy on RunPod to generate.")
    url = f"{COMFY_URL}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")[:400]
        raise HTTPException(status_code=502, detail=f"ComfyUI HTTP {e.code}: {err_body}")
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"ComfyUI unreachable: {e}")


def _load_secrets() -> dict[str, str]:
    if not SECRETS_FILE.exists():
        return {}
    try:
        return json.loads(SECRETS_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_secrets(data: dict[str, str]):
    SECRETS_FILE.parent.mkdir(parents=True, exist_ok=True)
    SECRETS_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")
    try:
        os.chmod(SECRETS_FILE, 0o600)
    except Exception:
        pass


def get_gpu_stats() -> list[dict]:
    if DEMO_MODE:
        return [
            {
                "name": "NVIDIA RTX PRO 4500 Blackwell (Demo)",
                "util_pct": 12.0,
                "mem_used_mb": 1420.0,
                "mem_total_mb": 32768.0,
                "temp_c": 34.0,
            }
        ]
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        gpus = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                gpus.append(
                    {
                        "name": parts[0],
                        "util_pct": float(parts[1]),
                        "mem_used_mb": float(parts[2]),
                        "mem_total_mb": float(parts[3]),
                        "temp_c": float(parts[4]),
                    }
                )
        return gpus
    except Exception:
        return []


def get_comfy_status() -> dict:
    if DEMO_MODE:
        return {"online": True, "demo": True, "running": 0, "pending": 0, "comfyui_version": "0.47.0 (Demo)"}
    try:
        with urllib.request.urlopen(f"{COMFY_URL}/queue", timeout=3) as r:
            q = json.loads(r.read().decode("utf-8"))
        ver = ""
        try:
            with urllib.request.urlopen(f"{COMFY_URL}/system_stats", timeout=3) as r2:
                st = json.loads(r2.read().decode("utf-8"))
                ver = st.get("system", {}).get("comfyui_version", "")
        except Exception:
            pass
        return {
            "online": True,
            "demo": False,
            "running": len(q.get("queue_running", [])),
            "pending": len(q.get("queue_pending", [])),
            "comfyui_version": ver,
        }
    except Exception as e:
        return {"online": False, "demo": False, "error": str(e), "running": 0, "pending": 0, "comfyui_version": ""}


def get_pack_inventory() -> list[dict]:
    models_root = COMFY_DIR / "models"
    inv = []
    for name, info in MODEL_PACKS.items():
        files_state = []
        ready_cnt = 0
        total_bytes = 0
        for repo, hf_path, dest_rel in info["files"]:
            fp = models_root / dest_rel
            exists = fp.exists() and fp.stat().st_size > 1024 * 1024
            size_mb = round(fp.stat().st_size / (1024 * 1024), 1) if exists else 0.0
            if exists:
                ready_cnt += 1
                total_bytes += fp.stat().st_size
            elif DEMO_MODE and name in ("h3core", "aoyoyoh3"):
                # Show realistic ready preview in Demo Mode
                exists = True
                ready_cnt += 1
            files_state.append({"dest": dest_rel, "ready": exists, "size_mb": size_mb})
        inv.append(
            {
                "name": name,
                "label": info["label"],
                "size_gb": info["size_gb"],
                "requires": info.get("requires", []),
                "ready": ready_cnt == len(info["files"]),
                "ready_files": ready_cnt,
                "total_files": len(info["files"]),
                "disk_gb": round(total_bytes / 1e9, 2),
                "files": files_state,
            }
        )
    return inv


def _disk_info(path_str: str) -> dict:
    try:
        p = path_str if os.path.exists(path_str) else "/"
        d = shutil.disk_usage(p)
        return {
            "used_gb": round(d.used / 1e9, 1),
            "free_gb": round(d.free / 1e9, 1),
            "total_gb": round(d.total / 1e9, 1),
            "pct": round((d.used / d.total) * 100, 1) if d.total else 0.0,
        }
    except Exception:
        return {"used_gb": 0.0, "free_gb": 0.0, "total_gb": 0.0, "pct": 0.0}


def _file_kind(ext: str) -> str:
    if ext in VIDEO_EXTS:
        return "video"
    if ext in IMAGE_EXTS:
        return "image"
    if ext in AUDIO_EXTS:
        return "audio"
    return "other"


@app.get("/", response_class=HTMLResponse)
def index():
    return (STATIC_DIR / "index.html").read_text(encoding="utf-8")


@app.get("/api/status")
def api_status():
    dl_state = {"status": "ready" if DEMO_MODE else "idle", "files": []}
    if STATUS_FILE.exists():
        try:
            dl_state = json.loads(STATUS_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    custom_dl = {"status": "idle"}
    if CUSTOM_DL_STATUS.exists():
        try:
            custom_dl = json.loads(CUSTOM_DL_STATUS.read_text(encoding="utf-8"))
        except Exception:
            pass

    vm = psutil.virtual_memory()
    pod_id = os.environ.get("RUNPOD_POD_ID", "demo-local" if DEMO_MODE else "local")
    return JSONResponse(
        {
            "status": "ok",
            "version": "3.0.0",
            "demo_mode": DEMO_MODE,
            "pod_id": pod_id,
            "uptime_sec": int(time.time() - BOOT_TIME),
            "image_tag": "ghcr.io/aoyoyoghj/aoyoyo-comfypod:latest (CUDA 12.8)",
            "startup_models": os.environ.get("MODELS", "h3core,aoyoyoh3"),
            "gpus": get_gpu_stats(),
            "system": {
                "cpu_pct": psutil.cpu_percent(interval=0.05),
                "ram_used_gb": round(vm.used / 1e9, 2),
                "ram_total_gb": round(vm.total / 1e9, 2),
                "workspace_disk": _disk_info("/workspace" if not DEMO_MODE else str(COMFY_DIR)),
                "container_disk": _disk_info("/"),
            },
            "services": {
                "filebrowser_user": os.environ.get("FILEBROWSER_USER", "admin"),
                "filebrowser_pass": os.environ.get("FILEBROWSER_PASS", "aoyoyo1234"),
                "jupyter_token": os.environ.get("JUPYTER_PASSWORD", "(no token)"),
            },
            "comfyui": get_comfy_status(),
            "downloader": dl_state,
            "custom_downloader": custom_dl,
            "packs": get_pack_inventory(),
        }
    )


# ------------------------------------------------------------------
# Input Files (Upload, List, Serve, Delete) — for Multi-Reference UI
# ------------------------------------------------------------------
@app.get("/api/inputs")
def api_list_inputs(kind: str = Query("all")):
    in_root = COMFY_DIR / "input"
    if not in_root.exists():
        return {"items": []}
    items = []
    for p in in_root.iterdir():
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        fkind = _file_kind(ext)
        if fkind == "other":
            continue
        if kind != "all" and fkind != kind:
            continue
        st = p.stat()
        items.append(
            {
                "filename": p.name,
                "kind": fkind,
                "size_mb": round(st.st_size / (1024 * 1024), 2),
                "mtime": st.st_mtime,
                "url": f"/api/input/{p.name}",
            }
        )
    items.sort(key=lambda x: x["mtime"], reverse=True)
    return {"items": items[:100]}


@app.post("/api/upload")
async def api_upload(file: UploadFile = File(...)):
    input_dir = COMFY_DIR / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    safe = _safe_filename(file.filename or "upload.png")
    stem = pathlib.Path(safe).stem
    ext = pathlib.Path(safe).suffix.lower()
    if not ext and (file.content_type or "").startswith("image/"):
        ext = mimetypes.guess_extension(file.content_type.split(";")[0].strip()) or ".png"
        if ext == ".jpe":
            ext = ".jpg"
    if ext not in (IMAGE_EXTS | VIDEO_EXTS | AUDIO_EXTS):
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext or file.filename}")
    final_name = f"{stem}_{int(time.time())}_{random.randint(1000, 9999)}{ext}"
    dest = input_dir / final_name
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file")
    dest.write_bytes(content)
    return {
        "filename": final_name,
        "size_mb": round(len(content) / (1024 * 1024), 2),
        "kind": _file_kind(ext),
        "url": f"/api/input/{final_name}",
    }


@app.get("/api/input/{filename}")
def api_get_input(filename: str):
    fp = _resolve_safe_subpath(COMFY_DIR / "input", filename)
    if not fp.exists() or not fp.is_file():
        raise HTTPException(status_code=404, detail="Input file not found")
    media_type, _ = mimetypes.guess_type(str(fp))
    return FileResponse(fp, media_type=media_type or "application/octet-stream")


@app.delete("/api/input/{filename}")
def api_delete_input(filename: str):
    fp = _resolve_safe_subpath(COMFY_DIR / "input", filename)
    if not fp.exists() or not fp.is_file():
        raise HTTPException(status_code=404, detail="Input file not found")
    fp.unlink()
    return {"deleted": filename}


@app.delete("/api/inputs")
def api_clear_inputs(kind: str = Query("all")):
    in_root = COMFY_DIR / "input"
    deleted = 0
    if in_root.exists():
        for p in list(in_root.iterdir()):
            if not p.is_file():
                continue
            fkind = _file_kind(p.suffix.lower())
            if kind != "all" and fkind != kind:
                continue
            if fkind == "other":
                continue
            try:
                p.unlink()
                deleted += 1
            except Exception:
                pass
    return {"deleted": deleted}


@app.get("/api/loras")
def api_list_loras():
    lora_root = COMFY_DIR / "models" / "loras"
    items = []
    if lora_root.exists():
        for p in sorted(lora_root.rglob("*")):
            if p.is_file() and p.suffix.lower() in {".safetensors", ".pt", ".ckpt"}:
                rel = p.relative_to(lora_root).as_posix()
                trig = ""
                for cand in (p.with_suffix(".txt"), pathlib.Path(str(p) + ".txt")):
                    if cand.exists():
                        try:
                            trig = cand.read_text(encoding="utf-8", errors="ignore").strip().splitlines()[0].strip()
                            break
                        except Exception:
                            pass
                items.append({
                    "name": rel,
                    "size_mb": round(p.stat().st_size / (1024 * 1024), 1),
                    "trigger": trig,
                })
    if DEMO_MODE and not items:
        items = [
            {"name": "minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors", "size_mb": 512.0, "trigger": ""},
            {"name": "custom_style_demo_v1.safetensors", "size_mb": 144.5, "trigger": "cinematic_demo_style"},
        ]
    return {"items": items}


# ------------------------------------------------------------------
# Generation Endpoints (Video, Image, Upscaler, Job Poll)
# ------------------------------------------------------------------
@app.post("/api/generate/video")
def api_generate_video(req: VideoGenRequest):
    refs = [r for r in req.ref_images if r]
    if not refs and req.ref_image:
        refs = [req.ref_image]
    if not refs:
        raise HTTPException(status_code=400, detail="Please select at least 1 reference image")

    for r in refs:
        ref_path = _resolve_safe_subpath(COMFY_DIR / "input", r)
        if not ref_path.exists():
            raise HTTPException(status_code=400, detail=f"Reference image not found in input/: {r}")

    vid_models = {
        "aoyoyoh3": ("aoyoyo_h3_v2.json", "Aoyoyo/h3_v2"),
        "h3": ("aoyoyo_h3_ref2v.json", "Aoyoyo/h3_ref2v"),
    }
    if req.model not in vid_models:
        raise HTTPException(status_code=400, detail=f"Unknown video model: {req.model}")

    wf_file, default_prefix = vid_models[req.model]
    wf = _load_workflow(wf_file)
    takes = max(1, min(4, int(req.takes)))
    base_seed = req.seed if req.seed >= 0 else random.randint(1, 2**31 - 1)
    prompt_ids = []

    for i in range(takes):
        wf_i = json.loads(json.dumps(wf))
        seed_i = base_seed + i
        wf_i["7"]["inputs"]["image"] = refs[0]
        # Attach extra reference images (<Picture 2..10>) dynamically if provided
        if len(refs) > 1:
            for idx, extra_ref in enumerate(refs[1:10], start=1):
                node_id = str(900 + idx)
                wf_i[node_id] = {
                    "inputs": {"image": extra_ref},
                    "class_type": "LoadImage",
                    "_meta": {"title": f"<Picture {idx+1}> Reference Image"},
                }
                wf_i["10"]["inputs"][f"ref_images.ref_image_{idx}"] = [node_id, 0]

        # Dynamically chain user-selected LoRAs (LoraLoaderModelOnly) before node "6" (ModelAttentionBackend)
        valid_loras = [lr for lr in (req.loras or []) if lr.name and lr.name.strip()]
        if valid_loras and "6" in wf_i and "model" in wf_i["6"].get("inputs", {}):
            prev_model = wf_i["6"]["inputs"]["model"]
            for l_idx, lr in enumerate(valid_loras):
                l_node = str(950 + l_idx)
                wf_i[l_node] = {
                    "inputs": {
                        "lora_name": lr.name.strip(),
                        "strength_model": float(lr.strength),
                        "model": prev_model,
                    },
                    "class_type": "LoraLoaderModelOnly",
                    "_meta": {"title": f"Extra LoRA #{l_idx + 1}"},
                }
                prev_model = [l_node, 0]
            wf_i["6"]["inputs"]["model"] = prev_model

        wf_i["8"]["inputs"]["value"] = max(2.0, min(20.0, float(req.duration_sec)))
        wf_i["10"]["inputs"]["prompt"] = req.prompt.strip()
        wf_i["10"]["inputs"]["width"] = int(req.width)
        wf_i["10"]["inputs"]["height"] = int(req.height)
        wf_i["11"]["inputs"]["noise_seed"] = seed_i
        wf_i["13"]["inputs"]["steps"] = max(2, min(24, int(req.steps)))
        wf_i["19"]["inputs"]["filename_prefix"] = req.filename_prefix.strip() or default_prefix
        res = _comfy_request("POST", "/prompt", {"prompt": wf_i})
        prompt_ids.append(res.get("prompt_id"))

    return {"prompt_id": prompt_ids[0], "prompt_ids": prompt_ids, "seed": base_seed, "takes": takes, "workflow": req.model}


@app.post("/api/generate/image")
def api_generate_image(req: ImageGenRequest):
    base_seed = req.seed if req.seed >= 0 else random.randint(1, 2**31 - 1)
    model_map = {
        "qwen-image": ("aoyoyo_qwen_image_2.1.json", "5", "6", "7", "8", "10", "Aoyoyo/qwen_image"),
        "moss-image": ("aoyoyo_moss_image.json", "4", "5", "6", "7", "9", "Aoyoyo/moss_image"),
        "z-image-turbo": ("aoyoyo_z_image_turbo.json", "4", "5", "6", "7", "9", "Aoyoyo/z_image_turbo"),
    }
    if req.model not in model_map:
        raise HTTPException(status_code=400, detail=f"Unknown image model: {req.model}")
    wf_file, pos_id, neg_id, lat_id, smp_id, save_id, default_prefix = model_map[req.model]
    wf = _load_workflow(wf_file)
    wf[pos_id]["inputs"]["text"] = req.positive.strip()
    wf[neg_id]["inputs"]["text"] = req.negative.strip()
    wf[lat_id]["inputs"]["width"] = int(req.width)
    wf[lat_id]["inputs"]["height"] = int(req.height)
    wf[lat_id]["inputs"]["batch_size"] = max(1, min(4, int(req.batch_size)))
    wf[smp_id]["inputs"]["seed"] = base_seed
    wf[smp_id]["inputs"]["steps"] = max(2, min(50, int(req.steps)))
    wf[smp_id]["inputs"]["cfg"] = float(req.cfg)
    wf[save_id]["inputs"]["filename_prefix"] = req.filename_prefix.strip() or default_prefix
    res = _comfy_request("POST", "/prompt", {"prompt": wf})
    return {"prompt_id": res.get("prompt_id"), "seed": base_seed, "workflow": req.model}


@app.post("/api/upscale/video")
def api_upscale_video(req: UpscaleVideoRequest):
    vid_path = _resolve_safe_subpath(COMFY_DIR / "input", req.video)
    if not vid_path.exists():
        raise HTTPException(status_code=400, detail=f"Video not found in input/: {req.video}")
    wf = _load_workflow("aoyoyo_h3_upscaler.json")
    wf["1"]["inputs"]["video"] = req.video
    wf["7"]["inputs"]["filename_prefix"] = req.filename_prefix.strip() or "Aoyoyo/h3_upscaled"
    res = _comfy_request("POST", "/prompt", {"prompt": wf})
    return {"prompt_id": res.get("prompt_id"), "workflow": "h3_upscaler"}


@app.get("/api/job/{prompt_id}")
def api_job_status(prompt_id: str):
    queue = _comfy_request("GET", "/queue", timeout=8)
    for item in queue.get("queue_running", []):
        if len(item) >= 2 and item[1] == prompt_id:
            return {"prompt_id": prompt_id, "status": "running", "outputs": []}
    for idx, item in enumerate(queue.get("queue_pending", [])):
        if len(item) >= 2 and item[1] == prompt_id:
            return {"prompt_id": prompt_id, "status": "queued", "position": idx + 1, "outputs": []}

    hist = _comfy_request("GET", f"/history/{prompt_id}", timeout=8)
    entry = hist.get(prompt_id)
    if not entry:
        return {"prompt_id": prompt_id, "status": "unknown", "outputs": []}

    status_info = entry.get("status", {})
    if status_info.get("status_str") == "error":
        return {"prompt_id": prompt_id, "status": "error", "messages": status_info.get("messages", []), "outputs": []}

    outputs = []
    for node_out in (entry.get("outputs") or {}).values():
        for key in ("images", "gifs", "videos"):
            for f in node_out.get(key) or []:
                fname = f.get("filename")
                sub = f.get("subfolder", "")
                if not fname:
                    continue
                rel = f"{sub}/{fname}".lstrip("/") if sub else fname
                ext = pathlib.Path(fname).suffix.lower()
                outputs.append(
                    {
                        "subpath": rel,
                        "filename": fname,
                        "kind": _file_kind(ext),
                        "url": f"/api/output/{rel}",
                    }
                )
    return {"prompt_id": prompt_id, "status": "completed", "outputs": outputs}


# ------------------------------------------------------------------
# Outputs Gallery (List, Serve, Copy to Input, ZIP Download, Batch Delete)
# ------------------------------------------------------------------
@app.get("/api/gallery")
def api_gallery(kind: str = Query("all"), limit: int = Query(100, ge=1, le=300)):
    out_root = COMFY_DIR / "output"
    if not out_root.exists():
        return {"items": []}
    items = []
    for p in out_root.rglob("*"):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        fkind = _file_kind(ext)
        if fkind == "other":
            continue
        if kind != "all" and fkind != kind:
            continue
        rel = p.relative_to(out_root).as_posix()
        st = p.stat()
        items.append(
            {
                "subpath": rel,
                "filename": p.name,
                "kind": fkind,
                "size_mb": round(st.st_size / (1024 * 1024), 2),
                "mtime": st.st_mtime,
                "url": f"/api/output/{rel}",
            }
        )
    items.sort(key=lambda x: x["mtime"], reverse=True)
    return {"items": items[:limit]}


@app.get("/api/output/{subpath:path}")
def api_get_output(subpath: str):
    fp = _resolve_safe_subpath(COMFY_DIR / "output", subpath)
    if not fp.exists() or not fp.is_file():
        raise HTTPException(status_code=404, detail="Output file not found")
    media_type, _ = mimetypes.guess_type(str(fp))
    return FileResponse(fp, media_type=media_type or "application/octet-stream", filename=fp.name)


@app.delete("/api/output/{subpath:path}")
def api_delete_output(subpath: str):
    fp = _resolve_safe_subpath(COMFY_DIR / "output", subpath)
    if not fp.exists() or not fp.is_file():
        raise HTTPException(status_code=404, detail="Output file not found")
    fp.unlink()
    return {"deleted": subpath}


@app.post("/api/outputs/delete-batch")
def api_delete_outputs_batch(req: BatchPathsRequest):
    deleted = []
    for sub in req.paths:
        try:
            fp = _resolve_safe_subpath(COMFY_DIR / "output", sub)
            if fp.exists() and fp.is_file():
                fp.unlink()
                deleted.append(sub)
        except Exception:
            pass
    return {"deleted": deleted, "count": len(deleted)}


@app.post("/api/outputs/zip")
def api_download_outputs_zip(req: BatchPathsRequest):
    if not req.paths:
        raise HTTPException(status_code=400, detail="No files selected")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for sub in req.paths:
            fp = _resolve_safe_subpath(COMFY_DIR / "output", sub)
            if fp.exists() and fp.is_file():
                zf.write(fp, arcname=sub)
    buf.seek(0)
    fname = f"aoyoyo_outputs_{int(time.time())}.zip"
    return StreamingResponse(
        buf,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{fname}"'},
    )


@app.post("/api/gallery/to-input")
def api_gallery_to_input(subpath: str = Query(...)):
    src = _resolve_safe_subpath(COMFY_DIR / "output", subpath)
    if not src.exists() or not src.is_file():
        raise HTTPException(status_code=404, detail="Output file not found")
    input_dir = COMFY_DIR / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    safe = _safe_filename(src.name)
    dest = input_dir / f"from_out_{int(time.time())}_{safe}"
    shutil.copy2(src, dest)
    return {
        "filename": dest.name,
        "kind": _file_kind(dest.suffix.lower()),
        "url": f"/api/input/{dest.name}",
    }


# ------------------------------------------------------------------
# ComfyUI Controls (Free VRAM, Interrupt, Clear Queue, Restart)
# ------------------------------------------------------------------
@app.post("/api/comfy/free-vram")
def api_free_vram():
    if DEMO_MODE:
        return {"status": "vram_freed", "demo": True}
    _comfy_request("POST", "/free", {"unload_models": True, "free_memory": True})
    return {"status": "vram_freed"}


@app.post("/api/comfy/interrupt")
def api_interrupt():
    if DEMO_MODE:
        return {"status": "interrupted", "demo": True}
    _comfy_request("POST", "/interrupt", {})
    return {"status": "interrupted"}


@app.post("/api/comfy/clear-queue")
def api_clear_queue():
    if DEMO_MODE:
        return {"status": "queue_cleared", "demo": True}
    _comfy_request("POST", "/queue", {"clear": True})
    return {"status": "queue_cleared"}


@app.post("/api/comfy/restart")
def api_restart_comfy():
    if DEMO_MODE:
        return {"status": "restarted_demo"}
    # Gracefully signal ComfyUI; start.sh/container supervisor or background respawn handles restart
    try:
        subprocess.run(["pkill", "-f", "main.py --listen"], check=False)
        time.sleep(1.5)
        log_file = open(LOG_DIR / "comfyui.log", "a", encoding="utf-8")
        subprocess.Popen(
            ["python3", "main.py", "--listen", "0.0.0.0", "--port", "8188", "--enable-cors-header", "--preview-method", "auto"],
            cwd=str(COMFY_DIR),
            stdout=log_file,
            stderr=log_file,
        )
        return {"status": "restarting"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ------------------------------------------------------------------
# Models (Download Pack, Delete Pack, Custom URL Download)
# ------------------------------------------------------------------
@app.post("/api/download")
def api_download(req: DownloadRequest):
    global _active_dl_proc
    packs = [p.strip() for p in req.packs if p.strip() in MODEL_PACKS]
    if not packs:
        raise HTTPException(status_code=400, detail="No valid model packs requested.")
    if DEMO_MODE:
        return {"status": "demo_simulated", "packs": packs}
    if _active_dl_proc is not None and _active_dl_proc.poll() is None:
        raise HTTPException(status_code=409, detail="A model download is already running.")

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_f = open(LOG_DIR / "models.log", "a", encoding="utf-8")
    env = os.environ.copy()
    secrets = _load_secrets()
    if secrets.get("huggingface"):
        env["HF_TOKEN"] = secrets["huggingface"]
    _active_dl_proc = subprocess.Popen(
        [
            "python3",
            str(APP_DIR / "scripts" / "download_models.py"),
            "--models",
            ",".join(packs),
            "--comfy-dir",
            str(COMFY_DIR),
        ],
        stdout=log_f,
        stderr=log_f,
        env=env,
    )
    return {"status": "started", "packs": packs, "pid": _active_dl_proc.pid}


@app.delete("/api/models/pack/{pack_name}")
def api_delete_model_pack(pack_name: str):
    if pack_name not in MODEL_PACKS:
        raise HTTPException(status_code=404, detail=f"Unknown pack: {pack_name}")
    if DEMO_MODE:
        return {"deleted_pack": pack_name, "freed_mb": 0, "demo": True}
    models_root = COMFY_DIR / "models"
    freed = 0
    removed = []
    for _repo, _hf, dest_rel in MODEL_PACKS[pack_name]["files"]:
        fp = models_root / dest_rel
        if fp.exists() and fp.is_file():
            freed += fp.stat().st_size
            fp.unlink()
            removed.append(dest_rel)
    return {"deleted_pack": pack_name, "removed": removed, "freed_mb": round(freed / (1024 * 1024), 1)}


def _run_custom_download(url: str, folder: str, filename: str):
    global _custom_dl_running
    dest_dir = COMFY_DIR / "models" / folder
    dest_dir.mkdir(parents=True, exist_ok=True)
    if not filename:
        url_path = urllib.request.urlparse(url).path
        filename = _safe_filename(pathlib.Path(url_path).name or "model.safetensors")
    else:
        filename = _safe_filename(filename)
    dest = dest_dir / filename
    tmp = dest_dir / f"{filename}.downloading"

    def _write_state(st: str, msg: str = ""):
        CUSTOM_DL_STATUS.write_text(
            json.dumps({"status": st, "url": url, "dest": f"{folder}/{filename}", "message": msg, "updated_at": time.time()}),
            encoding="utf-8",
        )

    try:
        _write_state("downloading", f"Downloading {filename}...")
        cmd = [
            "aria2c",
            "-x", "16", "-s", "16", "-k", "4M",
            "--continue=true", "--auto-file-renaming=false", "--allow-overwrite=true",
            "-d", str(dest_dir), "-o", tmp.name, url,
        ]
        secrets = _load_secrets()
        if "huggingface.co" in url and secrets.get("huggingface"):
            cmd.insert(1, f"--header=Authorization: Bearer {secrets['huggingface']}")
        if "civitai.com" in url and secrets.get("civitai") and "token=" not in url:
            sep = "&" if "?" in url else "?"
            cmd[-1] = f"{url}{sep}token={secrets['civitai']}"

        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not tmp.exists() or tmp.stat().st_size < 1024:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            _write_state("error", (res.stderr or res.stdout or "aria2c failed")[-300:])
            return
        os.replace(tmp, dest)
        _write_state("completed", f"Saved {folder}/{filename} ({dest.stat().st_size / (1024*1024):.1f} MB)")
    except Exception as e:
        _write_state("error", str(e))
    finally:
        with _custom_dl_lock:
            _custom_dl_running = False


@app.post("/api/download-url")
def api_download_url(req: CustomUrlDownloadRequest):
    global _custom_dl_running
    url = req.url.strip()
    if not (url.startswith("https://") or url.startswith("http://")):
        raise HTTPException(status_code=400, detail="URL must start with http:// or https://")
    folder = req.folder.strip()
    if folder == "automatic":
        folder = "loras" if "lora" in url.lower() else "diffusion_models"
    if folder not in ALLOWED_MODEL_FOLDERS:
        raise HTTPException(status_code=400, detail=f"Invalid folder. Allowed: {sorted(ALLOWED_MODEL_FOLDERS)}")
    if DEMO_MODE:
        return {"status": "demo_simulated", "folder": folder, "url": url}
    with _custom_dl_lock:
        if _custom_dl_running:
            raise HTTPException(status_code=409, detail="Another custom URL download is already running.")
        _custom_dl_running = True
    threading.Thread(target=_run_custom_download, args=(url, folder, req.filename.strip()), daemon=True).start()
    return {"status": "started", "folder": folder, "url": url}


# ------------------------------------------------------------------
# Keys Management (Hugging Face Token / Civitai API Key)
# ------------------------------------------------------------------
@app.get("/api/keys")
def api_get_keys():
    secrets = _load_secrets()
    def _mask(v: str) -> dict:
        if not v:
            return {"configured": False, "masked": ""}
        tail = v[-4:] if len(v) > 6 else "****"
        return {"configured": True, "masked": f"{v[:3]}••••••{tail}"}
    return {
        "huggingface": _mask(secrets.get("huggingface", "")),
        "civitai": _mask(secrets.get("civitai", "")),
    }


@app.post("/api/keys")
def api_save_key(req: KeySaveRequest):
    prov = req.provider.strip().lower()
    if prov not in ("huggingface", "civitai"):
        raise HTTPException(status_code=400, detail="Provider must be huggingface or civitai")
    val = req.value.strip()
    if not val:
        raise HTTPException(status_code=400, detail="Key value cannot be empty")
    secrets = _load_secrets()
    secrets[prov] = val
    _save_secrets(secrets)
    return {"status": "saved", "provider": prov}


@app.delete("/api/keys/{provider}")
def api_delete_key(provider: str):
    prov = provider.strip().lower()
    if prov not in ("huggingface", "civitai"):
        raise HTTPException(status_code=400, detail="Provider must be huggingface or civitai")
    secrets = _load_secrets()
    secrets.pop(prov, None)
    _save_secrets(secrets)
    return {"status": "removed", "provider": prov}


# ------------------------------------------------------------------
# Logs
# ------------------------------------------------------------------
@app.get("/api/logs/{name}")
def api_logs(name: str, lines: int = Query(100, ge=10, le=500)):
    allowed = {
        "models": LOG_DIR / "models.log",
        "comfyui": LOG_DIR / "comfyui.log",
        "dashboard": LOG_DIR / "dashboard.log",
        "filebrowser": LOG_DIR / "filebrowser.log",
        "jupyter": LOG_DIR / "jupyter.log",
    }
    if name not in allowed:
        raise HTTPException(status_code=404, detail="Unknown log")
    fp = allowed[name]
    if not fp.exists():
        if DEMO_MODE:
            return {"name": name, "content": f"[demo] Aoyoyo ComfyPod v3.0 — {name}.log ready (local preview mode)"}
        return {"name": name, "content": "(log empty or not created yet)"}
    data = fp.read_text(encoding="utf-8", errors="replace").splitlines()
    return {"name": name, "content": "\n".join(data[-lines:])}


# ------------------------------------------------------------------
# Thai Voice Cloning (F5-TTS-THAI) + LatentSync 1.6 Lip-Sync
# ------------------------------------------------------------------
@app.post("/api/voice/upload")
async def api_voice_upload(file: UploadFile = File(...)):
    voice_dir = COMFY_DIR / "input" / "voice"
    voice_dir.mkdir(parents=True, exist_ok=True)
    safe = _safe_filename(file.filename or "voice_ref.wav")
    dest = voice_dir / safe
    content = await file.read()
    dest.write_bytes(content)
    return {"status": "uploaded", "filename": safe, "path": str(dest), "size": len(content)}


def _resolve_media_path(raw: str, search_dirs: list[pathlib.Path]) -> pathlib.Path:
    if not raw:
        return pathlib.Path("")
    p = pathlib.Path(raw)
    if p.is_absolute() and p.exists():
        return p
    for base in search_dirs:
        cand = base / raw.lstrip("/\\")
        if cand.exists():
            return cand
    return p


def _run_thai_dub_job(job_id: str, req: ThaiDubRequest, out_file: pathlib.Path, out_rel: str) -> None:
    log_file = LOG_DIR / f"thai_dub_{job_id}.log"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    script = APP_DIR / "scripts" / "thai_dub.py"
    if not script.exists():
        script = DASH_DIR.parent / "scripts" / "thai_dub.py"

    vid_path = _resolve_media_path(req.video, [COMFY_DIR / "output", COMFY_DIR / "input"])
    ref_path = _resolve_media_path(req.ref_audio, [COMFY_DIR / "input" / "voice", COMFY_DIR / "input"])
    aud_path = _resolve_media_path(req.audio, [COMFY_DIR / "input" / "voice", COMFY_DIR / "output", COMFY_DIR / "input"])

    cmd = [
        sys.executable,
        str(script),
        "--mode", req.mode,
        "--output", str(out_file),
        "--tts-model", req.tts_model,
        "--tts-step", str(req.tts_step),
        "--tts-cfg", str(req.tts_cfg),
        "--tts-speed", str(req.tts_speed),
        "--lipsync-steps", str(req.lipsync_steps),
        "--guidance-scale", str(req.guidance_scale),
        "--seed", str(req.seed),
        "--comfy-url", COMFY_URL,
        "--comfy-dir", str(COMFY_DIR),
    ]
    if req.video:
        cmd.extend(["--video", str(vid_path)])
    if req.ref_audio:
        cmd.extend(["--ref-audio", str(ref_path)])
    if req.ref_text:
        cmd.extend(["--ref-text", req.ref_text])
    if req.gen_text:
        cmd.extend(["--gen-text", req.gen_text])
    if req.audio:
        cmd.extend(["--audio", str(aud_path)])

    t0 = time.time()
    try:
        with open(log_file, "w", encoding="utf-8") as lf:
            proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
        tail = "\n".join(log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-40:])
        with _thai_dub_lock:
            _thai_dub_jobs[job_id].update(
                {
                    "status": "done" if (proc.returncode == 0 and out_file.exists()) else "error",
                    "returncode": proc.returncode,
                    "elapsed_sec": round(time.time() - t0, 1),
                    "output_rel": out_rel if out_file.exists() else "",
                    "output_size": out_file.stat().st_size if out_file.exists() else 0,
                    "log_tail": tail,
                }
            )
    except Exception as exc:
        with _thai_dub_lock:
            _thai_dub_jobs[job_id].update(
                {
                    "status": "error",
                    "elapsed_sec": round(time.time() - t0, 1),
                    "error": str(exc),
                }
            )


@app.post("/api/thai-dub")
def api_thai_dub(req: ThaiDubRequest):
    if DEMO_MODE:
        raise HTTPException(status_code=503, detail="Demo mode — deploy on RunPod GPU to run Thai Dub")
    job_id = f"dub_{int(time.time())}_{random.randint(1000, 9999)}"
    ext = ".wav" if req.mode == "tts" else ".mp4"
    rel_clean = req.output_prefix.strip("/\\") or "Aoyoyo/thai_dub"
    out_rel = f"{rel_clean}_{job_id}{ext}"
    out_file = COMFY_DIR / "output" / out_rel
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with _thai_dub_lock:
        _thai_dub_jobs[job_id] = {
            "job_id": job_id,
            "mode": req.mode,
            "status": "running",
            "started_at": time.time(),
            "output_rel": out_rel,
            "log_tail": "",
        }
    threading.Thread(target=_run_thai_dub_job, args=(job_id, req, out_file, out_rel), daemon=True).start()
    return {"job_id": job_id, "status": "running", "output_rel": out_rel}


@app.get("/api/thai-dub/{job_id}")
def api_thai_dub_status(job_id: str):
    with _thai_dub_lock:
        job = _thai_dub_jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Unknown job_id")
        res = dict(job)
    if res.get("status") == "running":
        res["elapsed_sec"] = round(time.time() - res["started_at"], 1)
        log_file = LOG_DIR / f"thai_dub_{job_id}.log"
        if log_file.exists():
            res["log_tail"] = "\n".join(log_file.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
    return res
