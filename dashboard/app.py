#!/usr/bin/env python3
"""
Aoyoyo GHJ — ComfyPod Studio Dashboard v2.0 (Port 8189)
Full-featured AI Generator Studio frontend & FastAPI backend over ComfyUI (:8188):
  - Video Studio (MiniMax H3 Ref2V with image upload, aspect presets, duration slider, live player)
  - Image Studio (Qwen-Image 2.1 Turbo / MOSS-Image SFT / Z-Image Turbo)
  - Video Upscaler (MiniMax H3 2x 3D-Conv Latent Upscaler preserving audio)
  - Outputs Gallery (browse, preview, download, delete, 1-click send to Video/Upscaler)
  - Model Manager (Zero-Volume HF packs + Custom direct URL atomic downloader)
  - ComfyUI Controls (Free VRAM, Interrupt, Clear Queue, Live Telemetry & Logs)
"""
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
from typing import Any

import psutil
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel

APP_DIR = pathlib.Path(os.environ.get("APP_DIR", "/opt/aoyoyo"))
COMFY_DIR = pathlib.Path(os.environ.get("COMFY_DIR", "/workspace/ComfyUI"))
COMFY_URL = os.environ.get("COMFY_URL", "http://127.0.0.1:8188").rstrip("/")
STATUS_FILE = pathlib.Path("/tmp/aoyoyo_models_status.json")
CUSTOM_DL_STATUS = pathlib.Path("/tmp/aoyoyo_custom_dl.json")
LOG_DIR = pathlib.Path("/tmp/aoyoyo_logs")
DASH_DIR = pathlib.Path(__file__).resolve().parent
STATIC_DIR = DASH_DIR / "static"

# Locate bundled workflows (works both in container and local Windows dev)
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

app = FastAPI(title="Aoyoyo ComfyPod Studio Dashboard", version="2.0.0")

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
}

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
VIDEO_EXTS = {".mp4", ".webm", ".mov"}


class DownloadRequest(BaseModel):
    packs: list[str]


class CustomUrlDownloadRequest(BaseModel):
    url: str
    folder: str
    filename: str = ""


class VideoGenRequest(BaseModel):
    model: str = "aiangelh3"  # aiangelh3 | h3
    ref_image: str
    prompt: str
    width: int = 576
    height: int = 1024
    duration_sec: float = 5.0
    steps: int = 8
    seed: int = -1
    filename_prefix: str = "Aoyoyo/aiangel_h3"


class ImageGenRequest(BaseModel):
    model: str = "qwen-image"  # qwen-image | moss-image | z-image-turbo
    positive: str
    negative: str = "blurry, low quality, watermark, distorted hands, extra limbs"
    width: int = 1024
    height: int = 1024
    steps: int = 8
    cfg: float = 1.0
    seed: int = -1
    batch_size: int = 1
    filename_prefix: str = ""


class UpscaleVideoRequest(BaseModel):
    video: str
    filename_prefix: str = "Aoyoyo/h3_upscaled"


class OutputToInputRequest(BaseModel):
    subpath: str


def _safe_filename(name: str) -> str:
    base = pathlib.Path(name).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return cleaned or f"upload_{int(time.time())}"


def _resolve_safe_subpath(root: pathlib.Path, subpath: str) -> pathlib.Path:
    root_res = root.resolve()
    target = (root_res / subpath).resolve()
    if root_res != target and root_res not in target.parents:
        raise HTTPException(status_code=400, detail="Invalid file path")
    return target


def _load_workflow(filename: str) -> dict[str, Any]:
    for d in WORKFLOW_DIRS:
        fp = d / filename
        if fp.exists():
            return json.loads(fp.read_text(encoding="utf-8"))
    raise HTTPException(status_code=500, detail=f"Workflow template not found: {filename}")


def _comfy_request(method: str, path: str, payload: dict[str, Any] | None = None, timeout: int = 15) -> Any:
    url = f"{COMFY_URL}{path}"
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")[:400]
        raise HTTPException(status_code=502, detail=f"ComfyUI error ({e.code}): {body}")
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"ComfyUI unavailable: {e}")


def get_gpu_stats() -> list[dict[str, Any]]:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=3,
        )
        gpus = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 5:
                gpus.append(
                    {
                        "name": parts[0],
                        "vram_used_mb": int(parts[1]),
                        "vram_total_mb": int(parts[2]),
                        "util_pct": int(parts[3]),
                        "temp_c": int(parts[4]),
                    }
                )
        return gpus
    except Exception:
        return []


def get_comfy_status() -> dict[str, Any]:
    try:
        with urllib.request.urlopen(f"{COMFY_URL}/queue", timeout=2) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return {
            "online": True,
            "running": len(data.get("queue_running", [])),
            "pending": len(data.get("queue_pending", [])),
        }
    except Exception:
        return {"online": False, "running": 0, "pending": 0}


def get_pack_inventory() -> list[dict[str, Any]]:
    models_root = COMFY_DIR / "models"
    items = []
    for key, info in MODEL_PACKS.items():
        files_state = []
        ready_count = 0
        for _, _, rel in info["files"]:
            fp = models_root / rel
            exists = fp.exists() and fp.stat().st_size > 1024 * 1024
            if exists:
                ready_count += 1
            files_state.append(
                {
                    "path": rel,
                    "ready": exists,
                    "size_gb": round(fp.stat().st_size / 1e9, 2) if exists else 0.0,
                }
            )
        items.append(
            {
                "id": key,
                "label": info["label"],
                "size_gb": info["size_gb"],
                "requires": info.get("requires", []),
                "ready": ready_count == len(info["files"]) and len(info["files"]) > 0,
                "ready_files": ready_count,
                "total_files": len(info["files"]),
                "files": files_state,
            }
        )
    return items


@app.get("/", response_class=HTMLResponse)
def index():
    html_path = STATIC_DIR / "index.html"
    if not html_path.exists():
        raise HTTPException(status_code=500, detail="Dashboard UI file missing")
    return HTMLResponse(html_path.read_text(encoding="utf-8"))


@app.get("/api/status")
def api_status():
    vm = psutil.virtual_memory()
    disk_path = "/workspace" if os.path.exists("/workspace") else str(COMFY_DIR.anchor or "/")
    disk = psutil.disk_usage(disk_path)
    dl_state: dict[str, Any] = {"status": "idle", "files": [], "errors": []}
    if STATUS_FILE.exists():
        try:
            dl_state = json.loads(STATUS_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    custom_dl: dict[str, Any] = {"status": "idle"}
    if CUSTOM_DL_STATUS.exists():
        try:
            custom_dl = json.loads(CUSTOM_DL_STATUS.read_text(encoding="utf-8"))
        except Exception:
            pass
    return JSONResponse(
        {
            "brand": "Aoyoyo GHJ — ComfyPod Studio",
            "version": "2.0.0",
            "pod_id": os.environ.get("RUNPOD_POD_ID", "local"),
            "startup_models": os.environ.get("MODELS", ""),
            "gpus": get_gpu_stats(),
            "system": {
                "cpu_pct": psutil.cpu_percent(interval=0.1),
                "ram_used_gb": round(vm.used / 1e9, 2),
                "ram_total_gb": round(vm.total / 1e9, 2),
                "disk_used_gb": round(disk.used / 1e9, 1),
                "disk_total_gb": round(disk.total / 1e9, 1),
            },
            "comfyui": get_comfy_status(),
            "downloader": dl_state,
            "custom_downloader": custom_dl,
            "packs": get_pack_inventory(),
        }
    )


@app.post("/api/upload")
async def api_upload(file: UploadFile = File(...)):
    input_dir = COMFY_DIR / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    safe = _safe_filename(file.filename or "upload.png")
    stem = pathlib.Path(safe).stem
    ext = pathlib.Path(safe).suffix.lower()
    if ext not in (IMAGE_EXTS | VIDEO_EXTS):
        raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")
    final_name = f"{stem}_{int(time.time())}{ext}"
    dest = input_dir / final_name
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Empty file")
    dest.write_bytes(content)
    return {
        "filename": final_name,
        "size_mb": round(len(content) / (1024 * 1024), 2),
        "kind": "video" if ext in VIDEO_EXTS else "image",
        "url": f"/api/input/{final_name}",
    }


@app.get("/api/input/{filename}")
def api_get_input(filename: str):
    fp = _resolve_safe_subpath(COMFY_DIR / "input", filename)
    if not fp.exists() or not fp.is_file():
        raise HTTPException(status_code=404, detail="Input file not found")
    media_type, _ = mimetypes.guess_type(str(fp))
    return FileResponse(fp, media_type=media_type or "application/octet-stream")


@app.post("/api/generate/video")
def api_generate_video(req: VideoGenRequest):
    ref_path = _resolve_safe_subpath(COMFY_DIR / "input", req.ref_image)
    if not ref_path.exists():
        raise HTTPException(status_code=400, detail=f"Reference image not found in input/: {req.ref_image}")
    vid_models = {
        "aiangelh3": ("aoyoyo_aiangel_h3.json", "Aoyoyo/aiangel_h3"),
        "h3": ("aoyoyo_h3_ref2v.json", "Aoyoyo/h3_ref2v"),
    }
    if req.model not in vid_models:
        raise HTTPException(status_code=400, detail=f"Unknown video model: {req.model}")
    wf_file, default_prefix = vid_models[req.model]
    wf = _load_workflow(wf_file)
    seed = req.seed if req.seed >= 0 else random.randint(1, 2**31 - 1)
    wf["7"]["inputs"]["image"] = req.ref_image
    wf["8"]["inputs"]["value"] = max(2.0, min(20.0, float(req.duration_sec)))
    wf["10"]["inputs"]["prompt"] = req.prompt.strip()
    wf["10"]["inputs"]["width"] = int(req.width)
    wf["10"]["inputs"]["height"] = int(req.height)
    wf["11"]["inputs"]["noise_seed"] = seed
    wf["13"]["inputs"]["steps"] = max(2, min(24, int(req.steps)))
    wf["19"]["inputs"]["filename_prefix"] = req.filename_prefix.strip() or default_prefix
    res = _comfy_request("POST", "/prompt", {"prompt": wf})
    return {"prompt_id": res.get("prompt_id"), "seed": seed, "workflow": req.model}


@app.post("/api/generate/image")
def api_generate_image(req: ImageGenRequest):
    seed = req.seed if req.seed >= 0 else random.randint(1, 2**31 - 1)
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
    wf[smp_id]["inputs"]["seed"] = seed
    wf[smp_id]["inputs"]["steps"] = max(2, min(50, int(req.steps)))
    wf[smp_id]["inputs"]["cfg"] = float(req.cfg)
    wf[save_id]["inputs"]["filename_prefix"] = req.filename_prefix.strip() or default_prefix
    res = _comfy_request("POST", "/prompt", {"prompt": wf})
    return {"prompt_id": res.get("prompt_id"), "seed": seed, "workflow": req.model}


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
                        "kind": "video" if ext in VIDEO_EXTS else "image",
                        "url": f"/api/output/{rel}",
                    }
                )
    return {"prompt_id": prompt_id, "status": "completed", "outputs": outputs}


@app.get("/api/gallery")
def api_gallery(kind: str = Query("all"), limit: int = Query(60, ge=1, le=200)):
    out_root = COMFY_DIR / "output"
    if not out_root.exists():
        return {"items": []}
    items = []
    for fp in out_root.rglob("*"):
        if not fp.is_file():
            continue
        ext = fp.suffix.lower()
        if ext in VIDEO_EXTS:
            fkind = "video"
        elif ext in IMAGE_EXTS:
            fkind = "image"
        else:
            continue
        if kind != "all" and fkind != kind:
            continue
        rel = fp.relative_to(out_root).as_posix()
        st = fp.stat()
        items.append(
            {
                "subpath": rel,
                "filename": fp.name,
                "kind": fkind,
                "size_mb": round(st.st_size / (1024 * 1024), 2),
                "mtime": int(st.st_mtime),
                "url": f"/api/output/{rel}",
            }
        )
    items.sort(key=lambda x: x["mtime"], reverse=True)
    return {"items": items[:limit]}


@app.get("/api/output/{subpath:path}")
def api_get_output(subpath: str, download: int = 0):
    fp = _resolve_safe_subpath(COMFY_DIR / "output", subpath)
    if not fp.exists() or not fp.is_file():
        raise HTTPException(status_code=404, detail="Output file not found")
    media_type, _ = mimetypes.guess_type(str(fp))
    headers = {"Content-Disposition": f'attachment; filename="{fp.name}"'} if download else None
    return FileResponse(fp, media_type=media_type or "application/octet-stream", headers=headers)


@app.delete("/api/output/{subpath:path}")
def api_delete_output(subpath: str):
    fp = _resolve_safe_subpath(COMFY_DIR / "output", subpath)
    if not fp.exists() or not fp.is_file():
        raise HTTPException(status_code=404, detail="Output file not found")
    fp.unlink()
    return {"deleted": True, "subpath": subpath}


@app.post("/api/output/to-input")
def api_output_to_input(req: OutputToInputRequest):
    src = _resolve_safe_subpath(COMFY_DIR / "output", req.subpath)
    if not src.exists() or not src.is_file():
        raise HTTPException(status_code=404, detail="Source output file not found")
    input_dir = COMFY_DIR / "input"
    input_dir.mkdir(parents=True, exist_ok=True)
    safe = _safe_filename(src.name)
    dest = input_dir / f"from_out_{int(time.time())}_{safe}"
    shutil.copy2(src, dest)
    ext = dest.suffix.lower()
    return {
        "filename": dest.name,
        "kind": "video" if ext in VIDEO_EXTS else "image",
        "url": f"/api/input/{dest.name}",
    }


@app.post("/api/models/download")
def api_download_models(req: DownloadRequest):
    global _active_dl_proc
    if _active_dl_proc is not None and _active_dl_proc.poll() is None:
        raise HTTPException(status_code=409, detail="A model download is already running.")
    valid = [p for p in req.packs if p in MODEL_PACKS]
    if not valid:
        raise HTTPException(status_code=400, detail="No valid model packs specified.")
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_fp = open(LOG_DIR / "models.log", "a", encoding="utf-8")
    dl_script = APP_DIR / "scripts" / "download_models.py"
    if not dl_script.exists():
        dl_script = DASH_DIR.parent / "scripts" / "download_models.py"
    _active_dl_proc = subprocess.Popen(
        [sys.executable, str(dl_script), "--models", ",".join(valid), "--comfy-dir", str(COMFY_DIR)],
        stdout=log_fp,
        stderr=subprocess.STDOUT,
    )
    return {"started": True, "packs": valid, "pid": _active_dl_proc.pid}


@app.post("/api/models/download-url")
def api_download_custom_url(req: CustomUrlDownloadRequest):
    global _custom_dl_running
    if req.folder not in ALLOWED_MODEL_FOLDERS:
        raise HTTPException(status_code=400, detail=f"Invalid folder. Allowed: {sorted(ALLOWED_MODEL_FOLDERS)}")
    url = req.url.strip()
    if not (url.startswith("https://") or url.startswith("http://")):
        raise HTTPException(status_code=400, detail="URL must start with http:// or https://")
    fname = _safe_filename(req.filename.strip() or url.split("?")[0].rstrip("/").split("/")[-1])
    if not fname:
        raise HTTPException(status_code=400, detail="Could not determine filename")

    with _custom_dl_lock:
        if _custom_dl_running:
            raise HTTPException(status_code=409, detail="A custom URL download is already running.")
        _custom_dl_running = True

    dest_dir = COMFY_DIR / "models" / req.folder
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / fname
    part = dest.with_suffix(dest.suffix + ".part")

    def _worker():
        global _custom_dl_running
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        CUSTOM_DL_STATUS.write_text(
            json.dumps({"status": "downloading", "filename": fname, "folder": req.folder, "url": url}),
            encoding="utf-8",
        )
        try:
            with open(LOG_DIR / "custom_dl.log", "a", encoding="utf-8") as lf:
                lf.write(f"\n[{time.strftime('%H:%M:%S')}] Downloading {url} -> {dest}\n")
                cmd = ["curl", "-fL", "--retry", "3", "-o", str(part), url]
                if os.name == "nt":
                    cmd[0] = "curl.exe"
                proc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT)
                if proc.returncode != 0 or not part.exists() or part.stat().st_size == 0:
                    raise RuntimeError(f"curl failed (exit {proc.returncode})")
                part.replace(dest)
                lf.write(f"[{time.strftime('%H:%M:%S')}] DONE: {dest} ({dest.stat().st_size} bytes)\n")
            CUSTOM_DL_STATUS.write_text(
                json.dumps({"status": "done", "filename": fname, "folder": req.folder, "size_mb": round(dest.stat().st_size / 1e6, 1)}),
                encoding="utf-8",
            )
        except Exception as e:
            if part.exists():
                part.unlink(missing_ok=True)
            CUSTOM_DL_STATUS.write_text(
                json.dumps({"status": "error", "filename": fname, "error": str(e)}),
                encoding="utf-8",
            )
        finally:
            with _custom_dl_lock:
                _custom_dl_running = False

    threading.Thread(target=_worker, daemon=True).start()
    return {"started": True, "filename": fname, "folder": req.folder}


@app.post("/api/comfy/free")
def api_comfy_free():
    _comfy_request("POST", "/free", {"unload_models": True, "free_memory": True})
    return {"ok": True, "message": "VRAM cleared & models unloaded"}


@app.post("/api/comfy/interrupt")
def api_comfy_interrupt():
    _comfy_request("POST", "/interrupt", {})
    return {"ok": True, "message": "Interrupt signal sent"}


@app.post("/api/comfy/clear-queue")
def api_comfy_clear_queue():
    _comfy_request("POST", "/queue", {"clear": True})
    return {"ok": True, "message": "Pending queue cleared"}


@app.get("/api/logs/{name}")
def api_logs(name: str, lines: int = 120):
    allowed = {"models", "comfyui", "dashboard", "filebrowser", "custom_dl"}
    if name not in allowed:
        raise HTTPException(status_code=404, detail="Unknown log name")
    fp = LOG_DIR / f"{name}.log"
    if not fp.exists():
        return {"name": name, "content": "(no log yet)"}
    raw = fp.read_text(encoding="utf-8", errors="replace").splitlines()
    return {"name": name, "content": "\n".join(raw[-lines:])}
