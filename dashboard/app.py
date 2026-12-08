#!/usr/bin/env python3
"""
Aoyoyo GHJ — ComfyPod Studio Dashboard (Port 8189)
FastAPI control panel for RunPod Zero-Volume ComfyUI:
  - One-click proxy links to ComfyUI (:8188), FileBrowser (:8080), JupyterLab (:8888)
  - Live NVIDIA GPU, VRAM, CPU, RAM, and Disk telemetry
  - Live ComfyUI queue status
  - Model Pack inventory + on-demand atomic Hugging Face downloader
  - Live service logs viewer
"""
import json
import os
import pathlib
import subprocess
import sys
import urllib.request
from typing import Any

import psutil
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

APP_DIR = pathlib.Path(os.environ.get("APP_DIR", "/opt/aoyoyo"))
COMFY_DIR = pathlib.Path(os.environ.get("COMFY_DIR", "/workspace/ComfyUI"))
STATUS_FILE = pathlib.Path("/tmp/aoyoyo_models_status.json")
LOG_DIR = pathlib.Path("/tmp/aoyoyo_logs")

sys.path.insert(0, str(APP_DIR / "scripts"))
try:
    from download_models import MODEL_PACKS
except Exception:
    MODEL_PACKS = {}

app = FastAPI(title="Aoyoyo ComfyPod Studio Dashboard", version="1.0.0")

_active_dl_proc: subprocess.Popen | None = None


class DownloadRequest(BaseModel):
    packs: list[str]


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
        with urllib.request.urlopen("http://127.0.0.1:8188/queue", timeout=2) as resp:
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


@app.get("/api/status")
def api_status():
    vm = psutil.virtual_memory()
    disk_path = "/workspace" if os.path.exists("/workspace") else "/"
    disk = psutil.disk_usage(disk_path)
    dl_state: dict[str, Any] = {"status": "idle", "files": [], "errors": []}
    if STATUS_FILE.exists():
        try:
            dl_state = json.loads(STATUS_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return JSONResponse(
        {
            "brand": "Aoyoyo GHJ — ComfyPod",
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
            "packs": get_pack_inventory(),
        }
    )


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
    _active_dl_proc = subprocess.Popen(
        [
            sys.executable,
            str(APP_DIR / "scripts" / "download_models.py"),
            "--models",
            ",".join(valid),
            "--comfy-dir",
            str(COMFY_DIR),
        ],
        stdout=log_fp,
        stderr=subprocess.STDOUT,
    )
    return {"started": True, "packs": valid, "pid": _active_dl_proc.pid}


@app.get("/api/logs/{name}")
def api_logs(name: str, lines: int = 80):
    allowed = {"models", "dashboard", "filebrowser", "jupyter"}
    if name not in allowed:
        raise HTTPException(status_code=404, detail="Unknown log name")
    fp = LOG_DIR / f"{name}.log"
    if not fp.exists():
        return {"name": name, "content": "(no log yet)"}
    raw = fp.read_text(encoding="utf-8", errors="replace").splitlines()
    return {"name": name, "content": "\n".join(raw[-lines:])}


@app.get("/", response_class=HTMLResponse)
def index():
    return """<!doctype html>
<html lang="th">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>Aoyoyo GHJ — ComfyPod Studio Dashboard</title>
  <style>
    :root { --bg:#0b0f17; --card:#131a26; --border:#233044; --text:#e6edf7; --muted:#8fa3bf; --accent:#38bdf8; --ok:#22c55e; --warn:#f59e0b; --err:#ef4444; }
    * { box-sizing:border-box; font-family:system-ui,-apple-system,sans-serif; }
    body { margin:0; background:var(--bg); color:var(--text); padding:20px; }
    .wrap { max-width:1160px; margin:0 auto; }
    header { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px; margin-bottom:20px; }
    h1 { margin:0; font-size:22px; letter-spacing:.3px; }
    .badge { padding:4px 10px; border-radius:999px; font-size:12px; font-weight:600; background:#1e293b; color:var(--accent); border:1px solid var(--border); }
    .links { display:flex; flex-wrap:wrap; gap:10px; }
    .btn { text-decoration:none; background:#1b2638; color:var(--text); border:1px solid var(--border); padding:8px 14px; border-radius:8px; font-size:13px; font-weight:600; cursor:pointer; }
    .btn:hover { border-color:var(--accent); color:var(--accent); }
    .btn.primary { background:var(--accent); color:#06131f; border-color:var(--accent); }
    .btn.primary:hover { filter:brightness(1.1); color:#06131f; }
    .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); gap:14px; margin-bottom:18px; }
    .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }
    .card h2 { margin:0 0 10px; font-size:14px; color:var(--muted); text-transform:uppercase; letter-spacing:.6px; }
    .metric { font-size:20px; font-weight:700; margin-bottom:4px; }
    .sub { font-size:12px; color:var(--muted); }
    .dot { display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:6px; }
    .dot.ok { background:var(--ok); } .dot.warn { background:var(--warn); } .dot.err { background:var(--err); }
    table { width:100%; border-collapse:collapse; font-size:13px; }
    th,td { text-align:left; padding:10px 8px; border-bottom:1px solid var(--border); }
    th { color:var(--muted); font-weight:600; }
    pre { background:#070a10; border:1px solid var(--border); border-radius:8px; padding:12px; font-size:12px; overflow:auto; max-height:260px; color:#cbd5e1; }
  </style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>Aoyoyo GHJ — ComfyPod Studio</h1>
      <div class="sub" id="podMeta">Zero-Volume RunPod Control Panel</div>
    </div>
    <div class="links">
      <a class="btn primary" id="lnkComfy" target="_blank">ComfyUI :8188</a>
      <a class="btn" id="lnkFiles" target="_blank">FileBrowser :8080</a>
      <a class="btn" id="lnkJupyter" target="_blank">JupyterLab :8888</a>
    </div>
  </header>

  <div class="grid">
    <div class="card"><h2>ComfyUI Service</h2><div class="metric" id="comfyState">Checking...</div><div class="sub" id="comfyQueue">-</div></div>
    <div class="card"><h2>GPU / VRAM</h2><div class="metric" id="gpuName">-</div><div class="sub" id="gpuDetail">-</div></div>
    <div class="card"><h2>System / Disk</h2><div class="metric" id="sysRam">-</div><div class="sub" id="sysDisk">-</div></div>
    <div class="card"><h2>Model Downloader</h2><div class="metric" id="dlState">Idle</div><div class="sub" id="dlCurrent">-</div></div>
  </div>

  <div class="card" style="margin-bottom:18px;">
    <h2>Zero-Volume Model Packs (Hugging Face)</h2>
    <table>
      <thead><tr><th>Pack</th><th>Description</th><th>Est. Size</th><th>Status</th><th>Action</th></tr></thead>
      <tbody id="packRows"><tr><td colspan="5">Loading...</td></tr></tbody>
    </table>
  </div>

  <div class="card">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
      <h2 style="margin:0;">Models Download Log</h2>
      <button class="btn" onclick="refreshAll()">Refresh</button>
    </div>
    <pre id="logBox">Loading logs...</pre>
  </div>
</div>

<script>
function portUrl(port) {
  const host = window.location.host;
  if (host.includes('-8189.proxy.runpod.net')) {
    return window.location.protocol + '//' + host.replace('-8189.proxy.runpod.net', '-' + port + '.proxy.runpod.net');
  }
  return window.location.protocol + '//' + window.location.hostname + ':' + port;
}
document.getElementById('lnkComfy').href = portUrl(8188);
document.getElementById('lnkFiles').href = portUrl(8080);
document.getElementById('lnkJupyter').href = portUrl(8888);

async function triggerPack(packId) {
  const res = await fetch('/api/models/download', {
    method: 'POST',
    headers: {'Content-Type':'application/json'},
    body: JSON.stringify({packs:[packId]})
  });
  if (!res.ok) {
    const err = await res.json();
    alert(err.detail || 'Download failed');
  }
  refreshAll();
}

async function refreshAll() {
  try {
    const s = await (await fetch('/api/status')).json();
    document.getElementById('podMeta').textContent = `Pod: ${s.pod_id}  |  Startup MODELS=${s.startup_models || 'none'}`;
    document.getElementById('comfyState').innerHTML = s.comfyui.online
      ? '<span class="dot ok"></span>Online' : '<span class="dot warn"></span>Starting...';
    document.getElementById('comfyQueue').textContent = `Running: ${s.comfyui.running} | Pending: ${s.comfyui.pending}`;

    if (s.gpus.length > 0) {
      const g = s.gpus[0];
      document.getElementById('gpuName').textContent = g.name;
      document.getElementById('gpuDetail').textContent = `VRAM: ${(g.vram_used_mb/1024).toFixed(1)} / ${(g.vram_total_mb/1024).toFixed(1)} GB | Util: ${g.util_pct}% | ${g.temp_c}°C`;
    } else {
      document.getElementById('gpuName').textContent = 'No GPU detected';
      document.getElementById('gpuDetail').textContent = 'Running in CPU/local preview mode';
    }
    document.getElementById('sysRam').textContent = `RAM ${s.system.ram_used_gb}/${s.system.ram_total_gb} GB`;
    document.getElementById('sysDisk').textContent = `Disk ${s.system.disk_used_gb}/${s.system.disk_total_gb} GB | CPU ${s.system.cpu_pct}%`;

    const dl = s.downloader || {};
    document.getElementById('dlState').textContent = (dl.status || 'idle').toUpperCase();
    document.getElementById('dlCurrent').textContent = dl.current_file
      ? `Downloading: ${dl.current_file} (${dl.completed_files}/${dl.total_files})`
      : (dl.total_files ? `Completed ${dl.completed_files}/${dl.total_files} files` : 'Ready');

    const tbody = document.getElementById('packRows');
    tbody.innerHTML = s.packs.map(p => `
      <tr>
        <td><b>${p.id}</b></td>
        <td>${p.label}</td>
        <td>~${p.size_gb} GB</td>
        <td>${p.ready ? '<span class="dot ok"></span>Ready' : `<span class="dot warn"></span>${p.ready_files}/${p.total_files} files`}</td>
        <td><button class="btn" onclick="triggerPack('${p.id}')" ${p.ready ? 'disabled' : ''}>${p.ready ? 'Installed' : 'Download'}</button></td>
      </tr>
    `).join('');

    const log = await (await fetch('/api/logs/models')).json();
    document.getElementById('logBox').textContent = log.content;
  } catch (e) {
    console.error(e);
  }
}
refreshAll();
setInterval(refreshAll, 5000);
</script>
</body>
</html>"""
