#!/usr/bin/env python3
"""
Aoyoyo ComfyPod — GPU Thai Voice Cloning (F5-TTS-THAI) + Lip-Sync (ByteDance LatentSync 1.6)
Modes:
  - tts     : Generate Thai speech WAV from reference voice + Thai script (F5-TTS-THAI)
  - lipsync : Lip-sync an existing video to an audio WAV (LatentSync 1.6, 512px + DeepCache)
  - dub     : End-to-end F5-TTS-THAI -> duration alignment -> LatentSync 1.6 -> 48kHz stereo MP4
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request

COMFY_DIR = pathlib.Path(os.environ.get("COMFY_DIR", "/workspace/ComfyUI"))
APP_DIR = pathlib.Path(os.environ.get("APP_DIR", "/opt/aoyoyo"))
LATENTSYNC_DIR = pathlib.Path("/opt/LatentSync")


def log(msg: str) -> None:
    print(f"[thai_dub] {msg}", flush=True)


def run_cmd(cmd: list[str], cwd: str | None = None, env: dict | None = None) -> None:
    log("RUN: " + " ".join(str(c) for c in cmd))
    res = subprocess.run(cmd, cwd=cwd, env=env)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed (rc={res.returncode}): {cmd[0]}")


def ffprobe_duration(path: pathlib.Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        text=True,
    ).strip()
    return float(out)


def free_comfy_vram(comfy_url: str) -> None:
    try:
        req = urllib.request.Request(
            f"{comfy_url.rstrip('/')}/free",
            data=json.dumps({"unload_models": True, "free_memory": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10):
            pass
        log("ComfyUI VRAM freed via /free")
        time.sleep(2)
    except Exception as exc:
        log(f"WARN: ComfyUI /free skipped ({exc})")


def ensure_latentsync_models(comfy_dir: pathlib.Path) -> None:
    ckpt_dir = comfy_dir / "models" / "latentsync"
    unet_path = ckpt_dir / "latentsync_unet.pt"
    whisper_path = ckpt_dir / "whisper" / "tiny.pt"
    if unet_path.exists() and unet_path.stat().st_size > 100_000_000 and whisper_path.exists():
        log("LatentSync 1.6 checkpoints ready.")
        return
    log("Downloading LatentSync 1.6 checkpoints (thai-lipsync pack)...")
    dl_script = APP_DIR / "scripts" / "download_models.py"
    run_cmd([sys.executable, str(dl_script), "--models", "thai-lipsync", "--comfy-dir", str(comfy_dir)])


def run_f5_tts_thai(
    ref_audio: pathlib.Path,
    ref_text: str,
    gen_text: str,
    out_wav: pathlib.Path,
    tts_model: str = "v1",
    step: int = 32,
    cfg: float = 2.0,
    speed: float = 0.95,
) -> pathlib.Path:
    """Run F5-TTS-THAI in an isolated subprocess so all GPU VRAM is released on exit."""
    raw_wav = out_wav.with_suffix(".raw24k.wav")
    inline_code = r"""
import os, sys, json, torch, torchaudio, soundfile as sf

# PyTorch/torchaudio 2.9+ defaults torchaudio.load to torchcodec (not installed);
# route torchaudio.load cleanly through soundfile so f5_tts_th works on any CUDA/FFmpeg stack.
def _sf_torchaudio_load(filepath, *args, **kwargs):
    data, sr = sf.read(str(filepath), dtype="float32", always_2d=True)
    return torch.from_numpy(data.T.copy()), sr

torchaudio.load = _sf_torchaudio_load
from f5_tts_th.tts import TTS

cfg_data = json.loads(sys.argv[1])
print(f"[f5_tts_th] Loading model={cfg_data['model']}...", flush=True)
tts = TTS(model=cfg_data["model"])
print(f"[f5_tts_th] Generating Thai speech (step={cfg_data['step']}, cfg={cfg_data['cfg']}, speed={cfg_data['speed']})...", flush=True)
wav = tts.infer(
    ref_audio=cfg_data["ref_audio"],
    ref_text=cfg_data["ref_text"],
    gen_text=cfg_data["gen_text"],
    step=int(cfg_data["step"]),
    cfg=float(cfg_data["cfg"]),
    speed=float(cfg_data["speed"]),
)
sf.write(cfg_data["out_wav"], wav, 24000)
print(f"[f5_tts_th] Saved: {cfg_data['out_wav']} (samples={len(wav)}, dur={len(wav)/24000:.2f}s)", flush=True)
"""
    payload = json.dumps(
        {
            "model": tts_model,
            "ref_audio": str(ref_audio),
            "ref_text": ref_text,
            "gen_text": gen_text,
            "step": step,
            "cfg": cfg,
            "speed": speed,
            "out_wav": str(raw_wav),
        },
        ensure_ascii=False,
    )
    run_cmd([sys.executable, "-c", inline_code, payload])

    # Clean high-pass + peak limit + 48kHz stereo WAV
    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(raw_wav),
            "-af",
            "highpass=f=75,alimiter=limit=0.95",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(out_wav),
        ]
    )
    raw_wav.unlink(missing_ok=True)
    return out_wav


def align_video_and_audio(
    video_in: pathlib.Path,
    audio_in: pathlib.Path,
    work_dir: pathlib.Path,
    tail_pad: float = 0.35,
) -> tuple[pathlib.Path, pathlib.Path, float]:
    vid_dur = ffprobe_duration(video_in)
    aud_dur = ffprobe_duration(audio_in)
    target_dur = round(aud_dur + tail_pad, 3)
    log(f"Duration align: video={vid_dur:.2f}s audio={aud_dur:.2f}s -> target={target_dur:.2f}s")

    vid_25 = work_dir / "video_25fps.mp4"
    aud_aligned = work_dir / "audio_aligned.wav"

    if vid_dur >= target_dur:
        vf = "fps=25"
        run_cmd(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(video_in),
                "-t",
                f"{target_dur:.3f}",
                "-vf",
                vf,
                "-an",
                "-c:v",
                "libx264",
                "-crf",
                "16",
                "-pix_fmt",
                "yuv420p",
                str(vid_25),
            ]
        )
    else:
        ratio = target_dur / max(vid_dur, 0.1)
        if ratio <= 1.18:
            vf = f"setpts={ratio:.5f}*PTS,fps=25"
        else:
            extra = target_dur - vid_dur + 0.1
            vf = f"fps=25,tpad=stop_mode=clone:stop_duration={extra:.3f}"
        run_cmd(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(video_in),
                "-vf",
                vf,
                "-t",
                f"{target_dur:.3f}",
                "-an",
                "-c:v",
                "libx264",
                "-crf",
                "16",
                "-pix_fmt",
                "yuv420p",
                str(vid_25),
            ]
        )

    run_cmd(
        [
            "ffmpeg",
            "-y",
            "-i",
            str(audio_in),
            "-af",
            f"apad=whole_dur={target_dur:.3f}",
            "-t",
            f"{target_dur:.3f}",
            "-ar",
            "48000",
            "-ac",
            "2",
            str(aud_aligned),
        ]
    )
    return vid_25, aud_aligned, target_dur


def run_latentsync(
    video_25: pathlib.Path,
    audio_wav: pathlib.Path,
    raw_out: pathlib.Path,
    steps: int = 20,
    guidance_scale: float = 1.5,
    seed: int = 1247,
) -> pathlib.Path:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(LATENTSYNC_DIR) + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [
        sys.executable,
        "-m",
        "scripts.inference",
        "--unet_config_path",
        "configs/unet/stage2_512.yaml",
        "--inference_ckpt_path",
        "checkpoints/latentsync_unet.pt",
        "--inference_steps",
        str(steps),
        "--guidance_scale",
        str(guidance_scale),
        "--enable_deepcache",
        "--seed",
        str(seed),
        "--video_path",
        str(video_25),
        "--audio_path",
        str(audio_wav),
        "--video_out_path",
        str(raw_out),
    ]
    run_cmd(cmd, cwd=str(LATENTSYNC_DIR), env=env)
    return raw_out


def main() -> int:
    parser = argparse.ArgumentParser(description="Aoyoyo GPU Thai TTS (F5-TTS-THAI) + LatentSync 1.6 Lip-Sync")
    parser.add_argument("--mode", choices=["dub", "tts", "lipsync"], default="dub")
    parser.add_argument("--video", default="", help="Input video path")
    parser.add_argument("--ref-audio", default="", help="Reference voice WAV for F5-TTS-THAI")
    parser.add_argument("--ref-text", default="", help="Reference Thai transcript")
    parser.add_argument("--gen-text", default="", help="Target Thai script to synthesize")
    parser.add_argument("--audio", default="", help="Pre-existing audio WAV (for lipsync mode)")
    parser.add_argument("--output", required=True, help="Output MP4 (or WAV in tts mode)")
    parser.add_argument("--tts-model", default="v1", choices=["v1", "v2"])
    parser.add_argument("--tts-step", type=int, default=32)
    parser.add_argument("--tts-cfg", type=float, default=2.0)
    parser.add_argument("--tts-speed", type=float, default=0.95)
    parser.add_argument("--lipsync-steps", type=int, default=20)
    parser.add_argument("--guidance-scale", type=float, default=1.5)
    parser.add_argument("--seed", type=int, default=1247)
    parser.add_argument("--comfy-url", default=os.environ.get("COMFY_URL", "http://127.0.0.1:8188"))
    parser.add_argument("--comfy-dir", default=str(COMFY_DIR))
    args = parser.parse_args()

    t0 = time.time()
    out_path = pathlib.Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    comfy_dir = pathlib.Path(args.comfy_dir)

    free_comfy_vram(args.comfy_url)

    with tempfile.TemporaryDirectory(prefix="aoyoyo_dub_") as tmp:
        work_dir = pathlib.Path(tmp)

        if args.mode in ("tts", "dub"):
            if not args.ref_audio or not args.gen_text:
                raise SystemExit("--ref-audio and --gen-text are required for tts/dub mode")
            tts_wav = out_path if args.mode == "tts" else (work_dir / "tts_thai.wav")
            run_f5_tts_thai(
                ref_audio=pathlib.Path(args.ref_audio),
                ref_text=args.ref_text,
                gen_text=args.gen_text,
                out_wav=tts_wav,
                tts_model=args.tts_model,
                step=args.tts_step,
                cfg=args.tts_cfg,
                speed=args.tts_speed,
            )
            if args.mode == "tts":
                log(f"DONE (tts) -> {out_path} in {time.time() - t0:.1f}s")
                return 0
            audio_for_sync = tts_wav
        else:
            if not args.audio:
                raise SystemExit("--audio is required for lipsync mode")
            audio_for_sync = pathlib.Path(args.audio)

        if not args.video:
            raise SystemExit("--video is required for dub/lipsync mode")

        ensure_latentsync_models(comfy_dir)
        vid_25, aud_aligned, _ = align_video_and_audio(pathlib.Path(args.video), audio_for_sync, work_dir)
        raw_ls = work_dir / "latentsync_raw.mp4"
        run_latentsync(
            video_25=vid_25,
            audio_wav=aud_aligned,
            raw_out=raw_ls,
            steps=args.lipsync_steps,
            guidance_scale=args.guidance_scale,
            seed=args.seed,
        )

        # Final clean delivery encode: 24fps H.264 + crisp 48kHz stereo AAC + faststart
        run_cmd(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(raw_ls),
                "-i",
                str(aud_aligned),
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-c:v",
                "libx264",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-r",
                "24",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-ar",
                "48000",
                "-ac",
                "2",
                "-shortest",
                "-movflags",
                "+faststart",
                str(out_path),
            ]
        )

        # Also save companion TTS wav alongside output MP4 for inspection/QC
        if args.mode == "dub":
            shutil.copy2(aud_aligned, out_path.with_suffix(".wav"))

    log(f"DONE ({args.mode}) -> {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
