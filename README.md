# Aoyoyo ComfyPod — RunPod Zero-Volume ComfyUI Template

Template Docker สำหรับรัน **ComfyUI** บน **RunPod** ของช่อง **Aoyoyo GHJ** แบบ **Zero-Volume (0 บาทค่า Network Volume)** รองรับการ์ดจอรุ่นใหม่ **NVIDIA RTX PRO 4500 Blackwell (`sm_120`, CUDA 12.8)**

## พอร์ตที่เปิดใช้งาน
| Port | Service | หน้าที่ |
| :--- | :--- | :--- |
| `8188` | **ComfyUI** | หน้าหลักสำหรับเจนภาพและวิดีโอ + API |
| `8189` | **Aoyoyo Studio Dashboard** | หน้าคุม Pod ดู GPU/VRAM, คิว ComfyUI, สถานะโหลดโมเดล และกดโหลดโมเดลเพิ่มได้ทันที |
| `8080` | **FileBrowser** | จัดการ/อัปโหลด/ดาวน์โหลดไฟล์ใน `/workspace` (`admin` / `aoyoyo1234` แก้ได้ผ่าน ENV) |
| `8888` | **JupyterLab** | Terminal + Notebook สำหรับดีบัก/รันสคริปต์ |
| `22` | **SSH** | เชื่อมต่อผ่าน `PUBLIC_KEY` มาตรฐาน RunPod |

## ระบบโหลดโมเดลอัตโนมัติ (`MODELS=...`)
ใช้ระบบ **Atomic Download** (โหลดลงไฟล์ `.downloading` ด้วย `aria2c` 16-thread / `hf_transfer` แล้วค่อย `mv` เมื่อครบ 100%) ป้องกันปัญหา ComfyUI อ่านไฟล์ค้างแล้วพัง `truncated data`

| Pack | โมเดลโอเพ่นซอร์สจาก Hugging Face | ขนาดโดยประมาณ |
| :--- | :--- | :---: |
| `h3core` | `Comfy-Org/MiniMax-H3` — Qwen3-VL 32B NVFP4 + Video VAE FP16 + Audio VAE FP32 | ~20.0 GB |
| `h3` | `Comfy-Org/MiniMax-H3` — Ref2VA Pruned INT8 + 4-Step Turbo LoRA (ดึง `h3core` ให้อัตโนมัติ) | ~21.4 GB |
| `h3-fl2v` | `Comfy-Org/MiniMax-H3` — First/Last Frame Pruned INT8 + 4-Step Turbo LoRA | ~21.4 GB |
| `h3upscaler` | `SOLRICKS/MiniMax-H3-Upscaler` — 3D Conv Latent Upscaler FP16 + Refiner INT8 LoRA | ~2.4 GB |
| `qwen-image` | `Comfy-Org/Qwen-Image-2.1` — Turbo INT8 + Qwen3-VL 8B INT8 + VAE + Turbo LoRA | ~17.0 GB |
| `moss-image` | `Comfy-Org/MOSS-Image` — SFT INT8 + Qwen3.5 9B INT8 + FLUX2 VAE + Edit LoRA | ~14.7 GB |
| `z-image-turbo` | `Comfy-Org/z_image_turbo` — BF16 + Qwen3 4B + AE VAE | ~19.3 GB |

### ตัวอย่างตั้งค่า ENV บน RunPod Template
- **Container Image:** `ghcr.io/<github-username>/aoyoyo-comfypod:latest`
- **Container Disk:** `30 GB`
- **Volume Disk (Pod Disk ชั่วคราว):** `100 GB` (ไม่ต้องเช่า Network Volume)
- **Expose HTTP Ports:** `8188,8189,8080,8888`
- **Expose TCP Ports:** `22`
- **Environment Variables:**
  - `MODELS=h3core,h3` (หรือเลือกตามงาน เช่น `MODELS=qwen-image,z-image-turbo`)
  - `WAIT_FOR_MODELS=false` (ตั้ง `true` ถ้าอยากให้รอโหลดครบก่อนเปิด `:8188`)
  - `FILEBROWSER_PASS=รหัสผ่านของคุณ`

## ขั้นตอนอัปขึ้น GitHub & Build ขึ้น `ghcr.io` (เมื่อพร้อม)
```bash
cd D:\aoyoyo-comfypod
git init -b main
git add .
git commit -m "feat: initial Aoyoyo ComfyPod RunPod template"
git remote add origin https://github.com/<username>/aoyoyo-comfypod.git
git push -u origin main
```
หลัง Push ไปที่ `main` ไฟล์ `.github/workflows/build-push-ghcr.yml` จะ Build และ Push Image ไปที่ `ghcr.io/<username>/aoyoyo-comfypod:latest` ให้อัตโนมัติ (อย่าลืมตั้ง Package visibility ใน GitHub Packages เป็น **Public** เพื่อให้ RunPod ดึงได้โดยไม่ต้องใส่ Registry Auth)
