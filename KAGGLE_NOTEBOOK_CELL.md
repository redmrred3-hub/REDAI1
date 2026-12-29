# 📋 Copy-Paste This Entire Block Into a Kaggle Notebook Cell

## ⚙️ Notebook Settings (Configure Before Running)
- **Accelerator**: `GPU T4 × 2` (or single T4)
- **Internet**: `ON` (required for Gradio tunnel + pip installs)
- **Datasets**: Attach `volo000/red-ai-hunyuan3d-2-1-models` (Add Data → Datasets → Search)

---

```python
# ─── RED AI CORE — Kaggle Launcher ───
# Paste this entire cell and run. Public URL will appear in output.

import subprocess, sys, os, threading, time

REPO_URL = "https://github.com/redmrred3-hub/REDAI1.git"
REPO_DIR = "/kaggle/working/REDAI1"

# 1. Clone / update repo
if not os.path.isdir(REPO_DIR):
    subprocess.run(["git", "clone", REPO_URL, REPO_DIR], check=True)
else:
    subprocess.run(["git", "-C", REPO_DIR, "pull"], check=True)

os.chdir(REPO_DIR)
sys.path.insert(0, REPO_DIR)

# 2. Install deps (preserves Kaggle's CUDA torch)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-kaggle.txt"], check=True)

# 3. Symlink Hunyuan3D dataset (mounted at /kaggle/input/volo000/red-ai-hunyuan3d-2-1-models)
DATASET_ROOT = "/kaggle/input/volo000/red-ai-hunyuan3d-2-1-models"
LOCAL_DATA = "/kaggle/working/REDAI1/data"
os.makedirs(LOCAL_DATA, exist_ok=True)
for item in ["Hunyuan3D-2.1", "hunyuan3d-dit-v2-1", "hy3dpaint"]:
    src = os.path.join(DATASET_ROOT, item)
    dst = os.path.join(LOCAL_DATA, item)
    if os.path.exists(src) and not os.path.exists(dst):
        os.symlink(src, dst)

# 4. Quick health check
from core import get_core
core = get_core()
diag = core.diagnostics()
i23d = core.image_to_3d.availability()
paint = core.texture.hunyuan_paint_status()

print("=== RED AI HEALTH CHECK ===")
print(f"Env: {diag['environment']} | GPU: {diag['gpu'].get('primary_gpu')} (CUDA: {diag['gpu'].get('cuda_available')}) | VRAM: {diag['gpu'].get('free_vram_gb',0):.2f}GB")
neural_ready = all([i23d['cuda_available'], i23d['dataset'], i23d['shape_checkpoint'], i23d['shape_config'], i23d['source_repo']])
print(f"Neural 3D (Hunyuan3D-2.1): {'✅ READY' if neural_ready else '❌ MISSING'}")
print(f"Hunyuan3D-Paint: {'✅ READY' if paint['available'] else '⚠️ FALLBACK (procedural PBR)'}")
if not paint['available']:
    for r in paint['blocking_reasons']: print(f"  - {r}")

# 5. Launch Studio with public Gradio tunnel
print("\n🚀 Starting RED AI Studio... (public URL prints below)")
from browser.server import launch_studio_server

def run_server():
    launch_studio_server(host="0.0.0.0", port=7860, share=True, mount_gradio=True)

threading.Thread(target=run_server, daemon=True).start()

print("📍 Local: http://127.0.0.1:7860")
print("🌍 Public URL will appear above as: 'Running on public URL: https://xxxxx.gradio.live'")
print("⏳ Keep this cell running. Open the public URL in a new tab.")

# Keep alive
try:
    while True: time.sleep(60)
except KeyboardInterrupt:
    core.shutdown()
    print("\n🛑 Stopped.")
```

---

## ✅ What This Does

| Step | Action |
|------|--------|
| 1 | Clones `redmrred3-hub/REDAI` to `/kaggle/working/REDAI1` |
| 2 | Installs `requirements-kaggle.txt` (excludes `torch`/`torchvision` to keep Kaggle's CUDA build) |
| 3 | Symlinks the attached dataset (`volo000/red-ai-hunyuan3d-2-1-models`) so RED AI finds Hunyuan3D-2.1 weights at `data/Hunyuan3D-2.1`, `data/hunyuan3d-dit-v2-1`, `data/hy3dpaint` |
| 4 | Runs health check — confirms GPU, VRAM, neural pipeline readiness |
| 5 | Starts **FastAPI + Gradio** studio on port 7860 with **public Gradio tunnel** (`share=True`) |

---

## 🎯 Expected Output

```
=== RED AI HEALTH CHECK ===
Env: kaggle | GPU: Tesla T4 (CUDA: True) | VRAM: 14.56GB
Neural 3D (Hunyuan3D-2.1): ✅ READY
Hunyuan3D-Paint: ⚠️ FALLBACK (procedural PBR)
  - Free VRAM (14.56 GB) below recommended 15.5 GB for Hunyuan3D-Paint
  - Compiled CUDA extension 'custom_rasterizer' is not installed

🚀 Starting RED AI Studio...
📍 Local: http://127.0.0.1:7860
🌍 Public URL will appear above as: 'Running on public URL: https://abc123.gradio.live'
```

> **Hunyuan3D-Paint** needs >15.5 GB VRAM + compiled CUDA extensions → on T4 it gracefully falls back to RED AI's **procedural PBR engine** (UV-aware AO/curvature + 11 material presets). Neural **Text→Image→3D (Hunyuan3D-2.1 shape)** works fully on T4.

---

## 🧪 Tests to Run in the Studio

1. **Text-to-3D** (neural): `Create a futuristic military tank, weathered olive armor, 3m x 2m x 1.5m`
2. **Image-to-3D**: Upload a reference image → Generate
3. **Geometry Repair**: `Repair geometry and unwrap clean UVs on this model`
4. **PBR Materials**: `Bake AO + Curvature and apply weathered military armor PBR material`
5. **Blender Ops** (if Blender bridge connected): `Open Blender and add Hard Ops bevel + weighted normals`
6. **UE 5.8 Export**: `Prepare this model for Unreal Engine 5.8` → Download GLB/OBJ/FBX bundle

---

## 🛑 Troubleshooting

| Issue | Fix |
|-------|-----|
| `ModuleNotFoundError: gradio` | Re-run the cell (pip install may have raced) |
| Dataset not found | Verify dataset `volo000/red-ai-hunyuan3d-2-1-models` is attached in Kaggle sidebar |
| VRAM OOM | The engine auto-retries with CPU offload; reduce `octree_resolution` to 192 |
| No public URL | Check Kaggle **Internet = ON**; Gradio tunnel needs outbound HTTPS |
| Blender not connected | Run `blender --python blender/communication/bridge_server.py` locally (not on Kaggle) |