# 📋 Kaggle Launcher v2 — Auto-Discovers Repo Structure

```python
# ─── RED AI CORE — Kaggle Launcher (v2: Auto-Discover) ───
import subprocess, sys, os, threading, time

REPO_URL = "https://github.com/redmrred3-hub/REDAI1.git"
REPO_DIR = "/kaggle/working/REDAI1"

# 1. Clone / update repo
print("📥 Cloning/updating repo...")
if not os.path.isdir(REPO_DIR):
    subprocess.run(["git", "clone", REPO_URL, REPO_DIR], check=True)
else:
    subprocess.run(["git", "-C", REPO_DIR, "pull"], check=True)

# 2. Auto-discover project root (where core/ or red_ai/ exists)
def find_project_root(base):
    for root, dirs, files in os.walk(base):
        if "core" in dirs and "engines" in dirs:
            return root
        if "red_ai" in dirs and "engines" in dirs:
            return root
    return base

project_root = find_project_root(REPO_DIR)
os.chdir(project_root)
sys.path.insert(0, project_root)

print(f"📁 Project root: {project_root}")
print(f"📂 Contents: {os.listdir(project_root)}")

# 3. Install deps (preserves Kaggle's CUDA torch)
req_candidates = [
    os.path.join(project_root, "requirements-kaggle.txt"),
    os.path.join(project_root, "requirements.txt"),
]
req_file = next((f for f in req_candidates if os.path.isfile(f)), None)
if not req_file:
    raise FileNotFoundError("No requirements file found!")

print(f"📦 Installing from: {req_file}")
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", req_file], check=True)

# 4. Symlink Hunyuan3D dataset
DATASET_ROOT = "/kaggle/input/volo000/red-ai-hunyuan3d-2-1-models"
LOCAL_DATA = os.path.join(project_root, "data")
os.makedirs(LOCAL_DATA, exist_ok=True)

linked = []
for item in ["Hunyuan3D-2.1", "hunyuan3d-dit-v2-1", "hy3dpaint"]:
    src = os.path.join(DATASET_ROOT, item)
    dst = os.path.join(LOCAL_DATA, item)
    if os.path.exists(src) and not os.path.exists(dst):
        os.symlink(src, dst)
        linked.append(item)
print(f"🔗 Linked dataset items: {linked if linked else 'already linked or not in dataset'}")

# 5. Quick health check
print("\n🔍 Running health check...")
from core import get_core
core = get_core()
diag = core.diagnostics()
i23d = core.image_to_3d.availability()
paint = core.texture.hunyuan_paint_status()

print("=== RED AI HEALTH CHECK ===")
gpu = diag['gpu']
print(f"Env: {diag['environment']} | GPU: {gpu.get('primary_gpu')} (CUDA: {gpu.get('cuda_available')}) | VRAM: {gpu.get('free_vram_gb',0):.2f}GB")
neural_ready = all([i23d['cuda_available'], i23d['dataset'], i23d['shape_checkpoint'], i23d['shape_config'], i23d['source_repo']])
print(f"Neural 3D (Hunyuan3D-2.1): {'✅ READY' if neural_ready else '❌ MISSING'}")
if not neural_ready:
    for k, v in i23d.items():
        if not v and k in ('dataset', 'shape_checkpoint', 'shape_config', 'source_repo'):
            print(f"  Missing: {k}")
print(f"Hunyuan3D-Paint: {'✅ READY' if paint['available'] else '⚠️ FALLBACK (procedural PBR)'}")
if not paint['available']:
    for r in paint['blocking_reasons']: print(f"  - {r}")

# 6. Launch Studio with public Gradio tunnel
print("\n🚀 Starting RED AI Studio... (public URL prints below)")
from browser.server import launch_studio_server

def run_server():
    launch_studio_server(host="0.0.0.0", port=7860, share=True, mount_gradio=True)

threading.Thread(target=run_server, daemon=True).start()

print("📍 Local: http://127.0.0.1:7860")
print("🌍 Public URL will appear above as: 'Running on public URL: https://xxxxx.gradio.live'")
print("⏳ Keep this cell running. Open the public URL in a new tab.")

try:
    while True: time.sleep(60)
except KeyboardInterrupt:
    core.shutdown()
    print("\n🛑 Stopped.")
```

---

## 🔧 Key Improvements in v2

| Feature | How It Works |
|---------|--------------|
| **Auto-discovers project root** | Walks the cloned repo to find folder containing both `core/` and `engines/` |
| **Prints discovered structure** | Shows `📁 Project root` and `📂 Contents` so you can verify |
| **Finds requirements file** | Checks both `requirements-kaggle.txt` and `requirements.txt` |
| **Detailed health check** | Lists exactly which Hunyuan3D components are missing if neural 3D isn't ready |

---

## ▶️ Run This in a Fresh Kaggle Cell

The output will show:
```
📁 Project root: /kaggle/working/REDAI1/RED-AI-CORE-main   (or similar)
📂 Contents: ['core', 'engines', 'browser', 'blender', ...]
📦 Installing from: /kaggle/working/REDAI1/RED-AI-CORE-main/requirements-kaggle.txt
🔗 Linked dataset items: ['Hunyuan3D-2.1', 'hunyuan3d-dit-v2-1', 'hy3dpaint']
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

Then open the **public URL** in a new browser tab! 🎉