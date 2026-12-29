# 📋 Fixed Kaggle Launcher — Handles Repo Structure Variations

```python
# ─── RED AI CORE — Kaggle Launcher (Robust) ───
import subprocess, sys, os, threading, time, glob

REPO_URL = "https://github.com/redmrred3-hub/REDAI1.git"
REPO_DIR = "/kaggle/working/REDAI1"

# 1. Clone / update repo
if not os.path.isdir(REPO_DIR):
    subprocess.run(["git", "clone", REPO_URL, REPO_DIR], check=True)
else:
    subprocess.run(["git", "-C", REPO_DIR, "pull"], check=True)

# Find the actual project root (might be REDAI or RED-AI-CORE-main subfolder)
project_root = REPO_DIR
for candidate in [REPO_DIR, os.path.join(REPO_DIR, "RED-AI-CORE-main"), os.path.join(REPO_DIR, "redai")]:
    if os.path.isfile(os.path.join(candidate, "requirements-kaggle.txt")) or os.path.isfile(os.path.join(candidate, "core", "__init__.py")):
        project_root = candidate
        break

os.chdir(project_root)
sys.path.insert(0, project_root)

print(f"📁 Project root: {project_root}")

# 2. Install deps (preserves Kaggle's CUDA torch)
req_file = os.path.join(project_root, "requirements-kaggle.txt")
if not os.path.isfile(req_file):
    # Fallback: try requirements.txt
    req_file = os.path.join(project_root, "requirements.txt")
    print(f"⚠️ requirements-kaggle.txt not found, using {req_file}")

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", req_file], check=True)

# 3. Symlink Hunyuan3D dataset
DATASET_ROOT = "/kaggle/input/volo000/red-ai-hunyuan3d-2-1-models"
LOCAL_DATA = os.path.join(project_root, "data")
os.makedirs(LOCAL_DATA, exist_ok=True)

for item in ["Hunyuan3D-2.1", "hunyuan3d-dit-v2-1", "hy3dpaint"]:
    src = os.path.join(DATASET_ROOT, item)
    dst = os.path.join(LOCAL_DATA, item)
    if os.path.exists(src) and not os.path.exists(dst):
        os.symlink(src, dst)
        print(f"🔗 Linked {item}")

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

try:
    while True: time.sleep(60)
except KeyboardInterrupt:
    core.shutdown()
    print("\n🛑 Stopped.")
```

---

## 🔧 Key Fixes

| Issue | Fix |
|-------|-----|
| `requirements-kaggle.txt` not at root | Auto-detects project root (checks `REDAI/`, `REDAI/RED-AI-CORE-main/`, `REDAI/redai/`) |
| File missing | Falls back to `requirements.txt` |
| Dataset symlinks | Uses detected `project_root` for `data/` folder |

---

## 🏃 Run This Instead

Copy the **entire code block above** into a fresh Kaggle cell and run. It will:
1. Find the correct project folder automatically
2. Use whichever requirements file exists
3. Link the dataset to the right place
4. Launch the studio with a public URL