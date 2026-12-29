"""
Kaggle Notebook Launcher for RED AI CORE
Paste this entire cell into a Kaggle notebook (GPU T4, Internet ON)
Attach dataset: volo000/red-ai-hunyuan3d-2-1-models
"""

# ─── 1. Clone Repo & Install Dependencies ───
import subprocess, sys, os

REPO_URL = "https://github.com/redmrred3-hub/REDAI1.git"
REPO_DIR = "/kaggle/working/REDAI1"
BRANCH = "new-things"

# Clone or pull latest
if not os.path.isdir(REPO_DIR):
    subprocess.run(["git", "clone", "--branch", BRANCH, REPO_URL, REPO_DIR], check=True)
else:
    subprocess.run(["git", "-C", REPO_DIR, "fetch", "origin", BRANCH], check=True)
    subprocess.run(["git", "-C", REPO_DIR, "switch", BRANCH], check=True)
    subprocess.run(["git", "-C", REPO_DIR, "pull", "--ff-only", "origin", BRANCH], check=True)

os.chdir(REPO_DIR)
sys.path.insert(0, REPO_DIR)

# Install requirements (skips torch/torchvision to keep Kaggle's CUDA build)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "requirements-kaggle.txt"], check=True)

# ─── 2. Setup Hunyuan3D-2.1 Dataset Symlinks ───
# Kaggle dataset mounts at /kaggle/input/volo000/red-ai-hunyuan3d-2-1-models
DATASET_ROOT = "/kaggle/input/volo000/red-ai-hunyuan3d-2-1-models"
LOCAL_DATA = os.path.join(REPO_DIR, "data")
os.makedirs(LOCAL_DATA, exist_ok=True)

# Symlink dataset contents so RED AI finds them at expected paths
import shutil
for item in ["Hunyuan3D-2.1", "hunyuan3d-dit-v2-1", "hy3dpaint"]:
    src = os.path.join(DATASET_ROOT, item)
    dst = os.path.join(LOCAL_DATA, item)
    if os.path.exists(src) and not os.path.exists(dst):
        os.symlink(src, dst)

# ─── 3. Run Health Check ───
from core import get_core
core = get_core()
diag = core.diagnostics()

print("=== RED AI HEALTH CHECK ===")
print(f"Environment: {diag['environment']}")
print(f"GPU: {diag['gpu'].get('primary_gpu')} (CUDA: {diag['gpu'].get('cuda_available')})")
print(f"VRAM Free: {diag['gpu'].get('free_vram_gb', 0):.2f} GB")

i23d = core.image_to_3d.availability()
print(f"\nHunyuan3D-2.1 Ready: {all([i23d['cuda_available'], i23d['dataset'], i23d['shape_checkpoint'], i23d['shape_config'], i23d['source_repo']])}")
for k, v in i23d.items():
    print(f"  {k}: {v}")

paint = core.texture.hunyuan_paint_status()
print(f"\nHunyuan3D-Paint Ready: {paint['available']}")
if not paint['available']:
    for r in paint['blocking_reasons']:
        print(f"  ⚠ {r}")

# ─── 4. Launch Studio with Public Gradio Tunnel ───
print("\n=== LAUNCHING RED AI STUDIO ===")
print("Starting server... (public URL will appear below)")

from browser.server import launch_studio_server
import threading, time

# Launch in background thread so we can print the URL
def run_server():
    launch_studio_server(host="0.0.0.0", port=7860, share=True, mount_gradio=True)

server_thread = threading.Thread(target=run_server, daemon=True)
server_thread.start()

# Wait for Gradio tunnel to print the public URL
print("Waiting for public tunnel... (check Kaggle output/logs for the URL)")
print("Local URL: http://127.0.0.1:7860")
print("Public URL will appear above as: 'Running on public URL: https://xxxxx.gradio.live'")

# Keep notebook alive
try:
    while True:
        time.sleep(60)
except KeyboardInterrupt:
    print("\nShutting down...")
    core.shutdown()