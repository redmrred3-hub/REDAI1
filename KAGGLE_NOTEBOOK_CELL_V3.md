# 📋 Kaggle Launcher (new-things test branch)

## ⚙️ Notebook settings
- **Accelerator:** GPU T4 × 2 (or single T4)
- **Internet:** ON
- **Datasets:** attach `volo000/red-ai-hunyuan3d-2-1-models`

## Cell 1 — checkout, dependencies, Blender setup

```python
# RED AI — Kaggle launcher (safe, non-destructive; branch new-things)
import subprocess, sys, os

REPO_URL = "https://github.com/redmrred3-hub/REDAI1.git"
REPO_DIR = "/kaggle/working/REDAI1"
BRANCH = "new-things"

if not os.path.isdir(os.path.join(REPO_DIR, ".git")):
    subprocess.run(["git", "clone", "--branch", BRANCH, REPO_URL, REPO_DIR], check=True)
else:
    subprocess.run(["git", "-C", REPO_DIR, "fetch", "origin", BRANCH], check=True)
    subprocess.run(["git", "-C", REPO_DIR, "switch", BRANCH], check=True)
    subprocess.run(["git", "-C", REPO_DIR, "pull", "--ff-only", "origin", BRANCH], check=True)

os.chdir(REPO_DIR)
sys.path.insert(0, REPO_DIR)
subprocess.run([sys.executable, "scripts/kaggle_bootstrap.py", "--branch", BRANCH, "--install-deps"], check=True)
```

## Cell 2 — launch the Studio

```python
# Launch the Studio (public Gradio link appears in the output)
import subprocess, sys, os
REPO_DIR = "/kaggle/working/REDAI1"
os.chdir(REPO_DIR)
subprocess.run([sys.executable, "browser/app.py", "--share"], check=False)
```

Opening the Studio does not generate any model; generation starts only when you press a Studio generation button. Blender is started headlessly inside Kaggle automatically when a Blender operation runs.
