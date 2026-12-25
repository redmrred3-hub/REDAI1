# RED AI CORE

**RED AI** is a modular AI-powered 3D creation, mesh processing, PBR material generation, Unreal Engine 5.8 preparation, and Blender 5.1 automation platform.

---

## Architecture Overview (All 12 Stages)

| Stage | Subsystem | Directory / Entry Point | Responsibility |
| :--- | :--- | :--- | :--- |
| **1** | RED AI CORE | [core/](core/), [config/](config/) | Initialization, YAML/env configuration, GPU/RAM/disk monitoring, lazy staged model lifecycle, task queue, structured logs, OOM recovery |
| **2** | AI Understanding Engine | [intelligence/](intelligence/) | Natural-language intent classification, style/dimension/material extraction, session context tracking, model selection, output validation |
| **3** | Text-to-3D Pipeline | [engines/text_to_3d/](engines/text_to_3d/) | Staged Text-to-Image (`diffusers`) → Hunyuan3D-2.1 on CUDA GPU, with an explicitly labeled CPU parametric fallback |
| **4** | Image-to-3D (Hunyuan3D-2.1) | [engines/image_to_3d/](engines/image_to_3d/) | Lazy adapter for Tencent `Hunyuan3D-2.1` reusing `/kaggle/input/.../Hunyuan3D-2.1` weights without duplicate downloads |
| **5** | 3D Geometry Engine | [engines/geometry/](engines/geometry/) | Mesh inspection, NaN/floater/degenerate repair, normal fixing, UV generation (`xatlas` / box projection), vertex AO & curvature baking, decimation, validated GLB/OBJ/PLY/STL export |
| **6** | PBR Texture & Material Engine | [engines/texture/](engines/texture/) | Staged `Hunyuan3D-Paint` adapter + UV-space geometric AO/curvature raster baker + PBR map generator & `pygltflib` GLB packer + Cycles baking |
| **7** | Browser Studio & Gradio UI | [browser/](browser/) | Classic light Gradio Studio (`browser/app.py`, default launcher) + FastAPI service (`browser/server.py`) with multi-mesh/node GLB 3D viewport |
| **8** | Blender 5.1 Intelligence | [blender/operations/](blender/operations/), [blender/validation/](blender/validation/) | Natural-language → allowlisted `bpy` actions: Hard Ops/BoxCutter workflows, armature rigging, keyframe & NLA animation baking, Cycles AO/Normal/Combined baking, preview rendering, and UE5 FBX export |
| **9** | Blender 5.1 Controller & Bridge | [blender/controller/](blender/controller/), [blender/communication/](blender/communication/) | Blender detection, TCP JSON socket bridge (`bpy.app.timers` main-thread execution), headless/GUI launch, queue & recovery |
| **10** | Unreal Engine 5.8 Exporter | [exports/unreal_exporter.py](exports/unreal_exporter.py) | `SM_`/`M_` naming conventions, meter→cm scale validation, UV/triangle checks, GLB/OBJ (+ FBX via Blender), UE 5.8 import report |
| **11** | Model Library | [model_library/](model_library/) | SQLite catalog + JSON sidecars, project folders, SHA256 asset metadata, search, export history |
| **12** | Automation & Recovery | [storage/](storage/) | Atomic checkpoints, explicit SHA256-verified ZIP backups, Zip-Slip-safe restore, Kaggle temporary 20 GB disk monitoring |

---

## Character and AI Motion Tools

The optional Character & Motion Studio connects:
- [Humanoit](https://github.com/azakhary/humanoit) for editable character authoring and rigged GLB export.
- [kimodo.cpp](https://github.com/localai-org/kimodo.cpp) for text-prompted human/robot skeleton motion.

RED AI can inspect configured installations, explicitly launch the local editors, import a Humanoit rigged GLB into the asset library, and import/retarget a Kimodo skeleton-animation GLB onto a Humanoit skin hierarchy. The retargeted clip is registered in RED AI's animation engine; final skinned GLB/FBX baking still uses the existing Blender export stage. Setup, model downloads and motion generation are user-initiated. See [Character & Motion Integration](docs/CHARACTER_AND_MOTION_INTEGRATION.md).

## Current Build Status

The canonical development repository is `redmrred3-hub/REDAI1`. See [docs/BUILD_STATUS.md](docs/BUILD_STATUS.md).

### Safe Kaggle bootstrap

In a fresh Kaggle GPU notebook cell:

```python
!python - <<'PY'
import subprocess, sys
subprocess.run([
    sys.executable, "-c",
    "import urllib.request; print('Python ready')"
], check=True)
PY
!git clone --branch main https://github.com/redmrred3-hub/REDAI1.git /kaggle/working/REDAI1
%cd /kaggle/working/REDAI1
!python scripts/kaggle_preflight.py
```

To update an existing checkout safely, run:

```bash
python scripts/kaggle_bootstrap.py
```

Dependency installation is intentionally separate and opt-in. Run the read-only preflight first:

```bash
python scripts/kaggle_bootstrap.py --install-deps
```

The bootstrap never force-resets or cleans a working directory. Model checkpoints remain outside GitHub and are discovered under Kaggle input mounts.

## Quick Start

### 1. Kaggle GPU Notebook (Tesla T4, 14.56 GB VRAM)

Open `scripts/RED_AI_Kaggle_Runner.ipynb` on Kaggle with **GPU T4**, **Internet**, and dataset `volo000/red-ai-hunyuan3d-2-1-models` attached (or run the equivalent commands):

```bash
python scripts/kaggle_preflight.py
# Only after CUDA and the Hunyuan checkpoint are detected:
pip install -r requirements-kaggle.txt
python scripts/kaggle_setup.py
python scripts/health_check.py
python browser/app.py --share  # launches the classic light Gradio Studio
```

> **Note:** `requirements-kaggle.txt` intentionally omits `torch`/`torchvision` so Kaggle's preinstalled CUDA PyTorch build is preserved.

### 2. Local Windows 11 Workstation (Blender 5.1.1 & Browser Studio)

```powershell
.\scripts\install_local.ps1
.\.venv\Scripts\python.exe browser\app.py
```

Open `http://127.0.0.1:7860` to launch the classic light RED AI Studio.

To connect live **Blender 5.1.1**, run inside Blender (or let `BlenderController` launch it when `BLENDER_EXECUTABLE` is configured):

```powershell
blender --python blender\communication\bridge_server.py
```

---

## CPU regression suites

The terrain, rigging, and animation regression tests are wired into GitHub Actions. They can also be run manually from the repository root:

```bash
python -m pytest -q tests/test_terrain_engine.py tests/test_animation_engine.py
```

These tests do not replace the separate Kaggle GPU inference, live Blender bridge, or Unreal Editor import checks.

## Verification & Honesty Notes

- The original extensionless `RED-AI-CORE` notebook has been preserved untouched.
- Hunyuan3D-2.1 shape weights (`hunyuan3d-dit-v2-1`) are image-conditioned, **not** text-conditioned; Text-to-3D runs a two-stage `Text → Image → 3D` workflow on GPU or an explicitly tagged `procedural_offline_synthesizer` fallback on CPU.
- Hunyuan3D-Paint requires compiled C++/CUDA extensions (`custom_rasterizer`, `mesh_inpaint_processor`), paint weights, and >15.5 GB VRAM; when unavailable on T4, RED AI explicitly reports the gap and uses its UV-aware procedural PBR map packer.
- Unreal Engine 5.8 integration produces validated asset bundles and import manifests; no live Unreal Editor RPC control is claimed.
- See [documentation/COMPATIBILITY_AND_HARDWARE.md](documentation/COMPATIBILITY_AND_HARDWARE.md) and [documentation/VERIFICATION_STATUS.md](documentation/VERIFICATION_STATUS.md) for detailed checks.

### Kaggle Hunyuan shape smoke test

After the Kaggle bootstrap completes and the Hunyuan checkpoint dataset is mounted, upload an input image to the Kaggle working directory and run:

```bash
python scripts/kaggle_shape_smoke_test.py --image /kaggle/working/input.png
```

The smoke test loads the mounted local shape checkpoint through Hunyuan's supported `from_pretrained` API, performs image-to-shape inference, exports a GLB, then reloads the GLB to verify its mesh. It does not download model weights. The default run uses 25 inference steps; lower this to 8–12 for a quick runtime check.

## Final runtime smoke-test launchers

The build includes separate launchers for the final runtime verification phase:

- [Kaggle Hunyuan3D-2.1 GPU smoke-test notebook](notebooks/RED_AI_Hunyuan3D21_Kaggle_GPU_Smoke_Test.ipynb)
- [Live Blender 5.1+ GLB round-trip test](scripts/blender_live_smoke_test.py)
- [Live Unreal Engine Editor GLB import test](scripts/unreal_live_import_smoke.py)

These are prepared for the final testing phase and are not reported as passed until executed in their real environments.
