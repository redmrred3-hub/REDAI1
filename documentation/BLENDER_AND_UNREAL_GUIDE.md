# Blender 5.1 & Unreal Engine 5.8 Integration Guide

## 1. Blender 5.1 Security & Bridge Architecture

RED AI never executes arbitrary Python strings or shell commands from natural-language prompts.

1. User prompt -> `BlenderIntelligence.translate()` maps instructions to an explicit **allowlisted action schema** (`blender/validation/schema.py`).
2. `validate_blender_operation()` blocks unknown actions, rejects any `code`/`script`/`eval`/`exec`/`shell` fields, enforces path containment within workspace/exports, and blocks destructive actions (`delete_object`, `clear_scene`) unless explicitly confirmed.
3. `BlenderController` communicates over local TCP (`127.0.0.1:9876`, optional `RED_AI_BLENDER_TOKEN`) with `blender/communication/bridge_server.py`, which runs operations safely on Blender's main UI thread via `bpy.app.timers`.

### Cross-Machine Workflow (Kaggle GPU → Windows 11 Blender 5.1.1)

When generating 3D assets on Kaggle where Blender is not running locally:
1. Download the generated `.glb` (and optional `blender_ops_bundle.json`) from RED AI.
2. On your Windows 11 PC, start Blender 5.1 with the bridge:
   ```powershell
   "C:\Program Files\Blender Foundation\Blender 5.1\blender.exe" --python blender\communication\bridge_server.py
   ```
3. Run your local RED AI studio (`browser\server.py`) or `BlenderController` to inspect, unwrap UVs, apply materials, and export FBX/GLB.

---

## 2. Unreal Engine 5.8 Asset Preparation

Unreal Engine operates in **centimeters** (`1 unit = 1 cm`), whereas Blender and glTF/GLB export in **meters** (`1 unit = 1 m`).

`exports/unreal_exporter.py` validates:
- Asset naming (`SM_<Name>`, `M_<Material>`).
- Non-NaN geometry, normals, triangle budgets, and UV presence (required for UE textures/lightmaps).
- Scale checks and explicit `ue_import_uniform_scale` (`100.0` for meter-space exports, `1.0` if `scale_to_centimeters=True`).
- Exports validated `.glb` and `.obj` (plus `.fbx` when a live Blender 5.1 bridge is connected) alongside `SM_<Name>_UE58_Report.json`.

## 3. Live runtime smoke tests (final verification phase)

These scripts are intentionally separate from the automated CPU test suite:

### Blender GLB round-trip

Run from PowerShell using the installed Blender executable and the repository checkout:

```powershell
& "C:\Program Files\Blender Foundation\Blender 5.1\blender.exe" --background --python scripts\blender_live_smoke_test.py
```

The script uses Blender's factory scene in a separate background process, creates a temporary test cube, exports it to GLB, re-imports it, and checks that a mesh exists. It refuses to run in an interactive Blender session so it cannot reset the user's open scene. A successful run prints `RED_AI_BLENDER_SMOKE_RESULT` with `"status": "PASS"`.

### Unreal Engine 5.8 GLB import

Enable the Editor Python support and GLTF/Interchange importer plugins. Open the project, then run `scripts/unreal_live_import_smoke.py` from the Unreal Editor Python console or Execute Python Script command. Set `RED_AI_GLB_PATH` to the generated GLB path in the Editor process environment before launching Unreal. The script imports into `/Game/RED_AI_SmokeTest` without replacing existing assets and verifies that imported object paths exist. A successful run logs `RED_AI_UNREAL_SMOKE_RESULT` with `"status": "PASS"`.

### Kaggle GPU inference

Run the notebook linked in the repository README with the Hunyuan3D-2.1 model dataset attached and a GPU accelerator selected. The notebook does not install or replace PyTorch/CUDA. It creates a test reference image, invokes the real Hunyuan shape pipeline, exports a GLB, and reloads it for geometry validation.

A static launcher check or CPU mock test is not a substitute for these live application tests. Record each result separately; do not mark a runtime gate passed until its application actually ran.
