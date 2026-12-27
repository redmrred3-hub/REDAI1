# RED AI — Development & Verification Status

This report separates implemented subsystems, automated CPU verification, and runtime checks that require the user's Kaggle GPU or local applications.

## 1. Implemented subsystem areas

- **Core/configuration:** `core/`, `config/` — staged model lifecycle, runtime configuration, hardware/disk diagnostics, task handling, safe file operations, checkpoints and recovery.
- **AI understanding:** `intelligence/` — prompt intent, dimensions/material/style extraction, session context, assistant guidance and workflow planning.
- **Text-to-3D / Image-to-3D:** `engines/text_to_3d/`, `engines/image_to_3d/` — staged text-to-image then Hunyuan3D-2.1 image-to-shape path, plus explicitly labeled CPU procedural fallback.
- **Geometry and PBR:** `engines/geometry/`, `engines/texture/` — mesh validation/repair, UV generation, decimation, PBR maps, image-color projection, AO/curvature guides and GLB packing.
- **Studio/API:** `browser/` — classic light Gradio Studio, FastAPI routes, asynchronous jobs and GLB preview support.
- **Terrain:** `engines/terrain/` — Z-up LOD meshes, biome masks/textures, collision surfaces, deterministic vegetation instances and export manifests.
- **Rigging/animation:** `engines/animation/` — CPU skeleton and weight bundles, animation evaluation, procedural clips, retargeting and preview manifests.
- **Blender preparation:** `blender/` — allowlisted operation planning, bridge client/server and execution validation.
- **Library/recovery:** `model_library/`, `storage/` — asset catalog, history, checkpoints and verified backup/restore.

## 2. Automated CPU regression — PASS

GitHub Actions run **51724202052** completed successfully on Python 3.11.

**77 tests passed across 10 suites:**

| Test file | Passed |
|---|---:|
| `tests/test_core_and_config.py` | 9 |
| `tests/test_engines_3d.py` | 16 |
| `tests/test_intelligence.py` | 3 |
| `tests/test_terrain_engine.py` | 7 |
| `tests/test_animation_engine.py` | 11 |
| `tests/test_blender_integration.py` | Blender operations, rigging, animation and export |
| `tests/test_browser_interface.py` | 2 |
| `tests/test_runtime_launchers.py` | 3 |
| `tests/test_full_integration.py` | 1 |
| `tests/test_library_and_recovery.py` | 2 |
| **Total** | **77** |

Earlier regression results covered Hunyuan Paint cleanup, Blender bake-output fallback, glTF metadata inspection, path safety, and Kaggle launcher cleanup. These are CPU tests and mocks; they do not prove real Hunyuan inference or live Blender execution.

## Latest build changes (not runtime-verified)

The current `main` branch additionally contains exclusive GPU model lifecycle leases, model-aware T2I fallback settings, stricter Hunyuan parameter/config validation, CPU-first Hunyuan checkpoint loading, durable active-config persistence, dataset subpath traversal checks, and failure-safe Model Library registration. Studio now displays the actual T2I model used. The Kaggle bootstrap/runner now verifies and updates only `main`; the runner does not automatically execute the final test or health-check phase.

No new tests or live runtime checks were run for these latest commits. The earlier CPU regression result below applies to the commit tested by that historical GitHub Actions run, not automatically to every subsequent change.

## 3. Hunyuan3D-2.1 GPU verification — NOT YET RUN

- The adapter uses the upstream `Hunyuan3DDiTFlowMatchingPipeline.from_pretrained` API and the mounted local dataset. It does not download duplicate model weights.
- Kaggle preflight now checks for both the DiT shape checkpoint and its config; detecting only a VAE file is insufficient.
- The Kaggle workspace and cloned Hunyuan source resolve under `/kaggle/working/RED_AI_CORE`, outside the Git checkout.
- The smoke test uses 8,000 chunks by default, enables CPU offload when supported, exports a GLB and reloads it for mesh validation.
- **Not verified:** a real Kaggle T4 model load and inference. The CPU suite cannot substitute for this test.

Run in the configured Kaggle GPU session:

```bash
python scripts/kaggle_shape_smoke_test.py --image /kaggle/working/input.png
```

## 4. Blender runtime boundary

- Blender operation validation and socket round-trip are verified against a mock TCP bridge server. **Live execution inside Blender 5.1.1 has not been verified.**
- CPU skeleton hierarchies are now serialized into custom Blender armature operations; optional compressed NPZ weights are validated and assigned to Blender vertex groups. The bridge has a structured animation-clip action that creates per-bone location/quaternion keyframes in a Blender Action. The Blender export action includes animation for GLB/FBX. These paths are CPU-tested and statically validated, but still require live Blender runtime verification.

## 5. Verification summary

- **CPU regression:** PASS — 77/77 tests (GitHub Actions run 51724202052).
- **Browser/API construction:** PASS in CI.
- **Mocked Hunyuan adapter and CPU geometry/PBR:** PASS in CI.
- **Real Hunyuan3D-2.1 GPU generation:** pending Kaggle runtime.
- **Live Blender 5.1.1 operations:** pending Blender runtime.

Do not treat the project as fully runtime-verified until the real Kaggle generation smoke test completes successfully.

## Runtime test launchers prepared (not yet executed)

- `notebooks/RED_AI_Hunyuan3D21_Kaggle_GPU_Smoke_Test.ipynb`: checks the attached model dataset and CUDA, prepares the pinned Hunyuan source, creates a smoke input, and runs the actual Hunyuan3D-2.1 shape inference script. It does not replace the preinstalled PyTorch/CUDA stack.
- `scripts/blender_live_smoke_test.py`: runs an isolated live Blender GLB export/import round trip without opening or overwriting a user's project file.

**Important:** preparing these launchers is build work, not runtime testing. No real Hunyuan GPU inference or live Blender execution is claimed.

## `new-things` branch (not merged to main)

Implemented: Fast/Balanced/High Quality generation profiles, keep-warm model loading with load timing, managed reusable Hunyuan3D-Paint pipeline, per-stage timing and GPU-memory performance records, Blender bridge `ensure_bridge`/`health_check` and automated `process_mesh_in_blender` workflow, allowlisted `cleanup_mesh` action, headless-safe Cycles preview render, texture-preserving FBX/OBJ export, FBX export through Blender, seven-tab Studio navigation, and removal of character/Humanoit/Kimodo modules and character-motion API routes.

CPU verification: `pytest tests/` — 106 passed (includes new tests for profiles, performance records, Blender cleanup/export validation, the Blender processing workflow with a mocked bridge, FBX routing, and API profile/health endpoints). The previously failing terrain export test now passes after the Pillow 16-bit PNG fix.

Not yet verified at runtime: real Hunyuan3D-2.1 GPU inference with the new profiles/profiles timings, live Blender 5.1.1 bridge execution and preview rendering on Kaggle, FBX export fidelity in an external application, and the reorganized Studio in a live browser session.
