# RED AI build status

## Canonical repository

The selected development repository is `redmrred3-hub/REDAI1` on `main`. Keep this as the single canonical codebase.

## Build contents

- **Core and configuration:** staged subsystem loading, hardware/disk diagnostics, path-safe file management, task queue, checkpoint and backup/recovery.
- **AI understanding:** prompt classification, parameter extraction, session context, assistant responses, compound workflow routing.
- **3D generation:** Hunyuan3D-2.1 image-to-shape adapter; staged Text-to-Image → Image-to-3D path when the required GPU models are available; clearly labeled CPU procedural fallback.
- **Geometry and materials:** mesh validation/repair, UV generation, decimation, PBR map generation, image-color projection, AO/curvature guide baking, GLB export. Blender bridge now includes validated Principled BSDF presets for metal, plastic, rubber, wood, ceramic, glass, emissive, and custom materials, with bounded RGBA/roughness/metallic/specular inputs.
- **Studio/API:** classic light Gradio Studio, FastAPI endpoints, asynchronous task polling, GLB asset preview.
- **Terrain, rigging, animation:** CPU terrain generation with LODs, biome textures, collision and instance manifests; custom skeleton hierarchies and NPZ skinning weights transferred into Blender vertex groups; validated per-bone animation clip transfer into Blender Actions.
- **Blender and asset export:** validated Blender operation plans/bridge, custom armature and weight binding, animation baking/export, and standard GLB/FBX/OBJ/STL output. External application imports remain manual and user-controlled.
- **Library and recovery:** asset catalog, export history, checkpoints, verified ZIP backup and safe restore.

## Kaggle setup hardening

- `scripts/kaggle_preflight.py` is read-only. It checks CUDA and specifically requires the Hunyuan DiT shape checkpoint **and** its config; a VAE-only checkpoint is not treated as sufficient.
- `scripts/kaggle_bootstrap.py` safely clones/fast-forwards the canonical repo and refuses to overwrite a non-Git directory. It never uses `git reset --hard` or `git clean`.
- Kaggle workspace, generated outputs, checkpoints and Hunyuan source are kept under `/kaggle/working/RED_AI_CORE`, outside the Git checkout.
- Hunyuan model weights remain in the mounted Kaggle dataset; they are not copied into GitHub or downloaded by the setup script.
- Kaggle shape inference defaults to 8,000 chunks and enables model CPU offload in the smoke test when the upstream pipeline supports it.
- The Kaggle notebook now exports the discovered model subfolder through `RED_AI_HUNYUAN_SHAPE_SUBFOLDER`, so the full RED AI runtime resolves the same mounted checkpoint path as the smoke-test launcher.
- Dependency installation remains opt-in. `requirements-kaggle.txt` deliberately does not replace Kaggle's preinstalled `torch`/`torchvision` CUDA stack.
- The Kaggle bootstrap and runner always switch existing checkouts to canonical `main`, fast-forward only, and verify the active branch. The runner does not execute final health/test workflows automatically; it performs setup diagnostics and launches Studio.
- The PyTorch-preservation guard also detects PEP 508 direct references and editable VCS requirements, not just ordinary version pins.

## Latest implementation hardening

The latest commits on `main` add the following build protections:

- **GPU model lifecycle:** exclusive model leases serialize text-to-image, Hunyuan shape inference, and unmanaged Hunyuan Paint execution so a stage cannot unload another stage's active model. Registry telemetry remains readable while inference is running.
- **T2I fallback correctness:** records the actual diffusion model loaded and selects model-appropriate steps/guidance for Turbo versus Stable Diffusion fallback. Studio reports the model actually used.
- **Hunyuan input/config validation:** validates export formats, boolean processing options, VRAM settings, and background-removal configuration before model acquisition. CPU-first checkpoint loading avoids a needless full-model CUDA allocation.
- **Configuration durability:** active Studio settings are restored on restart, config writes are atomic, Hunyuan dataset subpaths are traversal-checked, and Blender bridge port overrides are range-validated.
- **Library integrity:** asset registration rolls back all copied files on persistence failure; integrity checks report unreadable/corrupt records without crashing the Studio callback; project creation refreshes the visible catalog immediately.

These changes are implementation commits only. No new test suite, Kaggle inference, or live Blender runtime was run for this latest batch.

## CPU regression verification

**PASS** GitHub Actions run **51724202052** completed successfully on Python 3.11.

**77 tests passed across all 10 test files:**

| Test suite | Passed |
|---|---:|
| Core and configuration | 9 |
| 3D engines, Hunyuan adapter mocks, geometry and PBR | 16 |
| AI understanding and assistant routing | 3 |
| Terrain generation and exports | 7 |
| Rigging and animation | 11 |
| Blender validation and bridge mocks | 23 |
| Browser API and Gradio interface | 2 |
| Runtime launcher static checks | 3 |
| Full CPU asset pipeline integration | 1 |
| Model library and recovery | 2 |
| **Total** | **77** |

The passing suites include Hunyuan Paint constructor-failure cleanup, missing Blender bake-output fallback, fail-closed glTF metadata inspection, percent-encoded URI dependency copying, path-traversal rejection, and Kaggle GPU launcher cleanup. All 10 jobs passed. This is CPU/mock verification, not live GPU or application testing.

## Remaining runtime verification gates

These checks have **not** been executed by this GitHub build:

1. **Real Kaggle Hunyuan3D-2.1 GPU inference.** A successful CPU/mock test does not prove that the mounted weights load or that a real T4 generation completes. The final GPU gate is `python scripts/kaggle_shape_smoke_test.py --image /kaggle/working/input.png` inside the configured Kaggle GPU session.
2. **Live Blender execution.** The Blender socket bridge tests use a mock server; they do not prove operations run inside Blender 5.1.1.

The CPU build is green. The project is not marked fully runtime-verified until the Kaggle GPU smoke test and any required live application checks pass.

## Runtime test launchers prepared

- `notebooks/RED_AI_Hunyuan3D21_Kaggle_GPU_Smoke_Test.ipynb` — Kaggle notebook that checks the mounted DiT checkpoint and CUDA GPU, prepares the pinned Hunyuan source, creates a small smoke-test input, and invokes real Hunyuan3D-2.1 inference. It does not replace the Kaggle PyTorch/CUDA stack.
- `scripts/blender_live_smoke_test.py` — isolated Blender 5.1+ GLB export/import round-trip test using a factory scene and temporary files; it does not alter a user's saved project.

These launchers are committed and ready, but have **not** been executed in their respective runtime environments. The final testing phase remains intentionally separate from this build phase.

## `new-things` branch improvements

All changes below live on the `new-things` branch (not merged to `main`).

- **Generation profiles:** `Fast`, `Balanced`, `High Quality` profiles in `generation.profiles` and `core/presets.py` (steps, guidance, octree resolution, texture resolution, Hunyuan Paint views/resolution). Engines accept a `profile` argument; API exposes `/api/generation/profiles`; Studio dropdown applies the profile to the creation controls.
- **Speed and memory:** keep-warm model manager (`gpu.keep_models_warm`), model load timing/counters, Hunyuan3D-Paint registered as a managed pipeline with configurable views/resolution, per-stage timings (prepare, load, inference, export, total) recorded on image-to-3D results.
- **Blender 5.1 connection:** `BlenderController.ensure_bridge()` and `health_check()` (auto-launch headless, Kaggle headless fixed), new allowlisted `cleanup_mesh` action (merge duplicates, remove loose/degenerate, fix normals, shade smooth), automated `process_mesh_in_blender` workflow (import → cleanup → UV → PBR material → exports → preview render), selected-object export, texture-preserving FBX/OBJ export, headless-safe Cycles preview rendering. Studio Blender tab gains a bridge health-check button and a "Process Active Model in Blender" action.
- **Materials and textures:** Studio generation now passes the input/reference image to the texture stage so image-based texturing (Hunyuan Paint when available, otherwise procedural PBR + Blender) can use it; downloads stay bundled as one ZIP (model + textures + maps).
- **Studio navigation:** top-level tabs are Dashboard, Text-to-3D, Image-to-3D, Model Library, Blender Control, Terrain Studio, Settings. Mesh tools, materials, mesh optimization, complete pipeline, GPU monitor and logs are accordions inside those tabs. Character/Humanoit/Kimodo integration modules, documentation and character-motion API routes were removed.
- **Exports:** FBX export routed through the Blender bridge (trimesh has no FBX writer) with a clear error when Blender is unavailable; FBX/OBJ exports preserve/copy textures.
- **Reporting:** `core/performance.py` records GPU memory and per-stage timings; results carry a `performance` block (duration, timings, GPU memory, output summary) and Studio result cards show load/inference/texture time and GPU peak.
- **Fix:** 16-bit terrain heightmap PNG export no longer passes a conflicting Pillow mode.

Verification: CPU test suite passes (106 tests). No Kaggle GPU inference or live Blender runtime was exercised in this change pass.
