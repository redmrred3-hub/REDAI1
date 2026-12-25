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
- **Blender and Unreal preparation:** validated Blender operation plans/bridge, custom armature and weight binding, animation baking/export, and Unreal Engine 5.8 asset bundles. Animated/skinned glTF scenes are preserved rather than flattened by static-mesh re-export. These are not claims of a live Blender or Unreal Editor session.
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

These changes are implementation commits only. Per the current build phase, no new test suite, Kaggle inference, Blender runtime, or Unreal Editor import has been run for this latest batch.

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
| Blender validation/bridge mocks and Unreal export | 23 |
| Browser API and Gradio interface | 2 |
| Runtime launcher static checks | 3 |
| Full CPU asset pipeline integration | 1 |
| Model library and recovery | 2 |
| **Total** | **77** |

The passing suites include Hunyuan Paint constructor-failure cleanup, missing Blender bake-output fallback, fail-closed glTF metadata inspection, percent-encoded URI dependency copying, path-traversal rejection, and Kaggle GPU launcher cleanup. All 10 jobs passed. This is CPU/mock verification, not live GPU or application testing.

## Character Studio and Kimodo motion integration

- Added the Character & Motion Studio tab to the classic Gradio interface.
- Humanoit adapter: checks Node.js 22.12+, an existing checkout, installed npm dependencies and completed local setup; can explicitly launch the editor; validates imported GLB 2.0 metadata and registers rigged character exports in the Model Library.
- kimodo.cpp adapter: checks an existing Go demo checkout and the presence of motion GGUF + tokenizer GGUF files; can explicitly launch the upstream Go demo; it does not download weights or generate motion automatically.
- Kimodo GLB importer: reads GLB binary/accessor data with bounds checks, validates skeleton nodes and supported LINEAR/STEP channels, samples local translations and quaternions, and creates RED AI Skeleton/AnimationClip records.
- Retargeting: extracts the first skin hierarchy from a Humanoit GLB, builds the existing humanoid mapping, requires at least five mapped joints, and registers retargeted clips in the RED AI animation engine.
- Limitation: Kimodo's GLB contains skeleton motion without the character mesh. The registered retargeted clip still requires the explicit Blender baking/export stage to produce a final skinned animated GLB/FBX. Skeleton naming may require a future explicit mapping profile.
- Setup remains user-controlled. RED AI does not clone either repository, run publisher setup, download character packs/model weights, or automatically generate a character or animation.
- Remote Kaggle localhost ports are not reachable from the user's desktop without a separate forwarding/exposure mechanism; RED AI does not create public tunnels.

These are implementation commits only. No tests, CI, character generation, Kimodo motion inference, Blender runtime, or Unreal Editor import were run during this build pass.

## Remaining runtime verification gates

These checks have **not** been executed by this GitHub build:

1. **Real Kaggle Hunyuan3D-2.1 GPU inference.** A successful CPU/mock test does not prove that the mounted weights load or that a real T4 generation completes. The final GPU gate is `python scripts/kaggle_shape_smoke_test.py --image /kaggle/working/input.png` inside the configured Kaggle GPU session.
2. **Live Blender execution.** The Blender socket bridge tests use a mock server; they do not prove operations run inside Blender 5.1.1.
3. **Live Unreal Editor import.** RED AI generates validated asset bundles and import instructions; no live Unreal Editor RPC/import test is claimed.

The CPU build is green. The project is not marked fully runtime-verified until the Kaggle GPU smoke test and any required live application checks pass.

## Runtime test launchers prepared

- `notebooks/RED_AI_Hunyuan3D21_Kaggle_GPU_Smoke_Test.ipynb` — Kaggle notebook that checks the mounted DiT checkpoint and CUDA GPU, prepares the pinned Hunyuan source, creates a small smoke-test input, and invokes real Hunyuan3D-2.1 inference. It does not replace the Kaggle PyTorch/CUDA stack.
- `scripts/blender_live_smoke_test.py` — isolated Blender 5.1+ GLB export/import round-trip test using a factory scene and temporary files; it does not alter a user's saved project.
- `scripts/unreal_live_import_smoke.py` — Unreal Editor Python test that imports a supplied GLB and verifies imported assets exist. The UE GLTF/Interchange importer and Editor Python support must be enabled.

These launchers are committed and ready, but have **not** been executed in their respective runtime environments. The final testing phase remains intentionally separate from this build phase.
