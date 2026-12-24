# RED AI build status

## Canonical repository
This repository, `redmrred3-hub/REDAI1`, is the selected working repository. The sibling `REDAI` repository was checked at the same starting commit and contained the same tree; keep one canonical checkout to avoid split development.

## Current build target
The first delivery gate is a reliable Kaggle Hunyuan3D-2.1 shape-generation path. The code must detect the actual runtime and model locations rather than assuming one Kaggle mount layout.

## Added in this build
- `scripts/kaggle_preflight.py`: read-only runtime, CUDA, disk, and checkpoint discovery report.
- `scripts/kaggle_bootstrap.py`: safe clone/fast-forward update of this repository; refuses to overwrite a non-Git folder and never runs `git reset --hard` or `git clean`.
- Dependency installation is opt-in and uses `requirements-kaggle.txt`, which deliberately does not replace Kaggle's PyTorch/CUDA packages.

## Verification boundary
These scripts are committed but have not been executed inside the user's Kaggle session. A successful preflight only proves that CUDA and candidate files are visible; it does not prove that Hunyuan3D imports, checkpoint loading, or inference succeeds. Those are the next runtime gates.

## Hunyuan shape-generation milestone

- The RED AI adapter now uses Hunyuan3D-2.1's upstream `from_pretrained` loader against the mounted local dataset.
- The adapter's generation defaults now read the existing `image_to_3d` configuration keys.
- The random generator is created on CUDA to match the inference device.
- Added `scripts/kaggle_shape_smoke_test.py` for a real GPU inference + GLB reload check.
- Kaggle bootstrap now runs the safe preflight, then the Hunyuan source setup. Incomplete source folders are preserved rather than deleted.
- **Not yet verified:** a real Kaggle inference run. The smoke test must complete successfully in the user's Kaggle GPU session before this milestone can be marked passed.

Run after bootstrap:

```bash
python scripts/kaggle_shape_smoke_test.py --image /kaggle/working/input.png
```


## Integrated terrain, rigging, and animation build

The build now also contains the following CPU-side subsystems and Studio/API entry points:

- Terrain generation now uses a consistent Z-up coordinate system for Blender and Unreal, world-scale slope calculations, five normalized biome channels, boundary-preserving LODs, upward-facing collision meshes, seeded vegetation placement, and a bounded meshlet fallback.
- Terrain exports include height/normal/colormap/splat maps, deterministic per-biome albedo/normal/roughness/metallic/AO maps, a material manifest, collision meshes, and instance manifests.
- Animation evaluation now validates skeletons/tracks, blends against bind poses, handles additive layers, and safely advances playback when no clip is active.
- Animation preview now loads clips into an evaluation layer; rigging emits valid IK chains and compressed skinning-weight bundles.
- Animation baking and retargeting now use four-component quaternion interpolation and preserve clip duration when resampling.
- Added core workflows for CPU rig-data generation and procedural locomotion clips, plus REST endpoints and Studio controls. These produce saved data and Blender execution plans; they do **not** claim to have created a live skinned/animated GLB without Blender execution.
- Added CPU regression suites for terrain, animation, rigging, and artifact generation under `.github/workflows/terrain-cpu-tests.yml`.

## Verification boundary for the integrated subsystems

The new code and regression tests are committed, but they have **not yet been executed** in the user's Kaggle or local environment. The GitHub Actions workflow is configured to run the CPU regression suites on relevant pushes and pull requests; its result must be checked before treating those suites as passed. Hunyuan GPU inference, Blender bridge execution, and Unreal Editor import remain separate runtime verification gates.

## Latest build fixes (2026-12-24)

- Fixed an undefined deterministic-seed variable in mountain, swamp, and plains terrain prompt presets; forest now shares the same stable seed calculation.
- Added a regression test covering stable biome prompt seeds.
- Split GitHub CPU regression into three parallel suites (core/engines, terrain/animation/Blender-Unreal validation, browser/integration/library).
- Corrected GitHub Actions matrix expressions after inspecting the workflow definition.
- The complete regression workflow is currently running. Earlier terrain/animation CI passed, but the full suite has not yet completed successfully.
- Hunyuan GPU inference and live Blender execution remain unverified because those runtimes are not attached to this GitHub session.
