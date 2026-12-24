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
