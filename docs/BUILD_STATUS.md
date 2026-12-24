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
