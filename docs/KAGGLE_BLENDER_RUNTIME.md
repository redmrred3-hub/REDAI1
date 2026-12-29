# Blender runs inside Kaggle

RED AI uses an official Blender 5.1.1 Linux build installed into the Kaggle workspace. It runs in background/headless mode inside the **same Kaggle machine** as RED AI and Hunyuan3D. No Windows PC, remote desktop, VPN, Tailscale, public tunnel, or separate Blender computer is involved.

## Setup

The standard Kaggle bootstrap installs Blender automatically after repository/Hunyuan setup:

```bash
%cd /kaggle/working/REDAI1
!git pull --ff-only origin new-things
!python scripts/kaggle_bootstrap.py --install-deps
```

The installer downloads the official Linux archive from download.blender.org and places the executable at:

```
/kaggle/working/RED_AI_CORE/tools/blender-5.1.1-linux-x64/blender
```

To skip the Blender download in a bootstrap run, pass `--skip-blender-install`.

## Runtime behavior

- The Blender controller connects only to `127.0.0.1:9876`.
- When a Blender operation is requested, RED AI starts Blender with `--background` and loads `blender/communication/bridge_server.py`.
- Blender's Python API executes mesh cleanup, UV unwrap, material-node setup, PBR and reference-image texture assignment, baking, preview rendering, scene edits, and interchange export inside the Kaggle runtime.
- The Hunyuan3D model generation remains a separate GPU inference stage. Blender operations run in the Kaggle runtime and may use CPU unless a compatible Blender render device is explicitly configured.
- The Blender bridge is not exposed outside the Kaggle machine.

Launching the Studio does not generate a model. A model is generated only when the user presses a generation control in the Studio.

## Storage

The Blender installation is stored under the configured RED AI workspace, not in the Git checkout. Kaggle sessions are temporary; if a new session has an empty workspace, run the bootstrap again to reinstall Blender.
