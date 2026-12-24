# Maker: image -> Hunyuan3D-2.1 shape -> Blender 5.3.1 finishing

## Kaggle: test first (no GPU, no model file)
Internet on. Blender 5.3.1 is downloaded and checksum verified if none is found.

    !apt-get install -y -qq libxrender1 libxi6 libxkbcommon0 libsm6 libxfixes3 libxxf86vm1 libegl1
    !git clone -b maker https://github.com/redmrred3-hub/REDAI1 /kaggle/working/maker-test
    %cd /kaggle/working/maker-test
    !python -m maker.run --demo --humanoid --cape --skin --preview --out /kaggle/working/demo

## Full Blender window on a virtual screen
    !apt-get install -y -qq xvfb xauth x11-apps imagemagick
Then add `--gui`. A screenshot is saved as `window.png`. In a `--steps` file, an `"area"` such as
`"ShaderNodeTree"` or `"UV"` opens that editor for operators that need it.

## High-poly to low-poly bake
For a textured GLB from the Hunyuan web app or elsewhere:

    !python -m maker.run --mesh /kaggle/input/YOUR/model.glb --lowpoly 30000 --preview --out /kaggle/working/low

Bakes base color, roughness, metallic and normal maps at 2048 px. Retopology is automatic decimation,
so check joints by hand before animating.

## From a photo (GPU)
Run `scripts/kaggle_setup.py` first and attach a dataset containing `hunyuan3d-dit-v2-1/model.fp16.ckpt`.

    !python -m maker.run --image /kaggle/input/YOUR/photo.png --out /kaggle/working/out

Add `--humanoid --cape` only for an upright A or T pose character. `--textures FOLDER` applies PBR maps.

## Status
Tested on the official Blender 5.3.1 Linux build (CPU) with test meshes: cleanup, UV, materials,
AO bake, spine and humanoid rigs, walk, cape cloth, export (GLB re-import checked), render, window mode.
Not tested: Kaggle, Hunyuan generation, your datasets, the Blender auto-download.
Not built: AI planner, hair, face rig, photo-real skin textures.
Skin pore bump shows in Blender renders but is not stored in GLB or FBX.
