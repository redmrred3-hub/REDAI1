# Maker: image -> Hunyuan3D-2.1 shape -> Blender finishing

## Kaggle
Enable GPU and Internet, attach `mrredred/hunyuan3d-2-1`, `mrredred/blender-5-3-1`
and `a23dco/a23d-pbr-materials-sample`, set up the repo dependencies, then:

    !git clone -b maker https://github.com/redmrred3-hub/REDAI1
    %cd REDAI1
    !python -m maker.run --image /kaggle/input/YOUR/photo.png --textures /kaggle/input/YOUR/material_folder --rig --out /kaggle/working/out

`--mesh file.glb` skips generation. `--catalog` writes every operator of your Blender to `operators.json`.
`--steps steps.json` runs your own plan, e.g.

    [{"do": "cleanup"}, {"do": "op", "name": "object.shade_flat"}, {"do": "export", "formats": ["glb"]}]

## Status
Tested: the Blender steps on Blender 4.0.2 (CPU) with a test mesh.
Not tested: Blender 5.3.1, Kaggle, the Hunyuan step, your datasets.
Not built: AI planner (chooses steps from a request), humanoid rig, cloth, hair, skin.
Some operators need a UI area and will fail in background mode.
