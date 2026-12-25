# Character Studio and AI Motion Integration

RED AI's Character & Motion Studio tab connects two optional upstream tools:

- Humanoit: browser-based character authoring for body/face shaping, hair, clothing, posing and export.
- kimodo.cpp: prompt-driven human/robot skeleton motion generation through a C++/GGML runtime.

They complement Hunyuan3D-2.1 and the existing RED AI animation engine.

## Intended workflow

1. Create or import character geometry with RED AI/Hunyuan3D.
2. Edit the character in Humanoit and save its editable .humanoit project. For retargeting, use **Pose → Rigging → Build rig → Export animation rig** to export a neutral, skinned GLB. The posed Rigged model export is suitable for static/current-pose use; the Animation rig export is the preferred retargeting input.
3. Generate motion with kimodo.cpp and download its `animation.glb` output from the motion gallery.
4. Upload the Humanoit Animation rig GLB and Kimodo skeleton-animation GLB in RED AI's Character & Motion Studio.
5. RED AI validates the character skin/joint references, imports Kimodo channels, applies exact-name and conservative humanoid alias mapping, and registers retargeted clips in its animation engine.
6. Use the existing Blender baking/export stage to bake the clip onto the target skinned mesh and produce the final animated GLB/FBX for Unreal Engine 5.8.

## Humanoit setup

Upstream: https://github.com/azakhary/humanoit

Humanoit requires Node.js 22.12 or newer. Clone the upstream repository yourself, then follow its local setup instructions. Its setup flow asks where to store character assets and presents publisher terms; complete that interactively after reviewing and accepting the terms. RED AI does not clone the repository, run setup, or download character packs.

Configure the existing repository path and editor URL in the Character & Motion Studio tab. The launcher is enabled only on a local workstation after it detects the repository, npm dependencies, .env.local, and supported Node version.

The original code is MIT-licensed, but third-party assets and packages can have separate terms. Review Humanoit's LICENSES.md and the terms for every asset used.

Default repository path: third_party/Humanoit

## kimodo.cpp setup

Upstream: https://github.com/localai-org/kimodo.cpp

The project is an Apache-2.0 C++/GGML port of NVIDIA Kimodo. Follow its README for C++23, CMake, Ninja, Go, GGML submodule and model setup. Configure the existing checkout and GGUF model directory in the Character & Motion Studio tab. RED AI checks for Go, the Go demo, a motion GGUF and tokenizer.gguf before enabling launch.

Default repository path: third_party/kimodo.cpp
Default model directory: third_party/kimodo.cpp/models

Hardware note: Kimodo's text encoder is large. The upstream README describes approximately 17 GB VRAM for a fully GPU-resident Python workflow. The C++ port supports CPU/Vulkan execution, but CPU mode still needs substantial system RAM and several GB of disk. An 8 GB workstation should not be assumed capable of running the complete model comfortably; use a suitably provisioned cloud runtime for heavy inference.

## Motion import and retargeting

The Kimodo importer reads the GLB 2.0 container and animation accessors directly. It validates buffer bounds, accessor dimensions, node references, keyframe ordering and supported interpolation. It currently supports LINEAR and STEP translation/rotation channels. CUBICSPLINE and sparse accessors fail closed rather than being silently misread.

The importer samples channels at the selected RED AI frame rate, preserves local quaternion rotations and root translation, and creates RED AI Skeleton/AnimationClip objects. The retargeter first uses the existing humanoid bone-map rules, then tries conservative aliases for common pelvis/hip, spine, collar/shoulder, elbow/wrist and leg naming conventions. It refuses to proceed when fewer than five joints can be mapped. This is a best-effort mapping foundation, not a universal retargeter: different proportions, joint orientations, rest poses, twist bones and unusual skeleton layouts may require a manually authored mapping profile and per-character calibration.

The resulting clip is registered in RED AI's animation engine. The Blender bridge now exposes a dedicated `bake_export_character_animation` action and `BlenderSocketClient.bake_export_character_animation(...)` client method. Supply the exact target armature object name, per-bone samples in RED AI's seven-value layout `[tx, ty, tz, qx, qy, qz, qw]`, frame rate, start frame, and a GLB or FBX output path. The bridge validates all track names and sample values, requires at least one mesh associated with the armature, creates and bakes a new pose action, and exports only that armature plus its associated skinned meshes (not unrelated scene objects). Blender quaternion order is converted from RED AI XYZW to Blender WXYZ. On export failure, the prior active action and scene timing are restored and any partial output is removed.

This provides the explicit baking/export operation, but it is not yet verified against actual Humanoit/Kimodo files or Unreal Engine 5.8. Blender version-specific exporter behavior, bone rest-pose calibration, root-motion conventions, material/texture fidelity and target-engine import settings still require final runtime validation.

## Important skeleton and licensing limitations

- kimodo.cpp currently exports a skeleton animation hierarchy without the skinned character mesh. Retarget it onto a Humanoit character rig before treating it as an animated character.
- Kimodo has several skeleton variants, including compact SOMA, SMPL-X and Unitree G1. The importer reads actual node counts and does not assume one fixed joint count.
- The compact SOMA native output is not the same as NVIDIA's expanded 77-joint presentation skeleton.
- The SMPL-X RP checkpoint is restricted to internal non-production research. Do not use it for commercial production. Review the exact model card and license before selecting any checkpoint.
- The C++ source license does not replace model-weight, text-encoder, dataset or third-party asset licenses.

## Runtime and network behavior

The launchers start only local web servers. They do not generate characters or motions automatically and do not run final project tests. Humanoit uses port 5848; kimodo.cpp uses port 8094.

On Kaggle, 127.0.0.1 refers to the remote notebook machine, not the user's Windows PC. A separately exposed or forwarded port is required to reach either service from an external browser. RED AI does not create public tunnels.

## Studio-to-Blender bake and export workflow

The Character & Motion Studio now exposes the complete handoff after retargeting:

1. Import a **skinned** Humanoit character GLB and a Kimodo skeleton-animation GLB.
2. Select the retarget FPS and run **Import & Retarget Motion**. RED AI registers the retargeted clip and retains its clip ID in the Studio session.
3. Open the corresponding character in Blender with its skinned mesh and armature present.
4. In **Blender — Bake & Export Retargeted Character**, enter the exact Blender armature object name and an output path visible to the Blender process.
5. Select GLB or FBX and the export FPS, then choose **Bake & Export Character Animation**. RED AI sends the registered per-bone transform samples to the Blender bridge; Blender keys the armature, bakes the pose action, and exports only the selected character armature and its associated skinned meshes.

The output extension is normalized to the selected format in Studio and validated again by the bridge. On a remote Kaggle runtime, the Blender process and RED AI Studio must share the same filesystem; use a path under /kaggle/working when both processes run there. A desktop Blender process cannot write to a Kaggle path, and a Kaggle Blender process cannot write directly to a user's desktop path.

The integration is implemented but deliberately not runtime-tested here. Final validation must confirm that the Humanoit bone names match the imported Blender armature, that the Blender bridge is connected, and that the exported GLB/FBX imports correctly into the target application. RED AI does not generate a character or motion automatically as part of this workflow.
