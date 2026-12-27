# RED AI — Optimization and completion plan

Working plan for RED AI: generation speed and quality on Hunyuan3D-2.1, a reliable Blender bridge on Kaggle, clean exports, and UI cleanup. Character creation, humanoid features, motion generation and Kimodo.cpp are out of scope. Status: plan — nothing in this document has been implemented or measured yet.

## Pipeline at a glance

1. Input image — normalize, mask, pad
2. Shape DiT — measure first
3. Mesh decode — octree dial, cleanup
4. PBR paint — the memory wall
5. Blender — must round-trip
6. Export — model + textures

## Scope

### Keep and finish

- Image-to-3D and Text-to-3D (text runs a text-to-image step first, then the same pipeline)
- Terrain Studio as a 3D creation tool
- Model Library and saved generations
- Blender as the connected 3D processing system
- GLB, FBX, OBJ and STL exports with their texture files

### Remove from product and UI

- Character creation
- Humanoid / rigging features
- Character-motion generation and Kimodo.cpp
- Any sidebar tab, button, config or model download that only serves them

Removing the entry points and dead code also shortens startup and stops those paths from throwing errors in the Studio.

## Speed and memory

### Measure first

Before changing any setting, generate a fixed set of test images in the Studio and log each stage separately: cold load, warm load, shape time, paint time, Blender time, export time, and peak GPU memory per stage, plus the Kaggle GPU type. Record them for real runs — nothing in this plan assumes a number, so the baseline table is filled from the first run.

### The first wall is memory, not compute

Tencent's Hunyuan3D-2.1 documentation states 10 GB VRAM for shape generation, 21 GB for texture generation and 29 GB for both together. Kaggle's free GPU is typically a T4 pair at about 16 GB each (around 15 GiB usable). The default combined pipeline therefore can't sit on one card, and the texture stage at default settings is over a single card's budget too.

| Documented stage | VRAM |
| --- | --- |
| Shape stage | 10 GB |
| Texture stage | 21 GB |
| Shape + texture | 29 GB |

So the order is: fit the pipeline on the GPU you actually have (release the shape model before paint, turn on `--low_vram_mode` only when needed — it costs speed — or split stages across the two T4s), then reduce work per request, then speed up the kernels.

### Levers, in the order to try them

| Lever | What changes | Quality risk | How to confirm |
| --- | --- | --- | --- |
| Load once, stay warm | Load shape and paint pipelines when the service starts, not per request; run one small warm-up generation. Keep them in the app's session state across UI reruns. | None | Second generation time vs first; no reload log lines between attempts |
| Stage the GPUs | Free the shape pipeline's memory (move to CPU / delete, clear cache) before paint starts. On T4 x2 consider pinning one stage to each GPU. | Low-VRAM mode may change tile or offload behaviour — compare output | Peak VRAM per stage; a full shape-to-texture run completes without OOM |
| Shape settings | Inference steps, guidance scale and octree resolution in the shape pipeline. Octree resolution is the main speed/detail dial: offer Fast / Balanced / Detailed presets. | Fewer steps and lower octree soften silhouette and fine parts | Side-by-side renders of the same 5 test inputs at each preset |
| Texture cost | Paint config exposes `max_num_view` (default 6) and `resolution` (default 512). Fewer views and smaller resolution for drafts; more views and larger resolution for finals. | Fewer views causes stretched back faces and seams | Texture time per preset; inspect the back and underside of the mesh |
| Faster kernels | Flash attention / xformers where the installed stack supports it, fp16 on T4, `torch.compile` on the DiT. Confirm the exact flag names in the installed Hunyuan3D code — the README does not list them. | Low if outputs are compared numerically | Same seed and image: output geometry and texture match closely, time drops |
| TensorRT | Convert the shape DiT only after the above is stable; engine build is per GPU model, so bake it at session start or cache it. | Parity risk; needs validation | Baseline vs engine output on the test set |
| Cache repeats | Hash input image + settings; return the stored model instead of regenerating. Reuse for Model Library entries and terrain tiles. | None | Repeat request returns instantly |
| Session prep | Keep model weights and the Blender archive in a Kaggle Dataset and mount them, instead of downloading each session. Keep a persistent cache path. | None | Cold start reaches first generation with no download step |

Kaggle context: GPU sessions run about 9 hours, the GPU quota is about 30 hours per week, and `/kaggle/working` holds about 20 GB. Long-lived services should not depend on one session staying alive — a fresh session must come back up with a single action.

## Realism and detail

### Input handling

- Accept PNG with transparency, JPG, WEBP; strip background when it is a busy photo (a toggle), keep alpha when the user made a cutout.
- Pad to a square instead of stretching; centre the subject and fill a sensible part of the frame; reject tiny or very blurry images with a clear message.
- For Text-to-3D, use a clean product- or object-style prompt template and show the generated reference image before shape generation.

### Shape and surface

- Raise octree resolution for the Detailed preset; let the user see triangle count and preview from four angles.
- Always pass the mesh through Blender cleanup: merge by distance, remove loose geometry, recalculate normals, fill small holes, optional smooth and decimate to a sensible triangle budget.
- Keep thin and overhang parts from collapsing by preferring a higher octree over heavy post-smoothing.

### Textures and materials

- Use the Hunyuan3D paint stage for image-based texturing, then give the mesh a real PBR material in Blender: base colour, metallic, roughness and normal where they exist, wired to Principled BSDF so glTF exports keep them.
- Offer 1K for drafts and 2K for finals; unwrap with a consistent texel density so texture is not stretched on large flat faces.
- Bake in Blender where the paint output is fragmented: bake base colour and roughness into the final UV layout, check seams on the back, top and underside.
- A preview render under neutral studio lighting is part of every result card, so the user judges texture quality before download.

Real-ESRGAN upscaling in the paint pipeline is optional and needs its checkpoint; Tencent provides the RealESRGAN_x4plus checkpoint path in the docs — confirm it is present before relying on it.

## Blender connection

Being installed is not the same as being connected. RED AI's backend should hand every generated mesh to a Blender job, get a status back, and receive the finished files. On Kaggle the simplest reliable shape is a separate job folder per request that the headless runner picks up and reports on.

Flow: RED AI Studio backend (writes job JSON) → job folder (`input.glb`, `job.json`, `status.json`) → headless Blender 5.1.1 (`blender -b -P pipeline.py`).

### Inside each Blender job

- Import the generated model, run cleanup, unwrap UVs, apply or bake the PBR material, bake textures, render a preview, then export in the requested formats.
- Write a manifest: every output file name, size, triangle count, texture list, and status (done / failed with the error tail).

### Reliability rules for Kaggle

- Ship a pinned Blender build as an archive in a Kaggle Dataset and call its binary by absolute path — do not install or re-download per session, and do not rely on `bpy` pip modules. Hunyuan3D's paint step defaults to converting OBJ to GLB with `bpy` 4.0; let our Blender 5.1.1 do that conversion instead.
- Run Blender headless as a subprocess per job with a hard timeout, kill and stderr capture. Use Cycles for baking and renders; don't depend on a GPU display context for EEVEE.
- One job directory under `/kaggle/working`, cleaned after the files are copied to the app's result store; watch the ~20 GB disk.
- A health check in Studio: Blender version plus a test cube round-trip, with the result shown on the Status panel. If Blender is missing, the UI says so plainly instead of hanging.
- Every stage reports back to Studio: queued, shaping, painting, Blender, exporting, done or failed with a readable reason.

## Exports

| Format | What the bundle contains | Notes |
| --- | --- | --- |
| GLB | One file, PBR textures embedded | Primary format; check it opens in a viewer and in Blender |
| FBX | Mesh with embedded textures, path mode copy | Confirm materials survive the re-import |
| OBJ | OBJ + MTL + texture files, zipped | Relative texture paths inside the zip |
| STL | Geometry only | Say in the UI that STL carries no colour or texture |

- One download button per result: a zip holding the model, its texture files, the preview image and a short manifest. Sanitize the file name from the prompt or image name.
- Validation before offering the download: re-import each exported file in Blender, confirm triangle count, check every referenced texture exists and no material is black or missing, and check scale and up-axis (Blender Z-up, glTF Y-up — the exporters handle it).

## Interface

- Main navigation: Create (Image-to-3D, Text-to-3D), Terrain, Model Library, Processing, Exports. Everything else leaves the sidebar.
- Each generation shows its live stage and a cancel button; failures show the stage, a plain reason and a retry, not a traceback.
- Fix the remaining UI errors by going through every control once in the Studio and logging what breaks — the missing material callback and Terrain Studio syntax errors were symptoms of untested paths.
- Result view: turntable preview, triangle count, texture size, the formats available, then download.

## Order of work

1. **Baseline run** — fixed test set of five varied inputs; record per-stage time and peak memory on the actual Kaggle GPU. This is the reference every later change is judged against.
2. **Fit the GPU and load once** — pipelines loaded at start, shape memory released before paint, low-VRAM or two-GPU layout chosen from the baseline numbers; a full run finishes without OOM.
3. **Speed levers and presets** — steps, octree, texture views and resolution become Fast / Balanced / Detailed presets; kernel acceleration and TensorRT if the stack allows; result cache on.
4. **Blender bridge** — headless worker, job folders, timeout and manifest, health check in Studio, cleanup + UV + PBR + bake + preview render + export, finished model returned to Studio.
5. **Quality pass** — input normalization, cleaner meshes, 2K texture option, baked PBR materials, preview renders, validated export bundles.
6. **UI cleanup and manual verification** — excluded features removed, navigation organized, every control exercised, and the verification checks below run by hand in the Studio.

## Manual verification in the Studio

| Check | How | Pass looks like |
| --- | --- | --- |
| Cold start | Open the notebook, start the app, generate one model | No missing weights or Blender errors; first model arrives |
| Warm speed | Generate two more from the same test set | Faster than baseline, stage timings logged, no reload between runs |
| Realistic shape | Five varied inputs at Detailed preset | Silhouette matches, no holes or melted thin parts, clean surface |
| Texture quality | Inspect front, back, top, underside of each result | Sharp texture, no stretched seams on the back, materials look like the object |
| Text-to-3D | One prompt from blank to download | Reference image shown, model generated, download works |
| Terrain | Generate a terrain and export it | No syntax or UI errors, mesh exports with textures |
| Blender round trip | Run each processing action and the health check | Status returns to Studio, finished mesh comes back, preview rendered |
| Exports | Open GLB, FBX, OBJ zip and STL in another app | All textures present, no black materials, right scale and orientation |
| Failure paths | Stop Blender / give a bad image | Clear message and retry, no frozen page or traceback |
| Excluded features | Look through the whole UI and sidebar | No character, humanoid or motion entry points |

## Sources for the figures cited

- Hunyuan3D-2.1 documentation: 10 GB shape, 21 GB texture, 29 GB combined VRAM; CPython 3.10 and PyTorch 2.5.1+cu124 tested; paint config defaults `max_num_view` 6, `resolution` 512; `bpy` 4.0 for its OBJ-to-GLB step.
- Kaggle notebook documentation: T4 x2, ~9 h GPU session, 30 h/week GPU quota, ~20 GB working disk.
- Blender 5.1.1 on Kaggle: from the project's own setup.

Speed and quality targets are left to measure from the baseline run. No code was changed for this plan.
