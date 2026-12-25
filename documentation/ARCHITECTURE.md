# RED AI — System Architecture

## Modular Subsystem Map

```
RED-AI-CORE/
├── config/
│   ├── default_config.yaml        # Master configuration (env, paths, GPU, engines, Blender, UE)
│   └── __init__.py                # ConfigManager (env detection, overrides, YAML persistence)
├── core/
│   ├── core.py                    # RedAICore orchestrator & execute_command() router
│   ├── diagnostics.py             # Dependency, GPU, dataset & compatibility diagnostics
│   ├── exceptions.py              # Domain exceptions
│   ├── file_manager.py            # Path traversal containment, safe filenames, SHA256
│   ├── hardware.py                # PyTorch CUDA + nvidia-smi fallback + psutil + disk monitor
│   ├── logging_manager.py         # Rotating logs + JSONL event stream + UI ring buffer
│   ├── model_manager.py           # Lazy, staged exclusive GPU model slot manager
│   ├── recovery.py                # Automatic CUDA OOM cache clear & conservative retry
│   └── task_manager.py            # ThreadPool async/sync task queue with progress
├── intelligence/
│   ├── classifier.py              # Intent classification (text_to_3d, image_to_3d, geometry, materials, blender)
│   ├── extractor.py               # Style, archetype, material preset, and dimension parser
│   ├── context_manager.py         # Session context tracking active image/mesh/Blender objects
│   └── planner.py                 # UnderstandingEngine: model selection, execution plans, validation
├── engines/
│   ├── text_to_3d/pipeline.py     # Two-stage Text -> Image -> Hunyuan3D-2.1 + CPU parametric fallback
│   ├── image_to_3d/hunyuan_adapter.py  # Lazy Hunyuan3D-2.1 DiT flow-matching adapter
│   ├── geometry/processor.py      # Mesh inspection, repair, normals, box/xatlas UVs, decimation, export
│   └── texture/
│       ├── pbr_generator.py       # Tileable Albedo/Roughness/Metallic/Normal/AO generator + pygltflib GLB packer
│       └── engine.py              # Staged Hunyuan3D-Paint adapter + procedural PBR fallback
├── blender/
│   ├── validation/schema.py       # Strict action allowlist & destructive confirmation gates
│   ├── operations/intelligence.py # NL -> Blender 5.1 bpy instruction planner
│   ├── communication/
│   │   ├── bridge_server.py       # Blender 5.1 TCP server using bpy.app.timers main-thread queue
│   │   └── client.py              # Socket client
│   └── controller/manager.py      # BlenderController: executable detection, launch, batch execution, recovery
├── exports/                       # Standard interchange formats (GLB/FBX/OBJ/STL)
├── model_library/library_manager.py # SQLite + JSON sidecar asset catalog & export history
├── storage/recovery_manager.py    # Checkpoints, SHA256 ZIP backups, Zip-Slip-safe restore, Kaggle disk monitor
├── browser/
│   ├── server.py                  # FastAPI REST backend & static SPA host
│   ├── static/                    # Dark futuristic RED AI HTML/CSS/JS + offline GLB Canvas3D viewport
│   └── app.py                     # Gradio 5/6 Kaggle share launcher with all 10 tabs
├── red_ai/                        # Compatibility facade for legacy Stage 1 entry points
├── scripts/
│   ├── kaggle_setup.py            # Kaggle setup & Hunyuan3D-2.1 commit 82920d6 preparation
│   ├── health_check.py            # Complete system health CLI
│   ├── install_local.ps1          # Windows 11 local setup script
│   └── RED_AI_Kaggle_Runner.ipynb # Kaggle notebook using Kaggle Secrets (no embedded tokens)
└── tests/                         # Pytest unit and end-to-end integration test suite
```
