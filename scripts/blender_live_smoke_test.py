"""Live Blender smoke test for RED AI.

Run with Blender 5.1+:
  blender --background --python scripts/blender_live_smoke_test.py
This uses an isolated factory scene and a temporary directory; it does not open
or overwrite the user's project file.
"""
from __future__ import annotations
import json
import sys
import tempfile
import traceback
from pathlib import Path

def main() -> int:
    import bpy
    report = {
        "blender_version": ".".join(str(x) for x in bpy.app.version),
        "background": bool(bpy.app.background),
        "tests": {},
    }
    if not bpy.app.background:\n        report["status"] = "BLOCKED"\n        report["error"] = "Run this smoke test in a separate Blender --background process; it intentionally refuses to reset an interactive user scene."\n        print("RED_AI_BLENDER_SMOKE_RESULT")\n        print(json.dumps(report, indent=2))\n        return 3\n    if bpy.app.version < (5, 1, 0):
        report["status"] = "FAIL"
        report["error"] = "Blender 5.1 or newer is required."
        print(json.dumps(report, indent=2))
        return 2
    try:
        # Factory settings ensure the test never modifies a user's open scene.
        bpy.ops.wm.read_factory_settings(use_empty=True)
        with tempfile.TemporaryDirectory(prefix="red_ai_blender_smoke_") as tmp:
            glb = Path(tmp) / "RED_AI_Blender_Smoke.glb"
            bpy.ops.mesh.primitive_cube_add(size=2.0, location=(0, 0, 0))
            obj = bpy.context.object
            obj.name = "RED_AI_SmokeCube"
            obj.data.name = "RED_AI_SmokeCubeMesh"
            bpy.ops.object.select_all(action="DESELECT")
            obj.select_set(True)
            bpy.context.view_layer.objects.active = obj
            export_result = bpy.ops.export_scene.gltf(
                filepath=str(glb), export_format="GLB", use_selection=True
            )
            report["tests"]["glb_export_operator"] = "FINISHED" in export_result
            report["tests"]["glb_file_exists"] = glb.is_file() and glb.stat().st_size > 256
            if not report["tests"]["glb_file_exists"]:
                raise RuntimeError("Blender did not create a valid-sized GLB file.")
            bpy.ops.wm.read_factory_settings(use_empty=True)
            import_result = bpy.ops.import_scene.gltf(filepath=str(glb))
            imported_meshes = [o.name for o in bpy.context.scene.objects if o.type == "MESH"]
            report["tests"]["glb_import_operator"] = "FINISHED" in import_result
            report["tests"]["reimported_mesh_count"] = len(imported_meshes)
            report["tests"]["round_trip"] = len(imported_meshes) >= 1
            if not report["tests"]["round_trip"]:
                raise RuntimeError("GLB re-import completed without a mesh object.")
        report["status"] = "PASS"
        report["message"] = "Live Blender GLB export/import round-trip passed."
        print("RED_AI_BLENDER_SMOKE_RESULT")
        print(json.dumps(report, indent=2))
        return 0
    except Exception as exc:
        report["status"] = "FAIL"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
        print("RED_AI_BLENDER_SMOKE_RESULT")
        print(json.dumps(report, indent=2))
        return 1

if __name__ == "__main__":
    raise SystemExit(main())
