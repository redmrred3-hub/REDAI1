"""Live Unreal Engine Editor GLB import smoke test.

Run this script inside the UE 5.8 Editor Python console or execute it with
the Editor's Python Script plugin. Set RED_AI_GLB_PATH to an existing RED AI
GLB file before running. Requires the GLTF/Interchange importer to be enabled.
"""
from __future__ import annotations
import json
import os
import traceback
import unreal

def main():
    source = os.environ.get("RED_AI_GLB_PATH", "").strip()
    destination = os.environ.get("RED_AI_UE_DEST", "/Game/RED_AI_SmokeTest")
    report_path = os.environ.get("RED_AI_UE_REPORT", "")
    report = {
        "engine_version": str(unreal.SystemLibrary.get_engine_version()),
        "source_glb": source,
        "destination": destination,
        "tests": {},
    }
    try:
        if not source or not os.path.isfile(source):
            raise FileNotFoundError(
                "Set RED_AI_GLB_PATH to an existing .glb file accessible to Unreal Editor."
            )
        if not source.lower().endswith(".glb"):
            raise ValueError("The smoke test expects a .glb file.")
        task = unreal.AssetImportTask()
        task.filename = source
        task.destination_path = destination
        task.automated = True
        task.replace_existing = False
        task.save = True
        unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([task])
        imported = list(task.imported_object_paths or [])
        existing = [
            path for path in imported
            if unreal.EditorAssetLibrary.does_asset_exist(path)
        ]
        report["tests"]["import_task_returned_assets"] = len(imported) > 0
        report["tests"]["imported_assets_exist"] = len(existing) > 0
        report["imported_object_paths"] = imported
        report["verified_assets"] = existing
        if not existing:
            raise RuntimeError(
                "No imported asset was verified. Check that UE's GLTF/Interchange "
                "importer is enabled and inspect the Output Log for importer errors."
            )
        report["status"] = "PASS"
        report["message"] = "Live Unreal Editor GLB import completed and assets were verified."
    except Exception as exc:
        report["status"] = "FAIL"
        report["error"] = "%s: %s" % (type(exc).__name__, exc)
        report["traceback"] = traceback.format_exc()
    rendered = json.dumps(report, indent=2)
    unreal.log("RED_AI_UNREAL_SMOKE_RESULT\n" + rendered)
    if report_path:
        with open(report_path, "w", encoding="utf-8") as stream:
            stream.write(rendered)
    if report["status"] != "PASS":
        raise RuntimeError(report.get("error", "Unreal smoke test failed."))
    return report

RESULT = main()
