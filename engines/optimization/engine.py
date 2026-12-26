"""Stage 5b: deterministic mesh optimization and export preparation.

This module is CPU-first and deliberately avoids pretending that optional native
meshoptimizer bindings are installed. If a decimator is unavailable, the report
records that optimization was skipped instead of corrupting topology.
"""
from __future__ import annotations

import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import trimesh

from core.exceptions import ValidationError

log = logging.getLogger("red_ai.optimization")


class MeshOptimizationEngine:
    """Validate, repair, optionally decimate, and export a mesh with a report."""

    SUPPORTED_FORMATS = {"glb", "gltf", "obj", "ply", "stl"}

    def __init__(self, core: Any):
        self.core = core

    @staticmethod
    def _mesh_stats(mesh: trimesh.Trimesh) -> Dict[str, Any]:
        bounds = np.asarray(mesh.bounds, dtype=float)
        extents = (bounds[1] - bounds[0]).tolist() if bounds.shape == (2, 3) else [0.0, 0.0, 0.0]
        return {
            "vertices": int(len(mesh.vertices)),
            "faces": int(len(mesh.faces)),
            "watertight": bool(mesh.is_watertight),
            "bounds": bounds.tolist() if bounds.shape == (2, 3) else None,
            "extents": [round(float(v), 6) for v in extents],
            "surface_area": round(float(mesh.area), 6) if np.isfinite(mesh.area) else None,
        }

    def optimize(
        self,
        mesh_path: str | Path,
        output_path: Optional[str | Path] = None,
        target_faces: Optional[int] = None,
        generate_uvs: bool = True,
        repair: bool = True,
        remove_unreferenced: bool = True,
        file_type: Optional[str] = None,
    ) -> Dict[str, Any]:
        src = Path(mesh_path).expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Mesh does not exist: {src}")
        fmt = str(file_type or (Path(output_path).suffix.lstrip(".") if output_path else (src.suffix.lstrip(".") or "glb"))).lower()
        if fmt not in self.SUPPORTED_FORMATS:
            raise ValidationError(f"Unsupported optimization export format: {fmt}", code="UNSUPPORTED_FORMAT")

        mesh = self.core.geometry.load_mesh(src)
        if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
            raise ValidationError("Input does not contain a non-empty triangle mesh.", code="INVALID_MESH")
        before = self._mesh_stats(mesh)
        warnings: list[str] = []
        mesh = mesh.copy()

        if repair:
            mesh.remove_infinite_values()
            mesh.update_faces(mesh.nondegenerate_faces())
            if remove_unreferenced:
                mesh.remove_unreferenced_vertices()
            try:
                trimesh.repair.fix_normals(mesh, multibody=True)
            except TypeError:
                trimesh.repair.fix_normals(mesh)
            except Exception as exc:
                warnings.append(f"Normal repair skipped: {exc}")

        decimation = {"requested": target_faces is not None, "applied": False, "reason": None}
        if target_faces is not None:
            target = int(target_faces)
            if target < 4:
                raise ValidationError("target_faces must be at least 4.", code="INVALID_TARGET_FACES")
            if target < len(mesh.faces):
                decimation_error = None
                try:
                    import pymeshlab
                    mesh_set = pymeshlab.MeshSet()
                    mesh_set.add_mesh(
                        pymeshlab.Mesh(
                            vertex_matrix=np.asarray(mesh.vertices, dtype=np.float64),
                            face_matrix=np.asarray(mesh.faces, dtype=np.int32),
                        )
                    )
                    mesh_set.apply_filter(
                        "meshing_decimation_quadric_edge_collapse",
                        targetfacenum=target,
                        preserveboundary=True,
                        preservenormal=True,
                        preservetopology=True,
                        autoclean=True,
                    )
                    reduced = mesh_set.current_mesh()
                    if reduced.face_number() >= 4:
                        mesh = trimesh.Trimesh(
                            vertices=reduced.vertex_matrix(),
                            faces=reduced.face_matrix(),
                            process=False,
                        )
                        decimation["applied"] = True
                except Exception as exc:
                    decimation_error = f"PyMeshLab decimation unavailable: {type(exc).__name__}: {exc}"

                if not decimation["applied"]:
                    decimator = getattr(mesh, "simplify_quadric_decimation", None)
                    if decimator is not None:
                        try:
                            simplified = decimator(face_count=target)
                            if simplified is not None and len(simplified.faces) >= 4:
                                mesh = simplified
                                decimation["applied"] = True
                        except Exception as exc:
                            decimation_error = f"Trimesh quadric decimation unavailable: {type(exc).__name__}: {exc}"
                    if not decimation["applied"]:
                        decimation["reason"] = decimation_error or "No supported quadric decimator is installed; original topology retained."
                if decimation["reason"]:
                    warnings.append(decimation["reason"])
            else:
                decimation["reason"] = "Requested target is not below the current face count."

        if generate_uvs and getattr(getattr(mesh, "visual", None), "uv", None) is None:
            try:
                mesh = self.core.geometry.generate_uvs(mesh)
            except Exception as exc:
                warnings.append(f"UV generation failed: {type(exc).__name__}: {exc}")

        mesh.remove_unreferenced_vertices()
        after = self._mesh_stats(mesh)
        if after["faces"] < 4 or after["vertices"] < 4:
            raise ValidationError("Optimization produced an invalid mesh.", code="OPTIMIZATION_INVALID_OUTPUT")

        if output_path is None:
            out_dir = self.core.config.path("output_dir") / "optimized"
            out_dir.mkdir(parents=True, exist_ok=True)
            dst = out_dir / f"{src.stem}_optimized.{fmt}"
        else:
            dst = Path(output_path).expanduser().resolve()
            if dst.suffix.lower() != f".{fmt}":
                dst = dst.with_suffix(f".{fmt}")
            dst.parent.mkdir(parents=True, exist_ok=True)

        mesh.export(str(dst), file_type=fmt)
        if not dst.is_file() or dst.stat().st_size < 128:
            raise ValidationError("Optimized mesh export failed.", code="OPTIMIZATION_EXPORT_FAILED")

        meshoptimizer_report = {
            "available": False,
            "applied": False,
            "tool": None,
            "reason": "Native gltfpack executable was not found; RED AI's CPU geometry path was retained.",
        }
        if fmt in {"glb", "gltf"}:
            configured_tool = str(self.core.config.get("external.meshoptimizer.gltfpack_path", "") or "").strip()
            tool = configured_tool if configured_tool and Path(configured_tool).is_file() else shutil.which("gltfpack")
            if tool:
                meshoptimizer_report.update({"available": True, "tool": str(tool), "reason": None})
                optimized_tmp = dst.with_name(f"{dst.stem}.meshoptimizer.tmp{dst.suffix}")
                try:
                    completed = subprocess.run(
                        [str(tool), "-i", str(dst), "-o", str(optimized_tmp)],
                        capture_output=True, text=True, timeout=180, check=False,
                    )
                    if completed.returncode == 0 and optimized_tmp.is_file() and optimized_tmp.stat().st_size >= 128:
                        optimized_tmp.replace(dst)
                        meshoptimizer_report.update({"applied": True, "reason": None})
                    else:
                        meshoptimizer_report["reason"] = (
                            (completed.stderr or completed.stdout or "gltfpack did not produce a valid output.")[-1200:]
                        )
                except Exception as exc:
                    meshoptimizer_report["reason"] = f"{type(exc).__name__}: {exc}"
                finally:
                    if optimized_tmp.exists():
                        optimized_tmp.unlink()

        reduction = 0.0 if before["faces"] == 0 else round(
            (1.0 - after["faces"] / before["faces"]) * 100.0, 2
        )
        report = {
            "engine": "RED-AI-Mesh-Optimization",
            "source": str(src),
            "output": str(dst),
            "format": fmt,
            "before": before,
            "after": after,
            "face_reduction_percent": reduction,
            "decimation": decimation,
            "meshoptimizer": meshoptimizer_report,
            "uvs_present": getattr(getattr(mesh, "visual", None), "uv", None) is not None,
            "warnings": warnings,
        }
        report_path = dst.with_suffix(dst.suffix + ".optimization.json")
        import json
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        report["report_path"] = str(report_path)
        return report
