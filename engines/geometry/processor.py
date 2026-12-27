"""Stage 5: 3D Mesh Inspection, Validation, Cleanup, UV Generation, Optimization, and Export."""
from __future__ import annotations

import os

import logging
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import trimesh

from core.exceptions import ValidationError

log = logging.getLogger("red_ai.geometry")


def validate_export_file(path: Path | str) -> Dict[str, Any]:
    """Validate an exported 3D file: exists, non-empty, and parseable geometry."""
    out = Path(path)
    fmt = out.suffix.lower().lstrip(".")
    result: Dict[str, Any] = {
        "path": str(out),
        "format": fmt,
        "valid": False,
        "size_bytes": out.stat().st_size if out.is_file() else 0,
        "vertices": 0,
        "faces": 0,
        "reason": None,
    }
    if not out.is_file():
        result["reason"] = "File does not exist"
        return result
    if result["size_bytes"] <= 0:
        result["reason"] = "File is empty"
        return result
    try:
        if fmt in {"glb", "gltf", "obj", "ply", "stl"}:
            loaded = trimesh.load(str(out), force="mesh")
            if isinstance(loaded, trimesh.Scene):
                geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
                if not geoms:
                    result["reason"] = "No triangle geometry found"
                    return result
                loaded = geoms[0] if len(geoms) == 1 else trimesh.util.concatenate(geoms)
            if not isinstance(loaded, trimesh.Trimesh) or len(loaded.vertices) == 0 or len(loaded.faces) == 0:
                result["reason"] = "Parsed geometry has no vertices or faces"
                return result
            result["vertices"] = int(len(loaded.vertices))
            result["faces"] = int(len(loaded.faces))
            result["valid"] = True
        elif fmt == "fbx":
            head = out.read_bytes()[:128]
            if head.startswith(b"Kaydara FBX Binary") or b"FBXHeaderExtension" in head or head.startswith(b"; FBX"):
                result["valid"] = True
            else:
                result["reason"] = "Missing FBX header signature"
        else:
            result["reason"] = f"Unsupported validation format '{fmt}'"
    except Exception as exc:
        result["reason"] = f"{type(exc).__name__}: {exc}"
    return result


def _unique_export_stem(output_dir: Path, requested_stem: str, formats: List[str]) -> str:
    """Choose a stem unused by all requested geometry formats and sidecars."""
    candidate = requested_stem
    suffix = 2
    normalized = {str(fmt).lower().lstrip(".") for fmt in formats}
    while any((output_dir / f"{candidate}.{fmt}").exists() for fmt in normalized) or any(output_dir.glob(f"{candidate}_*")):
        candidate = f"{requested_stem}_{suffix}"
        suffix += 1
    return candidate


class MeshProcessingEngine:
    """Validates, repairs, UV-unwraps, decimates, and exports 3D meshes."""

    SUPPORTED_FORMATS = {"glb", "gltf", "obj", "ply", "stl", "fbx"}

    def __init__(self, core: Any):
        self.core = core

    @staticmethod
    def load_mesh(mesh_path: Path | str) -> trimesh.Trimesh:
        path = Path(mesh_path)
        if not path.is_file():
            raise FileNotFoundError(f"Mesh file not found: {path}")
        loaded = trimesh.load(str(path), force="mesh")
        if isinstance(loaded, trimesh.Scene):
            geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh)]
            if not geoms:
                raise ValidationError(f"Scene contains no triangle geometry: {path}", code="EMPTY_MESH")
            loaded = trimesh.util.concatenate(geoms)
        if not isinstance(loaded, trimesh.Trimesh):
            raise ValidationError(f"Unsupported loaded mesh type: {type(loaded).__name__}", code="INVALID_MESH")
        if len(loaded.vertices) == 0 or len(loaded.faces) == 0:
            raise ValidationError(f"Mesh has zero vertices or faces: {path}", code="EMPTY_MESH")
        return loaded

    def inspect(self, mesh_or_path: trimesh.Trimesh | Path | str, fast: bool = False) -> Dict[str, Any]:
        mesh = self.load_mesh(mesh_or_path) if not isinstance(mesh_or_path, trimesh.Trimesh) else mesh_or_path
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        has_nan = bool(np.isnan(verts).any() or np.isinf(verts).any())

        areas = np.asarray(mesh.area_faces, dtype=np.float64) if len(faces) else np.array([])
        degenerate_faces = int(np.sum(areas <= 1e-12)) if len(areas) else 0

        bounds = mesh.bounds.tolist() if mesh.bounds is not None else [[0, 0, 0], [0, 0, 0]]
        extents = mesh.extents.tolist() if mesh.extents is not None else [0.0, 0.0, 0.0]

        has_uvs = bool(
            getattr(mesh, "visual", None) is not None
            and getattr(mesh.visual, "uv", None) is not None
            and len(mesh.visual.uv) == len(verts)
        )
        has_vertex_normals = bool(getattr(mesh, "vertex_normals", None) is not None and len(mesh.vertex_normals) == len(verts))

        heavy_mesh = fast or len(faces) > 60000
        if heavy_mesh:
            components = 1
            is_watertight = False
            winding_ok = True
            euler_num = None
            volume = None
        else:
            try:
                components = len(self._face_components(mesh))
            except Exception:
                components = 1
            is_watertight = bool(mesh.is_watertight)
            winding_ok = bool(mesh.is_winding_consistent)
            euler_num = int(mesh.euler_number) if not has_nan else None
            volume = round(float(mesh.volume), 5) if is_watertight and not has_nan else None

        issues: List[str] = []
        warnings: List[str] = []
        min_faces = int(self.core.config.get("geometry.min_faces_valid", 4))

        if len(faces) < min_faces:
            issues.append(f"Mesh has too few faces ({len(faces)} < {min_faces}).")
        if has_nan:
            issues.append("Mesh contains NaN or Inf vertex coordinates.")
        if degenerate_faces > 0:
            warnings.append(f"Mesh has {degenerate_faces} zero-area/degenerate faces.")
        if not heavy_mesh and not is_watertight:
            warnings.append("Mesh is not watertight (open boundary edges detected).")
        if not heavy_mesh and not winding_ok:
            warnings.append("Mesh face winding / normal orientation is inconsistent.")
        if not has_uvs:
            warnings.append("Mesh has no UV coordinates yet.")
        if components > 12:
            warnings.append(f"Mesh has {components} disconnected components (possible floaters).")

        return {
            "vertices": int(len(verts)),
            "faces": int(len(faces)),
            "triangles": int(len(faces)),
            "bounds_min": [round(float(x), 4) for x in bounds[0]],
            "bounds_max": [round(float(x), 4) for x in bounds[1]],
            "extents_m": [round(float(x), 4) for x in extents],
            "surface_area": round(float(mesh.area), 5) if not has_nan else 0.0,
            "volume": volume,
            "is_watertight": is_watertight,
            "is_winding_consistent": winding_ok,
            "euler_number": euler_num,
            "degenerate_faces": degenerate_faces,
            "disconnected_components": int(components),
            "has_uvs": has_uvs,
            "has_normals": has_vertex_normals,
            "has_nan_or_inf": has_nan,
            "valid_geometry": len(issues) == 0,
            "production_ready": len(issues) == 0 and has_uvs and winding_ok and degenerate_faces == 0,
            "issues": issues,
            "warnings": warnings,
        }

    @staticmethod
    def _face_components(mesh: trimesh.Trimesh) -> List[np.ndarray]:
        """Face indices of each connected piece.

        Vertices are welded by position first, so UV seams do not count as separate
        pieces. Unlike mesh.split(), no submeshes (or texture copies) are built.
        """
        verts = np.nan_to_num(np.asarray(mesh.vertices, dtype=np.float64))
        faces = np.asarray(mesh.faces, dtype=np.int64)
        tolerance = max(float(np.ptp(verts, axis=0).max()) * 1e-6, 1e-12)
        _, welded = np.unique(np.round(verts / tolerance).astype(np.int64), axis=0, return_inverse=True)
        adjacency = trimesh.graph.face_adjacency(faces=welded.reshape(-1)[faces])
        return list(trimesh.graph.connected_components(adjacency, nodes=np.arange(len(faces)), min_len=1))

    @staticmethod
    def _remove_floaters(mesh: trimesh.Trimesh, min_face_ratio: float = 0.005) -> trimesh.Trimesh:
        try:
            parts = MeshProcessingEngine._face_components(mesh)
        except Exception:
            return mesh
        if len(parts) <= 1:
            return mesh
        largest = max(range(len(parts)), key=lambda i: len(parts[i]))
        keep = np.zeros(len(mesh.faces), dtype=bool)
        for i, part in enumerate(parts):
            if len(part) / len(mesh.faces) >= min_face_ratio or i == largest:
                keep[part] = True
        if keep.all():
            return mesh
        out = mesh.copy()
        out.update_faces(keep)
        out.remove_unreferenced_vertices()
        return out

    @staticmethod
    def generate_uvs(mesh: trimesh.Trimesh, allow_xatlas: bool = True) -> trimesh.Trimesh:
        """Generate clean per-face triplanar/box-projected UVs (or xatlas charts if allowed & <= 45k faces)."""
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        if len(verts) == 0 or len(faces) == 0:
            return mesh

        # Use xatlas only when explicitly allowed and face count <= 45k; otherwise fast NumPy box projection runs in <0.2s
        # xatlas segfaults on single-core machines, which try/except cannot catch
        if allow_xatlas and len(faces) <= 45000 and (os.cpu_count() or 1) > 1:
            try:
                import xatlas

                vmapping, indices, uvs = xatlas.parametrize(verts.astype(np.float32), faces.astype(np.uint32))
                unwrapped = trimesh.Trimesh(vertices=verts[vmapping], faces=indices, process=False)
                unwrapped.visual = trimesh.visual.TextureVisuals(uv=np.clip(uvs, 0.0, 1.0))
                return unwrapped
            except Exception:
                pass

        # Deterministic triplanar/box UV projection per face (unwelds per-triangle for clean zero-seam stretching)
        tri_verts = verts[faces]  # (F, 3, 3)
        face_normals = np.asarray(mesh.face_normals, dtype=np.float64)
        if len(face_normals) != len(faces):
            trimesh.repair.fix_normals(mesh)
            face_normals = np.asarray(mesh.face_normals, dtype=np.float64)

        bmin = verts.min(axis=0)
        bspan = np.maximum(verts.max(axis=0) - bmin, 1e-6)
        norm_verts = (tri_verts - bmin) / bspan  # (F, 3, 3) in [0, 1]

        abs_n = np.abs(face_normals)
        dom_axis = np.argmax(abs_n, axis=1)  # 0=X, 1=Y, 2=Z

        uvs = np.zeros((len(faces), 3, 2), dtype=np.float32)
        mask_x = dom_axis == 0
        mask_y = dom_axis == 1
        mask_z = dom_axis == 2

        uvs[mask_x, :, 0] = norm_verts[mask_x, :, 1]
        uvs[mask_x, :, 1] = norm_verts[mask_x, :, 2]
        uvs[mask_y, :, 0] = norm_verts[mask_y, :, 0]
        uvs[mask_y, :, 1] = norm_verts[mask_y, :, 2]
        uvs[mask_z, :, 0] = norm_verts[mask_z, :, 0]
        uvs[mask_z, :, 1] = norm_verts[mask_z, :, 1]

        flat_verts = tri_verts.reshape(-1, 3)
        flat_faces = np.arange(len(flat_verts), dtype=np.int64).reshape(-1, 3)
        flat_uvs = np.clip(uvs.reshape(-1, 2), 0.0, 1.0)

        out = trimesh.Trimesh(vertices=flat_verts, faces=flat_faces, process=False)
        out.visual = trimesh.visual.TextureVisuals(uv=flat_uvs)
        return out

    @staticmethod
    def center_and_ground(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
        """Center mesh horizontally on X/Y origin and rest its bottom bounding box on Z=0."""
        out = mesh.copy()
        bounds = out.bounds
        if bounds is None:
            return out
        cx = 0.5 * (bounds[0][0] + bounds[1][0])
        cy = 0.5 * (bounds[0][1] + bounds[1][1])
        cz = bounds[0][2]
        out.apply_translation((-cx, -cy, -cz))
        return out

    @staticmethod
    def bake_vertex_ao_and_curvature(mesh: trimesh.Trimesh) -> Dict[str, np.ndarray]:
        """Compute fast geometric Ambient Occlusion [0.18..1.0] and signed Edge Curvature [-1..1] per vertex."""
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        n_verts = len(verts)
        if n_verts == 0:
            return {"vertex_ao": np.zeros(0, dtype=np.float32), "vertex_curvature": np.zeros(0, dtype=np.float32)}

        normals = np.asarray(mesh.vertex_normals, dtype=np.float64)
        if len(normals) != n_verts:
            normals = np.zeros_like(verts)
            normals[:, 2] = 1.0
        norms = normals / np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-8)

        ao = np.ones(n_verts, dtype=np.float64)
        curvature = np.zeros(n_verts, dtype=np.float64)

        bspan = np.linalg.norm(mesh.extents) if mesh.extents is not None else 1.0
        radius = max(0.05, float(bspan) * 0.16)

        try:
            from scipy.spatial import cKDTree

            # Downsample query set on ultra-dense meshes while preserving speed
            sample_idx = np.arange(n_verts) if n_verts <= 25000 else np.linspace(0, n_verts - 1, 25000, dtype=np.int64)
            tree = cKDTree(verts[sample_idx])
            k = min(14, len(sample_idx))
            dists, idxs = tree.query(verts, k=k)
            if k > 1:
                nbrs = verts[sample_idx[idxs[:, 1:]]]  # (N, k-1, 3)
                nbr_norms = norms[sample_idx[idxs[:, 1:]]]  # (N, k-1, 3)
                delta = nbrs - verts[:, None, :]
                dist_n = np.maximum(dists[:, 1:], 1e-6)
                dir_n = delta / dist_n[:, :, None]

                # Positive projection onto vertex normal -> geometry above local tangent plane -> occlusion
                proj = np.sum(dir_n * norms[:, None, :], axis=2)
                in_range = (dist_n < radius).astype(np.float64)
                falloff = np.exp(-dist_n / max(1e-4, radius * 0.45))
                occ = np.mean(np.clip(proj, 0.0, 1.0) * falloff * in_range, axis=1)
                ao = np.clip(1.0 - occ * 2.15, 0.18, 1.0)

                # Signed curvature: convex ridges stick out relative to neighbors (proj < 0) + normal variance
                dot_nn = np.sum(nbr_norms * norms[:, None, :], axis=2)
                ang_var = np.mean(np.clip(1.0 - dot_nn, 0.0, 1.0), axis=1)
                convex_sign = -np.sign(np.mean(proj, axis=1))
                curvature = np.clip(ang_var * 2.8 * np.where(convex_sign == 0, 1.0, convex_sign), -1.0, 1.0)
        except Exception:
            # Ground-contact gradient fallback when scipy is absent
            z_min = float(verts[:, 2].min())
            z_span = max(1e-4, float(verts[:, 2].max() - z_min))
            ao = np.clip(0.55 + 0.45 * ((verts[:, 2] - z_min) / z_span), 0.25, 1.0)

        return {
            "vertex_ao": ao.astype(np.float32),
            "vertex_curvature": curvature.astype(np.float32),
        }

    @staticmethod
    def _vertex_cluster_decimate(mesh: trimesh.Trimesh, target_faces: int) -> trimesh.Trimesh:
        """Pure-NumPy grid vertex clustering fallback when optional decimators are unavailable."""
        if len(mesh.faces) <= target_faces or target_faces < 4:
            return mesh
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        faces = np.asarray(mesh.faces, dtype=np.int64)
        ratio = max(0.05, min(0.95, target_faces / float(len(faces))))
        grid_res = max(6, int(round(np.cbrt(len(verts) * ratio) * 1.4)))

        bmin = verts.min(axis=0)
        bmax = verts.max(axis=0)
        span = np.maximum(bmax - bmin, 1e-6)
        coords = np.floor(((verts - bmin) / span) * grid_res).astype(np.int64)
        _, inverse, counts = np.unique(coords, axis=0, return_inverse=True, return_counts=True)

        new_verts = np.zeros((len(counts), 3), dtype=np.float64)
        np.add.at(new_verts, inverse, verts)
        new_verts /= counts[:, None]

        remapped = inverse[faces]
        valid = (remapped[:, 0] != remapped[:, 1]) & (remapped[:, 1] != remapped[:, 2]) & (remapped[:, 0] != remapped[:, 2])
        new_faces = remapped[valid]
        if len(new_faces) < 4:
            return mesh

        reduced = trimesh.Trimesh(vertices=new_verts, faces=new_faces, process=True)
        return reduced if len(reduced.faces) >= 4 else mesh

    def optimize(self, mesh: trimesh.Trimesh, target_faces: int) -> trimesh.Trimesh:
        if len(mesh.faces) <= target_faces:
            return mesh
        # Try pymeshlab quadric edge collapse (available on Kaggle), fast_simplification, then pure-NumPy clustering
        try:
            import pymeshlab

            ms = pymeshlab.MeshSet()
            ms.add_mesh(pymeshlab.Mesh(vertex_matrix=np.asarray(mesh.vertices), face_matrix=np.asarray(mesh.faces)))
            ms.apply_filter(
                "meshing_decimation_quadric_edge_collapse",
                targetfacenum=int(target_faces),
                preserveboundary=True,
                preservenormal=True,
                preservetopology=True,
                autoclean=True,
            )
            cm = ms.current_mesh()
            if cm.face_number() >= 4:
                return trimesh.Trimesh(vertices=cm.vertex_matrix(), faces=cm.face_matrix(), process=False)
        except Exception:
            pass

        if hasattr(mesh, "simplify_quadric_decimation"):
            try:
                simplified = mesh.simplify_quadric_decimation(face_count=int(target_faces))
                if isinstance(simplified, trimesh.Trimesh) and len(simplified.faces) >= 4:
                    return simplified
            except Exception:
                pass
        return self._vertex_cluster_decimate(mesh, target_faces)

    def repair_and_clean(
        self,
        mesh: trimesh.Trimesh,
        remove_floaters: bool = True,
        repair_normals: bool = True,
    ) -> trimesh.Trimesh:
        cleaned = mesh.copy()
        verts = np.asarray(cleaned.vertices, dtype=np.float64)
        if np.isnan(verts).any() or np.isinf(verts).any():
            valid_mask = np.isfinite(verts).all(axis=1)
            if not valid_mask.any():
                raise ValidationError("All mesh vertices are NaN or Inf.", code="CORRUPT_GEOMETRY")
            remap = np.full(len(verts), -1, dtype=np.int64)
            remap[valid_mask] = np.arange(int(valid_mask.sum()))
            f = np.asarray(cleaned.faces, dtype=np.int64)
            keep_f = (remap[f[:, 0]] >= 0) & (remap[f[:, 1]] >= 0) & (remap[f[:, 2]] >= 0)
            cleaned = trimesh.Trimesh(vertices=verts[valid_mask], faces=remap[f[keep_f]], process=False)

        if self.core.config.get("geometry.remove_duplicate_vertices", True):
            cleaned.merge_vertices()
        if self.core.config.get("geometry.remove_degenerate_faces", True):
            cleaned.update_faces(cleaned.nondegenerate_faces())
            cleaned.update_faces(cleaned.unique_faces())
        cleaned.remove_unreferenced_vertices()

        if remove_floaters and len(cleaned.faces) <= 100000:
            cleaned = self._remove_floaters(cleaned)

        if repair_normals:
            try:
                if len(cleaned.faces) <= 60000:
                    trimesh.repair.fix_winding(cleaned)
                trimesh.repair.fix_normals(cleaned)
            except Exception as exc:
                log.debug("Normal repair warning: %s", exc)

        return cleaned

    def export_mesh(
        self,
        mesh: trimesh.Trimesh,
        output_path: Path | str,
        fmt: Optional[str] = None,
    ) -> Dict[str, Any]:
        out = Path(output_path)
        ext = (fmt or out.suffix.lstrip(".") or "glb").lower()
        if ext not in self.SUPPORTED_FORMATS:
            raise ValidationError(
                f"Unsupported trimesh export format '{ext}'. Supported: {sorted(self.SUPPORTED_FORMATS)}.",
                code="UNSUPPORTED_EXPORT_FORMAT",
            )
        out = out.with_suffix(f".{ext}")
        out.parent.mkdir(parents=True, exist_ok=True)
        if ext == "fbx":
            return self._export_fbx_via_blender(mesh, out)
        mesh.export(str(out), file_type=ext)
        if not out.is_file() or out.stat().st_size == 0:
            raise ValidationError(f"Export failed or produced empty file: {out}", code="EXPORT_FAILED")
        validation = validate_export_file(out)
        if not validation["valid"]:
            raise ValidationError(
                f"Export validation failed for {out.name}: {validation['reason']}",
                code="EXPORT_VALIDATION_FAILED",
            )

        return {
            "path": str(out),
            "format": ext,
            "size_bytes": out.stat().st_size,
            "verified_vertices": int(validation["vertices"] or len(mesh.vertices)),
            "verified_faces": int(validation["faces"] or len(mesh.faces)),
            "validation": validation,
        }

    def _export_fbx_via_blender(self, mesh: trimesh.Trimesh, out: Path) -> Dict[str, Any]:
        """Export FBX through the Blender 5.1 bridge (trimesh has no FBX writer)."""
        controller = getattr(self.core, "blender_controller", None)
        if controller is None:
            raise ValidationError(
                "FBX export requires the Blender 5.1 bridge, which is not available in this runtime.",
                code="FBX_EXPORT_REQUIRES_BLENDER",
            )
        try:
            controller.ensure_bridge()
        except Exception as exc:
            raise ValidationError(
                f"FBX export requires a connected Blender 5.1 bridge: {exc}",
                code="FBX_EXPORT_REQUIRES_BLENDER",
            ) from exc
        temp_glb = out.with_name(f".{out.stem}_fbx_source.glb")
        try:
            mesh.export(str(temp_glb), file_type="glb")
            imported = controller.execute_operation({"action": "import_asset", "params": {"filepath": str(temp_glb)}})
            object_name = imported.get("active_mesh")
            export_params: Dict[str, Any] = {"filepath": str(out), "format": "fbx"}
            if object_name:
                export_params["object_name"] = object_name
            result = controller.execute_operation({"action": "export_asset", "params": export_params})
            exported_path = Path(result.get("filepath", out))
        finally:
            try:
                temp_glb.unlink()
            except OSError:
                pass
        if not exported_path.is_file() or exported_path.stat().st_size == 0:
            raise ValidationError(f"Blender FBX export failed or produced empty file: {exported_path}", code="EXPORT_FAILED")
        validation = validate_export_file(exported_path)
        if not validation["valid"]:
            raise ValidationError(
                f"FBX export validation failed for {exported_path.name}: {validation['reason']}",
                code="EXPORT_VALIDATION_FAILED",
            )
        return {
            "path": str(exported_path),
            "format": "fbx",
            "size_bytes": exported_path.stat().st_size,
            "verified_vertices": int(len(mesh.vertices)),
            "verified_faces": int(len(mesh.faces)),
            "exporter": "blender_bridge",
            "validation": validation,
        }

    def process(
        self,
        mesh_path: Path | str,
        output_path: Optional[Path | str] = None,
        optimize: bool = False,
        target_faces: Optional[int] = None,
        generate_uvs: bool = True,
        export_formats: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        started = time.perf_counter()
        src = Path(mesh_path)
        mesh = self.load_mesh(src)
        before_stats = self.inspect(mesh)

        processed = self.repair_and_clean(
            mesh,
            remove_floaters=True,
            repair_normals=bool(self.core.config.get("geometry.repair_normals", True)),
        )

        max_faces = int(self.core.config.get("geometry.target_max_faces", 100000) if target_faces is None else target_faces)
        if optimize and max_faces < 4:
            raise ValidationError("target_faces must be at least 4.", code="INVALID_TARGET_FACES")
        if optimize and len(processed.faces) > max_faces:
            processed = self.optimize(processed, max_faces)

        if generate_uvs and self.core.config.get("geometry.auto_uv_unwrap", True):
            processed = self.generate_uvs(processed)
            try:
                trimesh.repair.fix_normals(processed)
            except Exception:
                pass

        after_stats = self.inspect(processed)

        formats = export_formats or [Path(output_path).suffix.lstrip(".") if output_path else "glb"]
        if output_path:
            base_out = Path(output_path)
        else:
            export_root = self.core.config.path("exports_dir")
            export_root.mkdir(parents=True, exist_ok=True)
            unique_stem = _unique_export_stem(export_root, f"{src.stem}_processed", formats)
            base_out = export_root / f"{unique_stem}.glb"
        exports: Dict[str, Any] = {}
        for fmt in formats:
            target = base_out.with_suffix(f".{fmt.lower()}")
            exports[fmt.lower()] = self.export_mesh(processed, target, fmt=fmt)

        primary_export = next(iter(exports.values()))
        self.core.understanding.context.active_mesh_path = primary_export["path"]
        self.core.logs.record_event("geometry", "process", "ok", {"output": primary_export["path"], "faces": after_stats["faces"]})

        return {
            "source_path": str(src),
            "mesh_path": primary_export["path"],
            "exports": exports,
            "before_stats": before_stats,
            "after_stats": after_stats,
            "duration_sec": round(time.perf_counter() - started, 2),
        }
