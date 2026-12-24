"""Terrain Mesher — LOD mesh generation, meshlet creation, GPU-driven rendering prep."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import trimesh

from core.exceptions import ValidationError

log = logging.getLogger("red_ai.terrain.mesher")


@dataclass
class MeshLOD:
    """Single LOD level mesh."""
    level: int
    vertices: np.ndarray      # (N, 3) float32
    indices: np.ndarray       # (M, 3) uint32
    uvs: np.ndarray           # (N, 2) float32
    normals: np.ndarray       # (N, 3) float32
    vertex_colors: Optional[np.ndarray] = None  # (N, 3) uint8
    distance: float = 0.0     # Max view distance for this LOD
    triangle_count: int = 0
    vertex_count: int = 0


class TerrainMesher:
    """Generates LOD meshes from heightmaps."""

    def __init__(self, core: Any):
        self.core = core

    def generate_lod_meshes(self, heightmap: np.ndarray,
                            config: Any) -> List[Dict[str, Any]]:
        """Generate multiple LOD meshes from heightmap."""
        lod_meshes = []

        for lod_level in range(max(1, int(config.lod_levels))):
            # Preserve the terrain boundary at every LOD and stop before the
            # sampled grid becomes too small to form triangles.
            factor = 2 ** lod_level
            if factor >= min(heightmap.shape):
                break
            lod_heightmap = self._subsample_heightmap(heightmap, factor)
            if min(lod_heightmap.shape) < 2:
                break

            # Generate mesh
            mesh = self._generate_mesh(lod_heightmap, config, lod_level)

            # Calculate distance threshold
            distance = config.lod_distances[lod_level] if lod_level < len(config.lod_distances) else float('inf')

            lod_data = {
                "level": lod_level,
                "vertices": mesh["vertices"],
                "indices": mesh["indices"],
                "uvs": mesh["uvs"],
                "normals": mesh["normals"],
                "vertex_colors": mesh.get("vertex_colors"),
                "distance": distance,
                "triangle_count": len(mesh["indices"]),
                "vertex_count": len(mesh["vertices"]),
                "subsample_factor": factor,
            }
            lod_meshes.append(lod_data)
            log.info(f"LOD {lod_level}: {lod_data['vertex_count']} verts, {lod_data['triangle_count']} tris")

        return lod_meshes

    def _subsample_heightmap(self, heightmap: np.ndarray, factor: int) -> np.ndarray:
        """Subsample heightmap by factor using average pooling."""
        if factor == 1:
            return heightmap

        factor = max(1, int(factor))
        source = np.asarray(heightmap, dtype=np.float32)
        rows = np.arange(0, source.shape[0], factor, dtype=np.int64)
        cols = np.arange(0, source.shape[1], factor, dtype=np.int64)
        if rows[-1] != source.shape[0] - 1:
            rows = np.append(rows, source.shape[0] - 1)
        if cols[-1] != source.shape[1] - 1:
            cols = np.append(cols, source.shape[1] - 1)
        sampled = source[np.ix_(rows, cols)]
        return sampled.astype(np.float32)

    def _generate_mesh(self, heightmap: np.ndarray, config: Any, lod_level: int) -> Dict[str, np.ndarray]:
        """Generate a vectorized, Z-up terrain mesh (Blender/Unreal convention)."""
        h, w = heightmap.shape
        if h < 2 or w < 2:
            raise ValidationError("Heightmap must be at least 2x2.", code="INVALID_HEIGHTMAP")
        world_w, world_d = map(float, config.world_size)
        xs = np.linspace(-world_w / 2, world_w / 2, w, dtype=np.float32)
        zs = np.linspace(-world_d / 2, world_d / 2, h, dtype=np.float32)
        xx, zz = np.meshgrid(xs, zs)
        vertices = np.column_stack((xx.reshape(-1), zz.reshape(-1), heightmap.astype(np.float32).reshape(-1)))
        uvs = np.column_stack((
            np.tile(np.linspace(0.0, 1.0, w, dtype=np.float32), h),
            np.repeat(1.0 - np.linspace(0.0, 1.0, h, dtype=np.float32), w),
        ))
        grid = np.arange(h * w, dtype=np.uint32).reshape(h, w)
        a = grid[:-1, :-1].reshape(-1)
        b = grid[:-1, 1:].reshape(-1)
        c = grid[1:, 1:].reshape(-1)
        d = grid[1:, :-1].reshape(-1)
        # Keep the grid winding so face normals point upward (+Z).
        indices = np.vstack((np.column_stack((a, b, c)), np.column_stack((c, d, a)))).astype(np.uint32)
        normals = self._compute_vertex_normals(vertices, indices, (h, w))
        return {"vertices": vertices, "indices": indices, "uvs": uvs, "normals": normals}

    def _compute_vertex_normals(self, vertices: np.ndarray, indices: np.ndarray,
                                grid_size: Tuple[int, int]) -> np.ndarray:
        """Vectorized smooth vertex normals."""
        tri = vertices[indices.astype(np.int64)]
        face_normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normals = np.zeros_like(vertices, dtype=np.float32)
        for corner in range(3):
            np.add.at(normals, indices[:, corner], face_normals)
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        return (normals / np.maximum(lengths, 1e-8)).astype(np.float32)

    def generate_meshlets(self, vertices: np.ndarray, indices: np.ndarray,
                          max_vertices: int = 64, max_triangles: int = 124,
                          cone_weight: float = 0.0) -> Dict[str, Any]:
        """
        Generate meshlets for GPU-driven rendering (mesh shader pipeline).
        Based on meshoptimizer meshlet generation.
        """
        try:
            import meshoptimizer as mo
        except ImportError:
            log.warning("meshoptimizer not available, using fallback meshlet generation")
            return self._fallback_meshlets(vertices, indices, max_vertices, max_triangles)

        # Use meshoptimizer to build meshlets
        flat_indices = np.asarray(indices, dtype=np.uint32).reshape(-1)
        meshlets = mo.build_meshlets(vertices, flat_indices, max_vertices, max_triangles, cone_weight)

        # Extract meshlet data
        meshlet_vertices = []
        meshlet_triangles = []
        meshlet_bounds = []

        for meshlet in meshlets:
            meshlet_vertices.append(meshlet.vertices)
            meshlet_triangles.append(meshlet.triangles)
            meshlet_bounds.append({
                "center": meshlet.center.tolist(),
                "radius": float(meshlet.radius),
                "cone_apex": meshlet.cone_apex.tolist(),
                "cone_axis": meshlet.cone_axis.tolist(),
                "cone_cutoff": float(meshlet.cone_cutoff),
            })

        return {
            "meshlet_vertices": np.array(meshlet_vertices, dtype=np.uint32),
            "meshlet_triangles": np.array(meshlet_triangles, dtype=np.uint8),
            "meshlet_bounds": meshlet_bounds,
            "vertex_count": int(len(vertices)),
            "triangle_count": int(len(flat_indices) // 3),
            "meshlet_count": len(meshlet_vertices),
        }

    def _fallback_meshlets(self, vertices: np.ndarray, indices: np.ndarray,
                           max_vertices: int, max_triangles: int) -> Dict[str, Any]:
        """Linear-time meshlet partitioner used when meshoptimizer is unavailable."""
        faces = np.asarray(indices, dtype=np.int64).reshape(-1, 3)
        max_vertices = max(3, min(255, int(max_vertices)))
        max_triangles = max(1, int(max_triangles))
        meshlet_vertices: List[np.ndarray] = []
        meshlet_triangles: List[np.ndarray] = []
        meshlet_bounds: List[Dict[str, Any]] = []

        current_vertices: List[int] = []
        current_lookup: Dict[int, int] = {}
        current_triangles: List[List[int]] = []

        def flush() -> None:
            nonlocal current_vertices, current_lookup, current_triangles
            if not current_triangles:
                return
            vertex_ids = np.asarray(current_vertices, dtype=np.uint32)
            local_triangles = np.asarray(current_triangles, dtype=np.uint8)
            points = np.asarray(vertices, dtype=np.float32)[vertex_ids]
            center = points.mean(axis=0)
            radius = float(np.linalg.norm(points - center, axis=1).max())
            tri_points = points[local_triangles.astype(np.int64)]
            face_normals = np.cross(
                tri_points[:, 1] - tri_points[:, 0],
                tri_points[:, 2] - tri_points[:, 0],
            )
            lengths = np.linalg.norm(face_normals, axis=1, keepdims=True)
            face_normals = face_normals / np.maximum(lengths, 1e-8)
            cone_axis = face_normals.mean(axis=0)
            axis_len = float(np.linalg.norm(cone_axis))
            if axis_len > 1e-8:
                cone_axis = cone_axis / axis_len
                cone_cutoff = float(np.min(face_normals @ cone_axis))
            else:
                cone_axis = np.zeros(3, dtype=np.float32)
                cone_cutoff = -1.0
            meshlet_vertices.append(vertex_ids)
            meshlet_triangles.append(local_triangles.reshape(-1))
            meshlet_bounds.append({
                "center": center.astype(float).tolist(),
                "radius": radius,
                "cone_apex": center.astype(float).tolist(),
                "cone_axis": np.asarray(cone_axis, dtype=float).tolist(),
                "cone_cutoff": cone_cutoff,
            })
            current_vertices = []
            current_lookup = {}
            current_triangles = []

        for face in faces:
            needed = [int(vertex_id) for vertex_id in face if int(vertex_id) not in current_lookup]
            if current_triangles and (
                len(current_triangles) >= max_triangles
                or len(current_vertices) + len(needed) > max_vertices
            ):
                flush()
                needed = [int(vertex_id) for vertex_id in face]
            local_face = []
            for vertex_id in face:
                vertex_id = int(vertex_id)
                if vertex_id not in current_lookup:
                    current_lookup[vertex_id] = len(current_vertices)
                    current_vertices.append(vertex_id)
                local_face.append(current_lookup[vertex_id])
            current_triangles.append(local_face)
        flush()

        return {
            "meshlet_vertices": meshlet_vertices,
            "meshlet_triangles": meshlet_triangles,
            "meshlet_bounds": meshlet_bounds,
            "vertex_count": int(len(vertices)),
            "triangle_count": int(len(faces)),
            "meshlet_count": len(meshlet_vertices),
        }

    def optimize_mesh(self, vertices: np.ndarray, indices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Optimize mesh for vertex cache, overdraw, and vertex fetch."""
        try:
            import meshoptimizer as mo
            flat_indices = np.asarray(indices, dtype=np.uint32).reshape(-1)
            flat_indices = mo.optimize_vertex_cache(flat_indices, vertices.shape[0])
            flat_indices = mo.optimize_overdraw(flat_indices, vertices, threshold=1.05)
            vertices, flat_indices = mo.optimize_vertex_fetch(vertices, flat_indices)
            return vertices, np.asarray(flat_indices, dtype=np.uint32).reshape(-1, 3)
        except Exception as exc:
            log.warning("meshoptimizer unavailable or incompatible; preserving input mesh: %s", exc)
            return vertices, indices

    def quantize_mesh(self, vertices: np.ndarray, indices: np.ndarray,
                      pos_bits: int = 14, normal_bits: int = 10,
                      texcoord_bits: int = 12) -> Dict[str, Any]:
        """Uniformly quantize positions while preserving the mesh's world bounds."""
        vertices = np.asarray(vertices, dtype=np.float32)
        indices = np.asarray(indices, dtype=np.uint32)
        bits = int(pos_bits)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
            raise ValidationError("Position quantization expects a non-empty (N, 3) vertex array.", code="INVALID_QUANTIZE_INPUT")
        if not np.isfinite(vertices).all():
            raise ValidationError("Position quantization requires finite vertices.", code="INVALID_QUANTIZE_INPUT")
        if bits < 8 or bits > 24:
            raise ValidationError("Position quantization bits must be between 8 and 24.", code="INVALID_QUANTIZE_BITS")

        lower = vertices.min(axis=0)
        upper = vertices.max(axis=0)
        extent = upper - lower
        levels = float((1 << bits) - 1)
        safe_extent = np.where(extent > 1e-12, extent, 1.0)
        encoded = np.rint((vertices - lower) / safe_extent * levels)
        quantized = (encoded / levels * safe_extent + lower).astype(np.float32)
        return {
            "vertices": quantized,
            "indices": indices,
            "quantization": {
                "method": "uniform_position_quantization",
                "pos_bits": bits,
                "normal_bits_requested": int(normal_bits),
                "texcoord_bits_requested": int(texcoord_bits),
                "normal_and_uv_quantization": "not_applicable_without_those_attributes",
                "bounds_min": lower.astype(float).tolist(),
                "bounds_max": upper.astype(float).tolist(),
                "applied": True,
            },
        }

    def export_meshes(self, terrain_data: Any, output_dir: Path) -> List[str]:
        """Export all LOD meshes as GLB files."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        exported = []

        for lod in terrain_data.mesh_lods:
            # Create trimesh
            mesh = trimesh.Trimesh(
                vertices=lod["vertices"],
                faces=lod["indices"],
                vertex_normals=lod["normals"],
                process=False
            )
            mesh.visual = trimesh.visual.TextureVisuals(uv=np.asarray(lod["uvs"], dtype=np.float32))

            # Add vertex colors if available
            if "vertex_colors" in lod and lod["vertex_colors"] is not None:
                mesh.visual = trimesh.visual.ColorVisuals(
                    vertex_colors=lod["vertex_colors"]
                )

            # Export GLB
            glb_path = output_dir / f"terrain_lod{lod['level']}.glb"
            mesh.export(str(glb_path))
            exported.append(str(glb_path))

            # Also export OBJ for compatibility
            obj_path = output_dir / f"terrain_lod{lod['level']}.obj"
            mesh.export(str(obj_path))
            exported.append(str(obj_path))

        return exported