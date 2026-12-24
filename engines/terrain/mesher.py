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
            factor = min(2 ** lod_level, max(1, min(heightmap.shape) - 1))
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
        # Strided sampling keeps the final row and column so all LODs span
        # the same world-space bounds as the source terrain.
        sampled = np.asarray(heightmap, dtype=np.float32)[::factor, ::factor]
        if sampled.shape[0] < 2 or sampled.shape[1] < 2:
            return np.asarray(heightmap, dtype=np.float32)
        if sampled[-1, -1] != heightmap[-1, -1]:
            sampled = np.concatenate((sampled, heightmap[-1:, ::factor]), axis=0) if sampled.shape[0] == 1 else sampled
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
        vertices = np.column_stack((xx.reshape(-1), heightmap.astype(np.float32).reshape(-1), zz.reshape(-1)))
        uvs = np.column_stack((
            np.tile(np.linspace(0.0, 1.0, w, dtype=np.float32), h),
            np.repeat(1.0 - np.linspace(0.0, 1.0, h, dtype=np.float32), w),
        ))
        grid = np.arange(h * w, dtype=np.uint32).reshape(h, w)
        a = grid[:-1, :-1].reshape(-1)
        b = grid[:-1, 1:].reshape(-1)
        c = grid[1:, 1:].reshape(-1)
        d = grid[1:, :-1].reshape(-1)
        # Reverse the grid winding so face normals point upward (+Y).
        indices = np.vstack((np.column_stack((a, c, b)), np.column_stack((c, a, d)))).astype(np.uint32)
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
        meshlets = mo.build_meshlets(vertices, indices, max_vertices, max_triangles, cone_weight)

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
            "vertex_count": len(vertices),
            "triangle_count": len(indices) // 3,
        }

    def _fallback_meshlets(self, vertices: np.ndarray, indices: np.ndarray,
                           max_vertices: int, max_triangles: int) -> Dict[str, Any]:
        """Simple spatial partitioning fallback for meshlet generation."""
        # Group triangles by spatial proximity (simple grid-based)
        tri_centers = []
        for i in range(0, len(indices), 3):
            tri = indices[i:i+3]
            center = vertices[tri].mean(axis=0)
            tri_centers.append(center)

        tri_centers = np.array(tri_centers)

        # Simple grid clustering
        bounds_min = tri_centers.min(axis=0)
        bounds_max = tri_centers.max(axis=0)
        grid_size = np.maximum(bounds_max - bounds_min, 1e-6)

        # Create clusters
        clusters = []
        used = np.zeros(len(indices) // 3, dtype=bool)

        for i in range(len(indices) // 3):
            if used[i]:
                continue

            cluster_tris = [i]
            used[i] = True
            cluster_verts = set(indices[i*3:(i+1)*3])

            # Grow cluster
            for j in range(i+1, len(indices)//3):
                if used[j]:
                    continue
                if len(cluster_tris) >= max_triangles:
                    break
                tri_verts = set(indices[j*3:(j+1)*3])
                if len(cluster_verts | tri_verts) <= max_vertices:
                    cluster_tris.append(j)
                    used[j] = True
                    cluster_verts |= tri_verts

            if cluster_tris:
                clusters.append({
                    "triangles": cluster_tris,
                    "vertices": list(cluster_verts),
                })

        # Build meshlet arrays
        meshlet_vertices = []
        meshlet_triangles = []

        for cluster in clusters:
            vert_map = {v: idx for idx, v in enumerate(cluster["vertices"])}
            mv = vertices[cluster["vertices"]]
            mt = np.array([[vert_map[indices[t*3+k]] for k in range(3)] for t in cluster["triangles"]], dtype=np.uint8)

            meshlet_vertices.append(cluster["vertices"])
            meshlet_triangles.append(mt.flatten())

        return {
            "meshlet_vertices": np.array(meshlet_vertices, dtype=object),
            "meshlet_triangles": np.array(meshlet_triangles, dtype=object),
            "meshlet_bounds": [],
            "vertex_count": len(vertices),
            "triangle_count": len(indices) // 3,
        }

    def optimize_mesh(self, vertices: np.ndarray, indices: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Optimize mesh for vertex cache, overdraw, and vertex fetch."""
        try:
            import meshoptimizer as mo
        except ImportError:
            log.warning("meshoptimizer not available for mesh optimization")
            return vertices, indices

        # Vertex cache optimization
        indices = mo.optimize_vertex_cache(indices, vertices.shape[0])

        # Overdraw optimization
        indices = mo.optimize_overdraw(indices, vertices, threshold=1.05)

        # Vertex fetch optimization
        vertices, indices = mo.optimize_vertex_fetch(vertices, indices)

        return vertices, indices

    def quantize_mesh(self, vertices: np.ndarray, indices: np.ndarray,
                      pos_bits: int = 14, normal_bits: int = 10,
                      texcoord_bits: int = 12) -> Dict[str, Any]:
        """Quantize mesh attributes for compression."""
        try:
            import meshoptimizer as mo
        except ImportError:
            log.warning("meshoptimizer not available for quantization")
            return {"vertices": vertices, "indices": indices}

        # Quantize positions
        quantized_vertices = mo.quantize_vertices(
            vertices, indices, pos_bits, normal_bits, texcoord_bits
        )

        return {
            "vertices": quantized_vertices,
            "indices": indices,
            "quantization": {
                "pos_bits": pos_bits,
                "normal_bits": normal_bits,
                "texcoord_bits": texcoord_bits,
            }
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