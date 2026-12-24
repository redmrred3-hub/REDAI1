"""Terrain collision mesh generation and height queries."""
from __future__ import annotations

import logging
from pathlib import Path
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
import trimesh

log = logging.getLogger("red_ai.terrain.collision")


@dataclass
class CollisionConfig:
    simplification: float = 0.1
    min_height: float = 0.0
    max_height: float = 100.0
    terrain_layer_threshold: float = 0.1
    world_size: Tuple[float, float] = (1000.0, 1000.0)


class TerrainCollision:
    """Create a lower-resolution collision surface and answer height queries."""

    def __init__(self, core: Any):
        self.core = core

    def generate_collision_mesh(self, terrain_data: Any, config: CollisionConfig) -> Optional[Dict[str, Any]]:
        heightmap = np.asarray(terrain_data.heightmap, dtype=np.float32)
        if heightmap.ndim != 2 or min(heightmap.shape) < 2:
            return None
        reduction = float(np.clip(config.simplification, 0.0, 0.95))
        step = 1 if reduction <= 0 else max(1, int(np.ceil(1.0 / np.sqrt(1.0 - reduction))))
        rows = np.arange(0, heightmap.shape[0], step, dtype=np.int64)
        cols = np.arange(0, heightmap.shape[1], step, dtype=np.int64)
        if rows[-1] != heightmap.shape[0] - 1:
            rows = np.append(rows, heightmap.shape[0] - 1)
        if cols[-1] != heightmap.shape[1] - 1:
            cols = np.append(cols, heightmap.shape[1] - 1)
        sampled = heightmap[np.ix_(rows, cols)]
        h, w = sampled.shape
        world_w, world_d = map(float, config.world_size)
        xs = np.linspace(-world_w / 2, world_w / 2, w, dtype=np.float32)
        zs = np.linspace(-world_d / 2, world_d / 2, h, dtype=np.float32)
        xx, zz = np.meshgrid(xs, zs)
        vertices = np.column_stack((xx.reshape(-1), zz.reshape(-1), sampled.reshape(-1)))
        if h < 2 or w < 2:
            return None
        grid = np.arange(h * w, dtype=np.uint32).reshape(h, w)
        a = grid[:-1, :-1].reshape(-1)
        b = grid[:-1, 1:].reshape(-1)
        c = grid[1:, 1:].reshape(-1)
        d = grid[1:, :-1].reshape(-1)
        # Match the terrain's +Z-up coordinate system.
        faces = np.vstack((np.column_stack((a, b, c)), np.column_stack((c, d, a)))).astype(np.uint32)
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        if not mesh.is_winding_consistent:
            trimesh.repair.fix_winding(mesh)
        if len(mesh.face_normals) and float(np.mean(mesh.face_normals[:, 2])) < 0:
            mesh.invert()
        return {
            "vertices": vertices,
            "indices": faces,
            "mesh": mesh,
            "bounding_box": mesh.bounds,
            "triangle_count": int(len(faces)),
            "vertex_count": int(len(vertices)),
            "sample_step": step,
        }

    def export_collision(self, terrain_data: Any, output_dir: Path) -> list[str]:
        """Export the generated collision surface as GLB and OBJ."""
        if not terrain_data.collision_mesh or terrain_data.collision_mesh.get("mesh") is None:
            return []
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        mesh = terrain_data.collision_mesh["mesh"]
        glb = output_dir / "terrain_collision.glb"
        obj = output_dir / "terrain_collision.obj"
        mesh.export(str(glb), file_type="glb")
        mesh.export(str(obj), file_type="obj")
        return [str(glb), str(obj)]

    def get_terrain_height_at(self, terrain_data: Any, world_x: float, world_y: float) -> float:
        heightmap = np.asarray(terrain_data.heightmap, dtype=np.float32)
        h, w = heightmap.shape
        config = getattr(terrain_data, "config", None)
        world_w, world_d = getattr(config, "world_size", (1000.0, 1000.0))
        u = np.clip((float(world_x) + float(world_w) / 2) / max(float(world_w), 1e-8), 0.0, 1.0)
        v = np.clip((float(world_y) + float(world_d) / 2) / max(float(world_d), 1e-8), 0.0, 1.0)
        x = int(round(u * (w - 1)))
        z = int(round(v * (h - 1)))
        return float(heightmap[z, x])

    def check_collision_point(self, terrain_data: Any, point: np.ndarray) -> Dict[str, Any]:
        p = np.asarray(point, dtype=np.float32).reshape(3)
        height = self.get_terrain_height_at(terrain_data, float(p[0]), float(p[1]))
        collision = bool(p[2] <= height)
        return {
            "collision": collision,
            "terrain_height": height,
            "point_height": float(p[2]),
            "penetration": max(0.0, height - float(p[2])) if collision else 0.0,
        }
