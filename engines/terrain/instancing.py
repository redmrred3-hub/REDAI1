"""Terrain Instancing — Foliage, rocks, trees, and other instance generation."""
from __future__ import annotations

import logging
import random
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

log = logging.getLogger("red_ai.terrain.instancing")


@dataclass
class Instance:
    """Single instance (grass clump, rock, tree)."""
    name: str  # Model/asset name
    position: np.ndarray  # (3,) float32
    rotation: np.ndarray    # (4,) quaternion float32
    scale: np.ndarray       # (3,) float32
    material: Optional[str] = None  # Texture/splatmap index
    properties: Dict[str, Any] = field(default_factory=dict)  # Custom properties


@dataclass
class InstancingConfig:
    """Configuration for terrain instancing."""
    grass_density: float = 0.01
    rock_density: float = 0.001
    tree_density: float = 0.0005
    max_grass_clumps: int = 10000
    max_rocks: int = 500
    max_trees: int = 200
    height_range: Tuple[float, float] = (0.0, 1.0)
    slope_range: Tuple[float, float] = (0.0, 90.0)
    valid_material_layers: List[int] = None  # Splatmap layers where instances can appear
    sea_level: float = 0.0
    world_size: Tuple[float, float] = (1000.0, 1000.0)
    seed: int = 42


class TerrainInstancing:
    """Generates instances of foliage, rocks, and trees on terrain."""

    def __init__(self, core: Any):
        self.core = core

    def generate_instances(self, terrain_data: Any, splatmap: np.ndarray,
                           config: InstancingConfig) -> Dict[str, List[Instance]]:
        """Generate all types of instances on the terrain."""
        self._rng = random.Random(int(config.seed))
        instances = {
            "grass": [],
            "rocks": [],
            "trees": [],
        }

        heightmap = terrain_data.heightmap
        h, w = heightmap.shape
        valid_materials = set(config.valid_material_layers) if config.valid_material_layers else set(range(splatmap.shape[-1]))
        dx = float(config.world_size[0]) / max(1, w - 1)
        dz = float(config.world_size[1]) / max(1, h - 1)
        gy, gx = np.gradient(heightmap.astype(np.float32), dz, dx)
        self._slope_map = np.degrees(np.arctan(np.hypot(gx, gy)))

        # Generate grass instances
        grass_count = min(
            int(config.grass_density * h * w),
            config.max_grass_clumps
        )
        grass_instances = self._generate_grass(heightmap, splatmap, grass_count, config,
                                               valid_materials, "grass")
        instances["grass"] = grass_instances

        # Generate rock instances
        rock_count = min(
            int(config.rock_density * h * w),
            config.max_rocks
        )
        rock_instances = self._generate_rocks(heightmap, splatmap, rock_count, config,
                                              valid_materials)
        instances["rocks"] = rock_instances

        # Generate tree instances
        tree_count = min(
            int(config.tree_density * h * w),
            config.max_trees
        )
        tree_instances = self._generate_trees(heightmap, splatmap, tree_count, config,
                                              valid_materials)
        instances["trees"] = tree_instances

        log.info(f"Generated instances: {sum(len(v) for v in instances.values())} total "
                 f"({len(grass_instances)} grass, {len(rock_instances)} rocks, {len(tree_instances)} trees)")
        return instances

    def _is_valid_position(self, x: int, z: int, heightmap: np.ndarray,
                          config: InstancingConfig) -> bool:
        """Check if position is valid for instances."""
        if x < 0 or x >= heightmap.shape[1] or z < 0 or z >= heightmap.shape[0]:
            return False

        height = heightmap[z, x]

        # Check height range
        if height < config.height_range[0] or height > config.height_range[1]:
            return False

        # Check local slope using height gradients rather than absolute elevation.
        slope_deg = float(self._slope_map[z, x])
        if not (config.slope_range[0] <= slope_deg <= config.slope_range[1]):
            return False

        return True

    def _generate_grass(self, heightmap: np.ndarray, splatmap: np.ndarray,
                        count: int, config: InstancingConfig,
                        valid_materials: set, name: str) -> List[Instance]:
        """Generate grass clump instances."""
        instances = []
        h, w = heightmap.shape

        # Sample random positions
        attempts = 0
        while len(instances) < count and attempts < count * 10:
            attempts += 1

            # Random position
            x = self._rng.randint(0, w - 1)
            z = self._rng.randint(0, h - 1)

            if not self._is_valid_position(x, z, heightmap, config):
                continue
            if int(np.argmax(splatmap[z, x])) not in {1, 2}:
                continue

            # Height at position
            height = heightmap[z, x]

            # Random rotation
            roll = self._rng.uniform(0, 2 * 3.14159)
            rot = self._euler_to_quat([0, 0, roll])

            # Random scale
            scale = self._rng.uniform(0.5, 2.0)

            # Material based on splatmap
            if config.valid_material_layers:
                # Sample splatmap at this position
                s_x, s_z = int(x / w * splatmap.shape[1]), int(z / h * splatmap.shape[0])
                s_x = min(s_x, splatmap.shape[1] - 1)
                s_z = min(s_z, splatmap.shape[0] - 1)
                material_weights = splatmap[s_z, s_x]
                material_idx = np.argmax(material_weights)
                material = f"grass_{material_idx}" if material_idx < splatmap.shape[-1] else "default"
            else:
                material = name

            # Position
            pos = np.array([float(x) / max(1, w - 1) * config.world_size[0] - config.world_size[0] / 2,
                           float(z) / max(1, h - 1) * config.world_size[1] - config.world_size[1] / 2,
                           float(height)])

            instance = Instance(
                name=f"{name}_{len(instances)}",
                position=pos,
                rotation=rot,
                scale=np.array([scale, scale, scale]),
                material=material,
            )
            instances.append(instance)

        return instances

    def _generate_rocks(self, heightmap: np.ndarray, splatmap: np.ndarray,
                        count: int, config: InstancingConfig,
                        valid_materials: set) -> List[Instance]:
        """Generate rock instances."""
        instances = []
        h, w = heightmap.shape
        valid_material = config.valid_material_layers[0] if config.valid_material_layers else 0

        attempts = 0
        while len(instances) < count and attempts < count * 10:
            attempts += 1

            x = self._rng.randint(0, heightmap.shape[1] - 1)
            z = self._rng.randint(0, heightmap.shape[0] - 1)

            if not self._is_valid_position(x, z, heightmap, config):
                continue
            if int(np.argmax(splatmap[z, x])) != 0:
                continue

            height = heightmap[z, x]

            # Rocks prefer steeper areas
            h_norm = (height - float(heightmap.min())) / max(1e-8, float(heightmap.max() - heightmap.min()))
            if h_norm < 0.55:
                continue

            # Random rotation
            rot_x = self._rng.uniform(0, 3.14159)
            rot_y = self._rng.uniform(0, 3.14159)
            rot_z = self._rng.uniform(0, 3.14159)
            rot = self._euler_to_quat([rot_x, rot_y, rot_z])

            # Scale rocks larger than grass
            scale = self._rng.uniform(1.0, 5.0)

            pos = np.array([float(x) / max(1, heightmap.shape[1] - 1) * config.world_size[0] - config.world_size[0] / 2,
                           float(z) / max(1, heightmap.shape[0] - 1) * config.world_size[1] - config.world_size[1] / 2,
                           float(height)])

            instance = Instance(
                name=f"rock_{len(instances)}",
                position=pos,
                rotation=rot,
                scale=np.array([scale, scale, scale]),
                material="rock",
            )
            instances.append(instance)

        return instances

    def _generate_trees(self, heightmap: np.ndarray, splatmap: np.ndarray,
                        count: int, config: InstancingConfig,
                        valid_materials: set) -> List[Instance]:
        """Generate tree instances."""
        instances = []
        h, w = heightmap.shape

        # Trees prefer moderate heights and flat areas
        attempts = 0
        while len(instances) < count and attempts < count * 10:
            attempts += 1

            x = self._rng.randint(0, heightmap.shape[1] - 1)
            z = self._rng.randint(0, heightmap.shape[0] - 1)

            if not self._is_valid_position(x, z, heightmap, config):
                continue
            if int(np.argmax(splatmap[z, x])) != 1:
                continue

            height = heightmap[z, x]

            # Trees prefer middle heights
            h_norm = (height - float(heightmap.min())) / max(1e-8, float(heightmap.max() - heightmap.min()))
            if h_norm < 0.25 or h_norm > 0.78:
                continue

            # Random rotation
            rot_z = self._rng.uniform(0, 2 * 3.14159)
            rot = self._euler_to_quat([0, 0, rot_z])

            # Scale
            scale = self._rng.uniform(2.0, 8.0)

            pos = np.array([float(x) / max(1, heightmap.shape[1] - 1) * config.world_size[0] - config.world_size[0] / 2,
                           float(z) / max(1, heightmap.shape[0] - 1) * config.world_size[1] - config.world_size[1] / 2,
                           float(height)])

            instance = Instance(
                name=f"tree_{len(instances)}",
                position=pos,
                rotation=rot,
                scale=np.array([scale, scale, scale]),
                material="tree",
            )
            instances.append(instance)

        return instances

    def export_instances(self, terrain_data: Any, output_dir: Path) -> List[str]:
        """Export foliage/rock/tree transforms as an engine-neutral JSON manifest."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        payload = {}
        for kind, items in (terrain_data.instances or {}).items():
            payload[kind] = [
                {
                    "name": item.name,
                    "position": np.asarray(item.position, dtype=float).tolist(),
                    "rotation_xyzw": np.asarray(item.rotation, dtype=float).tolist(),
                    "scale": np.asarray(item.scale, dtype=float).tolist(),
                    "material": item.material,
                    "properties": item.properties or {},
                }
                for item in items
            ]
        path = output_dir / "terrain_instances.json"
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return [str(path)]

    @staticmethod
    def _euler_to_quat(euler: List[float]) -> np.ndarray:
        x, y, z = euler
        cx, sx = np.cos(x * 0.5), np.sin(x * 0.5)
        cy, sy = np.cos(y * 0.5), np.sin(y * 0.5)
        cz, sz = np.cos(z * 0.5), np.sin(z * 0.5)
        return np.array([
            sx * cy * cz - cx * sy * sz,
            cx * sy * cz + sx * cy * sz,
            cx * cy * sz - sx * sy * cz,
            cx * cy * cz + sx * sy * sz
        ], dtype=np.float32)