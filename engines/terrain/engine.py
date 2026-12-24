"""Terrain Engine — Core terrain generation and management."""
from __future__ import annotations

import logging
import hashlib
import time
import copy
from types import SimpleNamespace
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from core.exceptions import ValidationError
from engines.terrain.mesher import TerrainMesher
from engines.terrain.texturing import TerrainTexturing
from engines.terrain.instancing import TerrainInstancing
from engines.terrain.collision import TerrainCollision
from engines.terrain.procedural import ProceduralTerrain
from engines.terrain.instancing import InstancingConfig
from engines.terrain.collision import CollisionConfig

log = logging.getLogger("red_ai.terrain")


@dataclass
class TerrainConfig:
    """Configuration for terrain generation."""
    # Dimensions
    size: Tuple[int, int] = (512, 512)  # Heightmap resolution
    world_size: Tuple[float, float] = (1000.0, 1000.0)  # World units (meters)
    max_height: float = 100.0
    min_height: float = 0.0

    # Generation
    seed: int = 42
    noise_octaves: int = 6
    noise_persistence: float = 0.5
    noise_lacunarity: float = 2.0
    erosion_iterations: int = 50000
    erosion_strength: float = 0.3

    # LOD
    lod_levels: int = 5
    lod_distances: List[float] = field(default_factory=lambda: [50, 150, 400, 1000, 2500])

    # Texturing
    texture_resolution: int = 2048
    splat_layers: int = 5
    detail_texture_scale: float = 50.0

    # Instancing
    grass_density: float = 0.01
    rock_density: float = 0.001
    tree_density: float = 0.0005

    # Collision
    collision_simplification: float = 0.1
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TerrainData:
    """Complete terrain data package."""
    heightmap: np.ndarray  # (H, W) float32
    normalmap: np.ndarray  # (H, W, 3) float32
    splatmap: np.ndarray   # (H, W, layers) float32
    colormap: np.ndarray   # (H, W, 3) uint8
    mesh_lods: List[Dict[str, Any]]  # LOD meshes
    instances: Dict[str, List[Any]]  # Instanced objects
    collision_mesh: Optional[Dict[str, Any]] = None
    config: Optional[TerrainConfig] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class TerrainEngine:
    """Main terrain engine coordinating all terrain subsystems."""

    def __init__(self, core: Any):
        self.core = core
        self.mesher = TerrainMesher(core)
        self.texturing = TerrainTexturing(core)
        self.instancing = TerrainInstancing(core)
        self.collision = TerrainCollision(core)
        self.procedural = ProceduralTerrain(core)
        self.current_terrain: Optional[TerrainData] = None

    def generate_terrain(self, config: Optional[TerrainConfig] = None,
                         prompt: str = "") -> TerrainData:
        """Generate complete terrain from config and optional prompt."""
        config = copy.deepcopy(config) if config is not None else TerrainConfig()
        config.size = tuple(int(v) for v in config.size)
        config.world_size = tuple(float(v) for v in config.world_size)
        if len(config.size) != 2 or len(config.world_size) != 2:
            raise ValidationError("Terrain size and world_size must each contain two values.", code="INVALID_TERRAIN_SIZE")

        # Apply prompt-based modifications
        if prompt:
            config = self._apply_prompt_to_config(config, prompt)

        started = time.perf_counter()
        log.info(f"Generating terrain: {config.size[0]}x{config.size[1]}, seed={config.seed}")

        if min(config.size) < 8:
            raise ValidationError("Terrain size must contain two dimensions of at least 8.", code="INVALID_TERRAIN_SIZE")
        if not np.isfinite(config.world_size).all() or min(config.world_size) <= 0:
            raise ValidationError("Terrain world_size values must be finite and positive.", code="INVALID_WORLD_SIZE")
        if not np.isfinite([config.min_height, config.max_height]).all() or config.max_height <= config.min_height:
            raise ValidationError("Terrain max_height must exceed min_height.", code="INVALID_TERRAIN_RANGE")
        if int(config.lod_levels) < 1 or int(config.lod_levels) > 12:
            raise ValidationError("Terrain lod_levels must be between 1 and 12.", code="INVALID_LOD_LEVELS")
        if int(config.splat_layers) != 5:
            raise ValidationError("The current biome texturing pipeline requires exactly five splat layers.", code="INVALID_SPLAT_LAYER_COUNT")
        for density_name in ("grass_density", "rock_density", "tree_density"):
            density = float(getattr(config, density_name))
            if not np.isfinite(density) or density < 0:
                raise ValidationError(f"{density_name} must be finite and non-negative.", code="INVALID_INSTANCE_DENSITY")
        if int(config.erosion_iterations) < 0 or int(config.erosion_iterations) > 100000:
            raise ValidationError("erosion_iterations must be between 0 and 100000.", code="INVALID_EROSION_ITERATIONS")
        if int(config.noise_octaves) < 1 or int(config.noise_octaves) > 12:
            raise ValidationError("noise_octaves must be between 1 and 12.", code="INVALID_NOISE_OCTAVES")

        # 1. Generate deterministic heightmap and apply bounded erosion.
        heightmap = self.procedural.generate_heightmap(config)
        if config.erosion_iterations > 0:
            heightmap = self.procedural.apply_erosion(heightmap, config)
        heightmap = np.clip(heightmap, config.min_height, config.max_height).astype(np.float32)

        # 2. Generate surface data and LOD meshes.
        normalmap = self.procedural.compute_normals(heightmap)
        splatmap = self.procedural.generate_splatmap(heightmap, config)
        colormap = self.texturing.generate_colormap(heightmap, splatmap, config)
        mesh_lods = self.mesher.generate_lod_meshes(heightmap, config)

        # 3. Build correctly typed subsystem configs (these engines intentionally
        # have narrower configuration contracts than TerrainConfig).
        terrain_stub = SimpleNamespace(heightmap=heightmap, config=config)
        instancing_config = InstancingConfig(
            grass_density=float(config.grass_density),
            rock_density=float(config.rock_density),
            tree_density=float(config.tree_density),
            height_range=(float(config.min_height), float(config.max_height)),
            world_size=tuple(config.world_size),
            seed=int(config.seed),
        )
        instances = self.instancing.generate_instances(terrain_stub, splatmap, instancing_config)

        collision_config = CollisionConfig(
            simplification=float(config.collision_simplification),
            min_height=float(config.min_height),
            max_height=float(config.max_height),
            world_size=tuple(config.world_size),
        )
        collision_mesh = self.collision.generate_collision_mesh(terrain_stub, collision_config)

        # Package terrain data
        terrain_data = TerrainData(
            heightmap=heightmap,
            normalmap=normalmap,
            splatmap=splatmap,
            colormap=colormap,
            mesh_lods=mesh_lods,
            instances=instances,
            collision_mesh=collision_mesh,
            config=config,
            metadata={
                "seed": config.seed,
                "size": config.size,
                "world_size": config.world_size,
                "generation_time": round(time.perf_counter() - started, 3),
            }
        )

        self.current_terrain = terrain_data
        log.info("Terrain generation complete")
        return terrain_data

    def _apply_prompt_to_config(self, config: TerrainConfig, prompt: str) -> TerrainConfig:
        """Modify terrain config based on natural language prompt."""
        lower = prompt.lower()
        prompt_seed = int.from_bytes(hashlib.sha256(prompt.encode("utf-8")).digest()[:4], "big") % 10000

        # Biome types
        if any(k in lower for k in ["desert", "sand", "arid", "dunes"]):
            config.seed = prompt_seed
            config.max_height = 50.0
        elif any(k in lower for k in ["mountain", "alpine", "peak", "rocky"]):
            config.seed = prompt_seed
            config.max_height = 300.0
            config.noise_octaves = 8
        elif any(k in lower for k in ["forest", "woods", "trees", "jungle"]):
            config.seed = int.from_bytes(hashlib.sha256(prompt.encode('utf-8')).digest()[:4], 'big') % 10000
            config.tree_density = 0.002
            config.grass_density = 0.02
        elif any(k in lower for k in ["swamp", "marsh", "wetland", "bog"]):
            config.seed = prompt_seed
            config.min_height = -10.0
            config.max_height = 30.0
            config.grass_density = 0.015
        elif any(k in lower for k in ["plains", "field", "grassland", "prairie"]):
            config.seed = prompt_seed
            config.max_height = 30.0
            config.grass_density = 0.03

        # Size modifiers
        if any(k in lower for k in ["large", "huge", "massive", "vast"]):
            config.world_size = (config.world_size[0] * 2, config.world_size[1] * 2)
        elif any(k in lower for k in ["small", "tiny", "compact"]):
            config.world_size = (config.world_size[0] * 0.5, config.world_size[1] * 0.5)

        # Feature modifiers
        if any(k in lower for k in ["river", "stream", "water"]):
            config.metadata["has_river"] = True
        if any(k in lower for k in ["cave", "cavern", "underground"]):
            config.metadata["has_caves"] = True
        if any(k in lower for k in ["road", "path", "trail"]):
            config.metadata["has_paths"] = True

        return config

    def export_terrain(self, terrain_data: TerrainData, output_dir: Path,
                       formats: Optional[List[str]] = None) -> Dict[str, List[str]]:
        """Export terrain to various formats."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        formats = formats or ["heightmap", "mesh", "textures", "instances", "collision"]
        exported = {}

        if "heightmap" in formats:
            exported["heightmap"] = self._export_heightmap(terrain_data, output_dir)

        if "mesh" in formats:
            exported["mesh"] = self.mesher.export_meshes(terrain_data, output_dir)

        if "textures" in formats:
            exported["textures"] = self.texturing.export_textures(terrain_data, output_dir)

        if "instances" in formats:
            exported["instances"] = self.instancing.export_instances(terrain_data, output_dir)

        if "collision" in formats and terrain_data.collision_mesh:
            exported["collision"] = self.collision.export_collision(terrain_data, output_dir)

        # Export metadata
        metadata_path = output_dir / "terrain_metadata.json"
        import json
        metadata = {
            "config": {
                "size": terrain_data.config.size if terrain_data.config else None,
                "world_size": terrain_data.config.world_size if terrain_data.config else None,
                "max_height": terrain_data.config.max_height if terrain_data.config else None,
                "seed": terrain_data.config.seed if terrain_data.config else None,
            },
            "metadata": terrain_data.metadata,
            "exports": exported,
        }
        metadata_path.write_text(json.dumps(metadata, indent=2, default=str))
        exported["metadata"] = [str(metadata_path)]

        log.info(f"Exported terrain to {output_dir}")
        return exported

    def _export_heightmap(self, terrain_data: TerrainData, output_dir: Path) -> List[str]:
        """Export heightmap as PNG and raw data."""
        from PIL import Image

        exported = []

        # Normalize heightmap to 0-65535 for 16-bit PNG
        hm = terrain_data.heightmap
        hm_norm = ((hm - hm.min()) / (hm.max() - hm.min() + 1e-6) * 65535).astype(np.uint16)

        # Save as 16-bit PNG
        png_path = output_dir / "heightmap.png"
        Image.fromarray(hm_norm, mode="I;16").save(png_path)
        exported.append(str(png_path))

        # Save raw float32
        raw_path = output_dir / "heightmap.raw"
        hm.astype(np.float32).tofile(raw_path)
        exported.append(str(raw_path))

        # Save normal map
        nm = terrain_data.normalmap
        nm_img = ((nm * 0.5 + 0.5) * 255).astype(np.uint8)
        nm_path = output_dir / "normalmap.png"
        Image.fromarray(nm_img, mode="RGB").save(nm_path)
        exported.append(str(nm_path))

        return exported

    def get_terrain_info(self, terrain_data: TerrainData) -> Dict[str, Any]:
        """Get terrain statistics and info."""
        hm = terrain_data.heightmap
        return {
            "dimensions": f"{hm.shape[1]}x{hm.shape[0]}",
            "world_size": terrain_data.config.world_size if terrain_data.config else None,
            "height_range": [float(hm.min()), float(hm.max())],
            "height_mean": float(hm.mean()),
            "height_std": float(hm.std()),
            "lod_count": len(terrain_data.mesh_lods),
            "instance_counts": {k: len(v) for k, v in terrain_data.instances.items()},
            "has_collision": terrain_data.collision_mesh is not None,
        }


# Import at module level
import numpy as np