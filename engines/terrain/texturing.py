"""Terrain Texturing — Splat mapping, material blending, detail textures, colormap generation."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

log = logging.getLogger("red_ai.terrain.texturing")


@dataclass
class TerrainLayer:
    """Single terrain texture layer."""
    name: str
    albedo: np.ndarray        # (H, W, 3) uint8
    normal: np.ndarray        # (H, W, 3) uint8
    roughness: np.ndarray     # (H, W) uint8
    metallic: np.ndarray      # (H, W) uint8
    ao: np.ndarray            # (H, W) uint8
    tile_size: float = 10.0   # World units per tile
    height_range: Tuple[float, float] = (0.0, 1.0)
    slope_range: Tuple[float, float] = (0.0, 90.0)
    mask: Optional[np.ndarray] = None  # Optional additional mask


class TerrainTexturing:
    """Handles terrain texturing: splat maps, material blending, detail textures."""

    # Default terrain layers (can be extended)
    DEFAULT_LAYERS = [
        {
            "name": "rock",
            "color": (120, 110, 100),
            "roughness": 0.9,
            "metallic": 0.0,
            "height_range": (0.7, 1.0),
            "slope_range": (45.0, 90.0),
        },
        {
            "name": "grass",
            "color": (60, 100, 40),
            "roughness": 0.8,
            "metallic": 0.0,
            "height_range": (0.2, 0.7),
            "slope_range": (0.0, 45.0),
        },
        {
            "name": "dirt",
            "color": (100, 80, 60),
            "roughness": 0.85,
            "metallic": 0.0,
            "height_range": (0.1, 0.5),
            "slope_range": (0.0, 60.0),
        },
        {
            "name": "sand",
            "color": (190, 170, 130),
            "roughness": 0.7,
            "metallic": 0.0,
            "height_range": (0.0, 0.3),
            "slope_range": (0.0, 30.0),
        },
        {
            "name": "snow",
            "color": (240, 240, 245),
            "roughness": 0.6,
            "metallic": 0.0,
            "height_range": (0.85, 1.0),
            "slope_range": (0.0, 90.0),
        },
    ]

    def __init__(self, core: Any):
        self.core = core
        self.layers: List[TerrainLayer] = []

    def generate_colormap(self, heightmap: np.ndarray, splatmap: np.ndarray,
                          config: Any) -> np.ndarray:
        """Vectorized biome-weighted terrain color map."""
        h, w = heightmap.shape
        colors = np.asarray([layer["color"] for layer in self.DEFAULT_LAYERS], dtype=np.float32)
        layer_count = min(int(splatmap.shape[-1]), len(colors))
        weights = np.asarray(splatmap[..., :layer_count], dtype=np.float32)
        color = np.einsum("hwc,cd->hwd", weights, colors[:layer_count])
        sums = weights.sum(axis=-1, keepdims=True)
        fallback = self._height_to_color_map(heightmap)
        valid = sums[..., 0] > 1e-8
        color[~valid] = fallback[~valid]
        return np.clip(color, 0, 255).astype(np.uint8)

    def _height_to_color_map(self, heightmap: np.ndarray) -> np.ndarray:
        norm = (heightmap - float(heightmap.min())) / max(1e-8, float(heightmap.max() - heightmap.min()))
        thresholds = [0.1, 0.2, 0.4, 0.6, 0.8]
        palette = np.asarray([
            [30, 60, 120], [190, 170, 130], [100, 80, 60],
            [60, 100, 40], [120, 110, 100], [240, 240, 245],
        ], dtype=np.uint8)
        indices = np.digitize(norm, thresholds)
        return palette[indices]

    def _height_to_color(self, height: float) -> np.ndarray:
        """Convert normalized height to color (fallback)."""
        if height < 0.1:
            return np.array([30, 60, 120], dtype=np.uint8)  # Deep water
        elif height < 0.2:
            return np.array([190, 170, 130], dtype=np.uint8)  # Sand
        elif height < 0.4:
            return np.array([100, 80, 60], dtype=np.uint8)  # Dirt
        elif height < 0.6:
            return np.array([60, 100, 40], dtype=np.uint8)  # Grass
        elif height < 0.8:
            return np.array([120, 110, 100], dtype=np.uint8)  # Rock
        else:
            return np.array([240, 240, 245], dtype=np.uint8)  # Snow

    def _compute_slope(self, heightmap: np.ndarray) -> np.ndarray:
        """Compute slope in degrees from heightmap."""
        h, w = heightmap.shape
        slope = np.zeros((h, w), dtype=np.float32)

        # Sobel gradients
        gy, gx = np.gradient(heightmap.astype(np.float32))
        slope_rad = np.arctan(np.sqrt(gx**2 + gy**2))
        slope = np.degrees(slope_rad)

        return slope

    def generate_splatmap(self, heightmap: np.ndarray, config: Any) -> np.ndarray:
        """Generate the canonical five-channel biome mask used by terrain generation."""
        from engines.terrain.procedural import ProceduralTerrain
        return ProceduralTerrain.generate_splatmap(heightmap, config)

    def generate_detail_textures(self, base_size: int = 512, seed: int = 42) -> Dict[str, np.ndarray]:
        """Generate repeatable procedural detail textures for each terrain layer."""
        detail_textures = {}
        rng = np.random.default_rng(int(seed))

        for layer_def in self.DEFAULT_LAYERS:
            name = layer_def["name"]
            color = np.array(layer_def["color"], dtype=np.float32) / 255.0
            detail_textures[name] = self._generate_detail_noise(base_size, color, rng)

        return detail_textures

    def _generate_detail_noise(
        self, size: int, base_color: np.ndarray, rng: Optional[np.random.Generator] = None
    ) -> np.ndarray:
        """Generate procedural detail texture."""
        # Multi-octave noise
        rng = rng or np.random.default_rng(42)
        noise = np.zeros((size, size), dtype=np.float32)
        for octave in range(4):
            freq = 2 ** octave
            amp = 0.5 ** octave
            # Simple value noise
            grid = rng.random((size // freq + 1, size // freq + 1), dtype=np.float32)
            # Bilinear upsample
            from scipy.ndimage import zoom
            upsampled = zoom(grid, freq, order=1)[:size, :size]
            noise += upsampled * amp

        noise = (noise - noise.min()) / (noise.max() - noise.min() + 1e-6)

        # Apply color variation
        texture = np.zeros((size, size, 3), dtype=np.float32)
        for c in range(3):
            texture[:, :, c] = base_color[c] * (0.8 + 0.4 * noise)

        return np.clip(texture * 255, 0, 255).astype(np.uint8)

    def blend_materials(self, layers: List[TerrainLayer], weights: np.ndarray) -> Dict[str, np.ndarray]:
        """Blend multiple material layers by weight."""
        h, w = weights.shape[:2]
        num_layers = len(layers)

        blended = {
            "albedo": np.zeros((h, w, 3), dtype=np.float32),
            "normal": np.zeros((h, w, 3), dtype=np.float32),
            "roughness": np.zeros((h, w), dtype=np.float32),
            "metallic": np.zeros((h, w), dtype=np.float32),
            "ao": np.zeros((h, w), dtype=np.float32),
        }

        for i, layer in enumerate(layers):
            if i >= weights.shape[2]:
                break
            w = weights[:, :, i:i+1]

            blended["albedo"] += layer.albedo.astype(np.float32) / 255.0 * w
            blended["normal"] += (layer.normal.astype(np.float32) / 127.5 - 1.0) * w
            blended["roughness"] += (layer.roughness.astype(np.float32) / 255.0) * w[:, :, 0]
            blended["metallic"] += (layer.metallic.astype(np.float32) / 255.0) * w[:, :, 0]
            blended["ao"] += (layer.ao.astype(np.float32) / 255.0) * w[:, :, 0]

        # Normalize normal map
        normal_len = np.linalg.norm(blended["normal"], axis=2, keepdims=True)
        normal_len[normal_len == 0] = 1.0
        blended["normal"] = blended["normal"] / normal_len

        # Convert back to uint8
        result = {
            "albedo": np.clip(blended["albedo"] * 255, 0, 255).astype(np.uint8),
            "normal": np.clip((blended["normal"] + 1.0) * 127.5, 0, 255).astype(np.uint8),
            "roughness": np.clip(blended["roughness"] * 255, 0, 255).astype(np.uint8),
            "metallic": np.clip(blended["metallic"] * 255, 0, 255).astype(np.uint8),
            "ao": np.clip(blended["ao"] * 255, 0, 255).astype(np.uint8),
        }

        return result

    def export_textures(self, terrain_data: Any, output_dir: Path) -> List[str]:
        """Export biome masks plus deterministic per-biome PBR texture sets."""
        import json

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        exported: List[str] = []

        colormap_path = output_dir / "colormap.png"
        Image.fromarray(terrain_data.colormap, mode="RGB").save(colormap_path)
        exported.append(str(colormap_path))

        for index in range(terrain_data.splatmap.shape[2]):
            layer_name = self.DEFAULT_LAYERS[index]["name"] if index < len(self.DEFAULT_LAYERS) else f"layer_{index}"
            channel = np.clip(terrain_data.splatmap[:, :, index] * 255.0, 0, 255).astype(np.uint8)
            mask_path = output_dir / f"splatmap_{layer_name}.png"
            Image.fromarray(channel, mode="L").save(mask_path)
            exported.append(str(mask_path))

        normal = np.clip((terrain_data.normalmap * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
        normal_path = output_dir / "normalmap.png"
        Image.fromarray(normal, mode="RGB").save(normal_path)
        exported.append(str(normal_path))

        albedo_path = output_dir / "albedo.png"
        Image.fromarray(terrain_data.colormap, mode="RGB").save(albedo_path)
        exported.append(str(albedo_path))

        # Produce lightweight, deterministic tiling maps for each biome. These
        # are real PBR channels, not a claim of scanned/photo-real source data.
        cfg = getattr(terrain_data, "config", None)
        seed = int(getattr(cfg, "seed", 42))
        resolution = int(np.clip(getattr(cfg, "texture_resolution", 512), 128, 1024))
        detail_maps = self.generate_detail_textures(base_size=resolution, seed=seed)
        pbr_dir = output_dir / "terrain_pbr"
        pbr_dir.mkdir(parents=True, exist_ok=True)
        manifest: Dict[str, Any] = {
            "coordinate_system": "Z-up",
            "texture_resolution": resolution,
            "seed": seed,
            "materials": {},
        }

        for index, layer in enumerate(self.DEFAULT_LAYERS):
            name = layer["name"]
            albedo = detail_maps[name]
            gray = albedo.astype(np.float32).mean(axis=2) / 255.0
            gy, gx = np.gradient(gray)
            strength = 3.0
            nx, ny, nz = -gx * strength, -gy * strength, np.ones_like(gray)
            norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-8
            normal_rgb = np.stack((
                (nx / norm * 0.5 + 0.5) * 255.0,
                (ny / norm * 0.5 + 0.5) * 255.0,
                (nz / norm * 0.5 + 0.5) * 255.0,
            ), axis=-1).clip(0, 255).astype(np.uint8)
            rough_value = int(round(float(layer["roughness"]) * 255.0))
            metal_value = int(round(float(layer["metallic"]) * 255.0))
            roughness = np.full((resolution, resolution), rough_value, dtype=np.uint8)
            metallic = np.full((resolution, resolution), metal_value, dtype=np.uint8)
            ao = np.full((resolution, resolution), 255, dtype=np.uint8)

            channels = {
                "albedo": albedo,
                "normal": normal_rgb,
                "roughness": roughness,
                "metallic": metallic,
                "ao": ao,
            }
            channel_paths: Dict[str, str] = {}
            for channel_name, pixels in channels.items():
                path = pbr_dir / f"{name}_{channel_name}.png"
                Image.fromarray(pixels).save(path)
                channel_paths[channel_name] = str(path)
                exported.append(str(path))
            manifest["materials"][name] = {
                "tile_size": float(getattr(cfg, "detail_texture_scale", 10.0)),
                "height_range": list(layer["height_range"]),
                "slope_range_degrees": list(layer["slope_range"]),
                "maps": channel_paths,
            }

        manifest_path = pbr_dir / "terrain_materials.json"
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        exported.append(str(manifest_path))
        return exported
