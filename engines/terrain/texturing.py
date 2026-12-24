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
        """Generate splatmap (weight maps for texture layers)."""
        h, w = heightmap.shape
        num_layers = len(self.DEFAULT_LAYERS)
        splatmap = np.zeros((h, w, num_layers), dtype=np.float32)

        # Normalize heightmap
        hm_norm = (heightmap - heightmap.min()) / (heightmap.max() - heightmap.min() + 1e-6)
        slope = self._compute_slope(heightmap)
        slope_norm = slope / 90.0

        # Compute weights for each layer
        for i, layer_def in enumerate(self.DEFAULT_LAYERS):
            h_min, h_max = layer_def["height_range"]
            s_min, s_max = layer_def["slope_range"]

            # Height weight
            height_weight = np.clip((hm_norm - h_min) / (h_max - h_min + 1e-6), 0, 1)
            height_weight = np.where((hm_norm >= h_min) & (hm_norm <= h_max), 1.0,
                                    1.0 - np.abs(hm_norm - (h_min + h_max) / 2) / ((h_max - h_min) / 2 + 1e-6))
            height_weight = np.clip(height_weight, 0, 1)

            # Slope weight
            slope_weight = np.clip((slope_norm - s_min/90) / (s_max/90 - s_min/90 + 1e-6), 0, 1)
            slope_weight = np.where((slope_norm >= s_min/90) & (slope_norm <= s_max/90), 1.0,
                                   1.0 - np.abs(slope_norm - (s_min/90 + s_max/90) / 2) / ((s_max - s_min)/90 / 2 + 1e-6))
            slope_weight = np.clip(slope_weight, 0, 1)

            # Combine
            weight = height_weight * slope_weight
            splatmap[:, :, i] = weight

        # Normalize so weights sum to 1
        weight_sum = splatmap.sum(axis=2, keepdims=True)
        weight_sum[weight_sum == 0] = 1.0
        splatmap = splatmap / weight_sum

        return splatmap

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
        """Export all terrain textures."""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        exported = []

        # Export colormap
        cm_path = output_dir / "colormap.png"
        Image.fromarray(terrain_data.colormap, mode="RGB").save(cm_path)
        exported.append(str(cm_path))

        # Export splatmap channels
        for i in range(terrain_data.splatmap.shape[2]):
            layer_name = self.DEFAULT_LAYERS[i]["name"] if i < len(self.DEFAULT_LAYERS) else f"layer_{i}"
            channel = (terrain_data.splatmap[:, :, i] * 255).astype(np.uint8)
            ch_path = output_dir / f"splatmap_{layer_name}.png"
            Image.fromarray(channel, mode="L").save(ch_path)
            exported.append(str(ch_path))

        # Export normal map
        nm = terrain_data.normalmap
        nm_img = ((nm * 0.5 + 0.5) * 255).astype(np.uint8)
        nm_path = output_dir / "normalmap.png"
        Image.fromarray(nm_img, mode="RGB").save(nm_path)
        exported.append(str(nm_path))

        # Export combined material texture (albedo with splat blending)
        # This would require the actual layer textures
        # For now, export the colormap as albedo
        albedo_path = output_dir / "albedo.png"
        Image.fromarray(terrain_data.colormap, mode="RGB").save(albedo_path)
        exported.append(str(albedo_path))

        return exported