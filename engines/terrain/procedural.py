"""Deterministic CPU terrain height, erosion, normal, and biome generation."""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, zoom


class ProceduralTerrain:
    """Procedural terrain algorithms accepting TerrainConfig or explicit values."""

    def __init__(self, core: Any = None):
        self.core = core

    @staticmethod
    def generate_heightmap(
        size: Tuple[int, int] | Any = (512, 512),
        seed: int = 42,
        octaves: int = 6,
        persistence: float = 0.5,
        lacunarity: float = 2.0,
        scale: float = 1.0,
    ) -> np.ndarray:
        if not isinstance(size, (tuple, list)):
            cfg = size
            size = tuple(getattr(cfg, "size", (512, 512)))
            seed = int(getattr(cfg, "seed", seed))
            octaves = int(getattr(cfg, "noise_octaves", octaves))
            persistence = float(getattr(cfg, "noise_persistence", persistence))
            lacunarity = float(getattr(cfg, "noise_lacunarity", lacunarity))
            low = float(getattr(cfg, "min_height", 0.0))
            high = float(getattr(cfg, "max_height", 100.0))
        else:
            low, high = 0.0, 100.0

        h, w = (max(8, int(size[0])), max(8, int(size[1])))
        rng = np.random.default_rng(seed)
        result = np.zeros((h, w), dtype=np.float32)
        total_weight = 0.0
        frequency = 2
        amplitude = 1.0
        for _ in range(max(1, min(12, int(octaves)))):
            gh = max(2, min(h, int(np.ceil(h / max(1, frequency))) + 1))
            gw = max(2, min(w, int(np.ceil(w / max(1, frequency))) + 1))
            coarse = rng.standard_normal((gh, gw)).astype(np.float32)
            up = zoom(coarse, (h / gh, w / gw), order=1)
            up = up[:h, :w]
            if up.shape != (h, w):
                padded = np.zeros((h, w), dtype=np.float32)
                padded[:up.shape[0], :up.shape[1]] = up
                up = padded
            result += up * amplitude
            total_weight += amplitude
            amplitude *= float(persistence)
            frequency = max(2, int(round(frequency * float(lacunarity))))
        result /= max(total_weight, 1e-8)
        result -= float(result.min())
        span = float(result.max())
        if span > 1e-8:
            result /= span
        return (low + result * (high - low)).astype(np.float32)

    @staticmethod
    def apply_erosion(
        heightmap: np.ndarray,
        iterations: int | Any = 50000,
        strength: float = 0.3,
    ) -> np.ndarray:
        if not isinstance(iterations, (int, float)):
            cfg = iterations
            iterations = int(getattr(cfg, "erosion_iterations", 50000))
            strength = float(getattr(cfg, "erosion_strength", strength))
        data = np.asarray(heightmap, dtype=np.float32).copy()
        if data.ndim != 2 or min(data.shape) < 3 or int(iterations) <= 0:
            return data
        # Approximate hydraulic smoothing with bounded diffusion passes; avoids
        # a Python loop over tens of thousands of individual droplets.
        passes = max(1, min(12, int(np.sqrt(max(1, int(iterations))) / 20) + 1))
        alpha = float(np.clip(strength, 0.0, 1.0)) * 0.22
        for _ in range(passes):
            blurred = gaussian_filter(data, sigma=0.8, mode="nearest")
            data = data * (1.0 - alpha) + blurred * alpha
        return data.astype(np.float32)

    @staticmethod
    def compute_normals(heightmap: np.ndarray) -> np.ndarray:
        data = np.asarray(heightmap, dtype=np.float32)
        gy, gx = np.gradient(data)
        normals = np.stack((-gx, np.ones_like(data), -gy), axis=-1)
        lengths = np.linalg.norm(normals, axis=-1, keepdims=True)
        return (normals / np.maximum(lengths, 1e-8)).astype(np.float32)

    @staticmethod
    def generate_splatmap(heightmap: np.ndarray, config: Any = None) -> np.ndarray:
        data = np.asarray(heightmap, dtype=np.float32)
        norm = (data - data.min()) / max(1e-8, float(data.max() - data.min()))
        world_w, world_d = getattr(config, "world_size", (float(data.shape[1]), float(data.shape[0])))
        dx = float(world_w) / max(1, data.shape[1] - 1)
        dz = float(world_d) / max(1, data.shape[0] - 1)
        gy, gx = np.gradient(data, dz, dx)
        slope = np.degrees(np.arctan(np.hypot(gx, gy)))
        # Rock, grass, dirt, sand. Soft masks are normalized per texel.
        rock = np.clip((norm - 0.58) / 0.34, 0, 1) * np.clip(slope / 35.0, 0, 1)
        sand = np.clip((0.25 - norm) / 0.25, 0, 1)
        grass = np.clip(1.0 - np.abs(norm - 0.48) / 0.40, 0, 1) * np.clip(1.0 - slope / 55.0, 0, 1)
        dirt = np.clip(1.0 - np.abs(norm - 0.40) / 0.50, 0, 1) * 0.35
        snow = np.clip((norm - 0.86) / 0.14, 0, 1)
        weights = np.stack((rock, grass, dirt, sand, snow), axis=-1).astype(np.float32)
        total = weights.sum(axis=-1, keepdims=True)
        weights /= np.maximum(total, 1e-8)
        empty = total[..., 0] <= 1e-8
        weights[..., 1][empty] = 1.0
        return weights

    @staticmethod
    def generate_biomes(heightmap: np.ndarray) -> Dict[str, np.ndarray]:
        data = np.asarray(heightmap, dtype=np.float32)
        norm = (data - data.min()) / max(1e-8, float(data.max() - data.min()))
        return {
            "water": norm < 0.08,
            "sand": (norm >= 0.08) & (norm < 0.22),
            "dirt": (norm >= 0.22) & (norm < 0.42),
            "grass": (norm >= 0.42) & (norm < 0.70),
            "rock": (norm >= 0.70) & (norm < 0.92),
            "snow": norm >= 0.92,
        }
