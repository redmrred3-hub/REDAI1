"""Speed / detail presets shared by the 3D engines and the Studio UI."""
from __future__ import annotations

from typing import Any, Dict

DEFAULT_PRESETS: Dict[str, Dict[str, int]] = {
    "fast": {"steps": 12, "octree_resolution": 192, "texture_resolution": 512},
    "balanced": {"steps": 20, "octree_resolution": 256, "texture_resolution": 1024},
    "detailed": {"steps": 30, "octree_resolution": 384, "texture_resolution": 2048},
}

_BOUNDS = {
    "steps": (1, 100),
    "octree_resolution": (64, 512),
    "texture_resolution": (128, 2048),
}


def _clamp(name: str, value: Any, fallback: int) -> int:
    low, high = _BOUNDS[name]
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = fallback
    return max(low, min(high, parsed))


def available_presets(core: Any) -> Dict[str, Dict[str, int]]:
    """Configured presets merged over the built-in defaults, clamped to valid ranges."""
    configured = core.config.get("generation.presets", {})
    merged: Dict[str, Dict[str, int]] = {}
    names = list(DEFAULT_PRESETS.keys())
    if isinstance(configured, dict):
        for name in configured:
            key = str(name).strip().lower()
            if key and key not in names:
                names.append(key)
    for name in names:
        base = DEFAULT_PRESETS.get(name, DEFAULT_PRESETS["balanced"])
        override = configured.get(name) if isinstance(configured, dict) else None
        values = dict(base)
        if isinstance(override, dict):
            values.update(override)
        merged[name] = {
            field: _clamp(field, values.get(field), base[field])
            for field in ("steps", "octree_resolution", "texture_resolution")
        }
    return merged


def available_profiles(core: Any) -> list[str]:
    """Return available profile names."""
    return list(available_presets(core).keys())


def profile_label(name: str) -> str:
    """Format a human-readable label for a profile/preset name."""
    clean = str(name or "").strip().lower()
    labels = {
        "fast": "Fast (Low VRAM / Quick Preview)",
        "balanced": "Balanced (Recommended Standard)",
        "detailed": "Detailed (High Quality / Heavy VRAM)",
    }
    return labels.get(clean, clean.title())

