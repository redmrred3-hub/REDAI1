"""Generation profiles (Fast / Balanced / High Quality) shared by engines, API and Studio."""
from __future__ import annotations

from typing import Any, Dict

PROFILE_ALIASES = {
    "fast": "fast",
    "draft": "fast",
    "balanced": "balanced",
    "balanced_quality": "balanced",
    "high_quality": "high_quality",
    "high quality": "high_quality",
    "highquality": "high_quality",
    "quality": "high_quality",
    "detailed": "high_quality",
    "detailed_quality": "high_quality",
}

PROFILE_ORDER = ("fast", "balanced", "high_quality")

DEFAULT_PROFILES: Dict[str, Dict[str, int]] = {
    "fast": {
        "steps": 12,
        "guidance": 5,
        "octree_resolution": 192,
        "texture_resolution": 512,
        "paint_max_num_view": 4,
        "paint_resolution": 512,
    },
    "balanced": {
        "steps": 20,
        "guidance": 5,
        "octree_resolution": 256,
        "texture_resolution": 1024,
        "paint_max_num_view": 6,
        "paint_resolution": 512,
    },
    "high_quality": {
        "steps": 30,
        "guidance": 6,
        "octree_resolution": 384,
        "texture_resolution": 2048,
        "paint_max_num_view": 6,
        "paint_resolution": 768,
    },
}

_BOUNDS = {
    "steps": (1, 100),
    "guidance": (0, 20),
    "octree_resolution": (64, 512),
    "texture_resolution": (128, 2048),
    "paint_max_num_view": (2, 16),
    "paint_resolution": (128, 1024),
}


def _clamp(name: str, value: Any, fallback: int) -> int:
    low, high = _BOUNDS[name]
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        parsed = fallback
    return max(low, min(high, parsed))


def normalize_profile_name(name: str) -> str:
    key = str(name or "").strip().lower().replace("-", "_")
    return PROFILE_ALIASES.get(key, key)


def available_profiles(core: Any) -> Dict[str, Dict[str, int]]:
    """Configured generation profiles merged over built-in defaults, clamped to valid ranges."""
    configured = core.config.get("generation.profiles", None)
    if not isinstance(configured, dict):
        # Backwards compatibility with the earlier `generation.presets` block.
        configured = core.config.get("generation.presets", {})
    normalized: Dict[str, Dict[str, Any]] = {}
    if isinstance(configured, dict):
        for raw_name, values in configured.items():
            if not isinstance(values, dict):
                continue
            key = normalize_profile_name(raw_name)
            if key in PROFILE_ORDER:
                normalized[key] = values
    merged: Dict[str, Dict[str, int]] = {}
    for name in PROFILE_ORDER:
        base = DEFAULT_PROFILES[name]
        override = normalized.get(name, {})
        values = dict(base)
        values.update({k: v for k, v in override.items() if v is not None})
        merged[name] = {field: _clamp(field, values.get(field), base[field]) for field in _BOUNDS}
    return merged


def resolve_profile(core: Any, name: str) -> Dict[str, int]:
    """Return one profile's values by name (case-insensitive, common aliases accepted)."""
    profiles = available_profiles(core)
    key = normalize_profile_name(name)
    if key not in profiles:
        raise KeyError(f"Unknown generation profile '{name}'. Available: {', '.join(profiles)}")
    return profiles[key]


def profile_label(name: str) -> str:
    labels = {"fast": "Fast", "balanced": "Balanced", "high_quality": "High Quality"}
    key = normalize_profile_name(name)
    return labels.get(key, str(name).capitalize())


# Backwards-compatible aliases for the earlier preset-named API.
available_presets = available_profiles


def resolve_preset(core: Any, name: str) -> Dict[str, int]:
    return resolve_profile(core, name)


# Studio material preset names mapped to the Blender bridge material presets.
_BLENDER_MATERIAL_PRESETS = {
    "military_armor": "metal",
    "brushed_steel": "metal",
    "rusted_iron": "metal",
    "gold_brass": "metal",
    "cyber_neon_metal": "metal",
    "carbon_fiber": "custom",
    "weathered_concrete": "ceramic",
    "oak_wood": "wood",
    "matte_plastic": "plastic",
}
_VALID_BLENDER_PRESETS = {"metal", "plastic", "rubber", "wood", "ceramic", "glass", "emissive", "custom"}


def blender_material_preset(name: str) -> str:
    """Map a Studio PBR preset name to a Blender bridge material preset."""
    key = str(name or "").strip().lower()
    if key in _VALID_BLENDER_PRESETS:
        return key
    return _BLENDER_MATERIAL_PRESETS.get(key, "metal")
