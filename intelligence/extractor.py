"""Structured prompt parameter, style, material, and dimension extraction."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from intelligence.prompt_enhancer import enhance_3d_prompt, extract_subject, recommend_generation_profile


_STYLE_KEYWORDS = [
    "futuristic",
    "realistic",
    "abandoned",
    "cyberpunk",
    "sci-fi",
    "military",
    "industrial",
    "medieval",
    "stylized",
    "minimalist",
    "weathered",
    "damaged",
    "clean",
    "low poly",
    "high detail",
]

_ARCHETYPES = {
    "vehicle": ("vehicle", "tank", "car", "truck", "rover", "apc", "ship", "spaceship", "starfighter", "shuttle", "aircraft", "drone"),
    "building": ("building", "house", "bunker", "warehouse", "tower", "factory", "ruin", "structure", "bridge", "outpost"),
    "furniture": ("table", "chair", "desk", "bench", "cabinet", "shelf"),
    "weapon": ("rifle", "sword", "katana", "cannon", "turret", "blade", "shield", "axe", "pistol", "blaster", "gun"),
    "character_mech": ("mech", "robot", "android", "cyborg", "bot", "character", "knight", "soldier"),
    "nature": ("tree", "rock", "boulder", "crystal", "pine", "stone"),
    "primitive": ("cube", "box", "sphere", "cylinder", "cone", "plane", "torus", "monkey"),
    "prop": ("barrel", "container", "crate", "helmet", "console", "generator", "lantern", "chest", "pillar", "pedestal", "archway"),
}

_MATERIAL_PRESETS = {
    "military_armor": ("military", "armor", "armored", "tank", "olive", "camo", "kevlar"),
    "weathered_concrete": ("abandoned", "concrete", "ruin", "building", "brick", "wall", "bunker", "stone"),
    "oak_wood": ("wood", "wooden", "oak", "timber", "plank", "table", "chair"),
    "gold_brass": ("gold", "golden", "brass", "bronze", "copper", "gilded"),
    "titanium_scifi": ("titanium", "aerospace", "alloy", "spaceship", "hull"),
    "brushed_steel": ("steel", "metal", "iron", "chrome", "metallic", "futuristic", "sword"),
    "carbon_fiber": ("carbon", "cyberpunk", "sci-fi", "drone", "stealth"),
    "rusted_iron": ("rust", "rusted", "corroded", "scrap"),
    "matte_plastic": ("plastic", "polymer", "matte"),
    "cyber_neon_metal": ("neon", "glow", "emissive", "cyber"),
}

_DIM_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(m|cm|mm|ft)?\s*[x×by]+\s*(\d+(?:\.\d+)?)\s*(m|cm|mm|ft)?(?:\s*[x×by]+\s*(\d+(?:\.\d+)?)\s*(m|cm|mm|ft)?)?",
    re.IGNORECASE,
)
_FACES_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*(k)?\s*(?:faces|tris|triangles|polys|polygons)\b", re.IGNORECASE)
_TEX_RES_RE = re.compile(r"\b(256|512|1024|2048)\s*(?:px|resolution)?\b", re.IGNORECASE)
_FRAMES_RE = re.compile(r"\b(\d+)\s*frames?\b", re.IGNORECASE)
_FPS_RE = re.compile(r"\b(\d+)\s*fps\b", re.IGNORECASE)


def _to_meters(value: str, unit: Optional[str]) -> float:
    num = float(value)
    u = (unit or "m").lower()
    if u == "cm":
        return num / 100.0
    if u == "mm":
        return num / 1000.0
    if u == "ft":
        return num * 0.3048
    return num


def _extract_bake_and_anim(lower: str) -> Dict[str, Any]:
    bake_types: List[str] = []
    wants_bake = bool(re.search(r"\b(?:bake|baked|baking|ambient\s+occlusion|curvature|cavity)\b", lower))
    if wants_bake:
        if re.search(r"\b(?:ao|ambient\s+occlusion|cavity|curvature)\b", lower):
            bake_types.append("AO")
        if re.search(r"\bnormal(?:s|\s*map)?\b", lower):
            bake_types.append("NORMAL")
        if re.search(r"\broughness\b", lower):
            bake_types.append("ROUGHNESS")
        if re.search(r"\bdiffuse|albedo|base\s*color\b", lower):
            bake_types.append("DIFFUSE")
        if re.search(r"\bcombined|all\s+maps|full\s+pbr|lightmap\b", lower):
            bake_types.append("COMBINED")
        if not bake_types:
            bake_types = ["AO", "NORMAL"]

    wants_rig = bool(re.search(r"\b(?:rig|rigging|armature|skeleton|bones?|skinning)\b", lower))
    rig_preset = "spine_chain"
    if "biped" in lower or "character" in lower or "robot" in lower or "mech" in lower:
        rig_preset = "biped_simple"
    elif "turret" in lower or "tank" in lower:
        rig_preset = "turret_rig"
    elif "limb" in lower or "arm" in lower:
        rig_preset = "mech_limb"
    elif "single" in lower:
        rig_preset = "single_bone"

    wants_anim = bool(
        re.search(r"\b(?:animate|animation|turntable|spin|hover|float|wave|walk|idle|recoil|pulse|bounce)\b", lower)
    )
    anim_type = "turntable"
    for kw, preset in (
        ("wave", "wave"),
        ("hover", "hover"),
        ("float", "hover"),
        ("walk", "walk_bounce"),
        ("idle", "idle_breathe"),
        ("breathe", "idle_breathe"),
        ("recoil", "recoil"),
        ("pulse", "pulse"),
        ("bounce", "walk_bounce"),
        ("spin", "turntable"),
        ("turntable", "turntable"),
    ):
        if kw in lower:
            anim_type = preset
            break

    fm = _FRAMES_RE.search(lower)
    fps_m = _FPS_RE.search(lower)
    frames = max(12, min(1200, int(fm.group(1)))) if fm else 120
    fps = max(12, min(120, int(fps_m.group(1)))) if fps_m else 24
    wants_bake_anim = bool(re.search(r"\bbake\s+(?:anim(?:ation)?|keyframes?|action|rig)\b", lower))

    return {
        "wants_bake": wants_bake,
        "bake_types": bake_types,
        "wants_rig": wants_rig,
        "rig_preset": rig_preset,
        "wants_animation": wants_anim,
        "animation_type": anim_type,
        "animation_frames": frames,
        "animation_fps": fps,
        "wants_bake_animation": wants_bake_anim,
        "wants_hardops": bool(re.search(r"\b(?:hard\s*ops|hardops|hops|c?sharpen|weighted\s*normal)\b", lower)),
        "wants_boxcutter": bool(re.search(r"\b(?:box\s*cutter|boxcutter|bc\s+cut|cut\s+(?:\d+\s+)?vents?|slots?)\b", lower)),
    }


def extract_parameters(prompt: str = "") -> Dict[str, Any]:
    """Extract styles, archetype, dimensions, quality, baking, and animation targets."""
    text = (prompt or "").strip()
    lower = text.lower()

    styles: List[str] = [s for s in _STYLE_KEYWORDS if s in lower]

    archetype = "generic_object"
    for cat, terms in _ARCHETYPES.items():
        if any(re.search(rf"\b{re.escape(t)}\b", lower) for t in terms):
            archetype = cat
            break

    material_preset = None
    for preset, terms in _MATERIAL_PRESETS.items():
        if any(re.search(rf"\b{re.escape(t)}\b", lower) for t in terms):
            material_preset = preset
            break

    dimensions = None
    dim_match = _DIM_RE.search(text)
    if dim_match:
        u1 = dim_match.group(2) or dim_match.group(4) or dim_match.group(6) or "m"
        u2 = dim_match.group(4) or u1
        u3 = dim_match.group(6) or u2
        dims = {
            "width_m": round(_to_meters(dim_match.group(1), u1), 4),
            "depth_m": round(_to_meters(dim_match.group(3), u2), 4),
        }
        if dim_match.group(5):
            dims["height_m"] = round(_to_meters(dim_match.group(5), u3), 4)
        dimensions = dims

    # Quality / resolution tuning from natural language
    steps = 25
    octree_resolution = 256
    if any(k in lower for k in ("high detail", "more detailed", "detailed", "ultra", "realistic")):
        steps = 35
        octree_resolution = 320
    elif any(k in lower for k in ("fast", "draft", "quick", "preview", "low poly")):
        steps = 20
        octree_resolution = 192

    target_faces = None
    f_match = _FACES_RE.search(text)
    if f_match:
        val = float(f_match.group(1))
        if f_match.group(2):
            val *= 1000.0
        target_faces = max(500, min(250000, int(round(val))))

    tex_match = _TEX_RES_RE.search(text)
    texture_resolution = int(tex_match.group(1)) if tex_match else 1024

    subject = extract_subject(text)
    resolved_preset = material_preset or "brushed_steel"
    style_str = ", ".join(styles) if styles else "neutral"
    enhanced_prompt = enhance_3d_prompt(
        prompt=text,
        style=style_str,
        archetype=archetype,
        material_preset=resolved_preset,
    )
    wants_detail = any(k in lower for k in ("more detailed", "higher detail", "subdivide", "add detail"))
    wants_opt = any(k in lower for k in ("optimize", "optimise", "decimate", "low poly", "reduce"))
    profile = recommend_generation_profile(
        archetype=archetype,
        prompt=text,
        wants_more_detail=wants_detail,
        wants_optimization=wants_opt,
    )
    extra_hints = _extract_bake_and_anim(lower)

    # Clean asset name suggestion
    words = [re.sub(r"[^a-zA-Z0-9]", "", w) for w in text.split()]
    stop = {"a", "an", "the", "create", "generate", "make", "build", "add", "to", "this", "model", "object", "open", "blender", "and", "for"}
    filtered = [w for w in words if w and w.lower() not in stop]
    asset_name = "_".join(filtered[:4]) or "RED_AI_Asset"

    return {
        "subject": subject,
        "enhanced_prompt": enhanced_prompt,
        "styles": styles,
        "style": style_str,
        "archetype": archetype,
        "material_preset": resolved_preset,
        "dimensions": dimensions,
        "steps": steps,
        "guidance": 5.0,
        "octree_resolution": octree_resolution,
        "target_faces": target_faces,
        "texture_resolution": texture_resolution,
        "recommended_profile": profile,
        "asset_name": asset_name,
        "wants_more_detail": wants_detail,
        "wants_optimization": wants_opt,
        **extra_hints,
    }
