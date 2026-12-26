"""Stage 2/3: 3D Concept Prompt Enhancement & Workflow Advisory Helpers."""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

_COMMAND_PREFIX_RE = re.compile(
    r"^\s*(?:please\s+|can\s+you\s+|could\s+you\s+|i\s+want\s+(?:you\s+)?to\s+|help\s+me\s+)?"
    r"(?:create|generate|make|build|design|model|produce|synthesize|render|craft|draw|give\s+me)\s+(?:a|an|the)?\s*",
    re.IGNORECASE,
)
_DIM_STRIP_RE = re.compile(
    r"\b\d+(?:\.\d+)?\s*(?:m|cm|mm|ft)?\s*[x×by]+\s*\d+(?:\.\d+)?\s*(?:m|cm|mm|ft)?"
    r"(?:\s*[x×by]+\s*\d+(?:\.\d+)?\s*(?:m|cm|mm|ft)?)?",
    re.IGNORECASE,
)
_TRAILING_CMD_RE = re.compile(
    r"\b(?:for\s+unreal(?:\s+engine)?(?:\s*5\.?\d*)?|and\s+prepare.*|and\s+export.*|in\s+blender|with\s+materials?)\b.*$",
    re.IGNORECASE,
)

_ARCHETYPE_HINTS: Dict[str, str] = {
    "vehicle": "armored hard-surface proportions, distinct wheels/treads, crisp silhouette, cohesive chassis",
    "building": "complete architectural structure, distinct roof and facade bays, solid grounded silhouette",
    "furniture": "balanced joinery proportions, clear structural legs and frame, studio product presentation",
    "weapon": "crisp mechanical profile, clear silhouette separation, detailed receiver or blade geometry",
    "character_mech": "symmetrical T-pose or hero stance, articulated limbs, clean armor plating silhouette",
    "nature": "organic sculpted silhouette, crisp layered canopy or mineral facets, clean base",
    "prop": "clean hero prop silhouette, structural ribs and fasteners, crisp industrial surface",
    "primitive": "clean geometric form, smooth bevels, sharp studio definition",
    "generic_object": "coherent single solid object, well-defined silhouette, rich geometric detail",
}

_MATERIAL_TO_VISUAL: Dict[str, str] = {
    "military_armor": "matte olive tactical armor panels, subtle metallic edge wear",
    "weathered_concrete": "weathered architectural concrete, cracked plaster and surface patina",
    "oak_wood": "natural carved oak wood grain, warm satin timber finish",
    "brushed_steel": "machined brushed steel, clean specular metallic highlights",
    "carbon_fiber": "stealth matte carbon weave panels, dark satin finish",
    "rusted_iron": "oxidized weathered iron with subtle metallic bare steel edges",
    "matte_plastic": "injected satin polymer finish, crisp molding seams",
    "cyber_neon_metal": "dark anodized chassis with crisp red emissive accent trim",
    "gold_brass": "aged machined brass and bronze metallic detailing",
    "titanium_scifi": "light titanium aerospace plating, recessed panel lines",
}


def extract_subject(prompt: str) -> str:
    """Strip command wrappers, dimension strings, and trailing export clauses from a prompt."""
    clean = (prompt or "").strip()
    clean = _COMMAND_PREFIX_RE.sub("", clean)
    clean = _DIM_STRIP_RE.sub("", clean)
    clean = _TRAILING_CMD_RE.sub("", clean)
    clean = re.sub(r"\s+", " ", clean).strip(" .,:;-")
    return clean or (prompt or "").strip()


def enhance_3d_prompt(
    prompt: str,
    style: Optional[str] = None,
    archetype: str = "generic_object",
    material_preset: Optional[str] = None,
) -> str:
    """Rewrite a user prompt into a single-object studio prompt optimized for Image-to-3D."""
    subject = extract_subject(prompt)
    style_text = (style or "").strip()
    if style_text.lower() in {"", "neutral", "default"}:
        style_text = "realistic game-ready 3D asset"

    arch_hint = _ARCHETYPE_HINTS.get(archetype, _ARCHETYPE_HINTS["generic_object"])
    mat_hint = _MATERIAL_TO_VISUAL.get(material_preset or "", "")
    mat_clause = f", {mat_hint}" if mat_hint else ""

    return (
        f"studio 3D product render of a single {subject}, {style_text}{mat_clause}, "
        f"{arch_hint}, three-quarter isometric front view, whole object completely visible with margin, "
        "centered on pure solid uniform white background, soft diffused studio lighting, crisp silhouette, no text, no floor shadow"
    )


def recommend_generation_profile(
    archetype: str,
    prompt: str = "",
    wants_more_detail: bool = False,
    wants_optimization: bool = False,
) -> Dict[str, Any]:
    """Recommend practical 3D settings and poly targets for the given object type."""
    lower = (prompt or "").lower()
    if wants_more_detail or any(k in lower for k in ("hero", "realistic", "detailed", "ultra", "showcase")):
        steps, octree, target_faces = 35, 320, 45000
    elif wants_optimization or any(k in lower for k in ("mobile", "low poly", "fast", "draft", "game")):
        steps, octree, target_faces = 20, 192, 12000
    elif archetype in {"building", "vehicle", "character_mech"}:
        steps, octree, target_faces = 28, 256, 35000
    else:
        steps, octree, target_faces = 25, 256, 20000

    return {
        "recommended_steps": steps,
        "recommended_octree_resolution": octree,
        "recommended_target_faces": target_faces,
        "recommended_texture_resolution": 1024 if target_faces >= 25000 else 512,
    }


def workflow_suggestions(
    active_mesh_path: Optional[str],
    last_task_type: Optional[str],
    geometry_stats: Optional[Dict[str, Any]] = None,
    has_material: bool = False,
) -> List[str]:
    """Return concrete, high-value next prompts tailored to the active 3D asset state."""
    if not active_mesh_path:
        return [
            "Create a futuristic military armored vehicle",
            "Generate a realistic abandoned industrial building 6m x 5m x 4m",
            "Build a stylized mech robot in Blender / CPU fallback",
            "What GPU models and workflows are ready right now?",
        ]

    suggestions: List[str] = []
    if geometry_stats:
        faces = int(geometry_stats.get("faces", 0))
        if not geometry_stats.get("has_uvs"):
            suggestions.append("Repair geometry and unwrap clean UVs on this model")
        if faces > 40000:
            suggestions.append("Optimize this mesh to 20000 faces for real-time performance")
        elif faces < 2500 and last_task_type != "geometry_process":
            suggestions.append("Make this object more detailed")
    else:
        suggestions.append("Inspect this mesh topology and UV readiness")

    if not has_material:
        suggestions.append("Bake AO + Curvature and apply weathered military armor PBR material")
    else:
        suggestions.append("Rig armature, animate turntable 120 frames, and bake AO in Blender")

    suggestions.append("Export this model as FBX")
    suggestions.append("Open Blender and add a camera and studio lighting for this object")
    return suggestions[:4]
