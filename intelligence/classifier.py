"""Task classification and natural-language intent parsing for RED AI."""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import List, Optional


@dataclass
class IntentMatch:
    primary_task: str
    confidence: float
    secondary_tasks: List[str] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)


_BLENDER_PATTERNS = re.compile(
    r"\b(blender|open blender|bpy|cube|sphere|cylinder|table|chair|camera|lighting|light|"
    r"unwrap|uvs?|bevel|subdivide|decimate|remesh|modifier|scene|collection|move|rotate|scale|"
    r"animate|animation|turntable|rig|rigging|armature|skeleton|bones?|skinning|keyframe|"
    r"hard\s*ops|hardops|hops|boxcutter|box\s*cutter|render\s+preview)\b",
    re.IGNORECASE,
)
_MATERIAL_PATTERNS = re.compile(
    r"\b(material|materials|texture|textures|pbr|albedo|roughness|metallic|metal|wood|wooden|"
    r"concrete|rust|rusted|steel|armor|titanium|brass|gold|paint|shader|color|skin|bake|baked|ao|normal\s*map|curvature)\b",
    re.IGNORECASE,
)
_EXPLICIT_MATERIAL_REQUEST = re.compile(
    r"\b(material|materials|texture|textures|pbr|albedo|roughness|metallic|shader|retexture|uv\s*texture|bake\s+(?:ao|normal|pbr|textures?|maps?|curvature))\b",
    re.IGNORECASE,
)
_BAKE_PATTERNS = re.compile(
    r"\b(bake|baked|baking)\b.*\b(ao|ambient occlusion|normal|roughness|combined|diffuse|curvature|cavity|textures?|maps?|pbr|anim|animation|keyframes?)\b|\bbake\s+(?:ao|normals?|textures?|maps?|animation|action)\b",
    re.IGNORECASE,
)
_ANIM_PATTERNS = re.compile(
    r"\b(animate|animation|turntable|rig|rigging|armature|skeleton|bones?|keyframe|walk\s*cycle|idle\s*pose|hover\s*anim|wave\s*anim)\b",
    re.IGNORECASE,
)
_BLENDER_DIRECT_PHRASES = (
    "open blender",
    "in blender",
    "create a cube",
    "add a camera",
    "create lighting",
    "add lighting",
    "unwrap the uv",
    "wooden table",
    "modify this object",
    "scene",
    "bevel",
    "subdivide",
    "hard ops",
    "hardops",
    "hops",
    "boxcutter",
    "box cutter",
    "armature",
    "rig",
    "turntable",
    "animate",
    "render preview",
)
_GEOMETRY_PATTERNS = re.compile(
    r"\b(detailed|detail|optimize|optimise|cleanup|clean up|repair|normals|retopo|simplify|"
    r"reduce faces|decimate|low poly|watertight|manifold|fix mesh)\b",
    re.IGNORECASE,
)
_INSPECT_PATTERNS = re.compile(
    r"\b(inspect|audit|check\s+(?:mesh|active mesh|this mesh|topology|uvs?|poly(?:count)?|geometry|scale)|"
    r"validate\s+mesh|how many\s+(?:tris|triangles|faces|verts|vertices|polys?)|(?:active|this|current)\s+(?:poly|triangle)\s*count)\b",
    re.IGNORECASE,
)
_ADVISORY_PATTERNS = re.compile(
    r"(?:^\s*(?:what|how\s+(?:to|do|should|can)|why|which|where|when|who|help|capabilities|status|explain|suggest|recommend|advise)\b|\?\s*$)",
    re.IGNORECASE,
)
_CREATION_PATTERNS = re.compile(
    r"\b(create|generate|make|build|design|synthesize|craft|render|produce)\b",
    re.IGNORECASE,
)
_IMAGE_REF_PATTERNS = re.compile(
    r"\b(from image|this image|uploaded image|photo|picture|reference image|image to 3d|img2?3d)\b",
    re.IGNORECASE,
)


def _append_unique(lst: List[str], item: str) -> None:
    if item not in lst:
        lst.append(item)


def classify_intent(
    prompt: str = "",
    has_image: bool = False,
    has_mesh: bool = False,
) -> IntentMatch:
    """Classify a user request into one primary RED AI task plus optional follow-up stages."""
    text = (prompt or "").strip()
    lower = text.lower()
    reasons: List[str] = []
    secondary: List[str] = []

    def _collect_secondary(exclude: str) -> None:
        if exclude != "material_texture" and (_EXPLICIT_MATERIAL_REQUEST.search(lower) or (_BAKE_PATTERNS.search(lower) and "blender" not in lower)):
            _append_unique(secondary, "material_texture")
        if exclude != "blender_operation" and ("blender" in lower or _ANIM_PATTERNS.search(lower)):
            _append_unique(secondary, "blender_operation")

    if has_image and (not text or _IMAGE_REF_PATTERNS.search(lower) or not _BLENDER_PATTERNS.search(lower)):
        if _MATERIAL_PATTERNS.search(lower) and has_mesh:
            reasons.append("Mesh and material keywords present alongside image reference")
            _collect_secondary("material_texture")
            return IntentMatch("material_texture", 0.90, secondary, reasons)
        reasons.append("Image input provided for Image-to-3D generation")
        _collect_secondary("image_to_3d")
        return IntentMatch("image_to_3d", 0.94, secondary, reasons)

    if _INSPECT_PATTERNS.search(lower) and not _CREATION_PATTERNS.search(lower) and "blender" not in lower:
        reasons.append("Mesh inspection and topology audit request detected")
        return IntentMatch("inspect_asset", 0.92, [], reasons)

    if _ADVISORY_PATTERNS.search(lower) and not _CREATION_PATTERNS.search(lower) and not _BLENDER_PATTERNS.search(lower) and not _BAKE_PATTERNS.search(lower):
        reasons.append("Conversational question or 3D engineering advisory request detected")
        return IntentMatch("assistant_advice", 0.90, [], reasons)

    # Explicit Blender / animation / rigging / Cycles-baking command
    wants_blender_direct = (
        "blender" in lower
        or ("bake" in lower and _ANIM_PATTERNS.search(lower))
        or (
            _BLENDER_PATTERNS.search(lower)
            and any(kw in lower for kw in _BLENDER_DIRECT_PHRASES)
        )
    )
    if wants_blender_direct and not (
        _CREATION_PATTERNS.search(lower)
        and re.search(r"\b(vehicle|tank|ship|spaceship|mech|robot|building|bunker|weapon|rifle|sword|crate|barrel|drone|helmet|dragon)\b", lower)
        and "in blender" not in lower
        and "open blender" not in lower
    ):
        reasons.append("Explicit Blender operation, animation, rigging, or scene instruction detected")
        if _EXPLICIT_MATERIAL_REQUEST.search(lower):
            _append_unique(secondary, "material_texture")
        return IntentMatch("blender_operation", 0.93, secondary, reasons)

    # Requests modifying/optimizing an existing mesh
    if _GEOMETRY_PATTERNS.search(lower) and (
        has_mesh or any(ref in lower for ref in ("this object", "this model", "this mesh", "the mesh", "it", "optimize", "decimate", "repair"))
    ):
        reasons.append("Geometry optimization/detailing request on existing model")
        _collect_secondary("geometry_process")
        return IntentMatch("geometry_process", 0.89, secondary, reasons)

    # Baking / PBR texturing on existing mesh
    if (_MATERIAL_PATTERNS.search(lower) or _BAKE_PATTERNS.search(lower)) and (
        has_mesh
        or _EXPLICIT_MATERIAL_REQUEST.search(lower)
        or _BAKE_PATTERNS.search(lower)
        or any(ref in lower for ref in ("this object", "this model", "this mesh", "add materials", "apply a material", "apply "))
    ) and not _CREATION_PATTERNS.search(lower):
        reasons.append("Material/texture/baking request on model")
        _collect_secondary("material_texture")
        return IntentMatch("material_texture", 0.91, secondary, reasons)

    if text and _CREATION_PATTERNS.search(lower):
        reasons.append("3D asset creation prompt detected")
        _collect_secondary("text_to_3d")
        return IntentMatch("text_to_3d", 0.88, secondary, reasons)

    if has_mesh and _BLENDER_PATTERNS.search(lower):
        _collect_secondary("blender_operation")
        return IntentMatch("blender_operation", 0.84, secondary, ["Mesh context with Blender/animation keywords"])

    if text:
        reasons.append("Defaulting free-form object description to Text-to-3D pipeline")
        _collect_secondary("text_to_3d")
        return IntentMatch("text_to_3d", 0.72, secondary, reasons)

    if has_mesh:
        return IntentMatch("inspect_asset", 0.75, [], ["Mesh provided without prompt; defaulting to topology inspection"])

    return IntentMatch("assistant_advice", 0.60, [], ["No prompt, image, or mesh provided; returning assistant guidance"])
