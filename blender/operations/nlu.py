"""Stage 8->9 Natural Language Understanding & Parameter Resolution for Blender 5.1."""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from engines.texture.pbr_generator import MATERIAL_PRESETS, resolve_preset_name

_MATERIAL_LIBRARY: Dict[str, Dict[str, Any]] = {
    "dark_walnut": {"preset": "wood", "name": "M_Dark_Walnut", "base_color": [0.16, 0.08, 0.04, 1.0], "roughness": 0.42, "metallic": 0.0},
    "walnut": {"preset": "wood", "name": "M_Dark_Walnut", "base_color": [0.18, 0.09, 0.045, 1.0], "roughness": 0.44, "metallic": 0.0},
    "polished_oak": {"preset": "wood", "name": "M_Polished_Oak", "base_color": [0.48, 0.28, 0.13, 1.0], "roughness": 0.22, "metallic": 0.0},
    "oak_wood": {"preset": "wood", "name": "M_Oak_Wood", "base_color": [0.42, 0.24, 0.12, 1.0], "roughness": 0.56, "metallic": 0.0},
    "brushed_steel": {"preset": "metal", "name": "M_Brushed_Steel", "base_color": [0.66, 0.69, 0.73, 1.0], "roughness": 0.26, "metallic": 0.95},
    "dark_industrial": {"preset": "metal", "name": "M_Dark_Industrial", "base_color": [0.14, 0.15, 0.18, 1.0], "roughness": 0.46, "metallic": 0.80},
    "weathered_concrete": {"preset": "custom", "name": "M_Concrete", "base_color": [0.42, 0.41, 0.39, 1.0], "roughness": 0.88, "metallic": 0.0},
    "matte_plastic": {"preset": "plastic", "name": "M_Matte_Plastic", "base_color": [0.16, 0.17, 0.20, 1.0], "roughness": 0.78, "metallic": 0.0},
    "cyber_neon_metal": {
        "preset": "emissive",
        "name": "M_RGB_Accent",
        "base_color": [0.10, 0.11, 0.15, 1.0],
        "roughness": 0.22,
        "metallic": 0.65,
        "emission_color": [0.85, 0.14, 0.38, 1.0],
        "emission_strength": 5.0,
    },
    "gold_brass": {"preset": "metal", "name": "M_Gold_Brass", "base_color": [0.82, 0.62, 0.22, 1.0], "roughness": 0.24, "metallic": 0.96},
    "carbon_fiber": {"preset": "custom", "name": "M_Carbon_Fiber", "base_color": [0.08, 0.09, 0.11, 1.0], "roughness": 0.30, "metallic": 0.28},
    "ceramic": {"preset": "ceramic", "name": "M_Ceramic", "base_color": [0.78, 0.76, 0.70, 1.0], "roughness": 0.22, "metallic": 0.0},
    "glass": {"preset": "glass", "name": "M_Glass", "base_color": [0.82, 0.92, 1.0, 1.0], "roughness": 0.08, "metallic": 0.0, "transmission": 1.0},
    "rubber": {"preset": "rubber", "name": "M_Rubber", "base_color": [0.035, 0.035, 0.035, 1.0], "roughness": 0.88, "metallic": 0.0},
}

_COLOR_RGBA: Dict[str, List[float]] = {
    "red": [0.82, 0.09, 0.10, 1.0],
    "blue": [0.08, 0.30, 0.88, 1.0],
    "green": [0.09, 0.56, 0.22, 1.0],
    "black": [0.04, 0.04, 0.05, 1.0],
    "dark": [0.09, 0.10, 0.12, 1.0],
    "white": [0.86, 0.88, 0.91, 1.0],
    "gold": [0.88, 0.66, 0.18, 1.0],
    "silver": [0.76, 0.79, 0.83, 1.0],
    "orange": [0.90, 0.34, 0.06, 1.0],
    "cyan": [0.08, 0.72, 0.84, 1.0],
    "purple": [0.46, 0.12, 0.82, 1.0],
}

_NUMBER_WORDS = {
    "one": 1.0,
    "two": 2.0,
    "twice": 2.0,
    "double": 2.0,
    "three": 3.0,
    "triple": 3.0,
    "four": 4.0,
    "five": 5.0,
    "six": 6.0,
    "half": 0.5,
}

_MULTI_DIM_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(m|cm|mm|ft)?\s*[x×by]+\s*(\d+(?:\.\d+)?)\s*(m|cm|mm|ft)?"
    r"(?:\s*[x×by]+\s*(\d+(?:\.\d+)?)\s*(m|cm|mm|ft)?)?",
    re.IGNORECASE,
)

# Negative span rules evaluated BEFORE positive keyword matching
_NEGATION_RULES: List[Tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(?:don'?t|do\s+not|without|skip|no|never)\s+(?:\w+\s+){0,3}?(?:materials?|textures?|paint(?:ing)?|shaders?)(?:\s+yet)?\b", re.I), "materials"),
    (re.compile(r"\b(?:don'?t|do\s+not|without|skip|no|never)\s+(?:\w+\s+){0,3}?cameras?(?:\s+yet)?\b", re.I), "camera"),
    (re.compile(r"\b(?:don'?t|do\s+not|without|skip|no|never)\s+(?:\w+\s+){0,3}?(?:lights?|lighting)(?:\s+yet)?\b", re.I), "lighting"),
    (re.compile(r"\b(?:don'?t|do\s+not|without|skip|no|never)\s+(?:\w+\s+){0,3}?(?:render(?:ing)?|preview)(?:\s+yet)?\b", re.I), "render"),
    (re.compile(r"\b(?:don'?t|do\s+not|without|skip|no|never)\s+(?:\w+\s+){0,3}?(?:export(?:ing)?|fbx|glb)(?:\s+yet)?\b", re.I), "export"),
    (re.compile(r"\b(?:don'?t|do\s+not|without|skip|no|never)\s+(?:\w+\s+){0,3}?(?:animat(?:e|ion)|rig(?:ging)?)(?:\s+yet)?\b", re.I), "animation"),
    (re.compile(r"\b(?:keep\s+everything\s+else|keep\s+the\s+rest|keep\s+other\s+objects|only\s+delete|don'?t\s+clear\s+(?:the\s+)?scene)\b", re.I), "clear_scene"),
]


def _to_meters(val: float, unit: Optional[str]) -> float:
    u = (unit or "m").lower()
    if u == "cm":
        return val / 100.0
    if u == "mm":
        return val / 1000.0
    if u == "ft":
        return val * 0.3048
    return val


@dataclass
class ParsedIntent:
    raw_prompt: str
    positive_prompt: str
    primary_intent: str  # create_asset | modify_transform | modify_geometry | modify_material | prepare_model | setup_render | delete | undo | inspect | clarify
    secondary_intents: List[str] = field(default_factory=list)
    asset_type: Optional[str] = None
    primitive: Optional[str] = None
    components: List[str] = field(default_factory=list)
    legs_count: int = 4
    explicit_object_name: Optional[str] = None
    target_hint: Optional[str] = None
    contextual_ref: Optional[str] = None
    is_contextual: bool = False
    use_other_object: bool = False
    copy_material_from_context: bool = False
    needs_import_active: bool = False
    dimensions: Optional[Dict[str, float]] = None
    axis_multipliers: Dict[str, float] = field(default_factory=dict)
    uniform_scale_multiplier: Optional[float] = None
    delta_location: Optional[List[float]] = None
    rotation_deg: Optional[List[float]] = None
    material_spec: Optional[Dict[str, Any]] = None
    bevel_spec: Optional[Dict[str, Any]] = None
    subdivide_levels: Optional[int] = None
    decimate_ratio: Optional[float] = None
    remesh_voxel: Optional[float] = None
    wants_smooth: bool = False
    wants_unwrap: bool = False
    wants_organize: bool = False
    wants_bake: bool = False
    bake_types: List[str] = field(default_factory=list)
    texture_resolution: int = 1024
    wants_rig: bool = False
    rig_preset: str = "spine_chain"
    wants_animation: bool = False
    animation_type: str = "turntable"
    animation_frames: int = 120
    animation_fps: int = 24
    wants_bake_animation: bool = False
    wants_hardops: bool = False
    wants_boxcutter: bool = False
    boxcutter_spec: Dict[str, Any] = field(default_factory=dict)
    camera_spec: Optional[Dict[str, Any]] = None
    lighting_spec: Optional[Dict[str, Any]] = None
    render_spec: Optional[Dict[str, Any]] = None
    export_format: Optional[str] = None
    destructive_kind: Optional[str] = None  # delete_object | clear_scene
    exclusions: Set[str] = field(default_factory=set)
    constraints: Dict[str, Any] = field(default_factory=dict)
    ambiguity_reason: Optional[str] = None  # underspecified_creation | missing_target | unsupported
    conditions: List[str] = field(default_factory=list)


class ParameterResolver:
    """Extracts validated physical dimensions, material finishes, bevels, and render composition parameters."""

    @staticmethod
    def resolve_material(text: str) -> Optional[Dict[str, Any]]:
        lower = text.lower()
        for key, spec in _MATERIAL_LIBRARY.items():
            phrase = key.replace("_", " ")
            if phrase in lower or (key == "dark_industrial" and "industrial" in lower and "dark" in lower):
                out = dict(spec)
                out["base_color"] = list(spec["base_color"])
                return ParameterResolver._apply_finish_modifiers(out, lower)

        # Fallback to existing PBR preset resolution when explicit material/wood/metal finish requested
        has_mat_cue = bool(
            re.search(
                r"\b(?:material|texture|wood|wooden|oak|walnut|metal|metallic|steel|brass|gold|iron|"
                r"concrete|plastic|rubber|glass|ceramic|carbon|armor|polished|brushed|matte|glossy|satin|finish|aesthetic|rgb|neon)\b",
                lower,
            )
            or any(re.search(rf"\b{c}\b", lower) for c in _COLOR_RGBA)
        )
        if not has_mat_cue:
            return None

        preset_key = resolve_preset_name(prompt=text)
        base = _MATERIAL_LIBRARY.get(preset_key)
        if base:
            out = dict(base)
            out["base_color"] = list(base["base_color"])
        else:
            preset_obj = MATERIAL_PRESETS[preset_key]
            out = {
                "name": f"M_{preset_key.title()}",
                "base_color": [round(c / 255.0, 3) for c in preset_obj.base_rgb] + [1.0],
                "roughness": preset_obj.roughness_base,
                "metallic": preset_obj.metallic_base,
            }
        return ParameterResolver._apply_finish_modifiers(out, lower)

    @staticmethod
    def _apply_finish_modifiers(spec: Dict[str, Any], lower: str) -> Dict[str, Any]:
        for cname, rgba in _COLOR_RGBA.items():
            if re.search(rf"\b{cname}\b", lower) and cname not in spec["name"].lower():
                if cname != "dark" or "walnut" not in lower:
                    spec["base_color"] = list(rgba)
                    break
        if any(k in lower for k in ("polished", "glossy", "shiny", "varnished")):
            spec["roughness"] = round(min(float(spec.get("roughness", 0.5)), 0.22), 3)
        elif any(k in lower for k in ("matte", "flat", "dull", "rough")):
            spec["roughness"] = round(max(float(spec.get("roughness", 0.5)), 0.78), 3)
        if any(k in lower for k in ("metal", "metallic", "brushed", "chrome", "steel")) and "wood" not in lower and "oak" not in lower and "walnut" not in lower:
            spec["metallic"] = round(max(float(spec.get("metallic", 0.0)), 0.88), 3)
        if "rgb" in lower or "neon" in lower or "emissive" in lower:
            spec.setdefault("emission_color", [0.85, 0.14, 0.38, 1.0])
            spec.setdefault("emission_strength", 5.0)
        return spec

    @staticmethod
    def resolve_dimensions(text: str) -> Optional[Dict[str, float]]:
        m = _MULTI_DIM_RE.search(text)
        if m:
            u1 = m.group(2) or m.group(4) or m.group(6) or "m"
            u2 = m.group(4) or u1
            u3 = m.group(6) or u2
            dims = {
                "width_m": round(_to_meters(float(m.group(1)), u1), 4),
                "depth_m": round(_to_meters(float(m.group(3)), u2), 4),
            }
            if m.group(5):
                dims["height_m"] = round(_to_meters(float(m.group(5)), u3), 4)
            return dims

        dims_out: Dict[str, float] = {}
        for axis_key, kw_pat in (("width_m", "width|wide"), ("depth_m", "depth|deep|long|length"), ("height_m", "height|tall|high")):
            dm = re.search(rf"\b(?:{kw_pat})\s*(?:of|is|to|=)?\s*(\d+(?:\.\d+)?)\s*(m|cm|mm|ft)\b", text, re.I)
            if dm:
                dims_out[axis_key] = round(_to_meters(float(dm.group(1)), dm.group(2)), 4)
        return dims_out or None

    @staticmethod
    def resolve_camera_lighting_render(lower: str, exclusions: Set[str]) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        cam_spec: Optional[Dict[str, Any]] = None
        light_spec: Optional[Dict[str, Any]] = None
        render_spec: Optional[Dict[str, Any]] = None

        wants_render = bool(re.search(r"\brender\b", lower)) and "render" not in exclusions
        wants_cam = (
            bool(re.search(r"\b(?:camera|ortho(?:graphic)?|perspective|product\s+shot|arch(?:itectural)?\s+(?:view|viz|visualization)|composition|frame\s+(?:scene|shot))\b", lower))
            or wants_render
        ) and "camera" not in exclusions
        wants_light = (
            bool(re.search(r"\b(?:lighting|lights?|rgb|neon|low[- ]key|high[- ]key|cinematic|sun\s*sky|studio\s+light)\b", lower))
            or wants_render
        ) and "lighting" not in exclusions

        if wants_cam:
            lens = 50.0
            loc = [4.5, -4.5, 3.0]
            lens_type = "ORTHO" if "ortho" in lower else "PERSP"
            if "product" in lower:
                lens = 65.0
                loc = [3.6, -4.2, 2.2]
            elif "arch" in lower or "building" in lower or "room" in lower:
                lens = 24.0
                loc = [7.5, -7.5, 4.2]
            elif "cinematic" in lower:
                lens = 35.0
                loc = [4.0, -4.8, 2.0]
            lm = re.search(r"\b(\d+(?:\.\d+)?)\s*mm\b", lower)
            if lm:
                lens = max(12.0, min(200.0, float(lm.group(1))))
            cam_spec = {"name": "RED_AI_Camera", "location": loc, "lens_mm": lens, "lens_type": lens_type}
            if lens_type == "ORTHO":
                cam_spec["ortho_scale"] = 4.5

        if wants_light:
            rig = "studio_3point"
            energy = 1200.0
            if any(k in lower for k in ("rgb", "neon", "cyberpunk", "cyber")):
                rig = "cyber_neon"
            elif "low-key" in lower or "low key" in lower or "moody" in lower or "dramatic" in lower:
                rig = "low_key"
                energy = 900.0
            elif "high-key" in lower or "high key" in lower or "bright" in lower:
                rig = "high_key"
                energy = 1500.0
            elif "cinematic" in lower:
                rig = "cinematic"
            elif "sun" in lower or "daylight" in lower or "arch" in lower:
                rig = "sun_sky"
            em = re.search(r"\bintensity\s+(\d+(?:\.\d+)?)", lower)
            if em:
                energy = max(10.0, min(50000.0, float(em.group(1))))
            elif "dim" in lower:
                energy *= 0.5
            light_spec = {"rig": rig, "energy": energy}

        if wants_render:
            res = 1024 if any(k in lower for k in ("professional", "studio", "high", "ultra", "4k", "1024")) else 768
            samples = 32 if any(k in lower for k in ("professional", "high", "ultra", "clean")) else 16
            rm = re.search(r"\b(512|768|1024|1280|1920)\b", lower)
            if rm:
                res = min(2048, int(rm.group(1)))
            render_spec = {"resolution": res, "samples": samples}

        return cam_spec, light_spec, render_spec


class IntentUnderstandingEngine:
    """Structured multi-clause NLU parser resolving intents, negations, constraints, measurements, and references."""

    @staticmethod
    def parse(prompt: str) -> ParsedIntent:
        text = (prompt or "").strip()
        exclusions: Set[str] = set()
        constraints: Dict[str, Any] = {}
        conditions: List[str] = []

        # Track conditional instructions ("if ...", "when ...")
        for cond_m in re.finditer(r"\b(?:if|when)\s+([^,.;]+)", text, re.I):
            conditions.append(cond_m.group(0).strip())

        # Extract negative/exclusion scopes and strip them before positive matching
        cleaned = text
        for pattern, tag in _NEGATION_RULES:
            if pattern.search(cleaned):
                exclusions.add(tag)
                if tag == "clear_scene":
                    constraints["keep_other_objects"] = True
                cleaned = pattern.sub(" ", cleaned)

        pos = re.sub(r"\s+", " ", cleaned).strip()
        low = pos.lower()
        raw_low = text.lower()

        # Constraints detection (from full raw prompt so phrasing like "keep the edges relatively sharp" holds)
        if re.search(r"\b(?:keep(?:\s+the)?\s+edges?\s+(?:relatively\s+)?sharp|preserve\s+sharp|sharp\s+edges?)\b", raw_low):
            constraints["sharp_edges"] = True
        if re.search(r"\b(?:preserve(?:\s+its)?\s+(?:overall\s+)?details?|keep\s+details?|non[- ]destructive)\b", raw_low):
            constraints["preserve_details"] = True
            exclusions.update({"remesh", "decimate"})

        # Contextual & target resolution cues
        contextual_ref = None
        for cpat in (
            r"\b(?:the\s+existing\s+(?:model|object|mesh)|existing\s+model)\b",
            r"\b(?:the\s+current\s+(?:scene|model|object|mesh)|current\s+scene)\b",
            r"\b(?:previous\s+modification|last\s+change)\b",
            r"\b(?:this\s+(?:object|model|mesh|asset)|that|it|its)\b",
        ):
            cm = re.search(cpat, low)
            if cm:
                contextual_ref = cm.group(0)
                break

        # "Make a sphere and bevel it": here "it" is the object this request creates,
        # so it must not be read as a reference to an earlier one.
        if contextual_ref in {"it", "its"} and re.match(
            r"\s*(?:please\s+)?(?:create|make|build|spawn|generate|design|model)\s+(?:a|an)\s", low
        ):
            contextual_ref = None

        use_other = bool(re.search(r"\bother\s+(?:object|model|mesh|part)\b", low))
        copy_mat = bool(re.search(r"\bsame\s+material\b", low))

        # Target noun hint when referring to existing objects ("delete the table", "delete the spaceship", "change the wood")
        target_hint = None
        del_tm = re.search(
            r"\b(?:delete|remove)\s+(?:the\s+|my\s+|that\s+|this\s+)?([A-Za-z][A-Za-z0-9_.\-]*)\b",
            low,
        )
        if del_tm and del_tm.group(1).lower() not in {"model", "object", "mesh", "asset", "everything", "all", "it", "that", "this", "modifier", "modifiers", "doubles"}:
            target_hint = del_tm.group(1)
        if not target_hint:
            tm = re.search(
                r"\b(?:continue(?:\s+working)?\s+on|modify|change|edit|bevel|smooth|scale|move|rotate|prepare|export|on|to)\s+"
                r"(?:the\s+|my\s+)?([A-Za-z][A-Za-z0-9_.\-]*)\b",
                low,
            )
            if tm and tm.group(1).lower() not in {"model", "object", "mesh", "asset", "same", "other", "it", "that", "this", "edges", "left", "right", "up", "down", "sharp", "dark"}:
                target_hint = tm.group(1)
        if not target_hint:
            known_tm = re.search(
                r"\b(table|desk|chair|crate|barrel|pillar|pedestal|archway|cube|sphere|cylinder|cone|torus|monkey|wood)\b",
                low,
            )
            if known_tm and re.search(r"\b(?:modify|change|edit|bevel|smooth|scale|move|rotate|prepare|export|delete|remove|on|to)\b", low):
                target_hint = known_tm.group(1)

        explicit_name = None
        nm = re.search(r"\b(?:named|called)\s+([A-Za-z][A-Za-z0-9_.\-]*)", pos, re.I)
        if nm:
            explicit_name = nm.group(1)

        # Undo instruction
        if re.match(r"^\s*(?:please\s+)?undo\b", low) or (re.search(r"\bundo\b", low) and "previous" in raw_low):
            return ParsedIntent(
                raw_prompt=text,
                positive_prompt=pos,
                primary_intent="undo",
                exclusions=exclusions,
                constraints=constraints,
            )

        # Scene inspection only
        if re.search(r"\b(?:inspect|audit|list|check)\s+(?:the\s+)?scene\b", low) and not re.search(r"\b(?:create|build|make|render|export)\b", low):
            return ParsedIntent(raw_prompt=text, positive_prompt=pos, primary_intent="inspect", exclusions=exclusions, constraints=constraints)

        # Destructive classification (delete specific object vs clear scene)
        destructive_kind = None
        if re.search(r"\b(?:clear\s+scene|wipe\s+scene|delete\s+everything|reset\s+scene)\b", low) and "clear_scene" not in exclusions:
            destructive_kind = "clear_scene"
        elif re.search(r"\b(?:delete|remove)\b", low) and "modifier" not in low and "doubles" not in low:
            destructive_kind = "delete_object"

        # Underspecified creation ("Create something cool" / "Build anything")
        if re.search(r"\b(?:something|anything|stuff)\b", low) and re.search(r"\b(?:create|make|build|design|generate)\b", low):
            return ParsedIntent(
                raw_prompt=text,
                positive_prompt=pos,
                primary_intent="clarify",
                ambiguity_reason="underspecified_creation",
                exclusions=exclusions,
                constraints=constraints,
            )

        # Relative multipliers ("twice as wide", "half as deep", "3 times as tall", "bigger", "smaller")
        axis_multipliers: Dict[str, float] = {}
        uniform_mult: Optional[float] = None
        mult_pat = re.search(
            r"\b(?:(\d+(?:\.\d+)?)\s*(?:x|times)|(" + "|".join(_NUMBER_WORDS) + r")(?:\s+times)?)\s+(?:as\s+)?(wide|wider|deep|deeper|long|longer|tall|taller|high|higher|big|bigger|large|larger|small|smaller)\b",
            low,
        )
        if mult_pat:
            raw_num = mult_pat.group(1) or mult_pat.group(2)
            factor = float(raw_num) if mult_pat.group(1) else _NUMBER_WORDS[mult_pat.group(2)]
            dim_word = mult_pat.group(3)
            if dim_word.startswith("wide"):
                axis_multipliers["X"] = factor
            elif dim_word.startswith(("deep", "long")):
                axis_multipliers["Y"] = factor
            elif dim_word.startswith(("tall", "high")):
                axis_multipliers["Z"] = factor
            elif dim_word.startswith(("small",)):
                uniform_mult = 1.0 / factor if factor > 1.0 else factor
            else:
                uniform_mult = factor
        elif re.search(r"\b(?:bigger|larger)\b", low):
            uniform_mult = 1.5
        elif re.search(r"\bsmaller\b", low):
            uniform_mult = 0.7
        else:
            sm = re.search(r"\bscale\s+(?:by\s+)?(\d+(?:\.\d+)?)\s*x?\b", low)
            if sm:
                uniform_mult = float(sm.group(1))

        # Relative movement ("move that to the left / right / up / down / back / forward")
        delta_loc: Optional[List[float]] = None
        if re.search(r"\bmove\b", low):
            step = 1.5
            mm = re.search(r"\bby\s+(\d+(?:\.\d+)?)\s*(m|cm|mm)?\b", low)
            if mm:
                step = _to_meters(float(mm.group(1)), mm.group(2))
            if "left" in low:
                delta_loc = [-step, 0.0, 0.0]
            elif "right" in low:
                delta_loc = [step, 0.0, 0.0]
            elif "up" in low:
                delta_loc = [0.0, 0.0, step]
            elif "down" in low:
                delta_loc = [0.0, 0.0, -step]
            elif "back" in low or "backward" in low:
                delta_loc = [0.0, step, 0.0]
            elif "front" in low or "forward" in low:
                delta_loc = [0.0, -step, 0.0]

        rot_deg: Optional[List[float]] = None
        rm = re.search(r"\brotate\s+(?:by\s+)?(-?\d+(?:\.\d+)?)\s*(?:deg|degrees)?\b", low)
        if rm:
            ang = float(rm.group(1))
            if re.search(r"\bx\s*(?:axis)?\b", low):
                rot_deg = [ang, 0.0, 0.0]
            elif re.search(r"\by\s*(?:axis)?\b", low):
                rot_deg = [0.0, ang, 0.0]
            else:
                rot_deg = [0.0, 0.0, ang]

        # Legs count ("with four legs", "3 legs")
        legs_count = 4
        lm_legs = re.search(r"\b(\d+|one|two|three|four|six)\s+legs?\b", low)
        if lm_legs:
            raw_l = lm_legs.group(1)
            val_l = int(raw_l) if raw_l.isdigit() else int(_NUMBER_WORDS.get(raw_l, 4))
            if val_l in (1, 2, 3, 4, 6):
                legs_count = val_l

        # Composite asset detection (creation verb + concrete asset)
        asset_type: Optional[str] = None
        primitive: Optional[str] = None
        components: List[str] = []
        has_create_verb = bool(re.search(r"\b(?:create|make|build|spawn|generate|design|add|model)\b", low))
        is_explicit_create = has_create_verb and not contextual_ref and destructive_kind is None
        is_render_only_create = bool(re.search(r"\bcreate\b.*\brender\b", low) and "current scene" in low)

        if is_explicit_create and not is_render_only_create:
            if "gaming desk" in low or (re.search(r"\bdesk\b", low) and ("drawers" in low or "monitor" in low or "rgb" in low)):
                asset_type = "gaming_desk"
                components.append("desk_base")
                if "drawer" in low:
                    components.append("drawers")
                if "monitor" in low:
                    components.append("monitor_stand")
                if "rgb" in low or "led" in low or "neon" in low:
                    components.append("rgb_strip")
            elif "wooden table" in low or re.search(r"\btable\b", low):
                asset_type = "wooden_table"
            else:
                for p in ("barrel", "crate", "pillar", "pedestal", "archway"):
                    if re.search(rf"\b{p}\b", low):
                        asset_type = p
                        break
                if not asset_type:
                    for prim in ("cube", "sphere", "cylinder", "cone", "plane", "torus", "monkey"):
                        if re.search(rf"\b{prim}\b", low):
                            primitive = prim
                            break

        # Bevel / Geometry parameters
        bevel_spec = None
        if "bevel" in low or re.search(r"\b(?:hard\s*ops|hops|sharpen)\b", low):
            wm = re.search(r"\b(?:width|size|by)\s+(\d+(?:\.\d+)?)", low)
            sm_seg = re.search(r"\b(\d+)\s+segments?\b", low)
            is_sharp = bool(constraints.get("sharp_edges") or "sharpen" in low)
            width = float(wm.group(1)) if wm else (0.008 if is_sharp else 0.025)
            segs = int(sm_seg.group(1)) if sm_seg else (3 if is_sharp else 3)
            bevel_spec = {
                "width": max(0.0005, min(0.5, width)),
                "segments": max(1, min(8, segs)),
                "limit_method": "ANGLE",
                "angle_limit_deg": 30.0,
                "harden_normals": is_sharp,
                "apply_modifier": False if is_sharp else True,
                "use_hardops": bool(re.search(r"\b(?:hard\s*ops|hardops|hops|sharpen)\b", low) or is_sharp),
            }

        wants_smooth = bool(re.search(r"\b(?:smooth|smoother|shade\s+smooth)\b", low))
        subdivide_levels = None
        if any(k in low for k in ("subdivide", "more detailed", "add detail")):
            lvl_m = re.search(r"\blevels?\s+(\d+)", low)
            subdivide_levels = max(1, min(4, int(lvl_m.group(1)))) if lvl_m else 2
        elif wants_smooth and constraints.get("preserve_details") and "smooth" in low:
            # Angle-preserving smoothness: shade smooth + gentle bevel/level-1 without destructive decimation/remesh
            subdivide_levels = 1

        decimate_ratio = None
        if any(k in low for k in ("decimate", "optimize", "optimise", "low poly", "reduce")) and "decimate" not in exclusions:
            decimate_ratio = 0.5

        remesh_voxel = None
        if "remesh" in low and "remesh" not in exclusions:
            remesh_voxel = 0.03

        wants_boxcutter = bool(re.search(r"\b(?:box\s*cutter|boxcutter|cut\s+(?:\d+\s+)?(?:vents?|slots?|holes?))\b", low))
        bc_spec: Dict[str, Any] = {}
        if wants_boxcutter:
            side = next((s for s in ("front", "back", "left", "right", "top", "bottom") if s in low), "front")
            cnt_m = re.search(r"\b(\d+)\s+(?:vents?|slots?|holes?|cuts?)\b", lower := low)
            bc_op = "circle_cut" if any(k in lower for k in ("circle", "hole", "holes", "round")) else ("slice_cut" if "slice" in lower else "box_cut")
            bc_spec = {"operation": bc_op, "side": side, "count": int(cnt_m.group(1)) if cnt_m else 1}

        material_spec = None if "materials" in exclusions else ParameterResolver.resolve_material(pos)
        if asset_type in {"wooden_table", "gaming_desk"} and material_spec is None and "materials" not in exclusions:
            material_spec = dict(_MATERIAL_LIBRARY["dark_industrial" if asset_type == "gaming_desk" else "oak_wood"])

        export_fmt = None
        if "export" not in exclusions:
            if "fbx" in low:
                export_fmt = "fbx"
            elif "export" in low:
                named = re.search(r"\bexport\b.*?\b(obj|stl)\b", low)
                export_fmt = named.group(1) if named else "glb"
        wants_unwrap = bool("unwrap" in low or re.search(r"\buvs?\b", low) or "prepare" in low)
        wants_organize = bool(re.search(r"\b(?:organize|collection|prepare\s+(?:the\s+)?model)\b", low) or asset_type == "gaming_desk")

        # Textures baking & Animation/Rigging
        wants_bake = bool(re.search(r"\bbake\b", low) and not re.search(r"\bbake\s+anim", low))
        bake_types = [t for t in ("AO", "NORMAL", "ROUGHNESS", "DIFFUSE", "COMBINED") if re.search(rf"\b{t.lower()}\b", low)]
        if wants_bake and not bake_types:
            bake_types = ["AO", "NORMAL"]
        tr_m = re.search(r"\b(256|512|1024|2048)\s*(?:px)?\b", low)
        tex_res = int(tr_m.group(1)) if tr_m else 1024

        wants_rig = bool(re.search(r"\b(?:rig|rigging|armature|skeleton)\b", low)) and "animation" not in exclusions
        rig_preset = "biped_simple" if any(k in low for k in ("biped", "robot", "mech", "humanoid", "character", "human")) else ("turret_rig" if ("turret" in low or "tank" in low) else "spine_chain")
        wants_anim = bool(re.search(r"\b(?:animate|animation|turntable|wave|hover|walk|idle|recoil|pulse)\b", low)) and "animation" not in exclusions
        anim_type = next((k for k in ("wave", "hover", "turntable", "recoil", "pulse") if k in low), ("walk_bounce" if "walk" in low else ("idle_breathe" if "idle" in low else "turntable")))
        fm = re.search(r"\b(\d+)\s*frames?\b", low)
        fps_m = re.search(r"\b(\d+)\s*fps\b", low)

        cam_spec, light_spec, render_spec = ParameterResolver.resolve_camera_lighting_render(low, exclusions)
        if asset_type == "gaming_desk" and light_spec is None and ("rgb" in low or "lighting" in low) and "lighting" not in exclusions:
            light_spec = {"rig": "cyber_neon", "energy": 1200.0}

        needs_import = bool("import" in low or "open blender" in low)

        # Primary intent assignment
        ambiguity = None
        if destructive_kind:
            primary = "delete"
        elif asset_type or primitive:
            primary = "create_asset"
        elif render_spec is not None:
            primary = "setup_render"
        elif export_fmt:
            primary = "prepare_model"
        elif copy_mat or (material_spec and not bevel_spec and not axis_multipliers and not uniform_mult and not delta_loc and not wants_smooth):
            primary = "modify_material"
        elif axis_multipliers or uniform_mult is not None or delta_loc is not None or rot_deg is not None:
            primary = "modify_transform"
        elif bevel_spec or wants_smooth or subdivide_levels or decimate_ratio or remesh_voxel or wants_boxcutter:
            primary = "modify_geometry"
        elif "realistic" in low:
            primary = "enhance_realism"
        elif "prepare" in low or wants_unwrap or wants_organize or needs_import:
            primary = "prepare_model"
        elif wants_bake or wants_rig or wants_anim or cam_spec or light_spec:
            primary = "scene_action"
        elif target_hint and re.search(r"\b(?:continue|focus|select|work\s+on)\b", low):
            primary = "focus_target"
        else:
            primary = "clarify"
            ambiguity = "unsupported"

        is_ctx = bool(
            contextual_ref
            or target_hint
            or primary in {"modify_transform", "modify_geometry", "modify_material", "prepare_model", "enhance_realism", "delete"}
        )

        return ParsedIntent(
            raw_prompt=text,
            positive_prompt=pos,
            primary_intent=primary,
            asset_type=asset_type,
            primitive=primitive,
            components=components,
            legs_count=legs_count,
            explicit_object_name=explicit_name,
            target_hint=target_hint,
            contextual_ref=contextual_ref,
            is_contextual=is_ctx,
            use_other_object=use_other,
            copy_material_from_context=copy_mat,
            needs_import_active=needs_import,
            dimensions=ParameterResolver.resolve_dimensions(pos),
            axis_multipliers=axis_multipliers,
            uniform_scale_multiplier=uniform_mult,
            delta_location=delta_loc,
            rotation_deg=rot_deg,
            material_spec=material_spec,
            bevel_spec=bevel_spec,
            subdivide_levels=subdivide_levels,
            decimate_ratio=decimate_ratio,
            remesh_voxel=remesh_voxel,
            wants_smooth=wants_smooth,
            wants_unwrap=wants_unwrap,
            wants_organize=wants_organize,
            wants_bake=wants_bake,
            bake_types=bake_types,
            texture_resolution=tex_res,
            wants_rig=wants_rig,
            rig_preset=rig_preset,
            wants_animation=wants_anim,
            animation_type=anim_type,
            animation_frames=int(fm.group(1)) if fm else 120,
            animation_fps=int(fps_m.group(1)) if fps_m else 24,
            wants_bake_animation=bool(re.search(r"\bbake\s+anim", low)),
            wants_hardops=bool(bevel_spec and bevel_spec.get("use_hardops")),
            wants_boxcutter=wants_boxcutter,
            boxcutter_spec=bc_spec,
            camera_spec=cam_spec,
            lighting_spec=light_spec,
            render_spec=render_spec,
            export_format=export_fmt,
            destructive_kind=destructive_kind,
            exclusions=exclusions,
            constraints=constraints,
            ambiguity_reason=ambiguity,
            conditions=conditions,
        )
