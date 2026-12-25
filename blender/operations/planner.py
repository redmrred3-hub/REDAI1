"""Stage 8->9 Scene Understanding, Context Memory, Dependency Planning, and Execution Feedback."""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

from blender.operations.nlu import ParsedIntent
from blender.validation.schema import validate_blender_operation
from core.exceptions import BlenderConnectionError

_STAGE_RANK = {
    "undo_step": 5,
    "inspect_addons": 6,
    "inspect_scene": 7,
    "clear_scene": 10,
    "delete_object": 12,
    "import_asset": 15,
    "build_wooden_table": 20,
    "build_procedural_prop": 20,
    "create_primitive": 22,
    "modify_geometry": 30,
    "hardops_workflow": 32,
    "boxcutter_workflow": 34,
    "transform_object": 36,
    "unwrap_uvs": 40,
    "create_pbr_material": 50,
    "assign_material": 60,
    "bake_textures": 70,
    "create_armature": 75,
    "animate_object": 80,
    "apply_animation_clip": 81,
    "bake_animation": 85,
    "organize_scene": 88,
    "setup_lighting": 90,
    "setup_camera": 92,
    "render_preview": 95,
    "prepare_unreal_export": 98,
    "export_asset": 100,
}

_NON_RETRYABLE_ACTIONS = {"delete_object", "clear_scene", "build_wooden_table", "build_procedural_prop", "create_primitive"}


@dataclass
class SceneUnderstandingEngine:
    """Normalized live or cached view of the active Blender 5.1 scene."""

    source: str = "empty"  # live | context | empty
    blender_version: str = "5.1"
    render_engine: str = "BLENDER_EEVEE_NEXT"
    active_object: Optional[str] = None
    objects: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    cameras: List[str] = field(default_factory=list)
    lights: List[str] = field(default_factory=list)
    materials: List[str] = field(default_factory=list)
    collections: List[str] = field(default_factory=list)

    @classmethod
    def from_inspect_payload(cls, payload: Dict[str, Any]) -> "SceneUnderstandingEngine":
        objs: Dict[str, Dict[str, Any]] = {}
        cams: List[str] = []
        lts: List[str] = []
        mats: set[str] = set(str(m) for m in (payload.get("materials") or []))
        cols: set[str] = set(str(c) for c in (payload.get("collections") or []))
        for item in payload.get("objects") or []:
            name = str(item.get("name", ""))
            if not name:
                continue
            objs[name] = dict(item)
            if item.get("type") == "CAMERA":
                cams.append(name)
            elif item.get("type") == "LIGHT":
                lts.append(name)
            for m in item.get("materials") or []:
                mats.add(str(m))
            for c in item.get("collections") or []:
                cols.add(str(c))
        return cls(
            source="live",
            blender_version=str(payload.get("blender_version", "5.1")),
            render_engine=str(payload.get("render_engine", "BLENDER_EEVEE_NEXT")),
            active_object=payload.get("active_object"),
            objects=objs,
            cameras=cams,
            lights=lts,
            materials=sorted(mats),
            collections=sorted(cols),
        )

    def mesh_names(self) -> List[str]:
        return [n for n, o in self.objects.items() if o.get("type", "MESH") == "MESH"]

    def object_exists(self, name: str) -> bool:
        return name in self.objects

    def resolve_object_name(self, hint: Optional[str]) -> Optional[str]:
        if not hint:
            return self.active_object if self.active_object in self.objects else (self.mesh_names()[-1] if self.mesh_names() else None)
        if hint in self.objects:
            return hint
        low = hint.lower().replace("_", " ")
        # Role/material hint lookup ("table" -> "Wooden_Table", "wood" -> mesh with oak/walnut/wood material)
        for name, info in self.objects.items():
            if info.get("type", "MESH") != "MESH":
                continue
            if low in name.lower().replace("_", " "):
                return name
            if low == "wood" and any("wood" in str(m).lower() or "oak" in str(m).lower() or "walnut" in str(m).lower() for m in info.get("materials", [])):
                return name
        return None

    def to_summary(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "blender_version": self.blender_version,
            "render_engine": self.render_engine,
            "active_object": self.active_object,
            "mesh_count": len(self.mesh_names()),
            "meshes": self.mesh_names(),
            "cameras": self.cameras,
            "lights": self.lights,
            "materials": self.materials,
        }


@dataclass
class ConversationContextManager:
    """Persistent Stage 8/9 memory tracking created objects, materials, constraints, and execution results."""

    created_objects: List[str] = field(default_factory=list)
    object_records: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    target_object: Optional[str] = None
    last_material: Optional[Dict[str, Any]] = None
    previous_operations: Deque[Dict[str, Any]] = field(default_factory=lambda: deque(maxlen=60))
    last_plan: Optional[Dict[str, Any]] = None
    constraints: Dict[str, Any] = field(default_factory=dict)
    execution_history: Deque[Dict[str, Any]] = field(default_factory=lambda: deque(maxlen=80))

    def record_created(
        self,
        name: str,
        *,
        obj_type: str = "MESH",
        dimensions: Optional[List[float]] = None,
        materials: Optional[List[str]] = None,
        role: Optional[str] = None,
    ) -> None:
        if name not in self.created_objects:
            self.created_objects.append(name)
        rec = self.object_records.get(name, {})
        rec.update({
            "name": name,
            "type": obj_type,
            "scale": rec.get("scale", [1.0, 1.0, 1.0]),
            "dimensions": dimensions or rec.get("dimensions", [1.0, 1.0, 1.0]),
            "materials": materials if materials is not None else rec.get("materials", []),
            "role": role or rec.get("role") or name.lower(),
        })
        self.object_records[name] = rec
        if obj_type == "MESH":
            self.target_object = name

    def record_deleted(self, name: Optional[str]) -> None:
        if not name:
            return
        if name in self.created_objects:
            self.created_objects.remove(name)
        self.object_records.pop(name, None)
        if self.target_object == name:
            self.target_object = self.created_objects[-1] if self.created_objects else None

    def sync_from_scene(self, scene: SceneUnderstandingEngine) -> None:
        if scene.source != "live":
            return
        for name, info in scene.objects.items():
            if info.get("type") == "MESH":
                rec = self.object_records.get(name, {})
                rec.update({
                    "name": name,
                    "type": "MESH",
                    "dimensions": info.get("dimensions", rec.get("dimensions", [1.0, 1.0, 1.0])),
                    "scale": info.get("scale", rec.get("scale", [1.0, 1.0, 1.0])),
                    "materials": info.get("materials", rec.get("materials", [])),
                    "location": info.get("location", rec.get("location", [0.0, 0.0, 0.0])),
                    "role": rec.get("role") or name.lower(),
                })
                self.object_records[name] = rec
                if name not in self.created_objects:
                    self.created_objects.append(name)
        if scene.active_object and scene.active_object in scene.objects:
            self.target_object = scene.active_object
        elif self.target_object not in scene.objects and scene.mesh_names():
            self.target_object = scene.mesh_names()[-1]

    def resolve_target(
        self,
        hint: Optional[str],
        scene: SceneUnderstandingEngine,
        *,
        use_other: bool = False,
        require_in_live_scene: bool = False,
    ) -> Optional[str]:
        if use_other:
            pool = scene.mesh_names() if scene.source == "live" else [n for n in self.created_objects]
            others = [n for n in pool if n != self.target_object]
            if others:
                return others[-1]

        if scene.source == "live":
            resolved = scene.resolve_object_name(hint) if hint else None
            if resolved:
                return resolved
            if hint and require_in_live_scene:
                return None

        if hint:
            low = hint.lower()
            for name in reversed(self.created_objects):
                rec = self.object_records.get(name, {})
                if low in name.lower() or low in str(rec.get("role", "")).lower():
                    return name
                if low == "wood" and any("wood" in m.lower() or "oak" in m.lower() or "walnut" in m.lower() for m in rec.get("materials", [])):
                    return name
            if not require_in_live_scene and self.target_object and low in {"wood", "surface", "material"}:
                return self.target_object

        if scene.source == "live":
            return scene.resolve_object_name(None) or self.target_object
        return self.target_object or (self.created_objects[-1] if self.created_objects else None)


@dataclass
class PlanStep:
    step_id: str
    action: str
    params: Dict[str, Any]
    depends_on: List[str] = field(default_factory=list)
    expected_effect: str = ""
    risk_level: str = "low"  # low | medium | high
    reversible: bool = True


@dataclass
class TaskPlan:
    user_intent: str
    target_objects: List[str]
    steps: List[PlanStep]
    dependencies: Dict[str, List[str]]
    constraints: Dict[str, Any]
    exclusions: List[str]
    risks: List[str]
    validation_requirements: List[str]
    expected_results: List[str]
    requires_confirmation: bool = False
    pending_destructive_operations: List[Dict[str, Any]] = field(default_factory=list)
    needs_clarification: bool = False
    clarification_question: Optional[str] = None
    clarification_reason: Optional[str] = None

    @property
    def operations(self) -> List[Dict[str, Any]]:
        return [{"action": s.action, "params": s.params} for s in self.steps]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "user_intent": self.user_intent,
            "target_objects": self.target_objects,
            "steps": [asdict(s) for s in self.steps],
            "execution_order": [s.step_id for s in self.steps],
            "dependencies": self.dependencies,
            "constraints": self.constraints,
            "exclusions": self.exclusions,
            "risks": self.risks,
            "validation_requirements": self.validation_requirements,
            "expected_results": self.expected_results,
            "requires_confirmation": self.requires_confirmation,
            "pending_destructive_operations": self.pending_destructive_operations,
            "needs_clarification": self.needs_clarification,
            "clarification_question": self.clarification_question,
            "clarification_reason": self.clarification_reason,
        }


class ClarificationEngine:
    """Decides cleanly whether user intent is clear enough to act or needs one focused question."""

    @staticmethod
    def evaluate(
        parsed: ParsedIntent,
        resolved_target: Optional[str],
        scene: SceneUnderstandingEngine,
        active_asset: Optional[str],
    ) -> Optional[Tuple[str, str]]:
        if parsed.ambiguity_reason == "underspecified_creation":
            return (
                "underspecified_creation",
                "What specific 3D object or scene would you like me to create (e.g., a wooden table, gaming desk, sci-fi crate, or studio scene)?",
            )
        if parsed.primary_intent == "delete" and parsed.destructive_kind == "delete_object":
            if parsed.target_hint and scene.source == "live" and resolved_target is None:
                return (
                    "missing_target",
                    f"I could not find '{parsed.target_hint}' in the current Blender scene ({scene.mesh_names() or 'empty scene'}). Which object should I delete?",
                )
        if parsed.primary_intent == "enhance_realism" and not resolved_target and not active_asset:
            return (
                "missing_target",
                "There is no active object in the scene yet. Which object should I create or select to make more realistic?",
            )
        if parsed.primary_intent == "clarify" and parsed.ambiguity_reason == "unsupported":
            return (
                "unsupported_or_unclear",
                "I couldn't map that to a supported Blender operation yet. Specify an object, geometry tweak, material, lighting/camera setup, or export action.",
            )
        return None


class DependencyResolver:
    """Orders Blender operations topologically, binds step dependencies, and removes duplicates/blocked exclusions."""

    @staticmethod
    def resolve(
        raw_steps: List[Dict[str, Any]],
        *,
        exclusions: set[str],
    ) -> List[PlanStep]:
        filtered: List[Dict[str, Any]] = []
        created_mats_seen: set[str] = set()
        for raw in raw_steps:
            act = raw["action"]
            if act == "setup_camera" and "camera" in exclusions:
                continue
            if act == "setup_lighting" and "lighting" in exclusions:
                continue
            if act in {"create_pbr_material", "assign_material"} and "materials" in exclusions:
                continue
            if act == "render_preview" and "render" in exclusions:
                continue
            if act in {"prepare_unreal_export", "export_asset"} and "export" in exclusions:
                continue
            if act == "clear_scene" and "clear_scene" in exclusions:
                continue
            if act == "create_pbr_material":
                mname = str(raw["params"].get("name", ""))
                if mname in created_mats_seen:
                    continue
                created_mats_seen.add(mname)
            filtered.append(raw)

        # Stable sort by stage dependency rank
        indexed = list(enumerate(filtered))
        indexed.sort(key=lambda pair: (_STAGE_RANK.get(pair[1]["action"], 50), pair[0]))

        steps: List[PlanStep] = []
        last_by_action: Dict[str, str] = {}
        for i, (_, raw) in enumerate(indexed, start=1):
            sid = f"s{i:02d}"
            act = raw["action"]
            deps: List[str] = []
            if act == "assign_material" and "create_pbr_material" in last_by_action:
                deps.append(last_by_action["create_pbr_material"])
            for build_act in ("build_wooden_table", "build_procedural_prop", "create_primitive", "import_asset"):
                if act in {"transform_object", "modify_geometry", "unwrap_uvs", "assign_material", "bake_textures", "create_armature", "prepare_unreal_export"} and build_act in last_by_action:
                    if last_by_action[build_act] not in deps:
                        deps.append(last_by_action[build_act])
            if act == "bake_textures" and "unwrap_uvs" in last_by_action:
                deps.append(last_by_action["unwrap_uvs"])
            if act == "animate_object" and "create_armature" in last_by_action:
                deps.append(last_by_action["create_armature"])
            if act == "apply_animation_clip" and "create_armature" in last_by_action:
                deps.append(last_by_action["create_armature"])
            if act == "bake_animation":
                for animation_act in ("animate_object", "apply_animation_clip"):
                    if animation_act in last_by_action:
                        deps.append(last_by_action[animation_act])
                if "create_armature" in last_by_action and last_by_action["create_armature"] not in deps:
                    deps.append(last_by_action["create_armature"])
            if act in {"prepare_unreal_export", "export_asset"}:
                for animation_act in ("apply_animation_clip", "bake_animation"):
                    if animation_act in last_by_action and last_by_action[animation_act] not in deps:
                        deps.append(last_by_action[animation_act])
            if act == "render_preview":
                for req in ("setup_camera", "setup_lighting"):
                    if req in last_by_action:
                        deps.append(last_by_action[req])
            if act == "export_asset" and "prepare_unreal_export" in last_by_action:
                deps.append(last_by_action["prepare_unreal_export"])

            risk = "high" if act in {"delete_object", "clear_scene"} else ("medium" if act in {"export_asset", "bake_textures", "remesh"} else "low")
            steps.append(
                PlanStep(
                    step_id=sid,
                    action=act,
                    params=raw["params"],
                    depends_on=deps,
                    expected_effect=raw.get("effect", f"Execute {act}"),
                    risk_level=risk,
                    reversible=act not in {"delete_object", "clear_scene", "export_asset"},
                )
            )
            last_by_action[act] = sid
        return steps


class TaskPlanningEngine:
    """Compiles parsed NLU + scene awareness + conversation memory into a validated, dependency-ordered TaskPlan."""

    def __init__(self, core: Any):
        self.core = core

    def build_plan(
        self,
        parsed: ParsedIntent,
        scene: SceneUnderstandingEngine,
        context: ConversationContextManager,
        *,
        asset_path: Optional[Path | str] = None,
        target_object: Optional[str] = None,
        confirm_destructive: bool = False,
    ) -> TaskPlan:
        active_mesh_file = str(asset_path or self.core.understanding.context.active_mesh_path or "").strip() or None
        resolved_target = target_object or context.resolve_target(
            parsed.target_hint,
            scene,
            use_other=parsed.use_other_object,
            require_in_live_scene=(parsed.primary_intent == "delete" and parsed.destructive_kind == "delete_object"),
        )

        # Check ambiguous / missing-target requests before generating arbitrary actions
        clarify = ClarificationEngine.evaluate(parsed, resolved_target, scene, active_mesh_file)
        if clarify is not None:
            reason, question = clarify
            return TaskPlan(
                user_intent=parsed.primary_intent,
                target_objects=[],
                steps=[],
                dependencies={},
                constraints=parsed.constraints,
                exclusions=sorted(parsed.exclusions),
                risks=[],
                validation_requirements=[],
                expected_results=[],
                needs_clarification=True,
                clarification_question=question,
                clarification_reason=reason,
            )

        raw_steps: List[Dict[str, Any]] = []
        targets: List[str] = []
        risks: List[str] = []
        expected: List[str] = []

        # 0. Focus target change ("Continue working on the table")
        if parsed.primary_intent == "focus_target":
            if resolved_target:
                context.target_object = resolved_target
                targets.append(resolved_target)
            raw_steps.append({"action": "inspect_scene", "params": {}, "effect": f"Inspect scene focusing on {resolved_target or 'active scene'}"})
            return self._finalize_plan(parsed, raw_steps, targets, risks, expected, confirm_destructive)

        # 1. Undo
        if parsed.primary_intent == "undo":
            raw_steps.append({"action": "undo_step", "params": {"steps": 1}, "effect": "Undo previous Blender modification"})
            return self._finalize_plan(parsed, raw_steps, targets, risks, expected, confirm_destructive)

        # 2. Scene inspection
        if parsed.primary_intent == "inspect":
            raw_steps.append({"action": "inspect_scene", "params": {}, "effect": "Inspect active Blender scene state"})
            return self._finalize_plan(parsed, raw_steps, targets, risks, expected, confirm_destructive)

        # 3. Import active file only if explicitly requested OR preparing external active asset when scene lacks it
        if active_mesh_file and Path(active_mesh_file).is_file():
            should_import = parsed.needs_import_active or (
                parsed.primary_intent in {"prepare_unreal", "prepare_model"}
                and scene.source != "live"
                and not context.created_objects
            )
            if should_import:
                raw_steps.append({"action": "import_asset", "params": {"filepath": active_mesh_file}, "effect": f"Import {Path(active_mesh_file).name}"})

        # 4. Destructive actions
        if parsed.destructive_kind == "clear_scene":
            risks.append("Removes all objects in the Blender scene")
            raw_steps.append({"action": "clear_scene", "params": {}, "effect": "Clear all scene objects"})
        elif parsed.destructive_kind == "delete_object":
            del_target = resolved_target or context.target_object or "Cube"
            targets.append(del_target)
            risks.append(f"Deletes '{del_target}' from scene (other objects preserved)")
            raw_steps.append({"action": "delete_object", "params": {"object_name": del_target}, "effect": f"Delete {del_target}"})

        # 5. Asset creation (wooden table, gaming desk composite, procedural props, primitives)
        obj_name = resolved_target
        if parsed.asset_type == "wooden_table":
            dims = parsed.dimensions or {"width_m": 1.8, "depth_m": 0.95, "height_m": 0.76}
            obj_name = parsed.explicit_object_name or "Wooden_Table"
            targets.append(obj_name)
            raw_steps.append({
                "action": "build_wooden_table",
                "params": {"name": obj_name, **dims, "legs": parsed.legs_count, "bevel_edges": bool(parsed.bevel_spec or parsed.constraints.get("sharp_edges"))},
                "effect": f"Create wooden table '{obj_name}' with {parsed.legs_count} legs",
            })
            context.record_created(obj_name, dimensions=[dims.get("width_m", 1.8), dims.get("depth_m", 0.95), dims.get("height_m", 0.76)], role="table")
            if parsed.material_spec and "materials" not in parsed.exclusions:
                m_spec = dict(parsed.material_spec)
                raw_steps.append({"action": "create_pbr_material", "params": m_spec, "effect": f"Create material {m_spec['name']}"})
                raw_steps.append({"action": "assign_material", "params": {"object_name": obj_name, "material_name": m_spec["name"]}, "effect": f"Assign {m_spec['name']} to {obj_name}"})
                context.last_material = m_spec
                context.object_records[obj_name]["materials"] = [m_spec["name"]]
            raw_steps.append({"action": "unwrap_uvs", "params": {"object_name": obj_name, "mode": "smart_project"}, "effect": f"Generate UVs for {obj_name}"})

        elif parsed.asset_type == "gaming_desk":
            dims = parsed.dimensions or {"width_m": 1.8, "depth_m": 0.85, "height_m": 0.76}
            w_m = dims.get("width_m", 1.8)
            d_m = dims.get("depth_m", 0.85)
            h_m = dims.get("height_m", 0.76)
            obj_name = parsed.explicit_object_name or "Gaming_Desk"
            desk_parts = [obj_name]
            targets.append(obj_name)
            raw_steps.append({
                "action": "build_wooden_table",
                "params": {"name": obj_name, "width_m": w_m, "depth_m": d_m, "height_m": h_m, "legs": 4, "bevel_edges": True},
                "effect": f"Build main gaming desk frame '{obj_name}'",
            })
            context.record_created(obj_name, dimensions=[w_m, d_m, h_m], role="desk")
            desk_mat = parsed.material_spec or {"name": "M_Dark_Industrial", "base_color": [0.12, 0.13, 0.16, 1.0], "roughness": 0.42, "metallic": 0.65}
            if "materials" not in parsed.exclusions:
                raw_steps.append({"action": "create_pbr_material", "params": desk_mat, "effect": f"Create surface material {desk_mat['name']}"})
                raw_steps.append({"action": "assign_material", "params": {"object_name": obj_name, "material_name": desk_mat["name"]}, "effect": f"Assign {desk_mat['name']} to {obj_name}"})
                context.last_material = dict(desk_mat)

            if "drawers" in parsed.components:
                dr_name = f"{obj_name}_Drawers"
                desk_parts.append(dr_name)
                raw_steps.append({
                    "action": "create_primitive",
                    "params": {"primitive": "cube", "name": dr_name, "size": 1.0, "location": [-w_m * 0.34, 0.0, h_m * 0.46], "scale": [0.46, d_m * 0.85, h_m * 0.82], "apply_scale": True},
                    "effect": "Add desk drawer cabinet unit",
                })
                raw_steps.append({"action": "modify_geometry", "params": {"object_name": dr_name, "operation": "bevel", "width": 0.01, "segments": 2}, "effect": "Bevel drawer unit edges"})
                if "materials" not in parsed.exclusions:
                    raw_steps.append({"action": "assign_material", "params": {"object_name": dr_name, "material_name": desk_mat["name"]}, "effect": "Apply desk material to drawers"})

            if "monitor_stand" in parsed.components:
                ms_name = f"{obj_name}_MonitorStand"
                desk_parts.append(ms_name)
                raw_steps.append({
                    "action": "create_primitive",
                    "params": {"primitive": "cube", "name": ms_name, "size": 1.0, "location": [0.0, d_m * 0.28, h_m + 0.07], "scale": [w_m * 0.52, d_m * 0.30, 0.12], "apply_scale": True},
                    "effect": "Add elevated monitor stand riser",
                })
                raw_steps.append({"action": "modify_geometry", "params": {"object_name": ms_name, "operation": "bevel", "width": 0.008, "segments": 2}, "effect": "Bevel monitor stand edges"})
                if "materials" not in parsed.exclusions:
                    raw_steps.append({"action": "assign_material", "params": {"object_name": ms_name, "material_name": desk_mat["name"]}, "effect": "Apply material to monitor stand"})

            if "rgb_strip" in parsed.components:
                rgb_name = f"{obj_name}_RGB_Strip"
                desk_parts.append(rgb_name)
                raw_steps.append({
                    "action": "create_primitive",
                    "params": {"primitive": "cube", "name": rgb_name, "size": 1.0, "location": [0.0, d_m * 0.48, h_m + 0.01], "scale": [w_m * 0.94, 0.03, 0.025], "apply_scale": True},
                    "effect": "Add RGB LED accent strip",
                })
                if "materials" not in parsed.exclusions:
                    rgb_mat = {"name": "M_Desk_RGB_Emissive", "base_color": [0.85, 0.12, 0.38, 1.0], "roughness": 0.15, "metallic": 0.1, "emission_color": [0.85, 0.12, 0.38, 1.0], "emission_strength": 6.0}
                    raw_steps.append({"action": "create_pbr_material", "params": rgb_mat, "effect": "Create emissive RGB LED shader"})
                    raw_steps.append({"action": "assign_material", "params": {"object_name": rgb_name, "material_name": "M_Desk_RGB_Emissive"}, "effect": "Assign RGB LED material"})

            raw_steps.append({"action": "organize_scene", "params": {"collection": f"RED_AI_{obj_name}", "object_names": desk_parts}, "effect": "Organize desk components into collection"})
            expected.append(f"Composite gaming desk '{obj_name}' built with {len(desk_parts)} organized parts")

        elif parsed.asset_type in {"barrel", "crate", "pillar", "pedestal", "archway"}:
            obj_name = parsed.explicit_object_name or f"RED_AI_{parsed.asset_type.capitalize()}"
            targets.append(obj_name)
            raw_steps.append({"action": "build_procedural_prop", "params": {"prop_type": parsed.asset_type, "name": obj_name, "scale": 1.0}, "effect": f"Create {parsed.asset_type} prop '{obj_name}'"})
            context.record_created(obj_name, role=parsed.asset_type)
            raw_steps.append({"action": "unwrap_uvs", "params": {"object_name": obj_name, "mode": "smart_project"}, "effect": f"Generate UVs for {obj_name}"})

        elif parsed.primitive:
            obj_name = parsed.explicit_object_name or f"RED_AI_{parsed.primitive.capitalize()}"
            targets.append(obj_name)
            raw_steps.append({"action": "create_primitive", "params": {"primitive": parsed.primitive, "name": obj_name, "size": 2.0, "location": [0.0, 0.0, 1.0]}, "effect": f"Create primitive '{obj_name}'"})
            context.record_created(obj_name, dimensions=[2.0, 2.0, 2.0], role=parsed.primitive)

        # 6. Relative/absolute transformations on target object
        if obj_name and (parsed.axis_multipliers or parsed.uniform_scale_multiplier is not None or parsed.delta_location or parsed.rotation_deg):
            if obj_name not in targets:
                targets.append(obj_name)
            t_params: Dict[str, Any] = {"object_name": obj_name}
            has_rel = False
            if parsed.axis_multipliers:
                sx = parsed.axis_multipliers.get("X", 1.0)
                sy = parsed.axis_multipliers.get("Y", 1.0)
                sz = parsed.axis_multipliers.get("Z", 1.0)
                t_params["scale"] = [sx, sy, sz]
                t_params["relative"] = True
                has_rel = True
                rec = context.object_records.get(obj_name)
                if rec and len(rec.get("dimensions", [])) == 3:
                    d = rec["dimensions"]
                    rec["dimensions"] = [round(d[0] * sx, 4), round(d[1] * sy, 4), round(d[2] * sz, 4)]
            elif parsed.uniform_scale_multiplier is not None:
                m = parsed.uniform_scale_multiplier
                t_params["scale"] = [m, m, m]
                t_params["relative"] = parsed.is_contextual
                has_rel = parsed.is_contextual
            if parsed.delta_location is not None:
                t_params["location"] = parsed.delta_location
                t_params["relative"] = True
                has_rel = True
            if parsed.rotation_deg is not None:
                t_params["rotation_deg"] = parsed.rotation_deg
                if parsed.is_contextual and not has_rel:
                    t_params["relative"] = True
            raw_steps.append({"action": "transform_object", "params": t_params, "effect": f"Transform '{obj_name}'"})

        # 7. Geometry / Bevel / Detail-preserving smoothing / Add-ons
        if obj_name:
            if parsed.wants_boxcutter:
                raw_steps.append({"action": "boxcutter_workflow", "params": {"target": obj_name, **parsed.boxcutter_spec, "bevel_after": True}, "effect": f"Run Boxcutter cut on {obj_name}"})
            if parsed.bevel_spec:
                bs = parsed.bevel_spec
                if bs.get("use_hardops"):
                    raw_steps.append({"action": "hardops_workflow", "params": {"target": obj_name, "operation": "bevel_finish", "width": bs["width"], "segments": bs["segments"], "prefer_addon": True}, "effect": f"Apply crisp angle-limited Hard Ops bevel on {obj_name}"})
                else:
                    raw_steps.append({
                        "action": "modify_geometry",
                        "params": {
                            "object_name": obj_name,
                            "operation": "bevel",
                            "width": bs["width"],
                            "segments": bs["segments"],
                            "limit_method": bs["limit_method"],
                            "harden_normals": bs["harden_normals"],
                        },
                        "effect": f"Apply controlled bevel on {obj_name} (width={bs['width']})",
                    })
            if parsed.subdivide_levels and not parsed.constraints.get("sharp_edges"):
                raw_steps.append({
                    "action": "modify_geometry",
                    "params": {"object_name": obj_name, "operation": "subdivide", "levels": min(2 if parsed.constraints.get("preserve_details") else 4, parsed.subdivide_levels)},
                    "effect": f"Subdivide {obj_name} gently to refine surface smoothness",
                })
            if parsed.wants_smooth or parsed.primary_intent in {"enhance_realism", "prepare_model"}:
                raw_steps.append({
                    "action": "modify_geometry",
                    "params": {"object_name": obj_name, "operation": "shade_smooth", "auto_smooth_deg": 35.0},
                    "effect": f"Apply angle-aware smooth shading preserving crisp silhouette on {obj_name}",
                })
            if parsed.primary_intent == "enhance_realism" and not parsed.bevel_spec:
                raw_steps.append({
                    "action": "modify_geometry",
                    "params": {"object_name": obj_name, "operation": "bevel", "width": 0.012, "segments": 3, "limit_method": "ANGLE"},
                    "effect": f"Add subtle realistic catch-light edge bevel on {obj_name}",
                })
            if parsed.decimate_ratio is not None:
                raw_steps.append({"action": "modify_geometry", "params": {"object_name": obj_name, "operation": "decimate", "ratio": parsed.decimate_ratio}, "effect": f"Optimize {obj_name} polycount"})
            if parsed.remesh_voxel is not None:
                raw_steps.append({"action": "modify_geometry", "params": {"object_name": obj_name, "operation": "remesh", "voxel_size": parsed.remesh_voxel}, "effect": f"Voxel remesh {obj_name}"})

        # 8. Material modification or copy ("Change the wood to dark walnut", "Apply the same material to the other object")
        if parsed.primary_intent in {"modify_material", "enhance_realism"} and "materials" not in parsed.exclusions and obj_name:
            if parsed.copy_material_from_context and context.last_material:
                m_name = context.last_material["name"]
                if m_name not in scene.materials:
                    raw_steps.append({"action": "create_pbr_material", "params": dict(context.last_material), "effect": f"Ensure material {m_name} exists"})
                raw_steps.append({"action": "assign_material", "params": {"object_name": obj_name, "material_name": m_name}, "effect": f"Copy {m_name} to {obj_name}"})
            elif parsed.material_spec:
                m_spec = dict(parsed.material_spec)
                raw_steps.append({"action": "create_pbr_material", "params": m_spec, "effect": f"Create PBR material {m_spec['name']}"})
                raw_steps.append({"action": "assign_material", "params": {"object_name": obj_name, "material_name": m_spec["name"]}, "effect": f"Assign {m_spec['name']} to {obj_name}"})
                context.last_material = m_spec
                if obj_name in context.object_records:
                    context.object_records[obj_name]["materials"] = [m_spec["name"]]
            elif parsed.primary_intent == "enhance_realism":
                m_spec = {"name": "M_Realistic_Satin", "base_color": [0.35, 0.37, 0.40, 1.0], "roughness": 0.38, "metallic": 0.25}
                raw_steps.append({"action": "create_pbr_material", "params": m_spec, "effect": "Create realistic PBR material"})
                raw_steps.append({"action": "assign_material", "params": {"object_name": obj_name, "material_name": m_spec["name"]}, "effect": f"Assign {m_spec['name']} to {obj_name}"})

        # 9. UV unwrap & Scene Organization
        if parsed.wants_unwrap and obj_name and parsed.asset_type not in {"wooden_table", "barrel", "crate", "pillar", "pedestal", "archway"}:
            raw_steps.append({"action": "unwrap_uvs", "params": {"object_name": obj_name, "mode": "smart_project", "angle_limit_deg": 66.0}, "effect": f"Smart UV unwrap {obj_name}"})
        if parsed.wants_organize and parsed.asset_type != "gaming_desk":
            raw_steps.append({"action": "organize_scene", "params": {"collection": "RED_AI_Assets", "move_meshes": True}, "effect": "Organize scene meshes into RED_AI_Assets"})

        # 10. Cycles Texture Baking, Rigging & Animation
        if parsed.wants_bake and obj_name:
            bake_dir = self.core.config.path("exports_dir") / "Baked"
            bake_dir.mkdir(parents=True, exist_ok=True)
            if not any(r["action"] == "unwrap_uvs" for r in raw_steps):
                raw_steps.append({"action": "unwrap_uvs", "params": {"object_name": obj_name, "mode": "smart_project"}, "effect": f"Ensure UVs before Cycles bake on {obj_name}"})
            raw_steps.append({
                "action": "bake_textures",
                "params": {"target": obj_name, "output_dir": str(bake_dir), "bake_types": parsed.bake_types or ["AO", "NORMAL"], "resolution": parsed.texture_resolution, "samples": 32, "wire_material": True},
                "effect": f"Bake Cycles maps ({', '.join(parsed.bake_types or ['AO', 'NORMAL'])}) for {obj_name}",
            })

        anim_target = obj_name
        if parsed.wants_rig and obj_name:
            arm_name = f"{obj_name}_Rig"
            raw_steps.append({"action": "create_armature", "params": {"target": obj_name, "name": arm_name, "preset": parsed.rig_preset, "bind_weights": "AUTOMATIC"}, "effect": f"Create {parsed.rig_preset} rig '{arm_name}'"})
            if parsed.animation_type in {"wave", "walk_bounce", "idle_breathe"}:
                anim_target = arm_name
        if parsed.wants_animation and anim_target:
            animation_params = {
                "target": anim_target,
                "preset": parsed.animation_type,
                "frame_start": 1,
                "frame_end": parsed.animation_frames,
                "fps": parsed.animation_fps,
            }
            # The default biped rig has an explicit left-arm bone. Bind a wave
            # to that bone instead of relying on the bridge's last-bone fallback.
            if parsed.wants_rig and parsed.rig_preset == "biped_simple" and parsed.animation_type == "wave":
                animation_params["bone_name"] = "Arm.L"
            raw_steps.append({
                "action": "animate_object",
                "params": animation_params,
                "effect": f"Animate {anim_target} ({parsed.animation_type}, {parsed.animation_frames} frames)",
            })
        if (parsed.wants_bake_animation or (parsed.wants_animation and parsed.wants_unreal)) and anim_target:
            raw_steps.append({"action": "bake_animation", "params": {"target": anim_target, "frame_start": 1, "frame_end": parsed.animation_frames}, "effect": f"Bake keyframes for {anim_target}"})

        # 11. Camera, Lighting & Preview Render
        if parsed.camera_spec and "camera" not in parsed.exclusions:
            raw_steps.append({"action": "setup_camera", "params": dict(parsed.camera_spec), "effect": f"Configure camera ({parsed.camera_spec.get('lens_mm', 50)}mm {parsed.camera_spec.get('lens_type', 'PERSP')})"})
        if parsed.lighting_spec and "lighting" not in parsed.exclusions:
            raw_steps.append({"action": "setup_lighting", "params": dict(parsed.lighting_spec), "effect": f"Configure {parsed.lighting_spec['rig']} lighting rig"})
        if parsed.render_spec and "render" not in parsed.exclusions:
            render_dir = self.core.config.path("exports_dir") / "Renders"
            render_dir.mkdir(parents=True, exist_ok=True)
            out_png = str((render_dir / "studio_preview.png").resolve())
            raw_steps.append({"action": "render_preview", "params": {"filepath": out_png, **parsed.render_spec}, "effect": f"Render {parsed.render_spec['resolution']}px studio preview"})

        # 12. Unreal Engine 5.8 / Asset Export
        if (parsed.wants_unreal or parsed.export_format) and "export" not in parsed.exclusions:
            export_dir = self.core.config.path("exports_dir") / "Blender"
            export_dir.mkdir(parents=True, exist_ok=True)
            base_stem = self.core.files.sanitize_filename(obj_name or "Asset", fallback="Asset")
            safe_name = base_stem if base_stem.startswith("SM_") else f"SM_{base_stem}"
            fmt = parsed.export_format or "fbx"
            raw_steps.append({"action": "prepare_unreal_export", "params": {"object_name": obj_name, "asset_name": safe_name}, "effect": f"Prepare {safe_name} (scale/UVs/naming) for UE 5.8"})
            raw_steps.append({"action": "export_asset", "params": {"filepath": str(export_dir / f"{safe_name}.{fmt}"), "format": fmt}, "effect": f"Export {safe_name}.{fmt}"})

        if not raw_steps:
            raw_steps.append({"action": "inspect_scene", "params": {}, "effect": "Inspect scene"})

        if obj_name and obj_name not in targets:
            targets.append(obj_name)

        return self._finalize_plan(parsed, raw_steps, targets, risks, expected, confirm_destructive)

    def _finalize_plan(
        self,
        parsed: ParsedIntent,
        raw_steps: List[Dict[str, Any]],
        targets: List[str],
        risks: List[str],
        expected: List[str],
        confirm_destructive: bool,
    ) -> TaskPlan:
        allowed_roots = [
            self.core.config.path("workspace"),
            self.core.config.path("exports_dir"),
            self.core.config.path("output_dir"),
        ]
        ordered = DependencyResolver.resolve(raw_steps, exclusions=parsed.exclusions)
        safe_steps: List[PlanStep] = []
        blocked_destructive: List[Dict[str, Any]] = []
        req_conf = False

        for step in ordered:
            if step.action in {"delete_object", "clear_scene"} and not confirm_destructive:
                req_conf = True
                blocked_destructive.append({"action": step.action, "params": step.params})
                continue
            validated = validate_blender_operation({"action": step.action, "params": step.params}, allowed_roots=allowed_roots, confirm_destructive=confirm_destructive)
            step.params = validated["params"]
            safe_steps.append(step)

        deps = {s.step_id: list(s.depends_on) for s in safe_steps}
        return TaskPlan(
            user_intent=parsed.primary_intent,
            target_objects=targets,
            steps=safe_steps,
            dependencies=deps,
            constraints=parsed.constraints,
            exclusions=sorted(parsed.exclusions),
            risks=risks,
            validation_requirements=["allowlist_check", "path_containment", "numeric_bounds", "dependency_order"],
            expected_results=expected or [s.expected_effect for s in safe_steps if s.expected_effect],
            requires_confirmation=req_conf and not confirm_destructive,
            pending_destructive_operations=blocked_destructive,
        )


class SelfCorrectionEngine:
    """Provides bounded, safe diagnosis and corrective recovery operations on execution failure."""

    @staticmethod
    def diagnose_and_suggest_fix(
        step: PlanStep,
        error_msg: str,
        target_name: Optional[str],
    ) -> Optional[List[Dict[str, Any]]]:
        if step.action in _NON_RETRYABLE_ACTIONS:
            return None
        low = (error_msg or "").lower()
        if "uv" in low and target_name:
            return [{"action": "unwrap_uvs", "params": {"object_name": target_name, "mode": "smart_project"}}]
        if "no object" in low or "not found" in low:
            # Missing target is non-recoverable without hallucinating new geometry unless explicitly inspected
            return None
        return None


class ExecutionFeedbackEngine:
    """Executes validated TaskPlans step-by-step against BlenderController, verifying state & retrying safely."""

    MAX_STEP_RETRIES = 2

    @staticmethod
    def execute(
        plan: TaskPlan,
        controller: Any,
        context: ConversationContextManager,
        *,
        confirm_destructive: bool = False,
        local_mesh_path: Optional[Path | str] = None,
    ) -> Dict[str, Any]:
        if plan.needs_clarification:
            return {
                "executed_live": False,
                "status": "needs_clarification",
                "clarification_question": plan.clarification_question,
                "results": [],
                "execution_history": [],
                "recovery_events": [],
            }

        if plan.requires_confirmation and not plan.steps:
            return {
                "executed_live": False,
                "status": "awaiting_confirmation",
                "requires_confirmation": True,
                "pending_destructive_operations": plan.pending_destructive_operations,
                "results": [],
                "execution_history": [],
                "recovery_events": [],
            }

        raw_ops = plan.operations
        remapped_ops = controller.remap_cross_machine_operations(raw_ops, local_mesh_path=local_mesh_path)
        for step, remapped in zip(plan.steps, remapped_ops):
            step.params = remapped["params"]

        ping = controller.client.ping(connect_timeout=1.5)
        if ping is None and not controller.detect_blender()["detected"]:
            return {
                "executed_live": False,
                "status": "offline_planned",
                "reason": "Blender 5.1 bridge is not reachable and Blender is not installed in this runtime.",
                "operation_count": len(plan.steps),
                "operations": plan.operations,
                "execution_history": [],
                "recovery_events": [],
            }

        results: List[Dict[str, Any]] = []
        history: List[Dict[str, Any]] = []
        recoveries: List[Dict[str, Any]] = []
        verified_all = True

        for step in plan.steps:
            attempt = 0
            succeeded = False
            last_err = None
            while attempt < ExecutionFeedbackEngine.MAX_STEP_RETRIES and not succeeded:
                attempt += 1
                try:
                    resp = controller.execute_operation({"action": step.action, "params": step.params}, confirm_destructive=confirm_destructive)
                    results.append(resp)
                    if resp.get("object_name"):
                        if step.action == "delete_object":
                            context.record_deleted(resp["object_name"])
                        else:
                            context.record_created(
                                resp["object_name"],
                                dimensions=resp.get("dimensions"),
                            )
                    elif resp.get("deleted"):
                        context.record_deleted(resp["deleted"])
                    rec_ev = {
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        "step_id": step.step_id,
                        "action": step.action,
                        "attempt": attempt,
                        "status": "ok",
                        "object_name": resp.get("object_name") or resp.get("camera_name") or resp.get("material_name"),
                    }
                    history.append(rec_ev)
                    context.execution_history.append(rec_ev)
                    context.previous_operations.append({"action": step.action, "params": step.params})
                    succeeded = True
                except (BlenderConnectionError, RuntimeError, ValueError) as exc:
                    last_err = str(exc)
                    fix_ops = SelfCorrectionEngine.diagnose_and_suggest_fix(
                        step, last_err, step.params.get("object_name") or step.params.get("target") or context.target_object
                    )
                    if fix_ops and attempt < ExecutionFeedbackEngine.MAX_STEP_RETRIES:
                        for fix in fix_ops:
                            fix_res = controller.execute_operation(fix, confirm_destructive=False)
                            recoveries.append({"step_id": step.step_id, "recovery_action": fix["action"], "result": fix_res})
                    else:
                        rec_fail = {
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                            "step_id": step.step_id,
                            "action": step.action,
                            "attempt": attempt,
                            "status": "failed",
                            "error": last_err,
                        }
                        history.append(rec_fail)
                        context.execution_history.append(rec_fail)
                        verified_all = False
                        break
            if not succeeded:
                return {
                    "executed_live": True,
                    "status": "partial" if results else "failed",
                    "verified": False,
                    "failed_step": step.step_id,
                    "error": last_err,
                    "operation_count": len(results),
                    "results": results,
                    "execution_history": history,
                    "recovery_events": recoveries,
                }

        # Verify expected created objects exist via inspect_scene when creation/deletion ran live
        post_scene = None
        if any(s.action in {"build_wooden_table", "build_procedural_prop", "create_primitive", "delete_object", "import_asset"} for s in plan.steps):
            try:
                post_scene = controller.inspect_scene()
                context.sync_from_scene(SceneUnderstandingEngine.from_inspect_payload(post_scene))
                present_names = {o.get("name") for o in post_scene.get("objects", [])}
                for t in plan.target_objects:
                    deleted = any(s.action == "delete_object" and s.params.get("object_name") == t for s in plan.steps)
                    if not deleted and present_names and t not in present_names:
                        verified_all = False
            except Exception:
                pass

        return {
            "executed_live": True,
            "status": "executed" if verified_all else "partial",
            "verified": verified_all,
            "operation_count": len(results),
            "results": results,
            "execution_history": history,
            "recovery_events": recoveries,
            "post_scene_objects": len(post_scene.get("objects", [])) if post_scene else None,
        }
