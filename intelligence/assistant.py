"""RED AI Conversational 3D Maker Assistant — response formatting & domain guidance."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from engines.texture.pbr_generator import MATERIAL_PRESETS
from intelligence.prompt_enhancer import workflow_suggestions


class RedAIAssistant:
    """Turns diagnostics, plans, geometry audits, and pipeline results into clear assistant guidance."""

    def __init__(self, core: Any):
        self.core = core

    def respond(
        self,
        prompt: str,
        plan: Dict[str, Any],
        result: Dict[str, Any],
    ) -> Dict[str, Any]:
        task_type = plan.get("task_type", "system_command")
        params = plan.get("parameters") or {}
        active_mesh = self.core.understanding.context.active_mesh_path
        geo_stats: Optional[Dict[str, Any]] = None
        has_material = bool(result.get("texture"))

        lines: List[str] = []

        if task_type == "assistant_advice":
            reply_text = self._build_advisory_reply(prompt, plan, active_mesh)
        elif task_type == "inspect_asset":
            inspect_report = result.get("inspection") or {}
            geo_stats = inspect_report.get("geometry")
            reply_text = self._build_inspection_reply(inspect_report, active_mesh)
        else:
            lines.append(
                f"**Understood:** `{task_type}` (confidence {int(plan.get('confidence', 0) * 100)}%) — "
                f"subject `{params.get('subject') or params.get('asset_name')}`."
            )
            if params.get("enhanced_prompt") and task_type == "text_to_3d":
                lines.append(f"**Enhanced 3D Prompt:** {params['enhanced_prompt']}")

            gen = result.get("generation")
            if gen:
                geo_stats = gen.get("geometry")
                mode = (
                    f"Neural `{gen.get('pipeline', 'text_to_image_to_3d')}`"
                    if gen.get("neural_generation", gen.get("engine") == "Hunyuan3D-2.1")
                    else f"Parametric Maker (`{gen.get('archetype', params.get('archetype', 'mesh'))}` fallback)"
                )
                lines.append(f"**Generated Mesh:** `{Path(gen.get('glb_path') or gen.get('mesh_path', '')).name}` via {mode} in {gen.get('duration_sec', '-')}s.")
                if geo_stats:
                    lines.append(
                        f"- **Topology:** {geo_stats.get('vertices', '-')} verts / {geo_stats.get('faces', '-')} faces | "
                        f"UVs: {'Yes' if geo_stats.get('has_uvs') else 'No'} | "
                        f"Extents (m): {geo_stats.get('extents_m')}"
                    )
                if gen.get("neural_unavailable_reason"):
                    lines.append(f"- **Note:** {gen['neural_unavailable_reason']}")

            geo = result.get("geometry")
            if geo:
                geo_stats = geo.get("after_stats")
                b = geo.get("before_stats", {})
                a = geo.get("after_stats", {})
                lines.append(
                    f"**Geometry Processed:** `{Path(geo['mesh_path']).name}` — faces `{b.get('faces', '?')} -> {a.get('faces', '?')}`, "
                    f"UVs: `{'Ready' if a.get('has_uvs') else 'Missing'}`, valid: `{a.get('valid_geometry')}`."
                )

            tex = result.get("texture")
            if tex:
                has_material = True
                lines.append(
                    f"**Material Applied:** `{tex.get('preset')}` via `{tex.get('engine')}` "
                    f"at {tex.get('texture_resolution', 512)}px -> `{Path(tex.get('glb_path', '')).name}`."
                )

            bl_plan = result.get("blender_plan")
            if bl_plan:
                if bl_plan.get("needs_clarification") and bl_plan.get("clarification_question"):
                    lines.append(f"**Clarification Needed:** {bl_plan['clarification_question']}")
                else:
                    actions = [op["action"] for op in bl_plan.get("operations", [])]
                    lines.append(f"**Blender 5.1 Plan:** {', '.join(actions) if actions else 'inspect_scene'}")
                    bl_exec = result.get("blender_execution")
                    if bl_exec:
                        status_label = bl_exec.get("status") or bl_exec.get("reason") or "done"
                        lines.append(f"- **Bridge Status:** live={bl_exec.get('executed_live')} ({status_label})")
                        if bl_exec.get("recovery_events"):
                            lines.append(f"- **Self-Correction Applied:** {len(bl_exec['recovery_events'])} recovery step(s)")
                    elif bl_plan.get("requires_confirmation"):
                        lines.append("- **Safety Gate:** Destructive action held pending explicit confirmation.")

            if result.get("note") and len(lines) <= 1:
                lines.append(result["note"])

            reply_text = "\n".join(lines)

        suggestions = workflow_suggestions(
            active_mesh_path=active_mesh,
            last_task_type=task_type,
            geometry_stats=geo_stats,
            has_material=has_material,
        )
        return {"reply": reply_text, "suggestions": suggestions}

    def _build_inspection_reply(self, report: Dict[str, Any], active_mesh: Optional[str]) -> str:
        if not report or not report.get("geometry"):
            return (
                "**No active 3D mesh is loaded yet.**\n"
                "Generate an object with a prompt like `Create a futuristic military vehicle`, upload an image in **Image-to-3D**, "
                "or select an asset from **Model Library** first."
            )
        g = report["geometry"]
        lines = [
            f"**3D Inspection Audit (`{Path(report['mesh_path']).name}`):**",
            f"- **Geometry:** {g['vertices']} vertices, {g['faces']} faces, extents `{g['extents_m']}` m",
            f"- **Health:** Valid=`{g['valid_geometry']}` | Watertight=`{g['is_watertight']}` | Consistent Normals=`{g['is_winding_consistent']}` | UVs=`{g['has_uvs']}`",
            f"- **Production Ready:** `{g['production_ready']}` (floaters/components: {g['disconnected_components']}, degenerate faces: {g['degenerate_faces']})",
        ]
        if g.get("issues"):
            lines.append(f"- **Critical Issues:** {'; '.join(g['issues'])}")
        if g.get("warnings"):
            lines.append(f"- **Advisory Warnings:** {'; '.join(g['warnings'])}")
        if report.get("mesh_readiness"):
            lines.append(f"- **Mesh Readiness:** {report['mesh_readiness']}")
        return "\n".join(lines)

    def _build_advisory_reply(self, prompt: str, plan: Dict[str, Any], active_mesh: Optional[str]) -> str:
        lower = (prompt or "").lower()
        hw = self.core.hardware.gpu_status()
        avail = self.core.image_to_3d.availability()
        paint = self.core.texture.hunyuan_paint_status()
        bl = self.core.blender_controller.status()

        parts = ["**RED AI 3D Maker Assistant:**"]

        if any(k in lower for k in ("status", "gpu", "hardware", "ready", "capabilities", "can you", "help", "what can")):
            parts.append(
                f"- **Compute:** `{hw.get('primary_gpu') or 'CPU'}` | CUDA=`{hw.get('cuda_available')}` | Free VRAM=`{hw.get('free_vram_gb', 0)} GB`\n"
                f"- **Hunyuan3D-2.1 Shape Weights:** `{'Ready' if avail['shape_checkpoint'] else 'Not found locally (runs on Kaggle)'}`\n"
                f"- **Hunyuan3D-Paint:** `{'Ready' if paint['available'] else 'Procedural PBR & Atlas Fallback Active'}`\n"
                f"- **Blender 5.1:** `{'Live Bridge Connected' if bl['bridge_connected'] else ('Detected on PC' if bl['blender_detected'] else 'Offline / Bundle Export Mode')}`"
            )

        if any(k in lower for k in ("material", "texture", "pbr", "color", "bake", "ao", "curvature")):
            presets = ", ".join(sorted(MATERIAL_PRESETS.keys()))
            parts.append(
                f"- **Available PBR Presets:** `{presets}`.\n"
                "- **Baking & Textures:** RED AI bakes geometric Ambient Occlusion + edge-curvature wear into Albedo/ORM/Normal GLB maps on CPU, or runs real Blender Cycles `AO`/`NORMAL`/`ROUGHNESS`/`COMBINED` baking when Blender 5.1 is connected."
            )

        if any(k in lower for k in ("poly", "optimize", "topology", "lod", "fbx", "glb", "rig", "anim", "turntable")):
            parts.append(
                "- **Mesh & Animation Guidance:** inspect topology, keep UVs clean, choose an interchange format such as GLB or FBX, and bake armature/turntable actions in Blender before export."
            )

        if any(k in lower for k in ("blender", "scene", "lighting", "camera", "hops", "hard ops", "boxcutter")):
            parts.append(
                "- **Blender 5.1 Commands:** Tell me things like `Rig spine armature and animate turntable 120 frames`, `Bake AO and normal maps`, `Hard Ops bevel finish and BoxCutter vents`, or `Render a preview PNG and export FBX`."
            )

        if active_mesh:
            parts.append(f"- **Current Active Mesh:** `{Path(active_mesh).name}` — ask me to `inspect this mesh`, `optimize to 15000 faces`, or apply any PBR preset.")
        elif len(parts) == 1:
            parts.append(
                "- **Workflow:** Describe any object (`Create a futuristic military armored vehicle`), upload a reference image in **Image-to-3D**, refine faces/UVs, apply PBR textures, then export a standard **GLB/FBX** asset and import it manually into your chosen application."
            )

        return "\n".join(parts)
