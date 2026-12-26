"""Stage 7: Classic light RED AI Studio interface (Gradio 5/6 + live telemetry)."""
from __future__ import annotations

import argparse
import html
import inspect
import json
from pathlib import Path
import sys
import zipfile
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gradio as gr
from core import RedAIError, get_core
from engines.texture.pbr_generator import MATERIAL_PRESETS
from integrations.humanoit import configure_humanoit, inspect_glb2, inspect_humanoit, launch_humanoit
from integrations.kimodo_cpp import inspect_kimodo_cpp, launch_kimodo_demo, retarget_kimodo_to_character

RED_AI_LOGO = """
<svg width="42" height="42" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
 <defs><radialGradient id="redai-core" cx="50%" cy="50%" r="50%"><stop stop-color="#ffb1b8"/><stop offset=".42" stop-color="#ff4358"/><stop offset="1" stop-color="#8d1025" stop-opacity=".15"/></radialGradient></defs>
 <circle cx="32" cy="32" r="23" stroke="#f04459" stroke-width="1.2" stroke-dasharray="2 3" opacity=".9"/>
 <circle cx="32" cy="32" r="15" stroke="#ff6475" stroke-width="1" stroke-dasharray="1.5 2.5"/>
 <path d="M12 23L25 9L43 13L55 29L48 49L29 57L11 43Z" stroke="#e52d48" stroke-width="1" opacity=".85"/>
 <path d="M12 23L32 32L25 9M32 32L43 13M32 32L55 29M32 32L48 49M32 32L29 57M32 32L11 43" stroke="#ff5268" stroke-width="1" opacity=".7"/>
 <circle cx="32" cy="32" r="7" fill="url(#redai-core)"/>
 <g fill="#ff7887"><circle cx="12" cy="23" r="2"/><circle cx="25" cy="9" r="1.8"/><circle cx="43" cy="13" r="2"/><circle cx="55" cy="29" r="1.8"/><circle cx="48" cy="49" r="2"/><circle cx="29" cy="57" r="1.8"/><circle cx="11" cy="43" r="1.8"/></g>
</svg>
"""

RED_AI_CSS = """
:root {
 --bg:#09090c; --panel:rgba(22,18,21,.94); --surface:#171316; --well:#0e0d10;
 --line:#3a3035; --line-hover:#76515a; --text:#f4edf0; --sub:#c2b3b9; --muted:#93838a;
 --accent:#ed344f; --accent-hover:#ff536b;
}
html,body,.gradio-container {background:radial-gradient(ellipse at 52% 0%,#321019 0%,#100b0e 43%,#08080a 100%) !important;color:var(--text)!important;font-family:Inter,"Segoe UI",Arial,sans-serif!important}
body:before {content:"";position:fixed;inset:0;pointer-events:none;z-index:0;opacity:.22;background-image:radial-gradient(circle at 8% 18%,#ff526a 1px,transparent 2px),radial-gradient(circle at 91% 12%,#ff526a 1px,transparent 2px),radial-gradient(circle at 74% 82%,#ff526a 1px,transparent 2px),radial-gradient(circle at 22% 76%,#ff526a 1px,transparent 2px);background-size:170px 150px,210px 180px,190px 170px,230px 200px}
.gradio-container {position:relative;z-index:1}
footer {display:none!important}
.gradio-container .contain {max-width:1600px!important;padding-top:16px!important}
.block,.form,.panel,[data-testid="block"],.gr-box {background:var(--panel)!important;border:1px solid var(--line)!important;border-radius:12px!important;box-shadow:0 12px 35px rgba(0,0,0,.22)!important}
.form>.block {border:0!important;background:transparent!important;box-shadow:none!important}
.row,.column {gap:14px!important}
input,textarea,select,.wrap-inner,.secondary-wrap,[data-testid="textbox"] {background:var(--well)!important;border:1px solid var(--line)!important;border-radius:8px!important;color:var(--text)!important}
input:focus,textarea:focus,select:focus {border-color:var(--accent)!important;box-shadow:0 0 0 2px rgba(237,52,79,.16)!important}
label span,.block>label {color:var(--sub)!important;font-size:.84rem!important;font-weight:600!important}
[role="dialog"],.modal-box,.accordion {background:var(--panel)!important;border:1px solid var(--line)!important;border-radius:12px!important}
.tab-nav {border-bottom:1px solid var(--line)!important;gap:6px!important;padding:8px 4px 12px!important;margin-bottom:16px!important}
.tab-nav button {border:1px solid transparent!important;border-radius:9px!important;color:var(--sub)!important;font-size:.9rem!important;font-weight:600!important;padding:10px 15px!important;background:transparent!important}
.tab-nav button:hover {color:#fff!important;background:#29171d!important}
.tab-nav button.selected {color:#ff6578!important;background:#281319!important;border-color:#74303d!important}
button.primary {background:linear-gradient(135deg,#ed344f,#a91935)!important;border:1px solid #f14b63!important;border-radius:9px!important;color:#fff!important;font-weight:700!important;box-shadow:0 4px 18px rgba(237,52,79,.18)!important}
button.primary:hover {background:linear-gradient(135deg,#ff536b,#bd203e)!important}
button.secondary {background:#211a1e!important;border:1px solid #514047!important;border-radius:9px!important;color:#f4edf0!important}
button {transition:all .16s ease!important}
button:hover {border-color:#a33b4c!important}
pre,code {background:#100e11!important;color:#f3e8ec!important}
.studio-topbar {display:flex;align-items:center;justify-content:space-between;gap:18px;padding:15px 20px;margin-bottom:14px;border:1px solid #50323a;border-radius:15px;background:linear-gradient(110deg,rgba(27,17,21,.98),rgba(13,12,15,.97));box-shadow:0 8px 35px rgba(0,0,0,.32)}
.studio-brand {display:flex;align-items:center;gap:14px;min-width:0}
.studio-title {font-size:1.7rem;letter-spacing:.16em;font-weight:650;color:#f6e9ed}
.studio-sep {color:#8f737c}
.studio-meta {color:#bbaab0;font-size:.92rem;letter-spacing:.08em}
.studio-pills {display:flex;align-items:center;gap:7px;flex-wrap:wrap}
.m-pill {border:1px solid #48343b;background:#1b1519;color:#d8c7cd;border-radius:999px;padding:5px 10px;font-size:.75rem}
.m-pill.ok {border-color:#5d3941;color:#ff9aa8}
.m-pill.warn {border-color:#70512d;color:#f4c98b}
.m-card {background:linear-gradient(145deg,#1d171b,#110f12);border:1px solid #49343c;border-radius:13px;padding:16px;margin-bottom:12px}
.m-card-head {color:#f3e8ec;font-weight:700;letter-spacing:.06em;margin-bottom:12px}
.m-cell .k {color:#a9949d;font-size:.78rem}.m-cell .v {color:#f8edf0;font-size:1.02rem;font-weight:650}
.m-bar {height:6px;background:#38252c;border-radius:99px;overflow:hidden;margin-top:8px}.m-bar-fill {height:100%;background:linear-gradient(90deg,#b51f3b,#ff526a);border-radius:99px}
.m-logs {background:#0d0c0f;border:1px solid #382b31;border-radius:10px;padding:12px}
.m-log-line {color:#e9dfe3}
"""




def _esc(val: Any) -> str:
    return html.escape(str(val if val is not None else ""))


def _stat_cell(label: str, value: Any) -> str:
    return f"<div class='m-cell'><div class='k'>{_esc(label)}</div><div class='v'>{_esc(value)}</div></div>"


def _render_topbar_html(core) -> str:
    hw = core.hardware.snapshot()
    gpu = hw["gpu"]
    mem = hw["memory"]
    bl = core.blender_controller.status()
    ds = core.image_to_3d.availability()
    gpu_label = gpu.get("primary_gpu") or "CPU"
    used_gb = gpu.get("used_vram_gb", 0)
    free_gb = gpu.get("free_vram_gb", 0)
    total_gb = gpu.get("total_vram_gb", 0)
    vram_label = f"Used {used_gb}/{total_gb} GB • {free_gb} free" if total_gb else "CPU"
    ds_pill = "<span class='m-pill ok'><span class='dot-live'></span>Hunyuan3D-2.1</span>" if (ds["shape_checkpoint"] and gpu.get("cuda_available")) else "<span class='m-pill warn'>Hunyuan3D-2.1</span>"
    bl_pill = "<span class='m-pill ok'><span class='dot-live'></span>Blender 5.1</span>" if bl["bridge_connected"] else "<span class='m-pill'>Blender 5.1</span>"
    return (
        "<div class='studio-topbar'>"
        "<div class='studio-brand'>"
        f"{RED_AI_LOGO}"
        "<span class='studio-title'><span style='color:#d92638'>RED</span> AI CORE</span>"
        "<span class='studio-sep'>—</span>"
        "<span class='studio-meta'>3D Creation &amp; Blender 5.1 Automation</span>"
        "</div>"
        "<div class='studio-pills'>"
        f"{ds_pill}{bl_pill}"
        f"<span class='m-pill'>{_esc(gpu_label)} ({_esc(vram_label)})</span>"
        f"<span class='m-pill'>RAM {_esc(mem['ram_available_gb'])}/{_esc(mem['ram_total_gb'])} GB</span>"
        "</div></div>"
    )


def _render_result_card(title: str, tiles: List[tuple[str, Any]], note: str = "") -> str:
    grid = "".join(_stat_cell(k, v) for k, v in tiles)
    note_html = f"<p style='margin:8px 0 0;color:#a1a1aa;font-size:0.8rem'>{_esc(note)}</p>" if note else ""
    return f"<div class='m-card'><div class='m-card-head'><span>{_esc(title)}</span></div><div class='m-grid'>{grid}</div>{note_html}</div>"


def _render_gpu_dashboard(core) -> str:
    diag = core.diagnostics()
    gpu = diag["gpu"]
    mem = diag["memory"]
    disk = diag["disk"]
    total_vram = float(gpu.get("total_vram_gb") or 0.0)
    free_vram = float(gpu.get("free_vram_gb") or 0.0)
    used_vram = max(0.0, total_vram - free_vram)
    vram_pct = round((used_vram / total_vram) * 100.0, 1) if total_vram > 0 else 0.0
    ram_pct = float(mem.get("ram_percent", 0.0))
    disk_pct = float(disk.get("kaggle_budget_used_pct", 0.0)) if core.config.environment == "kaggle" else float(disk.get("fs_used_pct", 0.0))

    smi = (gpu.get("nvidia_smi_devices") or [{}])[0]
    gpu_util = smi.get("utilization_pct")
    gpu_temp = smi.get("temperature_c")
    util_text = f"{gpu_util}%" if gpu_util is not None else ("Active" if gpu.get("cuda_available") else "Idle")
    temp_text = f"{gpu_temp}°C" if gpu_temp is not None else "--"

    bars = (
        "<div class='m-card'>"
        "<div class='m-card-head'><span>Live Hardware Telemetry</span>"
        "<span class='m-pill ok'><span class='dot-live'></span>Auto 4s</span></div>"
        "<div class='m-grid'>"
        f"<div class='m-cell'><div class='k'>VRAM ({_esc(gpu.get('primary_gpu') or 'None')})</div>"
        f"<div class='v'>{used_vram:.2f} / {total_vram:.2f} GB</div>"
        f"<div class='m-bar'><div class='m-bar-fill' style='width:{vram_pct}%'></div></div></div>"
        f"<div class='m-cell'><div class='k'>GPU Load &amp; Temp</div>"
        f"<div class='v'>{_esc(util_text)} • {_esc(temp_text)}</div>"
        f"<div class='m-bar'><div class='m-bar-fill' style='width:{float(gpu_util or 0.0)}%'></div></div></div>"
        f"<div class='m-cell'><div class='k'>System RAM</div>"
        f"<div class='v'>{mem['ram_used_gb']} / {mem['ram_total_gb']} GB ({ram_pct}%)</div>"
        f"<div class='m-bar'><div class='m-bar-fill' style='width:{ram_pct}%'></div></div></div>"
        f"<div class='m-cell'><div class='k'>Workspace Disk</div>"
        f"<div class='v'>{disk['workspace_used_gb']} GB ({disk_pct}%)</div>"
        f"<div class='m-bar'><div class='m-bar-fill' style='width:{min(100.0, disk_pct)}%'></div></div></div>"
        "</div></div>"
    )

    deps = diag["dependencies"]
    dep_badges = "".join(
        f"<span class='m-pill {'ok' if info.get('installed') else 'warn'}'>{_esc(name)} {_esc(info.get('version') or 'missing')}</span>"
        for name, info in deps.items()
    )
    loaded_models = diag.get("models") or {}
    model_tiles = "".join(
        _stat_cell(m_name, "Loaded" if m_info.get("loaded") else f"Lazy ({m_info.get('min_vram_gb', 0)} GB)")
        for m_name, m_info in loaded_models.items()
    ) or _stat_cell("Models", "Idle")

    return (
        bars
        + "<div class='m-card'><div class='m-card-head'><span>Dataset &amp; Model Slots</span></div><div class='m-grid'>"
        + _stat_cell("Checkpoint", "Ready" if diag["shape_checkpoint_exists"] else "Missing")
        + _stat_cell("Config YAML", "Ready" if diag["shape_config_exists"] else "Missing")
        + _stat_cell("Hunyuan Source", "Ready" if diag["repo_exists"] else "Missing")
        + model_tiles
        + "</div></div><div class='m-card'><div class='m-card-head'><span>Dependencies</span></div>"
        + f"<div class='studio-pills'>{dep_badges}</div></div>"
    )


def _render_logs_html(core, level: str = "ALL") -> str:
    lvl = None if level == "ALL" else level
    entries = list(reversed(core.logs.recent_logs(limit=120, level=lvl)))
    if not entries:
        return "<div class='m-logs'><div class='m-log-line'>No log entries for this filter.</div></div>"
    rows = []
    for e in entries:
        lv = _esc(e.get("level", "INFO"))
        rows.append(
            f"<div class='m-log-line'>"
            f"<span style='color:#52525b;min-width:136px'>{_esc(e.get('timestamp', '')[:19].replace('T', ' '))}</span>"
            f"<span class='lvl-{lv}' style='min-width:60px'>{lv}</span>"
            f"<span style='color:#71717a;min-width:110px'>{_esc(e.get('logger', ''))}</span>"
            f"<span style='color:#e4e4e7'>{_esc(e.get('message', ''))}</span>"
            f"</div>"
        )
    return f"<div class='m-logs'>{''.join(rows)}</div>"


def _library_table_and_choices(core, query: str = "", project: Optional[str] = None):
    assets = core.library.list_assets(query=query, project=project or None, limit=100)
    rows = []
    choices = []
    for a in assets:
        meta = a.get("metadata") or {}
        geo = meta.get("geometry") or {}
        size_kb = round(float(meta.get("size_bytes", 0)) / 1024.0, 1)
        rows.append([
            a["asset_id"],
            a["name"],
            a["source_type"],
            (a.get("prompt") or "")[:60],
            str(geo.get("faces", "-")),
            f"{size_kb} KB",
            a["created_at"][:19].replace("T", " "),
        ])
        choices.append((f"{a['name']} ({a['asset_id']})", a["asset_id"]))
    return rows, choices


def _make_asset_download_bundle(asset_path: str | Path) -> str:
    """Bundle a generated mesh and its same-stem texture/material sidecars into one download."""
    asset = Path(asset_path).resolve()
    if not asset.is_file():
        return str(asset)
    bundle = asset.with_name(f"{asset.stem}_asset_bundle.zip")
    candidates = [asset]
    for candidate in asset.parent.iterdir():
        if candidate.is_file() and candidate != bundle and (
            candidate.stem == asset.stem or candidate.stem.startswith(asset.stem + "_")
        ):
            if candidate not in candidates:
                candidates.append(candidate)
    texture_dir = asset.parent / f"{asset.stem}_textures"
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
        for candidate in sorted(candidates):
            archive.write(candidate, arcname=candidate.name)
        if texture_dir.is_dir():
            for sidecar in sorted(texture_dir.rglob("*")):
                if sidecar.is_file():
                    archive.write(sidecar, arcname=str(Path("textures") / sidecar.relative_to(texture_dir)))
    return str(bundle)

def build_gradio_interface():
    core = get_core()
    try:
        ANIMATION_CHOICES = [item["name"] for item in core.procedural_animation.library.list_animations()]
        ANIMATION_CHOICES.extend(name for name in ("sprint", "sneak", "limp") if name not in ANIMATION_CHOICES)
    except Exception:
        ANIMATION_CHOICES = ["walk", "run", "idle", "idle_breathing", "jump", "crouch", "wave", "point"]

    def _file_box(label: str, height: Optional[int] = None, interactive: bool = True):
        kw: Dict[str, Any] = {"label": label, "interactive": interactive}
        if height is not None and "height" in inspect.signature(gr.File.__init__).parameters:
            kw["height"] = height
        return gr.File(**kw)

    def _resolve_file(file_obj):
        if isinstance(file_obj, (list, tuple)):
            file_obj = file_obj[0] if file_obj else None
        if file_obj is None:
            return None
        return getattr(file_obj, "name", file_obj)

    def _assistant_welcome() -> List[Dict[str, str]]:
        return [
            {
                "role": "assistant",
                "content": (
                    "**RED AI 3D Maker Assistant ready.**\n"
                    "Describe a 3D model (`Create a futuristic military armored vehicle`), upload a reference image, "
                    "ask me to refine (`Make this object more detailed`, `Apply dark carbon fiber PBR material`), "
                    "audit geometry (`Inspect this mesh`), or control **Blender 5.1**."
                ),
            }
        ]

    def _format_chat_history() -> List[Dict[str, str]]:
        msgs = core.understanding.context.gradio_chat_messages()
        return msgs if msgs else _assistant_welcome()

    def _run_command(prompt: str, mode: str, ref_img_input, allow_fallback: bool):
        text = (prompt or "").strip()
        if not text and ref_img_input is None and mode != "Inspect Active Mesh":
            raise gr.Error("Enter a prompt, question, or attach a reference image.")
        eff_prompt = text
        if mode == "Inspect Active Mesh" and not text:
            eff_prompt = "Inspect active mesh topology and UVs"
        elif mode == "Blender 5.1 Action" and text and "blender" not in text.lower():
            eff_prompt = f"Open Blender and {text}"
        elif mode == "Text-to-3D Generation" and text and not text.lower().startswith(("create", "generate", "make", "build")):
            eff_prompt = f"Create {text}"
        try:
            res = core.execute_command(
                prompt=eff_prompt,
                image_path=ref_img_input,
                allow_procedural_fallback=bool(allow_fallback),
            )
            plan = res["plan"]
            gen = res.get("generation") or res.get("geometry") or res.get("texture") or {}
            mesh = (
                gen.get("glb_path")
                or gen.get("mesh_path")
                or core.understanding.context.active_mesh_path
            )
            ref_preview = gen.get("reference_image") or plan["resolved_inputs"].get("image_path")
            sugg = res.get("suggestions") or []
            while len(sugg) < 3:
                sugg.append("")
            card = _render_result_card(
                "Assistant Execution",
                [
                    ("Intent", plan["task_type"]),
                    ("Engine", plan["selected_model"]),
                    ("Confidence", f"{int(plan['confidence'] * 100)}%"),
                    ("Active Asset", Path(mesh).name if mesh else "None"),
                ],
                note=(plan.get("enhanced_prompt") if plan["task_type"] == "text_to_3d" else "") or (gen.get("message") or res.get("note") or ""),
            )
            return (
                _format_chat_history(),
                "",
                mesh,
                ref_preview,
                mesh,
                card,
                json.dumps(res, indent=2),
                _render_topbar_html(core),
                gr.update(value=sugg[0] or "Inspect active mesh", visible=True),
                gr.update(value=sugg[1] or "Apply military armor PBR material", visible=True),
                gr.update(value=sugg[2] or "Inspect active mesh", visible=True),
            )
        except Exception as exc:
            raise gr.Error(f"{type(exc).__name__}: {exc}")

    def _clear_assistant():
        core.understanding.context.clear_chat()
        return _assistant_welcome(), ""

    def _animation_preview_card(name: str) -> str:
        labels = {
            "idle": "Idle stance", "idle_breathing": "Breathing idle",
            "idle_look_around": "Look around", "walk": "Walk cycle", "run": "Run cycle",
            "sprint": "Sprint cycle", "sneak": "Sneak cycle", "limp": "Limp cycle",
            "jump": "Jump", "crouch": "Crouch", "wave": "Wave", "point": "Point",
            "turn_left": "Turn left", "turn_right": "Turn right",
        }
        safe = _esc(name)
        return (
            "<div class='m-card' style='display:flex;align-items:center;gap:14px'>"
            "<svg width='76' height='76' viewBox='0 0 76 76' role='img' aria-label='Animation preview'>"
            "<circle cx='38' cy='12' r='7' fill='#ed344f'/>"
            "<path d='M38 20 L38 44 M38 26 L23 36 M38 26 L53 36 M38 44 L27 64 M38 44 L49 64' "
            "stroke='#ff7183' stroke-width='5' stroke-linecap='round' fill='none'>"
            "<animateTransform attributeName='transform' type='rotate' values='-5 38 38;5 38 38;-5 38 38' dur='1.2s' repeatCount='indefinite'/>"
            "</path></svg><div><div class='m-card-head'>"
            + _esc(labels.get(name, name.replace('_', ' ').title()))
            + "</div><div class='m-pill ok'>Procedural preview • 30 FPS</div>"
            "<div style='color:#a9949d;font-size:.78rem;margin-top:6px'>Preview silhouette; final motion is generated for the selected rig.</div>"
            "</div></div>"
        )

    def _register_generated_asset(mesh_path, source_type: str, prompt: str, input_path=None, metadata=None):
        """Persist every successful generated mesh in the Model Library."""
        mesh = Path(mesh_path).expanduser().resolve()
        if not mesh.is_file():
            raise FileNotFoundError(f"Generated mesh is missing: {mesh}")
        record = core.library.register_asset(
            name=mesh.stem,
            source_type=source_type,
            mesh_path=mesh,
            prompt=prompt or "",
            input_path=input_path,
            tags=["generated", source_type, "hunyuan3d"],
            metadata=metadata or {},
        )
        core.understanding.context.active_mesh_path = str(record["mesh_path"])
        return record

    def _postprocess_generated_mesh(mesh_path, prompt, apply_pbr, material_preset, texture_res,
                                    make_rig, make_animation, motion_type, motion_speed=1.0):
        """Prepare PBR maps and Blender rig/animation plans as optional post-generation stages."""
        final_mesh = str(mesh_path)
        report = {"material": None, "rigging": None, "animation": None, "warnings": []}
        if apply_pbr:
            try:
                material = core.texture.apply_material(
                    mesh_path=final_mesh,
                    prompt=prompt or "",
                    preset=material_preset,
                    resolution=int(texture_res),
                    prefer_hunyuan_paint=False,
                    project_image_colors=False,
                    use_blender_bridge=True,
                    bake_mesh_maps=True,
                )
                final_mesh = material.get("glb_path") or material.get("mesh_path") or final_mesh
                report["material"] = material
            except Exception as exc:
                report["warnings"].append(f"PBR material stage: {type(exc).__name__}: {exc}")
        if make_rig or make_animation:
            try:
                if make_animation:
                    animation = core.generate_animation(
                        mesh_path=final_mesh, preset_name="biped_simple",
                        motion_type=str(motion_type or "walk"), speed=float(motion_speed),
                    )
                    report["animation"] = animation
                    plan_path = animation.get("blender_plan")
                    report["rigging"] = {"status": "included_in_animation_rig", "blender_plan": plan_path}
                else:
                    rig = core.rig_mesh(mesh_path=final_mesh, preset_name="biped_simple")
                    report["rigging"] = rig
                    plan_path = rig.get("blender_plan")
                # The remote Kaggle runtime cannot see the user's Windows files.
                # Execute the generated plan only when RED AI and Blender share
                # a local filesystem and the Blender bridge is already connected.
                if str(getattr(core.config, "environment", "")).lower() != "kaggle" and plan_path:
                    bridge = core.blender_controller
                    if bridge.client.ping(connect_timeout=0.5) is not None:
                        plan_data = json.loads(Path(plan_path).read_text(encoding="utf-8"))
                        operations = plan_data.get("operations", plan_data if isinstance(plan_data, list) else [])
                        if operations:
                            report["blender_execution"] = bridge.execute_batch(
                                operations, save_bundle_if_offline=False, local_mesh_path=final_mesh
                            )
                    else:
                        report["blender_execution"] = {"executed_live": False, "reason": "Blender bridge is not connected."}
                else:
                    report["blender_execution"] = {
                        "executed_live": False,
                        "reason": "Kaggle and the local Blender PC do not share a filesystem; download the asset bundle for local Blender processing.",
                    }
            except Exception as exc:
                report["warnings"].append(f"Rig/animation stage: {type(exc).__name__}: {exc}")
        return final_mesh, report

    def _run_text3d(prompt: str, style: str, steps: int, octree: int, seed: int,
                    allow_fallback: bool, project_colors: bool, enhance_p: bool,
                    apply_pbr: bool, material_preset: str, texture_res: int,
                    make_rig: bool, make_animation: bool, motion_type: str, motion_speed: float):
        try:
            res = core.text_to_3d.generate(
                prompt=prompt,
                style=style,
                steps=int(steps),
                octree_resolution=int(octree),
                seed=int(seed),
                allow_procedural_fallback=bool(allow_fallback),
                project_colors=bool(project_colors),
                enhance_prompt=bool(enhance_p),
            )
            generated = res["glb_path"]
            final_mesh, post = _postprocess_generated_mesh(
                generated, prompt, apply_pbr, material_preset, texture_res,
                make_rig, make_animation, motion_type, motion_speed,
            )
            record = _register_generated_asset(final_mesh, "text_to_3d", prompt, metadata={"pipeline": "text_to_3d", "postprocess": {key: (value.get("status") if isinstance(value, dict) else None) for key, value in post.items() if key != "warnings"}, "warnings": post.get("warnings", [])})
            res["postprocess"] = post
            res["library_asset_id"] = record["asset_id"]
            res["glb_path"] = final_mesh
            geo = res.get("geometry") or {}
            ref_img = res.get("reference_image")
            warnings = "; ".join(post.get("warnings") or [])
            card = _render_result_card(
                "Text-to-3D Result",
                [
                    ("Pipeline", res.get("pipeline", "text_to_3d")),
                    ("Mode", f"Neural {res.get('text_to_image_model') or 'T2I'} -> Hunyuan3D" if res.get("neural_generation") else f"Parametric {res.get('archetype', 'fallback')}"),
                    ("Verts / Faces", f"{geo.get('vertices', '-')} / {geo.get('faces', '-')}"),
                    ("Library", record["asset_id"]),
                ],
                note=(res.get("enhanced_prompt") or res.get("message", "")) + (f" | {warnings}" if warnings else ""),
            )
            return final_mesh, ref_img, _make_asset_download_bundle(final_mesh), card, json.dumps(res, indent=2), _render_topbar_html(core)
        except Exception as exc:
            raise gr.Error(f"{type(exc).__name__}: {exc}")

    def _run_image3d(image, steps: int, guidance: float, octree: int, seed: int, rembg: bool,
                     project_colors: bool, apply_pbr: bool, material_preset: str, texture_res: int,
                     make_rig: bool, make_animation: bool, motion_type: str, motion_speed: float):
        if image is None:
            raise gr.Error("Upload a reference image first.")
        try:
            res = core.image_to_3d.generate(
                image_path=image,
                steps=int(steps),
                guidance=float(guidance),
                octree_resolution=int(octree),
                seed=int(seed),
                remove_background=bool(rembg),
                project_colors=bool(project_colors),
                export_formats=["glb"],
            )
            generated = res["glb_path"]
            final_mesh, post = _postprocess_generated_mesh(
                generated, "Image-to-3D generated asset", apply_pbr, material_preset,
                texture_res, make_rig, make_animation, motion_type, motion_speed,
            )
            record = _register_generated_asset(
                final_mesh, "image_to_3d", "Image-to-3D generated asset",
                input_path=image, metadata={"pipeline": "image_to_3d", "postprocess": {key: (value.get("status") if isinstance(value, dict) else None) for key, value in post.items() if key != "warnings"}, "warnings": post.get("warnings", [])},
            )
            res["postprocess"] = post
            res["library_asset_id"] = record["asset_id"]
            res["glb_path"] = final_mesh
            geo = res.get("geometry") or {}
            warnings = "; ".join(post.get("warnings") or [])
            card = _render_result_card(
                "Image-to-3D Result",
                [
                    ("Engine", res.get("engine")),
                    ("Color", res.get("color_mode")),
                    ("Verts / Faces", f"{geo.get('vertices', '-')} / {geo.get('faces', '-')}"),
                    ("Library", record["asset_id"]),
                ],
                note=(res.get("message", "") + (f" | {warnings}" if warnings else "")),
            )
            return final_mesh, _make_asset_download_bundle(final_mesh), card, json.dumps(res, indent=2), _render_topbar_html(core)
        except Exception as exc:
            raise gr.Error(f"{type(exc).__name__}: {exc}")

    def _process_mesh(mesh_file, optimize: bool, target_faces: int):
        target = _resolve_file(mesh_file) or core.understanding.context.active_mesh_path
        if not target:
            raise gr.Error("Generate or select a 3D model first.")
        try:
            res = core.geometry.process(mesh_path=target, optimize=bool(optimize), target_faces=int(target_faces), generate_uvs=True)
            a = res["after_stats"]
            b = res["before_stats"]
            card = _render_result_card(
                "Geometry Validation",
                [
                    ("Faces", f"{b['faces']} -> {a['faces']}"),
                    ("UVMap", "Ready" if a["has_uvs"] else "Missing"),
                    ("Valid", "Yes" if a["valid_geometry"] else "Issues"),
                    ("Extents (m)", str(a["extents_m"])),
                ],
            )
            return res["mesh_path"], res["mesh_path"], card, json.dumps(res, indent=2)
        except Exception as exc:
            raise gr.Error(f"{type(exc).__name__}: {exc}")

    def _run_optimization(mesh_file, target_faces: int):
        target = _resolve_file(mesh_file) or core.understanding.context.active_mesh_path
        if not target:
            raise gr.Error("Generate or select a 3D model first.")
        try:
            res = core.optimize_mesh(mesh_path=target, target_faces=int(target_faces))
            card = _render_result_card(
                "Mesh Optimization",
                [
                    ("Faces", f"{res['before']['faces']} -> {res['after']['faces']}"),
                    ("Reduction", f"{res['face_reduction_percent']}%"),
                    ("UVMap", "Ready" if res["uvs_present"] else "Missing"),
                    ("Output", Path(res["output"]).name),
                ],
                note="A decimation skip is reported rather than silently damaging the mesh.",
            )
            return res["output"], card, json.dumps(res, indent=2)
        except Exception as exc:
            raise gr.Error(f"{type(exc).__name__}: {exc}")

    def _run_terrain(prompt: str, resolution: int, seed: int, world_size: int):
        try:
            res = core.generate_terrain(
                prompt=prompt,
                config={
                    "size": [int(resolution), int(resolution)],
                    "seed": int(seed),
                    "world_size": [float(world_size), float(world_size)],
                    "erosion_iterations": 12000,
                },
            )
            heightmap = (res.get("exports", {}).get("heightmap") or [None])[0]
            terrain_info = res.get("terrain") or {}
            lod_count = terrain_info.get("lod_count", terrain_info.get("lod_levels", 0))
            card = _render_result_card(
                "Terrain Generated",
                [
                    ("Resolution", terrain_info.get("dimensions", "Unknown")),
                    ("Height range", str(terrain_info.get("height_range", []))),
                    ("LOD levels", lod_count),
                    ("Output", Path(res["output_dir"]).name),
                ],
            )
            return heightmap, card, json.dumps(res, indent=2)
        except Exception as exc:
            raise gr.Error(f"{type(exc).__name__}: {exc}")

    def _run_full_pipeline(prompt: str, image_file, mesh_file, allow_fallback: bool,
                           do_material: bool, do_optimize: bool,
                           target_faces: int, texture_res: int):
        image_target = _resolve_file(image_file)
        mesh_target = _resolve_file(mesh_file)
        try:
            res = core.run_asset_pipeline(
                prompt=prompt or "",
                image_path=image_target,
                mesh_path=mesh_target,
                allow_procedural_fallback=bool(allow_fallback),
                apply_material=bool(do_material),
                optimize_mesh=bool(do_optimize),
                target_faces=int(target_faces),
                texture_resolution=int(texture_res),
            )
            card = _render_result_card(
                "RED AI Pipeline",
                [
                    ("Status", res["status"]),
                    ("Final GLB", Path(res["final_mesh"]).name),
                    ("Stages", ", ".join(res["stages"].keys())),
                ],
                note="This builds the requested artifacts; live GPU/Blender execution is verified separately.",
            )
            return res["final_mesh"], res["final_mesh"], card, json.dumps(res, indent=2)
        except Exception as exc:
            raise gr.Error(f"{type(exc).__name__}: {exc}")

    def _run_auto_rig(mesh_file, preset_name: str, method: str, max_influences: int):
        target = _resolve_file(mesh_file) or core.understanding.context.active_mesh_path
        if not target:
            raise gr.Error("Generate or select a mesh first.")
        try:
            result = core.rig_mesh(
                mesh_path=target,
                preset_name=preset_name,
                skinning_method=method,
                max_influences=int(max_influences),
            )
            card = _render_result_card(
                "Rig Data Created",
                [
                    ("Rig preset", result["preset"]),
                    ("Bones", result["bundle"]["bone_count"]),
                    ("Vertices", result["bundle"]["vertex_count"]),
                    ("Weights", Path(result["bundle"]["weights_path"]).name),
                ],
                note="This creates a CPU skeleton/weight bundle and a Blender execution plan. It does not modify the source mesh or run Blender.",
            )
            return result["bundle"]["manifest_path"], card, json.dumps(result, indent=2)
        except Exception as exc:
            raise gr.Error(f"{type(exc).__name__}: {exc}")

    def _run_animation_generation(mesh_file, preset_name: str, motion_type: str,
                                  speed: float, method: str, max_influences: int):
        target = _resolve_file(mesh_file) or core.understanding.context.active_mesh_path
        if not target:
            raise gr.Error("Generate or select a mesh first.")
        try:
            result = core.generate_animation(
                mesh_path=target,
                preset_name=preset_name,
                motion_type=motion_type,
                speed=float(speed),
                skinning_method=method,
                max_influences=int(max_influences),
            )
            card = _render_result_card(
                "Procedural Animation Data Created",
                [
                    ("Motion", result["motion_type"]),
                    ("Duration", f"{result['duration_seconds']:.2f}s"),
                    ("FPS / Frames", f"{result['fps']} / {result['frames']}"),
                    ("Rig preset", result["preset"]),
                ],
                note="The clip, preview data, rig bundle, and Blender execution plan are saved. A skinned animated GLB requires the Blender execution stage.",
            )
            return result["animation_clip"], result["blender_plan"], card, json.dumps(result, indent=2)
        except Exception as exc:
            raise gr.Error(f"{type(exc).__name__}: {exc}")

    def _refresh_character_integrations():
        humanoit = inspect_humanoit(core.config)
        kimodo = inspect_kimodo_cpp(core.config)
        payload = {"humanoit": humanoit, "kimodo_cpp": kimodo}
        card = _render_result_card(
            "Character & Motion Tool Status",
            [
                ("Humanoit", "Ready" if humanoit.get("can_launch") else "Setup required / remote"),
                ("Node.js", humanoit.get("node_version")),
                ("kimodo.cpp", "Ready" if kimodo.get("ready_to_launch") else "Setup required"),
                ("Go", kimodo.get("go_version")),
            ],
            note="Read-only inspection. No repositories, weights, characters, or animations are downloaded or generated.",
        )
        return card, json.dumps(payload, indent=2)

    def _save_character_tool_paths(h_path, h_url, k_path, k_models, k_port):
        try:
            configure_humanoit(core.config, str(h_path or ""), str(h_url or "http://127.0.0.1:5848/editor"))
            core.config.set("integrations.kimodo_cpp.repository_path", str(k_path or "").strip())
            core.config.set("integrations.kimodo_cpp.models_path", str(k_models or "").strip())
            core.config.set("integrations.kimodo_cpp.port", int(k_port))
            saved = core.config.save_user_config()
            card, payload = _refresh_character_integrations()
            return card, payload, f"Saved integration settings to {saved}"
        except Exception as exc:
            raise gr.Error(f"{type(exc).__name__}: {exc}")

    def _launch_humanoit_editor():
        try:
            result = launch_humanoit(core.config)
            card = _render_result_card(
                "Humanoit Editor",
                [("Started", result.get("started")), ("PID", result.get("pid") or "-"), ("URL", result.get("url"))],
                note="This starts the already-installed local editor only. It does not run the publisher setup or download character assets.",
            )
            return card, json.dumps(result, indent=2)
        except Exception as exc:
            raise gr.Error(f"{type(exc).__name__}: {exc}")

    def _launch_kimodo_motion_demo():
        try:
            result = launch_kimodo_demo(core.config)
            card = _render_result_card(
                "kimodo.cpp Motion Demo",
                [("Started", result.get("started")), ("PID", result.get("pid") or "-"), ("URL", result.get("url"))],
                note="The demo server starts only. Motion generation happens only after the user opens the demo and submits a prompt.",
            )
            return card, json.dumps(result, indent=2)
        except Exception as exc:
            raise gr.Error(f"{type(exc).__name__}: {exc}")

    def _import_humanoit_character(file_obj, project_name):
        target = _resolve_file(file_obj)
        if not target:
            raise gr.Error("Upload a Humanoit rigged character GLB first.")
        try:
            glb_report = inspect_glb2(target)
            record = core.library.register_asset(
                name=Path(target).stem,
                source_type="humanoit_character",
                mesh_path=target,
                project=(str(project_name or "").strip() or None),
                tags=["character", "humanoit", "rigged" if glb_report.get("has_rig") else "static"],
                metadata={"character_authoring": "Humanoit", "gltf": glb_report},
            )
            card = _render_result_card(
                "Humanoit Character Imported",
                [
                    ("Asset ID", record["asset_id"]),
                    ("Meshes", glb_report["mesh_count"]),
                    ("Skins / Rigs", glb_report["skin_count"]),
                    ("Animation clips", glb_report["animation_count"]),
                ],
                note="The original GLB is copied into the RED AI Model Library. Its rig and animation data are preserved in the GLB file.",
            )
            return card, json.dumps({"asset": record, "glb": glb_report}, indent=2)
        except Exception as exc:
            raise gr.Error(f"{type(exc).__name__}: {exc}")

    def _retarget_kimodo_animation(motion_file, character_file, fps):
        motion_path = _resolve_file(motion_file)
        character_path = _resolve_file(character_file)
        if not motion_path or not character_path:
            raise gr.Error("Upload both a Kimodo skeleton-animation GLB and a Humanoit rigged character GLB.")
        try:
            result = retarget_kimodo_to_character(
                motion_path=motion_path,
                character_path=character_path,
                core=core,
                fps=int(fps),
            )
            card = _render_result_card(
                "Kimodo Motion Retargeted",
                [
                    ("Source joints", result["source_joint_count"]),
                    ("Character joints", result["target_joint_count"]),
                    ("Mapped joints", result["mapped_joint_count"]),
                    ("Registered clips", len(result["clips"])),
                ],
                note=result["note"],
            )
            active_clip_id = result["clips"][0]["clip_id"] if result.get("clips") else None
            return card, json.dumps(result, indent=2), active_clip_id
        except Exception as exc:
            raise gr.Error(f"{type(exc).__name__}: {exc}")

    def _bake_export_retargeted_character(clip_id, armature_name, output_path, export_format, export_fps, frame_start):
        if not clip_id:
            raise gr.Error("Import and retarget a Kimodo motion clip first.")
        target = str(armature_name or "").strip()
        destination = str(output_path or "").strip()
        if not target:
            raise gr.Error("Enter the exact Blender armature object name.")
        if not destination:
            raise gr.Error("Enter an output path visible to the Blender runtime.")
        clip = core.animation.clips.get(str(clip_id))
        if clip is None:
            raise gr.Error("The selected retargeted clip is no longer registered. Import and retarget it again.")
        tracks = {}
        for bone_name, samples in clip.tracks.items():
            rows = samples.tolist() if hasattr(samples, "tolist") else samples
            tracks[str(bone_name)] = rows
        if not tracks:
            raise gr.Error("The selected animation clip contains no bone tracks.")
        try:
            selected_format = str(export_format).lower()
            if selected_format not in {"glb", "fbx"}:
                raise ValueError("Export format must be GLB or FBX.")
            output_path = Path(destination).expanduser()
            if output_path.suffix.lower() != f".{selected_format}":
                output_path = output_path.with_suffix(f".{selected_format}")
            controller = core.blender_controller
            response = controller.client.bake_export_character_animation(
                target=target,
                tracks=tracks,
                filepath=str(output_path),
                fps=int(export_fps),
                frame_start=int(frame_start),
                format=selected_format,
                action_name=str(clip.name or "RED_AI_Retargeted"),
                connect_timeout=controller.connect_timeout,
            )
            result = response.get("result") or response
            exported = result.get("filepath") or destination
            card = _render_result_card(
                "Character Animation Export",
                [
                    ("Clip", clip.name),
                    ("Bones", len(tracks)),
                    ("FPS", int(export_fps)),
                    ("Format", str(export_format).upper()),
                ],
                note=f"Blender exported the retargeted animation to {exported}",
            )
            return card, json.dumps(response, indent=2)
        except Exception as exc:
            raise gr.Error(f"{type(exc).__name__}: {exc}")


    def _apply_material(mesh_file, preset: str, prompt: str, res_px: int, ref_image, project_img_colors: bool):
        target = _resolve_file(mesh_file) or core.understanding.context.active_mesh_path
        if not target:
            raise gr.Error("Generate or select a 3D model first.")
        img_target = _resolve_file(ref_image) or core.understanding.context.active_image_path
        try:
            res = core.texture.apply_material(
                mesh_path=target,
                preset=preset,
                prompt=prompt,
                image_path=img_target,
                resolution=int(res_px),
                project_image_colors=bool(project_img_colors),
            )
            albedo_preview = (res.get("texture_maps") or {}).get("albedo")
            card = _render_result_card(
                "Material Applied",
                [
                    ("Engine", res.get("engine")),
                    ("Preset", res.get("preset")),
                    ("Resolution", f"{res.get('texture_resolution', res_px)} px"),
                    ("Size", f"{round(res.get('size_bytes', 0) / 1024.0, 1)} KB"),
                ],
            )
            record = _register_generated_asset(
                res["glb_path"], "material_textured", prompt or preset,
                metadata={"material_result": res},
            )
            return res["glb_path"], albedo_preview, _make_asset_download_bundle(res["glb_path"]), card, json.dumps({**res, "library_asset_id": record["asset_id"]}, indent=2)
        except Exception as exc:
            raise gr.Error(f"{type(exc).__name__}: {exc}")

    def _refresh_library(query: str = "", project: Optional[str] = None):
        rows, choices = _library_table_and_choices(core, query, project)
        return rows, gr.update(choices=choices, value=choices[0][1] if choices else None)

    def _create_library_project(project_name: str):
        name = (project_name or "").strip()
        if not name:
            raise gr.Error("Enter a project name.")
        project_path = core.library.create_project(name)
        core.config.set("library.active_project", project_path.name)
        core.config.save_user_config()
        projects = core.library.list_projects()
        project_choices = [("All projects", "")] + [(item["name"], item["name"]) for item in projects]
        rows, asset_choices = _library_table_and_choices(core, "", project_path.name)
        return (
            gr.update(choices=project_choices, value=project_path.name),
            "",
            rows,
            gr.update(choices=asset_choices, value=asset_choices[0][1] if asset_choices else None),
        )

    def _select_library_project(project: Optional[str], query: str = ""):
        active_project = (project or "").strip()
        core.config.set("library.active_project", active_project or "default")
        core.config.save_user_config()
        return _refresh_library(query, active_project)

    def _preview_library_asset(asset_id: Optional[str]):
        if not asset_id:
            raise gr.Error("Select an asset first.")
        item = core.library.get_asset(asset_id)
        if not item:
            raise gr.Error("Asset not found.")
        mesh = item["mesh_path"]
        core.understanding.context.active_mesh_path = mesh
        card = _render_result_card(
            item["name"],
            [
                ("ID", item["asset_id"]),
                ("Source", item["source_type"]),
                ("Created", item["created_at"][:19].replace("T", " ")),
                ("Prompt", item.get("prompt") or "-"),
            ],
        )
        return mesh, mesh, card

    def _verify_library_asset(asset_id: Optional[str]):
        if not asset_id:
            raise gr.Error("Select an asset first.")
        report = core.library.verify_asset(asset_id)
        return _render_result_card(
            "Asset Integrity",
            [
                ("Status", "Verified" if report.get("valid") else "Needs attention"),
                ("File exists", "Yes" if report.get("exists") else "No"),
                ("SHA-256", "Match" if report.get("sha256_matches") else "Mismatch"),
                ("Size", "Match" if report.get("size_matches") else "Mismatch"),
            ],
            note=report.get("reason", ""),
        )

    def _delete_library_asset(asset_id: Optional[str], query: str = "", project: Optional[str] = None):
        if asset_id:
            core.library.delete_asset(asset_id)
        return _refresh_library(query, project)

    def _blender_run(prompt: str, live_exec: bool, confirm_dest: bool):
        try:
            plan = core.blender_intelligence.translate(prompt=prompt, confirm_destructive=bool(confirm_dest))
            steps_html = "".join(
                f"<div class='m-step'><span><strong>{_esc(op['action'])}</strong> — {_esc(op.get('params', {}))}</span>"
                f"<span class='m-pill {'warn' if op.get('destructive') else 'ok'}'>{'DESTRUCTIVE' if op.get('destructive') else 'SAFE'}</span></div>"
                for op in plan["operations"]
            )
            bundle_file = None
            if live_exec:
                exec_res = core.blender_controller.execute_batch(plan["operations"], confirm_destructive=bool(confirm_dest))
                summary = _render_result_card(
                    "Blender Execution",
                    [("Live", str(exec_res.get("executed_live"))), ("Actions", exec_res.get("operation_count", 0))],
                    note=exec_res.get("reason", "Executed on live Blender 5.1 bridge."),
                )
                raw = json.dumps({"plan": plan, "execution": exec_res}, indent=2)
                if exec_res.get("bundle_path"):
                    bundle_file = exec_res["bundle_path"]
            else:
                bundle = core.blender_intelligence.save_instruction_bundle(plan)
                bundle_file = str(bundle)
                summary = _render_result_card(
                    "Blender Action Plan",
                    [("Target", f"Blender {plan['target_blender_version']}"), ("Actions", len(plan["operations"])), ("Bundle", bundle.name)],
                    note="Download bundle for offline PC or enable live Blender bridge.",
                )
                raw = json.dumps({"plan": plan, "bundle_path": bundle_file}, indent=2)
            return summary + f"<div>{steps_html}</div>", bundle_file, raw
        except RedAIError as exc:
            raise gr.Error(str(exc))

    def _save_settings(steps, guidance, octree, flashvdm, rembg, max_faces, pbr_res, blender_exe):
        core.config.set("generation.default_steps", int(steps))
        core.config.set("generation.default_guidance", float(guidance))
        core.config.set("generation.default_octree_resolution", int(octree))
        core.config.set("generation.enable_flashvdm", bool(flashvdm))
        core.config.set("generation.enable_background_removal", bool(rembg))
        core.config.set("geometry.target_max_faces", int(max_faces))
        core.config.set("materials.default_texture_resolution", int(pbr_res))
        core.config.set("blender.executable_path", str(blender_exe or "").strip())
        saved_path = core.config.save_user_config()
        card = _render_result_card(
            "Settings Saved",
            [("File", saved_path.name), ("Steps", steps), ("Octree", octree), ("FlashVDM", "On" if flashvdm else "Off")],
            note=f"Saved to {saved_path}",
        )
        return card, json.dumps(core.config.to_dict(), indent=2), _render_topbar_html(core)

    def _create_backup():
        res = core.storage.create_backup_archive(include_outputs=True)
        card = _render_result_card(
            "Backup Created",
            [
                ("Archive", Path(res["backup_path"]).name),
                ("Files", res["file_count"]),
                ("Size", f"{round(res['size_bytes'] / (1024 * 1024), 2)} MB"),
                ("Verified", "Yes" if res["verified"] else "No"),
            ],
            note="Download this backup ZIP before closing Kaggle.",
        )
        return res["backup_path"], card

    def _unload_gpu_models():
        count = core.models.unload_all()
        core.models.clear_cuda_cache()
        return _render_gpu_dashboard(core), f"Unloaded {count} model(s) and cleared CUDA cache.", _render_topbar_html(core)

    def _live_tick():
        return _render_topbar_html(core), _render_gpu_dashboard(core)

    blocks_params = inspect.signature(gr.Blocks.__init__).parameters
    blocks_kwargs: Dict[str, Any] = {"title": "RED AI Studio"}
    if "theme" in blocks_params:
        blocks_kwargs["theme"] = gr.themes.Base()
    if "css" in blocks_params:
        blocks_kwargs["css"] = RED_AI_CSS

    init_active_project = str(core.config.get("library.active_project", "") or "")
    if init_active_project and init_active_project != "default":
        core.library.create_project(init_active_project)
    init_rows, init_choices = _library_table_and_choices(core, project=init_active_project)
    init_project_choices = [("All projects", "")] + [
        (item["name"], item["name"]) for item in core.library.list_projects()
    ]

    with gr.Blocks(**blocks_kwargs) as demo:
        hero_banner = gr.HTML(_render_topbar_html(core))
        telemetry_timer = gr.Timer(value=4.0) if hasattr(gr, "Timer") else None

        with gr.Tabs() as main_tabs:
            with gr.Tab("Dashboard", id="dashboard"):
                # Top Row: 5 Quick-Access Feature Cards
                with gr.Row():
                    q_t23d = gr.Button("Text to 3D — Create from text", elem_classes=["quick-card-btn"])
                    q_i23d = gr.Button("Image to 3D — Convert image to 3D", elem_classes=["quick-card-btn"])
                    q_prev = gr.Button("3D Preview — View, edit & export", elem_classes=["quick-card-btn"])
                    q_mat = gr.Button("Materials — PBR textures & shaders", elem_classes=["quick-card-btn"])
                    q_bl = gr.Button("Blender Control — Automate Blender 5.1", elem_classes=["quick-card-btn"])

                # Prominent AI Command Input Section
                with gr.Group():
                    with gr.Row():
                        cmd_in = gr.Textbox(
                            label="AI Command",
                            placeholder="Create a futuristic military vehicle...",
                            scale=5,
                        )
                        cmd_mode = gr.Dropdown(
                            choices=[
                                "RED AI Natural-Language Command",
                                "Text-to-3D Generation",
                                "Inspect Active Mesh",
                                "Blender 5.1 Action",
                            ],
                            value="RED AI Natural-Language Command",
                            label="Mode",
                            scale=2,
                        )
                        cmd_btn = gr.Button("Execute Command", variant="primary", scale=1)
                    with gr.Row():
                        sugg1 = gr.Button("Create a futuristic military vehicle", size="sm")
                        sugg2 = gr.Button("Build a sci-fi bipedal mech robot", size="sm")
                        sugg3 = gr.Button("Inspect active mesh topology and UVs", size="sm")
                        cmd_fallback = gr.Checkbox(value=True, label="CPU 3D fallback if no CUDA")
                        cmd_clear = gr.Button("Clear", size="sm", scale=0)
                    with gr.Accordion("Attach Reference Image (optional)", open=False):
                        cmd_img = gr.Image(label="Reference Image", type="filepath", height=150)

                chatbot_params = inspect.signature(gr.Chatbot.__init__).parameters
                cb_kwargs: Dict[str, Any] = {
                    "label": "Execution Plan & Assistant Output",
                    "value": _format_chat_history(),
                    "height": 340,
                }
                if "type" in chatbot_params:
                    cb_kwargs["type"] = "messages"
                if "render_markdown" in chatbot_params:
                    cb_kwargs["render_markdown"] = True

                # Two Clearly Separated Side-by-Side Workspace Panels
                with gr.Row():
                    with gr.Column(scale=1):
                        dash_3d = gr.Model3D(label="3D Viewport", height=460)
                        dash_dl = _file_box("Download Output GLB", height=84, interactive=False)
                    with gr.Column(scale=1):
                        dash_card = gr.HTML(_render_result_card("Execution Plan & Output", [("Status", "No execution yet")], "Run a command above to generate or inspect a 3D model."))
                        chat_box = gr.Chatbot(**cb_kwargs)
                        dash_ref_img = gr.Image(label="Concept Preview", interactive=False, height=130)
                        with gr.Accordion("Raw JSON", open=False):
                            dash_out = gr.Code(label="Response JSON", language="json")

                cmd_outputs = [chat_box, cmd_in, dash_3d, dash_ref_img, dash_dl, dash_card, dash_out, hero_banner, sugg1, sugg2, sugg3]
                cmd_btn.click(_run_command, inputs=[cmd_in, cmd_mode, cmd_img, cmd_fallback], outputs=cmd_outputs, concurrency_limit=1, concurrency_id="gpu")
                cmd_in.submit(_run_command, inputs=[cmd_in, cmd_mode, cmd_img, cmd_fallback], outputs=cmd_outputs, concurrency_limit=1, concurrency_id="gpu")
                cmd_clear.click(_clear_assistant, outputs=[chat_box, cmd_in], queue=False)
                for s_btn in (sugg1, sugg2, sugg3):
                    s_btn.click(lambda label: label, inputs=[s_btn], outputs=[cmd_in], queue=False)
                q_t23d.click(lambda: gr.Tabs(selected="text_to_3d"), outputs=[main_tabs], queue=False)
                q_i23d.click(lambda: gr.Tabs(selected="image_to_3d"), outputs=[main_tabs], queue=False)
                q_prev.click(lambda: gr.Tabs(selected="preview"), outputs=[main_tabs], queue=False)
                q_mat.click(lambda: gr.Tabs(selected="materials"), outputs=[main_tabs], queue=False)
                q_bl.click(lambda: gr.Tabs(selected="blender"), outputs=[main_tabs], queue=False)

            with gr.Tab("Text-to-3D", id="text_to_3d"):
                with gr.Row():
                    with gr.Column(scale=1):
                        t_prompt = gr.Textbox(label="Prompt", placeholder="Describe one model or character")
                        t_style = gr.Textbox(label="Style", value="realistic")
                        with gr.Row():
                            t_steps = gr.Slider(10, 50, value=int(core.config.get("generation.default_steps", 20)), step=5, label="3D Steps")
                            t_seed = gr.Number(value=1234, label="Seed")
                        t_octree = gr.Radio([192, 256, 320, 384], value=int(core.config.get("generation.default_octree_resolution", 192)), label="Geometry Resolution")
                        with gr.Accordion("Options — Processing, Blender, Materials & Animation", open=False):
                            t_enhance = gr.Checkbox(value=True, label="Enhance prompt")
                            t_proj = gr.Checkbox(value=False, label="Project concept colors (extra processing)")
                            t_fallback = gr.Checkbox(value=True, label="Allow CPU parametric fallback")
                            t_pbr = gr.Checkbox(value=True, label="Generate PBR maps + apply in Blender when local bridge is connected")
                            t_mat_preset = gr.Dropdown(choices=list(MATERIAL_PRESETS.keys()), value="military_armor", label="Material preset")
                            t_tex_res = gr.Radio([512, 1024, 2048], value=1024, label="Texture resolution")
                            t_rig = gr.Checkbox(value=False, label="Prepare character rig for Blender")
                            t_anim = gr.Checkbox(value=False, label="Prepare animation for Blender")
                            t_motion = gr.Dropdown(choices=ANIMATION_CHOICES, value="walk", label="Animation")
                            t_motion_speed = gr.Slider(0.25, 3.0, value=1.0, step=0.25, label="Animation speed")
                            t_anim_preview = gr.HTML(_animation_preview_card("walk"))
                            t_motion.change(lambda name: _animation_preview_card(name), inputs=[t_motion], outputs=[t_anim_preview], queue=False)
                            gr.Markdown("**Character and motion tools**")
                            with gr.Row():
                                t_humanoit_btn = gr.Button("Open Humanoit Character Studio")
                                t_kimodo_btn = gr.Button("Open Kimodo.cpp Motion Studio")
                                t_char_refresh = gr.Button("Refresh Status")
                            t_char_status = gr.HTML()
                            t_char_report = gr.Code(label="Character Tool Status", language="json")
                            t_humanoit_btn.click(_launch_humanoit_editor, outputs=[t_char_status, t_char_report])
                            t_kimodo_btn.click(_launch_kimodo_motion_demo, outputs=[t_char_status, t_char_report])
                            t_char_refresh.click(_refresh_character_integrations, outputs=[t_char_status, t_char_report])
                        t_btn = gr.Button("Generate 3D", variant="primary")
                        t_ref_img = gr.Image(label="Generated Concept Image", interactive=False, height=160)
                        t_card = gr.HTML()
                        t_dl = _file_box("Download Model + Textures Bundle", height=90, interactive=False)
                    with gr.Column(scale=2):
                        t_model = gr.Model3D(label="3D Preview", height=580)
                with gr.Accordion("Generation Report", open=False):
                    t_status = gr.Code(label="Result JSON", language="json")
                t_gen_event = t_btn.click(_run_text3d, [t_prompt, t_style, t_steps, t_octree, t_seed, t_fallback, t_proj, t_enhance,
                    t_pbr, t_mat_preset, t_tex_res, t_rig, t_anim, t_motion, t_motion_speed],
                    [t_model, t_ref_img, t_dl, t_card, t_status, hero_banner], concurrency_limit=1, concurrency_id="gpu")

            with gr.Tab("Image-to-3D", id="image_to_3d"):
                with gr.Row():
                    with gr.Column(scale=1):
                        i_img = gr.Image(label="Reference Image", type="filepath", height=230)
                        with gr.Row():
                            i_steps = gr.Slider(10, 50, value=int(core.config.get("generation.default_steps", 20)), step=5, label="3D Steps")
                            i_cfg = gr.Slider(1.0, 8.0, value=5.0, step=0.5, label="Guidance")
                        with gr.Row():
                            i_oct = gr.Radio([192, 256, 320, 384], value=int(core.config.get("generation.default_octree_resolution", 192)), label="Geometry Resolution")
                            i_seed = gr.Number(value=1234, label="Seed")
                        with gr.Accordion("Options — Processing, Blender, Materials & Animation", open=False):
                            i_rembg = gr.Checkbox(value=True, label="Remove Background")
                            i_proj_color = gr.Checkbox(value=False, label="Project Input Colors (extra processing)")
                            i_pbr = gr.Checkbox(value=True, label="Generate PBR material maps")
                            i_mat_preset = gr.Dropdown(choices=list(MATERIAL_PRESETS.keys()), value="military_armor", label="Material preset")
                            i_tex_res = gr.Radio([512, 1024, 2048], value=1024, label="Texture resolution")
                            i_rig = gr.Checkbox(value=False, label="Prepare character rig for Blender")
                            i_anim = gr.Checkbox(value=False, label="Prepare animation for Blender")
                            i_motion = gr.Dropdown(choices=ANIMATION_CHOICES, value="walk", label="Animation")
                            i_motion_speed = gr.Slider(0.25, 3.0, value=1.0, step=0.25, label="Animation speed")
                            i_anim_preview = gr.HTML(_animation_preview_card("walk"))
                            i_motion.change(lambda name: _animation_preview_card(name), inputs=[i_motion], outputs=[i_anim_preview], queue=False)
                            gr.Markdown("**Character and motion tools**")
                            with gr.Row():
                                i_humanoit_btn = gr.Button("Open Humanoit Character Studio")
                                i_kimodo_btn = gr.Button("Open Kimodo.cpp Motion Studio")
                                i_char_refresh = gr.Button("Refresh Status")
                            i_char_status = gr.HTML()
                            i_char_report = gr.Code(label="Character Tool Status", language="json")
                            i_humanoit_btn.click(_launch_humanoit_editor, outputs=[i_char_status, i_char_report])
                            i_kimodo_btn.click(_launch_kimodo_motion_demo, outputs=[i_char_status, i_char_report])
                            i_char_refresh.click(_refresh_character_integrations, outputs=[i_char_status, i_char_report])
                        i_btn = gr.Button("Generate 3D", variant="primary")
                        i_card = gr.HTML()
                        i_dl = _file_box("Download Model + Textures Bundle", height=90, interactive=False)
                    with gr.Column(scale=2):
                        i_model = gr.Model3D(label="3D Viewport", height=580)
                with gr.Accordion("Generation Report", open=False):
                    i_status = gr.Code(label="Result JSON", language="json")
                i_gen_event = i_btn.click(_run_image3d, [i_img, i_steps, i_cfg, i_oct, i_seed, i_rembg, i_proj_color,
                    i_pbr, i_mat_preset, i_tex_res, i_rig, i_anim, i_motion, i_motion_speed],
                    [i_model, i_dl, i_card, i_status, hero_banner], concurrency_limit=1, concurrency_id="gpu")

            with gr.Tab("3D Preview", id="preview"):
                with gr.Row():
                    with gr.Column(scale=1):
                        p_file = _file_box("Mesh File (uses active mesh if empty)", height=110)
                        with gr.Row():
                            p_opt = gr.Checkbox(value=False, label="Decimate / Optimize")
                            p_faces = gr.Number(value=25000, label="Target Faces")
                        p_btn = gr.Button("Repair Geometry & Unwrap UVs", variant="primary")
                        p_card = gr.HTML()
                        p_dl = _file_box("Download Asset", height=90, interactive=False)
                    with gr.Column(scale=2):
                        p_model = gr.Model3D(label="Mesh Viewport", height=560)
                with gr.Accordion("Technical Report", open=False):
                    p_report = gr.Code(label="Report JSON", language="json")
                p_btn.click(_process_mesh, [p_file, p_opt, p_faces], [p_model, p_dl, p_card, p_report])

            with gr.Tab("Materials", id="materials", visible=False):
                with gr.Row():
                    with gr.Column(scale=1):
                        with gr.Row():
                            m_file = _file_box("Mesh (optional)", height=130)
                            m_img = gr.Image(label="Image (optional)", type="filepath", height=130)
                        m_proj = gr.Checkbox(value=False, label="Project Image Colors instead of PBR Preset")
                        with gr.Row():
                            m_preset = gr.Dropdown(choices=list(MATERIAL_PRESETS.keys()), value="military_armor", label="PBR Preset")
                            m_res = gr.Radio([512, 1024], value=1024, label="Texture Size")
                        m_prompt = gr.Textbox(label="Material Prompt", placeholder="weathered olive military armor")
                        m_btn = gr.Button("Apply Material", variant="primary")
                        m_tex_prev = gr.Image(label="Generated Albedo Texture", interactive=False, height=160)
                        m_card = gr.HTML()
                        m_dl = _file_box("Download Textured GLB", height=90, interactive=False)
                    with gr.Column(scale=2):
                        m_model = gr.Model3D(label="Material Viewport", height=580)
                with gr.Accordion("Material Details", open=False):
                    m_out = gr.Code(label="Report JSON", language="json")
                m_btn.click(_apply_material, [m_file, m_preset, m_prompt, m_res, m_img, m_proj], [m_model, m_tex_prev, m_dl, m_card, m_out], concurrency_limit=1, concurrency_id="gpu")

            with gr.Tab("Model Library"):
                with gr.Row():
                    lib_q = gr.Textbox(label="Search", placeholder="Search assets...", scale=3)
                    lib_project = gr.Dropdown(choices=init_project_choices, value=init_active_project, label="Project filter", scale=2)
                    lib_btn = gr.Button("Refresh", variant="primary", scale=1)
                with gr.Row():
                    lib_new_project = gr.Textbox(label="New project", placeholder="e.g. Deep Reckment Assets", scale=3)
                    lib_create_project_btn = gr.Button("Create Project", scale=1)
                lib_table = gr.Dataframe(
                    headers=["Asset ID", "Name", "Type", "Prompt", "Faces", "Size", "Created"],
                    value=init_rows,
                    interactive=False,
                    label="Catalog",
                )
                with gr.Row():
                    lib_pick = gr.Dropdown(choices=init_choices, value=init_choices[0][1] if init_choices else None, label="Select Asset", scale=3)
                    lib_load_btn = gr.Button("Preview", variant="primary", scale=1)
                    lib_verify_btn = gr.Button("Verify", scale=1)
                    lib_del_btn = gr.Button("Delete", scale=1)
                with gr.Row():
                    lib_3d = gr.Model3D(label="Viewport", height=420)
                    with gr.Column():
                        lib_card = gr.HTML()
                        lib_dl = _file_box("Download", height=90, interactive=False)
                lib_btn.click(_refresh_library, [lib_q, lib_project], [lib_table, lib_pick])
                lib_project.change(_select_library_project, [lib_project, lib_q], [lib_table, lib_pick])
                lib_create_project_btn.click(
                    _create_library_project,
                    [lib_new_project],
                    [lib_project, lib_new_project, lib_table, lib_pick],
                )
                lib_load_btn.click(_preview_library_asset, [lib_pick], [lib_3d, lib_dl, lib_card])
                lib_verify_btn.click(_verify_library_asset, [lib_pick], [lib_card])
                lib_del_btn.click(_delete_library_asset, [lib_pick, lib_q, lib_project], [lib_table, lib_pick])
                # Refresh the catalog only after the generation callback has completed.
                t_gen_event.then(_refresh_library, [lib_q, lib_project], [lib_table, lib_pick])
                i_gen_event.then(_refresh_library, [lib_q, lib_project], [lib_table, lib_pick])

            with gr.Tab("Blender Control", id="blender"):
                with gr.Row():
                    with gr.Column(scale=1):
                        b_prompt = gr.Textbox(label="Blender 5.1 Instruction", placeholder="Rig biped armature + turntable 120 frames / Bake AO + Normal / HOps bevel / Export FBX or GLB")
                        with gr.Row():
                            b_q1 = gr.Button("HOps + BoxCutter")
                            b_q2 = gr.Button("Bake AO + Normal")
                            b_q3 = gr.Button("Rig + Turntable")
                            b_q4 = gr.Button("Export FBX")
                        b_live = gr.Checkbox(value=False, label="Execute on Live Blender 5.1 Bridge")
                        b_conf = gr.Checkbox(value=False, label="Confirm Destructive Operations")
                        b_btn = gr.Button("Run Blender Action", variant="primary")
                        b_dl = _file_box("Instruction Bundle", height=90, interactive=False)
                    with gr.Column(scale=1):
                        b_cards = gr.HTML(_render_result_card("Blender 5.1 Bridge", [("Mode", "Allowlisted bpy Actions")], "Enter an instruction or pick a preset."))
                with gr.Accordion("Raw Payload", open=False):
                    b_out = gr.Code(label="Payload JSON", language="json")
                b_q1.click(lambda: "Cut 3 vents on front with boxcutter, hard ops bevel width 0.02, unwrap UVs", outputs=[b_prompt])
                b_q2.click(lambda: "Unwrap UVs, bake AO and normal textures 1024px", outputs=[b_prompt])
                b_q3.click(lambda: "Add biped rig armature, animate turntable 120 frames, add camera and studio lighting", outputs=[b_prompt])
                b_q4.click(lambda: "Export selected asset as FBX", outputs=[b_prompt])
                b_btn.click(_blender_run, [b_prompt, b_live, b_conf], [b_cards, b_dl, b_out])

            with gr.Tab("Settings"):
                with gr.Row():
                    with gr.Column(scale=1):
                        s_steps = gr.Slider(10, 50, value=int(core.config.get("generation.default_steps", 20)), step=5, label="Default Steps (15–20 for faster drafts)")
                        s_guidance = gr.Slider(1.0, 10.0, value=float(core.config.get("generation.default_guidance", 5.0)), step=0.5, label="Default Guidance")
                        s_octree = gr.Radio([192, 256, 320, 384], value=int(core.config.get("generation.default_octree_resolution", 256)), label="Default Resolution")
                        s_flash = gr.Checkbox(value=bool(core.config.get("generation.enable_flashvdm", True)), label="Enable FlashVDM Fast Decoding")
                        s_rembg = gr.Checkbox(value=bool(core.config.get("generation.enable_background_removal", True)), label="Enable Background Removal")
                    with gr.Column(scale=1):
                        s_faces = gr.Number(value=int(core.config.get("geometry.target_max_faces", 100000)), label="Target Max Faces")
                        s_pbr_res = gr.Radio([512, 1024, 2048], value=int(core.config.get("materials.default_texture_resolution", 1024)), label="Default Texture Resolution")
                        s_blender_exe = gr.Textbox(value=str(core.config.get("blender.executable_path", "") or ""), label="Blender 5.1 Path")
                with gr.Row():
                    s_save_btn = gr.Button("Save Settings", variant="primary")
                    s_bkp_btn = gr.Button("Create Backup ZIP")
                s_card = gr.HTML()
                s_bkp_file = _file_box("Download Backup ZIP", height=90, interactive=False)
                with gr.Accordion("Raw Config", open=False):
                    s_out = gr.Code(label="Active Config", language="json", value=json.dumps(core.config.to_dict(), indent=2))
                s_save_btn.click(
                    _save_settings,
                    [s_steps, s_guidance, s_octree, s_flash, s_rembg, s_faces, s_pbr_res, s_blender_exe],
                    [s_card, s_out, hero_banner],
                )
                s_bkp_btn.click(_create_backup, outputs=[s_bkp_file, s_card])

            with gr.Tab("Complete Pipeline", id="pipeline"):
                gr.Markdown("Run the full asset path from prompt, reference image, or existing mesh through geometry repair, UVs, PBR materials, and optimization.")
                with gr.Row():
                    with gr.Column(scale=2):
                        p_prompt = gr.Textbox(label="Asset description", lines=3, placeholder="Describe the asset to create, or leave blank when using an image or mesh.")
                        p_image = _file_box("Reference Image (optional)")
                        p_mesh = _file_box("Existing Mesh (optional)")
                        p_fallback = gr.Checkbox(value=True, label="Allow procedural fallback if neural generation is unavailable")
                    with gr.Column(scale=1):
                        p_material = gr.Checkbox(value=True, label="Generate PBR materials")
                        p_optimize = gr.Checkbox(value=True, label="Optimize mesh")
                        p_faces = gr.Number(value=100000, precision=0, label="Target face count")
                        p_texture_res = gr.Radio([256, 512, 1024, 2048], value=512, label="Texture resolution")
                p_run = gr.Button("Run Complete RED AI Pipeline", variant="primary")
                p_file = _file_box("Final GLB")
                p_card = gr.HTML()
                p_preview = _file_box("Final Mesh Path", interactive=False)
                with gr.Accordion("Pipeline Report", open=False):
                    p_report = gr.Code(label="Pipeline JSON", language="json")
                p_run.click(
                    _run_full_pipeline,
                    [p_prompt, p_image, p_mesh, p_fallback, p_material, p_optimize, p_faces, p_texture_res],
                    [p_file, p_preview, p_card, p_report],
                )

            with gr.Tab("Terrain Studio", id="terrain"):
                gr.Markdown("Generate deterministic heightfields, biome maps, LOD meshes, instance manifests, and collision meshes.")
                with gr.Row():
                    t_prompt = gr.Textbox(label="Terrain description", lines=2, placeholder="Mountain valley, desert dunes, dense forest, coastal island...")
                    t_resolution = gr.Radio([128, 256, 512], value=256, label="Heightmap resolution")
                with gr.Row():
                    t_seed = gr.Number(value=42, precision=0, label="Seed")
                    t_world = gr.Number(value=1000, precision=0, label="World width/depth (meters)")
                    t_run = gr.Button("Generate Terrain Package", variant="primary")
                t_image = gr.Image(label="Generated Heightmap", type="filepath")
                t_card = gr.HTML()
                with gr.Accordion("Terrain Export Report", open=False):
                    t_report = gr.Code(label="Terrain JSON", language="json")
                t_run.click(_run_terrain, [t_prompt, t_resolution, t_seed, t_world], [t_image, t_card, t_report])

            with gr.Tab("Optimization", id="optimization"):
                gr.Markdown("Repair topology, generate UVs, and request quadric mesh reduction. If no supported decimator is available, RED AI preserves the original topology and reports why.")
                with gr.Row():
                    o_mesh = _file_box("Mesh to Optimize")
                    o_faces = gr.Number(value=100000, precision=0, label="Target faces")
                    o_run = gr.Button("Optimize Mesh", variant="primary")
                o_file = _file_box("Optimized GLB")
                o_card = gr.HTML()
                with gr.Accordion("Optimization Report", open=False):
                    o_report = gr.Code(label="Optimization JSON", language="json")
                o_run.click(_run_optimization, [o_mesh, o_faces], [o_file, o_card, o_report])

            with gr.Tab("Animation & Rigging", id="animation", visible=False):
                gr.Markdown("Generate a CPU rig template, normalized skinning weights, procedural animation clips, and a Blender execution plan. The source mesh is not modified until the Blender plan is explicitly executed.")
                try:
                    animation_catalog = {
                        "rig_presets": core.rigging.list_presets(),
                        "animation_presets": core.procedural_animation.library.list_animations(),
                    }
                except Exception as exc:
                    animation_catalog = {"status": f"Catalog unavailable: {exc}"}
                gr.JSON(value=animation_catalog, label="Rig and Animation Catalog")
                a_mesh = _file_box("Mesh for Rigging / Animation")
                with gr.Row():
                    a_preset = gr.Dropdown(["biped_simple", "quadruped", "turret_rig", "mech_limb", "single_bone"], value="biped_simple", label="Rig preset")
                    a_method = gr.Dropdown(["heat_diffusion", "distance", "voxel"], value="heat_diffusion", label="Skinning method")
                    a_influences = gr.Slider(1, 8, value=4, step=1, label="Maximum bone influences")
                a_rig_run = gr.Button("Generate Rig & Skinning Data", variant="primary")
                a_rig_file = _file_box("Rig Bundle Manifest", interactive=False)
                a_rig_card = gr.HTML()
                with gr.Accordion("Rigging Report", open=False):
                    a_rig_report = gr.Code(label="Rigging JSON", language="json")
                a_rig_run.click(
                    _run_auto_rig,
                    [a_mesh, a_preset, a_method, a_influences],
                    [a_rig_file, a_rig_card, a_rig_report],
                )
                gr.Markdown("**Procedural animation**")
                with gr.Row():
                    a_motion = gr.Dropdown(["walk", "run", "sprint", "sneak", "limp"], value="walk", label="Motion")
                    a_speed = gr.Slider(0.25, 4.0, value=1.0, step=0.25, label="Motion speed")
                    a_anim_run = gr.Button("Generate Animation Clip", variant="primary")
                a_clip_file = _file_box("Animation Clip Manifest", interactive=False)
                a_plan_file = _file_box("Blender Execution Plan", interactive=False)
                a_anim_card = gr.HTML()
                with gr.Accordion("Animation Report", open=False):
                    a_anim_report = gr.Code(label="Animation JSON", language="json")
                a_anim_run.click(
                    _run_animation_generation,
                    [a_mesh, a_preset, a_motion, a_speed, a_method, a_influences],
                    [a_clip_file, a_plan_file, a_anim_card, a_anim_report],
                )
                gr.Markdown("**Natural-language Blender plan (optional)**")
                a_prompt = gr.Textbox(label="Animation or rigging instruction", lines=2, value="Create a biped armature, apply automatic weights, add a walk cycle, and prepare animation for export.")
                a_live = gr.Checkbox(value=False, label="Execute through connected Blender bridge")
                a_confirm = gr.Checkbox(value=False, label="Confirm destructive operations (only required for destructive scene edits)")
                a_run = gr.Button("Build Blender Plan", variant="secondary")
                a_card = gr.HTML()
                a_bundle = _file_box("Blender Instruction Bundle", interactive=False)
                a_report = gr.Code(label="Blender Plan JSON", language="json")
                a_run.click(_blender_run, [a_prompt, a_live, a_confirm], [a_card, a_bundle, a_report])

            with gr.Tab("Character & Motion Studio", id="character_motion", visible=False):
                gr.Markdown(
                    "Humanoit is the character-authoring editor. kimodo.cpp generates skeleton motion from text. "
                    "Import a Humanoit rigged GLB and a Kimodo animation GLB to register and retarget motion in RED AI. "
                    "No character or animation is generated automatically."
                )
                with gr.Row():
                    with gr.Column(scale=1):
                        gr.Markdown("### Humanoit — Character Studio")
                        h_repo = gr.Textbox(
                            value=str(core.config.get("humanoit.repository_path", "") or ""),
                            label="Existing Humanoit checkout path",
                            placeholder="Path to cloned azakhary/humanoit repository",
                        )
                        h_url = gr.Textbox(
                            value=str(core.config.get("humanoit.editor_url", "http://127.0.0.1:5848/editor")),
                            label="Editor URL",
                        )
                        h_launch = gr.Button("Launch Humanoit", variant="primary")
                        h_glb = _file_box("Import Humanoit Rigged Character GLB")
                        h_project = gr.Textbox(label="RED AI project (optional)", placeholder="Deep Reckment Characters")
                        h_import = gr.Button("Import Character into Model Library")
                        h_card = gr.HTML()
                        h_report = gr.Code(label="Humanoit Report", language="json")
                    with gr.Column(scale=1):
                        gr.Markdown("### kimodo.cpp — AI Motion")
                        k_repo = gr.Textbox(
                            value=str(core.config.get("integrations.kimodo_cpp.repository_path", "") or ""),
                            label="Existing kimodo.cpp checkout path",
                            placeholder="Path to cloned localai-org/kimodo.cpp repository",
                        )
                        k_models = gr.Textbox(
                            value=str(core.config.get("integrations.kimodo_cpp.models_path", "") or ""),
                            label="GGUF model directory",
                        )
                        k_port = gr.Number(value=int(core.config.get("integrations.kimodo_cpp.port", 8094)), precision=0, label="Demo port")
                        k_launch = gr.Button("Launch kimodo.cpp Demo", variant="primary")
                        k_motion = _file_box("Kimodo Skeleton Animation GLB")
                        k_character = _file_box("Humanoit Rigged Character GLB for Retargeting")
                        k_fps = gr.Radio([24, 30, 60], value=30, label="Retarget FPS")
                        k_retarget = gr.Button("Import & Retarget Motion", variant="primary")
                        k_card = gr.HTML()
                        k_report = gr.Code(label="Kimodo / Retarget Report", language="json")
                        retargeted_clip_state = gr.State(value=None)
                with gr.Accordion("Blender — Bake & Export Retargeted Character", open=True):
                    gr.Markdown(
                        "After retargeting, bake the registered RED AI bone tracks onto the matching armature already open in Blender. "
                        "The output path must be writable from the Blender runtime (on Kaggle, use a path under /kaggle/working)."
                    )
                    with gr.Row():
                        bake_armature = gr.Textbox(label="Exact Blender armature object name", placeholder="Armature")
                        bake_path = gr.Textbox(label="Output file path", value=str(core.config.path("workspace") / "exports" / "RED_AI_Character_Animation.glb"))
                    with gr.Row():
                        bake_format = gr.Radio(["glb", "fbx"], value="glb", label="Export format")
                        bake_fps = gr.Radio([24, 30, 60], value=30, label="Export FPS")
                        bake_frame_start = gr.Number(value=1, precision=0, label="Start frame")
                    bake_button = gr.Button("Bake & Export Character Animation", variant="primary")
                    bake_card = gr.HTML()
                    bake_report = gr.Code(label="Blender Bake / Export Report", language="json")
                with gr.Row():
                    tool_refresh = gr.Button("Refresh Tool Status")
                    tool_save = gr.Button("Save Tool Paths", variant="secondary")
                    tool_status_card = gr.HTML()
                with gr.Accordion("Tool Status & Setup Details", open=False):
                    tool_status_json = gr.Code(
                        label="Integration Status",
                        language="json",
                        value=json.dumps(
                            {"humanoit": inspect_humanoit(core.config), "kimodo_cpp": inspect_kimodo_cpp(core.config)},
                            indent=2,
                        ),
                    )
                gr.Markdown(
                    "Local service links: [Humanoit](http://127.0.0.1:5848/) · "
                    "[kimodo.cpp](http://127.0.0.1:8094/). On Kaggle, these are loopback addresses on the remote runtime; "
                    "a separately exposed/forwarded port is needed to reach them from your browser. "
                    "The launchers do not create public tunnels."
                )
                h_launch.click(_launch_humanoit_editor, outputs=[h_card, h_report], queue=False)
                h_import.click(_import_humanoit_character, [h_glb, h_project], [h_card, h_report])
                k_launch.click(_launch_kimodo_motion_demo, outputs=[k_card, k_report], queue=False)
                k_retarget.click(
                    _retarget_kimodo_animation,
                    [k_motion, k_character, k_fps],
                    [k_card, k_report, retargeted_clip_state],
                )
                bake_button.click(
                    _bake_export_retargeted_character,
                    [retargeted_clip_state, bake_armature, bake_path, bake_format, bake_fps, bake_frame_start],
                    [bake_card, bake_report],
                )
                tool_refresh.click(_refresh_character_integrations, outputs=[tool_status_card, tool_status_json], queue=False)
                tool_save.click(
                    _save_character_tool_paths,
                    [h_repo, h_url, k_repo, k_models, k_port],
                    [tool_status_card, tool_status_json, h_report],
                    queue=False,
                )

            with gr.Tab("GPU Monitor"):
                with gr.Row():
                    g_btn = gr.Button("Refresh", variant="primary")
                    g_unload_btn = gr.Button("Unload Models & Free VRAM")
                g_status_msg = gr.Textbox(label="Status", interactive=False)
                g_html = gr.HTML(_render_gpu_dashboard(core))
                with gr.Accordion("Raw Telemetry", open=False):
                    g_raw = gr.Code(label="Diagnostics", language="json", value=json.dumps(core.diagnostics(), indent=2))
                g_btn.click(
                    lambda: (_render_gpu_dashboard(core), json.dumps(core.diagnostics(), indent=2), _render_topbar_html(core)),
                    outputs=[g_html, g_raw, hero_banner],
                    queue=False,
                )
                g_unload_btn.click(_unload_gpu_models, outputs=[g_html, g_status_msg, hero_banner], queue=False)

            with gr.Tab("Logs"):
                with gr.Row():
                    l_lvl = gr.Radio(["ALL", "INFO", "WARNING", "ERROR"], value="ALL", label="Filter", scale=4)
                    l_btn = gr.Button("Refresh", variant="primary", scale=1)
                l_html = gr.HTML(_render_logs_html(core, "ALL"))
                l_btn.click(lambda lvl: _render_logs_html(core, lvl), inputs=[l_lvl], outputs=[l_html], queue=False)
                l_lvl.change(lambda lvl: _render_logs_html(core, lvl), inputs=[l_lvl], outputs=[l_html], queue=False)

        if telemetry_timer is not None:
            telemetry_timer.tick(_live_tick, outputs=[hero_banner, g_html], queue=False, show_progress="hidden")

    return demo


def main():
    parser = argparse.ArgumentParser(description="Launch RED AI Studio Interface")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Enable public share URL (recommended on Kaggle)")
    parser.add_argument("--ui", choices=["desktop", "gradio"], default="gradio", help="Launch the classic Gradio Studio (default) or the legacy static desktop UI")
    args = parser.parse_args()

    core = get_core()
    share = bool(args.share or core.config.environment == "kaggle")

    if args.ui == "desktop":
        from browser.server import launch_studio_server

        launch_studio_server(host=args.host, port=args.port, share=share, mount_gradio=True)
        return

    demo = build_gradio_interface()
    launch_params = inspect.signature(demo.launch).parameters
    launch_kwargs: Dict[str, Any] = {
        "server_name": args.host,
        "server_port": args.port,
        "share": share,
        "show_error": True,
    }
    if "allowed_paths" in launch_params:
        output_dir = str(core.config.path("output_dir").resolve())
        workspace_dir = str(core.config.path("workspace").resolve())
        launch_kwargs["allowed_paths"] = [output_dir, workspace_dir]
    if "theme" not in inspect.signature(gr.Blocks.__init__).parameters and "theme" in launch_params:
        launch_kwargs["theme"] = gr.themes.Base()
    if "css" not in inspect.signature(gr.Blocks.__init__).parameters and "css" in launch_params:
        launch_kwargs["css"] = RED_AI_CSS

    if hasattr(demo, "queue"):
        q_params = inspect.signature(demo.queue).parameters
        q_kwargs: Dict[str, Any] = {"max_size": 16}
        if "default_concurrency_limit" in q_params:
            q_kwargs["default_concurrency_limit"] = 4
        demo.queue(**q_kwargs)

    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
