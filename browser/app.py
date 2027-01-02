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
from core.presets import available_presets, available_profiles, profile_label
from engines.texture.pbr_generator import MATERIAL_PRESETS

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


def _make_asset_download_bundle(asset_path: str | Path, metadata: Optional[Dict[str, Any]] = None) -> str:
    """Bundle a mesh, its texture folders, previews and a manifest into one download ZIP."""
    asset = Path(asset_path).resolve()
    if not asset.is_file():
        return str(asset)
    bundle = asset.with_name(f"{asset.stem}_asset_bundle.zip")
    candidates: List[Path] = [asset]
    texture_dirs: List[Path] = []
    for candidate in asset.parent.iterdir():
        if candidate.is_file() and candidate != bundle and (
            candidate.stem == asset.stem or candidate.stem.startswith(asset.stem + "_")
        ):
            if candidate not in candidates:
                candidates.append(candidate)
        elif candidate.is_dir() and (candidate.name == f"{asset.stem}_textures" or candidate.name.startswith(f"{asset.stem}_blender_")):
            if candidate.is_dir() and candidate.name in {f"{asset.stem}_textures", f"{asset.stem}_baked"}:
                texture_dirs.append(candidate)
    if asset.parent.is_dir():
        for candidate in asset.parent.glob("*preview*.png"):
            if candidate.is_file() and candidate not in candidates and candidate.stem.startswith(asset.stem):
                candidates.append(candidate)
    manifest = {
        "asset": asset.name,
        "created_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
        "files": [],
    }
    if isinstance(metadata, dict):
        manifest["metadata"] = {k: v for k, v in metadata.items() if isinstance(k, str) and k in {
            "pipeline", "engine", "pipeline_mode", "profile", "duration_sec", "timings", "performance",
            "postprocess", "texture_resolution", "material_preset", "color_mode", "exports", "geometry",
            "blender_executed", "blender_object", "blender_transfer", "message", "reference_image",
            "baked_maps_dir", "preview_path", "texture_maps", "paint_used",
        }}
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as archive:
        for candidate in sorted(candidates):
            archive.write(candidate, arcname=candidate.name)
            manifest["files"].append({"name": candidate.name, "size_bytes": candidate.stat().st_size})
        for texture_dir in texture_dirs:
            for sidecar in sorted(texture_dir.rglob("*")):
                if sidecar.is_file():
                    arc = str(Path("textures") / sidecar.relative_to(texture_dir))
                    archive.write(sidecar, arcname=arc)
                    manifest["files"].append({"name": arc, "size_bytes": sidecar.stat().st_size})
        archive.writestr("manifest.json", json.dumps(manifest, indent=2, default=str))
    return str(bundle)


def _render_performance_html(core) -> str:
    """Render the recent generation/processing performance reports for the Studio."""
    try:
        from core.performance import recent_performance
        records = recent_performance(core, limit=12)
    except Exception:
        records = []
    if not records:
        return _render_result_card("Performance Reports", [("Status", "No reports yet")], "Run a generation, material or Blender process to record timings and GPU memory.")
    rows = []
    for rec in records:
        timings = rec.get("timings") or {}
        gpu = rec.get("gpu_memory") or {}
        stage = str(rec.get("stage") or "-")
        when = str(rec.get("timestamp") or "")[:19].replace("T", " ")
        duration = rec.get("duration_sec")
        load_s = timings.get("load_seconds")
        infer_s = timings.get("inference_seconds")
        peak = gpu.get("peak_allocated_mb")
        output = rec.get("output") or {}
        out_name = output.get("file") or output.get("object") or ""
        detail = []
        if load_s is not None:
            detail.append(f"load {load_s}s")
        if infer_s is not None:
            detail.append(f"infer {infer_s}s")
        if peak:
            detail.append(f"peak {peak} MB")
        rows.append(
            f"<tr><td>{_esc(when)}</td><td>{_esc(stage)}</td><td>{_esc(str(duration) + 's' if duration is not None else '-')}</td>"
            f"<td>{_esc(', '.join(detail) or '-')}</td><td>{_esc(str(out_name))}</td></tr>"
        )
    table = (
        "<div class='m-card'><div class='m-card-head'><span>Performance Reports</span>"
        "<span class='m-pill ok'>Latest first</span></div>"
        "<table style='width:100%;border-collapse:collapse;font-size:0.78rem'>"
        "<thead><tr><th style='text-align:left'>When (UTC)</th><th style='text-align:left'>Stage</th>"
        "<th style='text-align:left'>Duration</th><th style='text-align:left'>Detail</th><th style='text-align:left'>Output</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )
    return table


def build_gradio_interface():
    core = get_core()
    profile_values = available_presets(core)
    profile_labels = {profile_label(name): values for name, values in profile_values.items()}
    default_profile_label = profile_label("balanced")

    def _profile_updates(label: str):
        values = profile_labels.get(label or "", profile_values.get("balanced", {}))
        steps = int(values.get("steps", core.config.get("generation.default_steps", 20)))
        guidance = float(values.get("guidance", core.config.get("image_to_3d.default_guidance", 5.0)))
        octree = int(values.get("octree_resolution", core.config.get("generation.default_octree_resolution", 192)))
        texture_res = int(values.get("texture_resolution", 1024))
        return steps, guidance, octree, texture_res

    def _apply_text_profile(label: str):
        steps, _guidance, octree, texture_res = _profile_updates(label)
        return gr.update(value=steps), gr.update(value=octree), gr.update(value=texture_res)

    def _apply_image_profile(label: str):
        steps, guidance, octree, texture_res = _profile_updates(label)
        return (
            gr.update(value=steps),
            gr.update(value=guidance),
            gr.update(value=octree),
            gr.update(value=texture_res),
        )

    def _performance_rows(result: Dict[str, Any]) -> List[tuple]:
        rows: List[tuple] = []
        perf = result.get("performance") or {}
        timings = perf.get("timings") or result.get("timings") or {}
        if timings.get("load_seconds") is not None:
            rows.append(("Model load", f"{timings['load_seconds']} s"))
        if timings.get("inference_seconds") is not None:
            rows.append(("Shape inference", f"{timings['inference_seconds']} s"))
        material = ((result.get("postprocess") or {}).get("material") or {}) if isinstance(result.get("postprocess"), dict) else {}
        if isinstance(material, dict) and material.get("duration_sec") is not None:
            rows.append(("Texture stage", f"{material['duration_sec']} s"))
        gpu = perf.get("gpu_memory") or {}
        if gpu.get("cuda_available"):
            rows.append(("GPU peak", f"{gpu.get('peak_allocated_mb', 0)} MB"))
        return rows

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

    def _postprocess_generated_mesh(mesh_path, prompt, apply_pbr, material_preset, texture_res, image_path=None, optimize_faces: int = 0):
        """Optional mesh optimization and PBR materials; the reference image feeds image-based texturing."""
        final_mesh = str(mesh_path)
        report = {"material": None, "geometry": None, "warnings": []}
        try:
            target_faces = int(optimize_faces or 0)
        except (TypeError, ValueError):
            target_faces = 0
        if target_faces > 0:
            try:
                geo_res = core.geometry.process(
                    mesh_path=final_mesh,
                    output_path=final_mesh,
                    optimize=True,
                    target_faces=target_faces,
                    generate_uvs=True,
                    export_formats=["glb"],
                )
                final_mesh = geo_res.get("mesh_path") or final_mesh
                report["geometry"] = geo_res
            except Exception as exc:
                report["warnings"].append(f"Geometry optimization: {type(exc).__name__}: {exc}")
        if apply_pbr:
            try:
                material = core.texture.apply_material(
                    mesh_path=final_mesh,
                    prompt=prompt or "",
                    preset=material_preset,
                    image_path=image_path,
                    resolution=int(texture_res),
                    prefer_hunyuan_paint=None,
                    project_image_colors=False,
                    use_blender_bridge=True,
                    bake_mesh_maps=True,
                )
                final_mesh = material.get("glb_path") or material.get("mesh_path") or final_mesh
                report["material"] = material
            except Exception as exc:
                report["warnings"].append(f"PBR material stage: {type(exc).__name__}: {exc}")
        return final_mesh, report

    def _run_text3d(prompt: str, style: str, steps: int, octree: int, seed: int,
                    allow_fallback: bool, project_colors: bool, enhance_p: bool,
                    apply_pbr: bool, material_preset: str, texture_res: int, profile: str, optimize_faces: int = 0):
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
                profile=str(profile).lower().replace(" ", "_"),
            )
            generated = res["glb_path"]
            final_mesh, post = _postprocess_generated_mesh(
                generated, prompt, apply_pbr, material_preset, texture_res,
                image_path=res.get("reference_image"), optimize_faces=int(optimize_faces or 0),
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
                    ("Time", f"{res.get('duration_sec', '-')} s"),
                    *_performance_rows(res),
                    ("Library", record["asset_id"]),
                ],
                note=(res.get("enhanced_prompt") or res.get("message", "")) + (f" | {warnings}" if warnings else ""),
            )
            return final_mesh, ref_img, _make_asset_download_bundle(final_mesh, res), card, json.dumps(res, indent=2), _render_topbar_html(core)
        except Exception as exc:
            raise gr.Error(f"{type(exc).__name__}: {exc}")

    def _run_image3d(image, steps: int, guidance: float, octree: int, seed: int, rembg: bool,
                     project_colors: bool, apply_pbr: bool, material_preset: str, texture_res: int, profile: str,
                     optimize_faces: int = 0):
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
                profile=str(profile).lower().replace(" ", "_"),
            )
            generated = res["glb_path"]
            final_mesh, post = _postprocess_generated_mesh(
                generated, "Image-to-3D generated asset", apply_pbr, material_preset,
                texture_res, image_path=image, optimize_faces=int(optimize_faces or 0),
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
                    ("Time", f"{res.get('duration_sec', '-')} s"),
                    *_performance_rows(res),
                    ("Library", record["asset_id"]),
                ],
                note=(res.get("message", "") + (f" | {warnings}" if warnings else "")),
            )
            return final_mesh, _make_asset_download_bundle(final_mesh, res), card, json.dumps(res, indent=2), _render_topbar_html(core)
        except Exception as exc:
            raise gr.Error(f"{type(exc).__name__}: {exc}")

    def _apply_material(mesh_file, preset: str, prompt: str, resolution: int, image_file, project_image: bool):
        """Apply a PBR preset or project an uploaded reference image onto a mesh."""
        target = _resolve_file(mesh_file) or core.understanding.context.active_mesh_path
        if not target:
            raise gr.Error("Upload a mesh or generate/select an active 3D model first.")
        image_path = _resolve_file(image_file)
        if project_image and not image_path:
            raise gr.Error("Upload a reference image, or turn off image projection to use the PBR preset.")
        try:
            result = core.texture.apply_material(
                mesh_path=target,
                prompt=(prompt or "").strip(),
                preset=preset or None,
                image_path=image_path,
                resolution=int(resolution),
                prefer_hunyuan_paint=False,
                project_image_colors=bool(project_image and image_path),
                use_blender_bridge=True,
                bake_mesh_maps=True,
            )
            final_mesh = result.get("glb_path") or result.get("mesh_path")
            if not final_mesh or not Path(final_mesh).is_file():
                raise FileNotFoundError("Material processing did not produce a downloadable GLB.")
            core.understanding.context.active_mesh_path = str(final_mesh)
            maps = result.get("texture_maps") or {}
            albedo = maps.get("albedo") if isinstance(maps, dict) else None
            if albedo and not Path(albedo).is_file():
                albedo = None
            card = _render_result_card(
                "Material Applied",
                [
                    ("Engine", result.get("engine", "RED AI PBR")),
                    ("Preset", result.get("preset") or preset or "Image projection"),
                    ("Color Mode", result.get("color_mode", "PBR")),
                    ("Texture Size", result.get("texture_resolution", int(resolution))),
                    ("Blender Executed", "Yes" if result.get("blender_executed") else "Portable GLB pipeline"),
                ],
                note=("Reference image projected onto the mesh." if project_image and image_path else
                      "PBR material maps generated from the selected preset.")
            )
            return (
                str(final_mesh),
                str(albedo) if albedo else None,
                _make_asset_download_bundle(final_mesh, result),
                card,
                json.dumps(result, indent=2, default=str),
            )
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
                core.blender_controller.ensure_bridge()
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

    def _save_settings(steps, guidance, octree, keep_warm, rembg, max_faces, pbr_res, paint_views, paint_res, blender_exe):
        core.config.set("generation.default_steps", int(steps))
        core.config.set("image_to_3d.default_steps", int(steps))
        core.config.set("generation.default_guidance", float(guidance))
        core.config.set("image_to_3d.default_guidance", float(guidance))
        core.config.set("generation.default_octree_resolution", int(octree))
        core.config.set("image_to_3d.default_octree_resolution", int(octree))
        core.config.set("gpu.keep_models_warm", bool(keep_warm))
        core.config.set("image_to_3d.enable_background_removal", bool(rembg))
        core.config.set("geometry.target_max_faces", int(max_faces))
        core.config.set("texture.default_texture_resolution", int(pbr_res))
        core.config.set("texture.paint_max_num_view", int(paint_views))
        core.config.set("texture.paint_resolution", int(paint_res))
        core.config.set("blender.executable_path", str(blender_exe or "").strip())
        saved_path = core.config.save_user_config()
        card = _render_result_card(
            "Settings Saved",
            [
                ("File", saved_path.name),
                ("Steps", steps),
                ("Octree", octree),
                ("Keep models warm", "On" if keep_warm else "Off"),
                ("Paint views / resolution", f"{paint_views} / {paint_res}"),
            ],
            note=f"Saved to {saved_path}",
        )
        return card, json.dumps(core.config.to_dict(), indent=2), _render_topbar_html(core)

    def _blender_health():
        try:
            res = core.blender_controller.health_check(launch_if_needed=True)
            card = _render_result_card(
                "Blender Bridge Health",
                [
                    ("Connected", "Yes" if res.get("connected") else "No"),
                    ("Blender detected", "Yes" if res.get("blender_detected") else "No"),
                    ("Executable", Path(res["executable"]).name if res.get("executable") else "-"),
                    ("Version", res.get("version") or "-"),
                    ("Endpoint", f"{res.get('host', core.blender_controller.host)}:{res.get('port', core.blender_controller.port)}"),
                ],
                note=res.get("error") or "Blender 5.1.1 bridge is connected.",
            )
            return card, json.dumps(res, indent=2, default=str)
        except RedAIError as exc:
            raise gr.Error(str(exc))

    def _blender_process_active(export_format: str, render_preview: bool, reference_image, bake_maps: bool):
        mesh = core.understanding.context.active_mesh_path
        if not mesh or not Path(mesh).is_file():
            raise gr.Error("Generate or select an active 3D model first.")
        try:
            result = core.blender_controller.process_mesh_in_blender(
                mesh_path=mesh,
                export_formats=[export_format] if export_format else ["glb"],
                render_preview=bool(render_preview),
                image_path=_resolve_file(reference_image),
                bake_types=["AO", "NORMAL"] if bake_maps else None,
            )
            step_summary = "; ".join(f"{step['action']}: {step['status']}" for step in result.get("steps", []))
            rows = [
                ("Result", "OK" if result.get("ok") else "Completed with issues"),
                ("Object", result.get("object_name") or "-"),
                ("Texturing", result.get("texturing_mode") or "-"),
                ("Exports", ", ".join(item["format"] for item in result.get("exports", [])) or "-"),
                ("Preview render", "Yes" if result.get("preview_path") else "No"),
                ("Time", f"{result.get('duration_sec', '-')} s"),
            ]
            note = step_summary
            if result.get("export_failures"):
                note += " | export failures: " + ", ".join(f"{item['format']} ({item.get('error')})" for item in result["export_failures"])
            card = _render_result_card("Blender Processing", rows, note=note)
            return card, result.get("preview_path"), json.dumps(result, indent=2, default=str)
        except Exception as exc:
            raise gr.Error(f"{type(exc).__name__}: {exc}")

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
                # Top Row: Quick-Access Feature Cards
                with gr.Row():
                    q_t23d = gr.Button("Text to 3D — Create from text", elem_classes=["quick-card-btn"])
                    q_i23d = gr.Button("Image to 3D — Convert image to 3D", elem_classes=["quick-card-btn"])
                    q_lib = gr.Button("Model Library — Assets, mesh tools & materials", elem_classes=["quick-card-btn"])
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
                        sugg2 = gr.Button("Create a futuristic sci-fi rover", size="sm")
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
                q_lib.click(lambda: gr.Tabs(selected="library"), outputs=[main_tabs], queue=False)
                q_bl.click(lambda: gr.Tabs(selected="blender"), outputs=[main_tabs], queue=False)

            with gr.Tab("Text-to-3D", id="text_to_3d"):
                with gr.Row():
                    with gr.Column(scale=1):
                        t_prompt = gr.Textbox(label="Prompt", placeholder="Describe the 3D model you want to create")
                        t_style = gr.Textbox(label="Style", value="realistic")
                        t_preset = gr.Dropdown(choices=list(profile_labels), value=default_profile_label, label="Generation profile (Fast / Balanced / High Quality)")
                        with gr.Row():
                            t_steps = gr.Slider(10, 50, value=int(core.config.get("generation.default_steps", 20)), step=5, label="3D Steps")
                            t_seed = gr.Number(value=1234, label="Seed")
                        t_octree = gr.Radio([192, 256, 320, 384], value=int(core.config.get("generation.default_octree_resolution", 192)), label="Geometry Resolution")
                        with gr.Accordion("Options — Processing & Materials", open=False):
                            t_enhance = gr.Checkbox(value=True, label="Enhance prompt")
                            t_proj = gr.Checkbox(value=False, label="Project concept colors (extra processing)")
                            t_fallback = gr.Checkbox(value=True, label="Allow CPU parametric fallback")
                            t_pbr = gr.Checkbox(value=True, label="Generate PBR maps + apply in Blender when local bridge is connected")
                            t_mat_preset = gr.Dropdown(choices=list(MATERIAL_PRESETS.keys()), value="military_armor", label="Material preset")
                            t_tex_res = gr.Radio([512, 1024, 2048], value=1024, label="Texture resolution")
                            t_opt_faces = gr.Number(value=0, precision=0, label="Optimize mesh to target faces (0 = off)")
                        t_preset.change(_apply_text_profile, inputs=[t_preset], outputs=[t_steps, t_octree, t_tex_res], queue=False)
                        t_btn = gr.Button("Generate 3D", variant="primary")
                        t_ref_img = gr.Image(label="Generated Concept Image", interactive=False, height=160)
                        t_card = gr.HTML()
                        t_dl = _file_box("Download Model + Textures Bundle", height=90, interactive=False)
                    with gr.Column(scale=2):
                        t_model = gr.Model3D(label="3D Preview", height=580)
                with gr.Accordion("Generation Report", open=False):
                    t_status = gr.Code(label="Result JSON", language="json")
                t_gen_event = t_btn.click(_run_text3d, [t_prompt, t_style, t_steps, t_octree, t_seed, t_fallback, t_proj, t_enhance,
                    t_pbr, t_mat_preset, t_tex_res, t_preset, t_opt_faces],
                    [t_model, t_ref_img, t_dl, t_card, t_status, hero_banner], concurrency_limit=1, concurrency_id="gpu")

            with gr.Tab("Image-to-3D", id="image_to_3d"):
                with gr.Row():
                    with gr.Column(scale=1):
                        i_img = gr.Image(label="Reference Image", type="filepath", height=230)
                        i_preset = gr.Dropdown(choices=list(profile_labels), value=default_profile_label, label="Generation profile (Fast / Balanced / High Quality)")
                        with gr.Row():
                            i_steps = gr.Slider(10, 50, value=int(core.config.get("generation.default_steps", 20)), step=5, label="3D Steps")
                            i_cfg = gr.Slider(1.0, 8.0, value=5.0, step=0.5, label="Guidance")
                        with gr.Row():
                            i_oct = gr.Radio([192, 256, 320, 384], value=int(core.config.get("generation.default_octree_resolution", 192)), label="Geometry Resolution")
                            i_seed = gr.Number(value=1234, label="Seed")
                        with gr.Accordion("Options — Processing & Materials", open=False):
                            i_rembg = gr.Checkbox(value=True, label="Remove Background")
                            i_proj_color = gr.Checkbox(value=False, label="Use reference image as texture (image projection)")
                            i_pbr = gr.Checkbox(value=True, label="Generate PBR material maps")
                            i_mat_preset = gr.Dropdown(choices=list(MATERIAL_PRESETS.keys()), value="military_armor", label="Material preset")
                            i_tex_res = gr.Radio([512, 1024, 2048], value=1024, label="Texture resolution")
                            i_opt_faces = gr.Number(value=0, precision=0, label="Optimize mesh to target faces (0 = off)")
                        i_preset.change(_apply_image_profile, inputs=[i_preset], outputs=[i_steps, i_cfg, i_oct, i_tex_res], queue=False)
                        i_btn = gr.Button("Generate 3D", variant="primary")
                        i_card = gr.HTML()
                        i_dl = _file_box("Download Model + Textures Bundle", height=90, interactive=False)
                    with gr.Column(scale=2):
                        i_model = gr.Model3D(label="3D Viewport", height=580)
                with gr.Accordion("Generation Report", open=False):
                    i_status = gr.Code(label="Result JSON", language="json")
                i_gen_event = i_btn.click(_run_image3d, [i_img, i_steps, i_cfg, i_oct, i_seed, i_rembg, i_proj_color,
                    i_pbr, i_mat_preset, i_tex_res, i_preset, i_opt_faces],
                    [i_model, i_dl, i_card, i_status, hero_banner], concurrency_limit=1, concurrency_id="gpu")

            with gr.Tab("Model Library", id="library"):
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

                with gr.Accordion("Mesh Tools — Repair geometry & unwrap UVs", open=False):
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

                with gr.Accordion("Materials — PBR preset or reference image texture", open=False):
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

                with gr.Accordion("Mesh Optimization", open=False):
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

            with gr.Tab("Blender Control", id="blender"):
                with gr.Row():
                    with gr.Column(scale=1):
                        b_prompt = gr.Textbox(label="Blender 5.1 Instruction", placeholder="Clean mesh + unwrap UVs / Bake AO + Normal / HOps bevel / Setup lighting + render preview / Export FBX or GLB")
                        with gr.Row():
                            b_q1 = gr.Button("HOps + BoxCutter")
                            b_q2 = gr.Button("Bake AO + Normal")
                            b_q3 = gr.Button("Clean + UV + PBR")
                            b_q4 = gr.Button("Export FBX")
                        b_live = gr.Checkbox(value=False, label="Execute on Live Blender 5.1 Bridge")
                        b_conf = gr.Checkbox(value=False, label="Confirm Destructive Operations")
                        b_btn = gr.Button("Run Blender Action", variant="primary")
                        b_dl = _file_box("Instruction Bundle", height=90, interactive=False)
                        b_health_btn = gr.Button("Connect / Health Check Blender Bridge")
                        b_proc_format = gr.Radio(["glb", "fbx", "obj", "stl"], value="glb", label="Blender export format")
                        b_proc_render = gr.Checkbox(value=True, label="Render preview image")
                        b_proc_bake = gr.Checkbox(value=False, label="Bake AO + Normal maps in Cycles")
                        b_ref_img = gr.Image(label="Reference image texture for Blender (optional)", type="filepath", height=140)
                        b_proc_btn = gr.Button("Process Active Model in Blender (cleanup · UV · PBR · export)")
                        b_prev = gr.Image(label="Blender Preview Render", interactive=False, height=220)
                    with gr.Column(scale=1):
                        b_cards = gr.HTML(_render_result_card("Blender 5.1 Bridge", [("Mode", "Allowlisted bpy Actions")], "Enter an instruction or pick a preset."))
                with gr.Accordion("Raw Payload", open=False):
                    b_out = gr.Code(label="Payload JSON", language="json")
                b_q1.click(lambda: "Cut 3 vents on front with boxcutter, hard ops bevel width 0.02, unwrap UVs", outputs=[b_prompt])
                b_q2.click(lambda: "Unwrap UVs, bake AO and normal textures 1024px", outputs=[b_prompt])
                b_q3.click(lambda: "Import the active asset, clean the mesh, unwrap UVs, add a PBR material, studio lighting and a preview render", outputs=[b_prompt])
                b_q4.click(lambda: "Export selected asset as FBX", outputs=[b_prompt])
                b_btn.click(_blender_run, [b_prompt, b_live, b_conf], [b_cards, b_dl, b_out])
                b_health_btn.click(_blender_health, outputs=[b_cards, b_out])
                b_proc_btn.click(_blender_process_active, [b_proc_format, b_proc_render, b_ref_img, b_proc_bake], [b_cards, b_prev, b_out])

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

            with gr.Tab("Settings"):
                with gr.Row():
                    with gr.Column(scale=1):
                        s_steps = gr.Slider(10, 50, value=int(core.config.get("generation.default_steps", 20)), step=5, label="Default Steps (15–20 for faster drafts)")
                        s_guidance = gr.Slider(1.0, 10.0, value=float(core.config.get("generation.default_guidance", 5.0)), step=0.5, label="Default Guidance")
                        s_octree = gr.Radio([192, 256, 320, 384], value=int(core.config.get("generation.default_octree_resolution", 256)), label="Default Resolution")
                        s_warm = gr.Checkbox(value=bool(core.config.get("gpu.keep_models_warm", True)), label="Keep models warm when GPU memory allows")
                        s_rembg = gr.Checkbox(value=bool(core.config.get("image_to_3d.enable_background_removal", True)), label="Enable Background Removal")
                    with gr.Column(scale=1):
                        s_faces = gr.Number(value=int(core.config.get("geometry.target_max_faces", 100000)), label="Target Max Faces")
                        s_pbr_res = gr.Radio([512, 1024, 2048], value=int(core.config.get("texture.default_texture_resolution", 1024)), label="Default Texture Resolution")
                        s_paint_views = gr.Slider(2, 12, value=int(core.config.get("texture.paint_max_num_view", 6)), step=1, label="Hunyuan Paint Views")
                        s_paint_res = gr.Radio([256, 512, 768, 1024], value=int(core.config.get("texture.paint_resolution", 512)), label="Hunyuan Paint Resolution")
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
                    [s_steps, s_guidance, s_octree, s_warm, s_rembg, s_faces, s_pbr_res, s_paint_views, s_paint_res, s_blender_exe],
                    [s_card, s_out, hero_banner],
                )
                s_bkp_btn.click(_create_backup, outputs=[s_bkp_file, s_card])

                with gr.Accordion("GPU Monitor", open=False):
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

                with gr.Accordion("System Logs", open=False):
                    with gr.Row():
                        l_lvl = gr.Radio(["ALL", "INFO", "WARNING", "ERROR"], value="ALL", label="Filter", scale=4)
                        l_btn = gr.Button("Refresh", variant="primary", scale=1)
                    l_html = gr.HTML(_render_logs_html(core, "ALL"))
                    l_btn.click(lambda lvl: _render_logs_html(core, lvl), inputs=[l_lvl], outputs=[l_html], queue=False)
                    l_lvl.change(lambda lvl: _render_logs_html(core, lvl), inputs=[l_lvl], outputs=[l_html], queue=False)

                with gr.Accordion("Performance Reports", open=False):
                    perf_refresh = gr.Button("Refresh Performance Reports")
                    perf_html = gr.HTML(_render_performance_html(core))
                    perf_refresh.click(lambda: _render_performance_html(core), outputs=[perf_html], queue=False)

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