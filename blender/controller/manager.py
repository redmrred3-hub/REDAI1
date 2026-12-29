"""Stage 9: Blender 5.1 Controller — detection, connection, command queue, execution, recovery."""
from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import platform
import shutil
import subprocess
import threading
import time
from typing import Any, Deque, Dict, List, Optional

from blender.communication.client import BlenderSocketClient
from blender.communication.result_check import OpStatus, evaluate_blender_result
from blender.validation.schema import validate_blender_operation
from core.exceptions import BlenderConnectionError

log = logging.getLogger("red_ai.blender_controller")


@dataclass
class BlenderCommandRecord:
    command_id: str
    action: str
    params: Dict[str, Any]
    status: str = "queued"  # queued | executed | failed | queued_for_local_bundle
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class BlenderController:
    """Detects Blender 5.1, manages live bridge connections, queues commands, and handles recovery."""

    def __init__(self, core: Any):
        self.core = core
        # Blender runs inside the same Kaggle Linux runtime as RED AI.
        self.host = "127.0.0.1"
        self.port = int(core.config.get("blender.port", 9876))
        self.connect_timeout = float(core.config.get("blender.connect_timeout_sec", 5.0))
        self.command_timeout = float(core.config.get("blender.command_timeout_sec", 300.0))
        self.token = ""
        self.client = BlenderSocketClient(self.host, self.port, timeout=self.command_timeout, token="")
        self._process: Optional[subprocess.Popen] = None
        self._history: Deque[BlenderCommandRecord] = deque(maxlen=200)
        self._counter = 0
        self._launch_lock = threading.Lock()

    def detect_blender(self) -> Dict[str, Any]:
        """Search explicit config, env var, PATH, standard install folders, and Windows Registry."""
        candidates: List[Path] = []
        configured = str(self.core.config.get("blender.executable_path", "") or "").strip()
        if configured:
            candidates.append(Path(configured))
        local_cfg = self.core.config.path("repo_root") / ".redai-local.json"
        if local_cfg.is_file():
            try:
                import json
                local_exe = str(json.loads(local_cfg.read_text(encoding="utf-8")).get("blender", "") or "").strip()
                if local_exe:
                    candidates.append(Path(local_exe))
            except Exception:
                pass
        env_exe = os.environ.get("BLENDER_EXECUTABLE", "").strip()
        if env_exe:
            candidates.append(Path(env_exe))
        which_exe = shutil.which("blender")
        if which_exe:
            candidates.append(Path(which_exe))
        if self.core.config.environment == "kaggle":
            workspace_blender = self.core.config.path("workspace") / "tools" / "blender-5.1.1-linux-x64" / "blender"
            candidates.insert(0, workspace_blender)
            candidates.insert(1, Path("/kaggle/working/RED_AI_CORE/tools/blender-5.1.1-linux-x64/blender"))

        if platform.system() == "Windows":
            # Check Windows .blend file association / registered blender.exe before folder scans
            try:
                import winreg

                for root_hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
                    for subkey in (
                        r"Software\Classes\Applications\blender.exe\shell\open\command",
                        r"Software\Classes\blendfile\shell\open\command",
                    ):
                        try:
                            with winreg.OpenKey(root_hive, subkey) as k:
                                cmd_val, _ = winreg.QueryValueEx(k, None)
                                if cmd_val and "blender.exe" in cmd_val.lower():
                                    exe_str = cmd_val.strip().split('"')[1] if cmd_val.strip().startswith('"') else cmd_val.strip().split()[0]
                                    candidates.append(Path(exe_str))
                        except OSError:
                            continue
            except Exception:
                pass

            for direct_root in (Path("D:\\blender.exe"), Path("C:\\blender.exe")):
                candidates.append(direct_root)
            for root in (
                Path(r"C:\Program Files\Blender Foundation"),
                Path(r"D:\Program Files\Blender Foundation"),
                Path(r"C:\Program Files (x86)\Steam\steamapps\common\Blender"),
                Path(r"D:\SteamLibrary\steamapps\common\Blender"),
                Path.home() / "AppData" / "Local" / "Programs" / "Blender Foundation",
            ):
                try:
                    if root.is_dir():
                        direct = root / "blender.exe"
                        candidates.append(direct)
                        for sub in sorted(root.iterdir(), reverse=True):
                            try:
                                if sub.is_dir():
                                    candidates.append(sub / "blender.exe")
                            except OSError:
                                continue
                except OSError:
                    continue
        else:
            for p in (Path("/usr/bin/blender"), Path("/usr/local/bin/blender"), Path("/snap/bin/blender")):
                candidates.append(p)

        detected_path: Optional[Path] = None
        for cand in candidates:
            try:
                if cand.is_file():
                    detected_path = cand
                    break
            except OSError:
                continue

        version_text = None
        if detected_path is not None:
            try:
                out = subprocess.check_output([str(detected_path), "--version"], text=True, timeout=8, stderr=subprocess.STDOUT)
                version_text = out.splitlines()[0].strip() if out else None
            except Exception:
                version_text = None

        return {
            "detected": detected_path is not None,
            "executable": str(detected_path) if detected_path else "",
            "version": version_text,
            "target_version": str(self.core.config.get("blender.target_version", "5.1")),
        }

    def status(self) -> Dict[str, Any]:
        detect = self.detect_blender()
        ping_resp = self.client.ping(connect_timeout=1.5)
        return {
            "blender_detected": detect["detected"],
            "executable": detect["executable"],
            "detected_version": detect["version"],
            "bridge_connected": ping_resp is not None,
            "bridge_info": ping_resp,
            "host": self.host,
            "port": self.port,
            "managed_process_alive": self._process is not None and self._process.poll() is None,
            "recent_commands": [asdict(r) for r in list(self._history)[-10:]],
        }

    def launch_blender(self, headless: bool = False, wait_sec: float = 10.0) -> Dict[str, Any]:
        if self.client.ping(connect_timeout=1.0):
            return {"launched": False, "already_running": True, "status": self.status()}

        detect = self.detect_blender()
        if not detect["detected"]:
            raise BlenderConnectionError(
                "Blender executable not found on this machine. Install Blender 5.1.1 or set BLENDER_EXECUTABLE.",
                code="BLENDER_NOT_INSTALLED",
                recoverable=False,
            )

        if self.core.config.environment == "kaggle":
            headless = True

        bridge_script = self.core.config.path("repo_root") / "blender" / "communication" / "bridge_server.py"
        cmd = [detect["executable"]]
        if headless:
            cmd.append("--background")
        cmd.extend(["--python", str(bridge_script)])

        env = os.environ.copy()
        env["RED_AI_BLENDER_HOST"] = "127.0.0.1"
        env["RED_AI_BLENDER_PORT"] = str(self.port)
        env.pop("RED_AI_BLENDER_TOKEN", None)

        self._process = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        deadline = time.time() + wait_sec
        while time.time() < deadline:
            if self.client.ping(connect_timeout=1.0):
                return {"launched": True, "pid": self._process.pid, "status": self.status()}
            if self._process.poll() is not None:
                break
            time.sleep(0.5)

        raise BlenderConnectionError(
            "Launched Blender process, but bridge server did not respond within timeout.",
            code="BLENDER_LAUNCH_TIMEOUT",
            recoverable=True,
        )

    def disconnect(self) -> None:
        if self._process is not None and self._process.poll() is None:
            self._process.terminate()
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
        self._process = None

    def ensure_bridge(self, wait_sec: float = 30.0, headless: Optional[bool] = None) -> Dict[str, Any]:
        """Return a connected bridge status, launching Blender headless first when needed.

        Raises BlenderConnectionError with a clear code when Blender is not installed
        or the bridge cannot be reached after launch.
        """
        if self.client.ping(connect_timeout=1.5):
            return self.status()
        detect = self.detect_blender()
        if not detect["detected"]:
            raise BlenderConnectionError(
                "Blender executable not found on this machine. Install Blender 5.1.1 or set BLENDER_EXECUTABLE.",
                code="BLENDER_NOT_INSTALLED",
                recoverable=False,
            )
        with self._launch_lock:
            if self.client.ping(connect_timeout=1.0):
                return self.status()
            use_headless = True if headless is None else bool(headless)
            if self.core.config.environment == "kaggle":
                use_headless = True
            self.launch_blender(headless=use_headless, wait_sec=wait_sec)
        return self.status()

    def health_check(self, launch_if_needed: bool = True) -> Dict[str, Any]:
        """Bridge health check: connection, version and a lightweight ping round trip."""
        detect = self.detect_blender()
        connected = self.client.ping(connect_timeout=1.5) is not None
        if not connected and launch_if_needed and detect["detected"]:
            try:
                self.ensure_bridge()
                connected = True
            except Exception as exc:
                return {
                    "ok": False,
                    "connected": False,
                    "blender_detected": detect["detected"],
                    "executable": detect["executable"],
                    "version": detect["version"],
                    "error": f"{type(exc).__name__}: {exc}",
                }
        return {
            "ok": bool(connected),
            "connected": bool(connected),
            "blender_detected": detect["detected"],
            "executable": detect["executable"],
            "version": detect["version"],
            "host": self.host,
            "port": self.port,
            "error": None if connected else "Blender bridge is not reachable.",
        }

    def process_mesh_in_blender(
        self,
        mesh_path: Path | str,
        output_dir: Optional[Path | str] = None,
        material_preset: str = "metal",
        export_formats: Optional[List[str]] = None,
        render_preview: bool = True,
        light_rig: str = "studio_3point",
        auto_smooth_deg: float = 35.0,
        resolution: int = 640,
        image_path: Optional[Path | str] = None,
        bake_types: Optional[List[str]] = None,
        texture_resolution: int = 1024,
    ) -> Dict[str, Any]:
        """Automated Blender processing with accurate completed/skipped/failed reporting.

        Steps: import -> cleanup + normals -> UV unwrap -> material (image texture from a
        reference image when supplied, otherwise a PBR preset) -> optional texture bake ->
        verified exports (GLB/FBX/OBJ/STL) -> camera/lighting/preview render.
        """
        from core.presets import blender_material_preset
        from engines.geometry.processor import validate_export_file

        src = Path(mesh_path).expanduser().resolve()
        if not src.is_file():
            raise FileNotFoundError(f"Mesh not found: {src}")
        out_dir = Path(output_dir) if output_dir else self.core.config.path("exports_dir") / "Blender"
        out_dir.mkdir(parents=True, exist_ok=True)
        formats = [str(f).lower().lstrip(".") for f in (export_formats or ["glb"])]
        for fmt in formats:
            if fmt not in {"glb", "fbx", "obj", "stl"}:
                raise ValueError(f"Unsupported Blender export format '{fmt}'. Use glb, fbx, obj or stl.")
        preset = blender_material_preset(material_preset)
        reference_image = Path(image_path).expanduser().resolve() if image_path else None
        if reference_image is not None and not reference_image.is_file():
            raise FileNotFoundError(
                f"Reference image not found: {reference_image}. "
                "Provide an existing PNG, JPG, JPEG, or WEBP image."
            )
        started = time.perf_counter()
        bridge = self.ensure_bridge()
        steps: List[Dict[str, Any]] = []

        def _step(action: str, params: Dict[str, Any], required: bool = False) -> Optional[Dict[str, Any]]:
            try:
                res = self.execute_operation({"action": action, "params": params})
                status = evaluate_blender_result(res, action)
                if status == OpStatus.FAILED:
                    detail = (res or {}).get("error") or (res or {}).get("message") or "Blender returned an unsuccessful result."
                    raise BlenderConnectionError(
                        f"{action} failed: {detail}",
                        code="BLENDER_EXECUTION_ERROR",
                        recoverable=True,
                    )
                if status == OpStatus.NOT_EXECUTED:
                    raise BlenderConnectionError(
                        f"{action} returned no verifiable execution result.",
                        code="BLENDER_EMPTY_RESULT",
                        recoverable=True,
                    )
                steps.append({"action": action, "status": status})
                return res if status == OpStatus.COMPLETED else None
            except Exception as exc:
                steps.append({"action": action, "status": "failed", "error": str(exc)})
                if required:
                    raise
                return None

        imported = _step("import_asset", {"filepath": str(src)}, required=True)
        obj_name = (imported or {}).get("active_mesh")
        if not obj_name:
            raise BlenderConnectionError(
                "Blender imported the mesh but did not report a mesh object.",
                code="BLENDER_PROCESS_FAILED",
                recoverable=True,
            )
        _step("cleanup_mesh", {"object_name": obj_name, "auto_smooth_deg": float(auto_smooth_deg)})
        _step("unwrap_uvs", {"object_name": obj_name, "mode": "smart_project"})

        material_name = None
        texturing_mode = None
        if reference_image is not None:
            textured = _step(
                "apply_image_texture",
                {
                    "object_name": obj_name,
                    "material_name": f"RED_AI_{obj_name}_Image",
                    "image": str(reference_image),
                },
            )
            if textured:
                material_name = textured.get("material_name")
                texturing_mode = "reference_image"
        if not material_name:
            if reference_image is not None:
                steps.append({"action": "apply_image_texture", "status": "skipped", "reason": "reference image texturing failed; using PBR preset"})
            mat = _step("create_pbr_material", {"name": f"RED_AI_{obj_name}_Mat", "preset": preset}, required=True)
            material_name = (mat or {}).get("material_name")
            texturing_mode = f"pbr_preset:{preset}"
        if material_name:
            _step("assign_material", {"object_name": obj_name, "material_name": material_name})

        bake_dir = None
        if bake_types:
            bake_dir = out_dir / f"{src.stem}_baked"
            _step(
                "bake_textures",
                {
                    "target": obj_name,
                    "output_dir": str(bake_dir),
                    "bake_types": [str(t).upper() for t in bake_types],
                    "resolution": int(texture_resolution),
                },
            )
        else:
            steps.append({"action": "bake_textures", "status": "skipped", "reason": "not requested"})

        exports: List[Dict[str, Any]] = []
        export_failures: List[Dict[str, Any]] = []
        for fmt in formats:
            target = out_dir / f"{src.stem}_blender.{fmt}"
            exported = _step("export_asset", {"filepath": str(target), "format": fmt, "object_name": obj_name})
            if not exported:
                export_failures.append({"format": fmt, "error": next((s.get("error") for s in steps if s["action"] == "export_asset" and s["status"] == "failed"), "export failed")})
                continue
            exported_path = Path(exported.get("filepath") or target)
            validation = validate_export_file(exported_path)
            if not validation["valid"]:
                steps.append({"action": f"export_asset:{fmt}", "status": "failed", "error": validation["reason"]})
                export_failures.append({"format": fmt, "error": validation["reason"]})
                continue
            exports.append({
                "format": fmt,
                "path": str(exported_path),
                "size_bytes": exported_path.stat().st_size,
                "validation": validation,
            })

        preview_path = None
        if render_preview:
            _step("setup_camera", {})
            _step("setup_lighting", {"rig": light_rig})
            preview_target = out_dir / f"{src.stem}_preview.png"
            rendered = _step(
                "render_preview",
                {"filepath": str(preview_target), "resolution": int(resolution)},
            )
            if rendered and preview_target.is_file() and preview_target.stat().st_size > 0:
                preview_path = str(preview_target)
        else:
            steps.append({"action": "render_preview", "status": "skipped", "reason": "not requested"})
        if reference_image is None:
            steps.append({"action": "apply_image_texture", "status": "skipped", "reason": "no reference image supplied"})

        duration = round(time.perf_counter() - started, 2)
        statuses = [s["status"] for s in steps]
        ok = bool(exports) and not export_failures and "failed" not in statuses
        result = {
            "ok": ok,
            "executed_live": True,
            "object_name": obj_name,
            "material_name": material_name,
            "material_preset": preset,
            "texturing_mode": texturing_mode,
            "reference_image": str(reference_image) if reference_image else None,
            "exports": exports,
            "export_failures": export_failures,
            "baked_maps_dir": str(bake_dir) if bake_dir and bake_dir.is_dir() else None,
            "preview_path": preview_path,
            "steps": steps,
            "duration_sec": duration,
            "bridge": bridge,
        }
        try:
            from core.performance import record_performance
            record_performance(
                self.core,
                "blender",
                {
                    "duration_sec": duration,
                    "output": {
                        "object": obj_name,
                        "exports": [e["format"] for e in exports],
                        "preview": bool(preview_path),
                    },
                },
            )
        except Exception:
            pass
        return result

    def animate_object(
        self,
        object_name: str,
        keyframes: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Create generic object transform keyframes (not a character animation workflow)."""
        return self.execute_operation({
            "action": "animate_object",
            "params": {"object_name": object_name, "keyframes": keyframes},
        })

    def execute_operation(
        self,
        op: Dict[str, Any],
        confirm_destructive: bool = False,
        auto_recover: bool = True,
    ) -> Dict[str, Any]:
        allowed_roots = [
            self.core.config.path("workspace"),
            self.core.config.path("exports_dir"),
            self.core.config.path("output_dir"),
        ]
        validated = validate_blender_operation(op, allowed_roots=allowed_roots, confirm_destructive=confirm_destructive)
        self._counter += 1
        rec = BlenderCommandRecord(
            command_id=f"bl_{self._counter:05d}",
            action=validated["action"],
            params=validated["params"],
        )

        payload = {
            "action": validated["action"],
            "params": validated["params"],
            "confirmed": bool(confirm_destructive or not validated["destructive"]),
        }

        try:
            resp = self.client.send(payload, connect_timeout=self.connect_timeout)
        except BlenderConnectionError as exc:
            if auto_recover and self.detect_blender()["detected"]:
                log.warning("Blender bridge unreachable (%s); attempting launch recovery.", exc)
                self.launch_blender(headless=bool(self.core.config.get("blender.auto_launch_headless", False)))
                resp = self.client.send(payload, connect_timeout=self.connect_timeout)
            else:
                rec.status = "failed"
                rec.error = str(exc)
                self._history.append(rec)
                raise

        if not resp.get("ok"):
            rec.status = "failed"
            rec.error = str(resp.get("error", "Unknown Blender error"))
            self._history.append(rec)
            raise BlenderConnectionError(rec.error, code="BLENDER_EXECUTION_ERROR", recoverable=True)

        verification_error = self._verify_operation_output(validated["action"], validated["params"], resp)
        if verification_error:
            rec.status = "failed"
            rec.error = verification_error
            self._history.append(rec)
            raise BlenderConnectionError(verification_error, code="BLENDER_OUTPUT_INVALID", recoverable=True)

        rec.status = "executed"
        rec.result = resp
        self._history.append(rec)
        if resp.get("object_name"):
            self.core.understanding.context.active_blender_object = resp["object_name"]
        self.core.logs.record_event("blender", validated["action"], "ok", resp)
        return resp

    @staticmethod
    def _verify_operation_output(action: str, params: Dict[str, Any], resp: Dict[str, Any]) -> Optional[str]:
        """Reject a successful response when the operation produced no valid output."""
        from engines.geometry.processor import validate_export_file

        if action == "export_asset":
            filepath = Path(str(resp.get("filepath") or params.get("filepath") or ""))
            if params.get("return_base64"):
                if not resp.get("file_data_base64"):
                    return "export_asset reported success but returned no file data."
            elif not filepath.is_file() or filepath.stat().st_size <= 0:
                return f"export_asset reported success but no file exists at {filepath}."
            validation = validate_export_file(filepath)
            if not validation["valid"]:
                return f"export_asset produced an invalid {params.get('format', '')} file: {validation['reason']}"
        elif action == "render_preview":
            filepath = Path(str(resp.get("filepath") or params.get("filepath") or ""))
            if not filepath.is_file() or filepath.stat().st_size <= 0:
                return f"render_preview reported success but no image exists at {filepath}."
        elif action == "bake_textures":
            out_dir = Path(str(params.get("output_dir") or ""))
            if not out_dir.is_dir() or not any(out_dir.iterdir()):
                return f"bake_textures reported success but no baked files were written to {out_dir}."
        elif action == "import_asset":
            if not resp.get("imported_objects") and not resp.get("active_mesh"):
                return "import_asset reported success but no objects were imported."
        return None

    def remap_cross_machine_operations(
        self,
        operations: List[Dict[str, Any]],
        local_mesh_path: Optional[Path | str] = None,
    ) -> List[Dict[str, Any]]:
        """Resolve paths in saved Blender operation bundles against the active RED AI runtime."""
        allowed_roots = [
            self.core.config.path("workspace").resolve(),
            self.core.config.path("exports_dir").resolve(),
            self.core.config.path("output_dir").resolve(),
        ]
        fallback_mesh = str(local_mesh_path or self.core.understanding.context.active_mesh_path or "").strip() or None
        local_export_dir = self.core.config.path("exports_dir") / "Blender"
        local_export_dir.mkdir(parents=True, exist_ok=True)

        remapped: List[Dict[str, Any]] = []
        for raw_op in operations:
            op = {"action": raw_op.get("action"), "params": dict(raw_op.get("params") or {})}
            if raw_op.get("confirmed"):
                op["confirmed"] = True
            action = op["action"]
            params = op["params"]

            if action == "import_asset":
                raw_fp = str(params.get("filepath", "") or "")
                cand = Path(raw_fp) if raw_fp else None
                is_local_allowed = bool(
                    cand
                    and cand.is_file()
                    and any(
                        str(cand.resolve()).startswith(str(r))
                        for r in allowed_roots
                    )
                )
                if not is_local_allowed:
                    fname = Path(raw_fp.replace("\\", "/")).name if raw_fp else ""
                    searched = None
                    if fname:
                        for search_dir in (
                            self.core.config.path("assets_dir") / "uploads",
                            self.core.config.path("exports_dir"),
                            self.core.config.path("output_dir"),
                        ):
                            hit = search_dir / fname
                            if hit.is_file():
                                searched = str(hit)
                                break
                    resolved_fp = searched or fallback_mesh
                    if not resolved_fp:
                        raise BlenderConnectionError(
                            f"Imported bundle references '{raw_fp}' which is missing in this Kaggle runtime; select a generated or uploaded model in RED AI first.",
                            code="LOCAL_MESH_MISSING",
                            recoverable=True,
                        )
                    params["filepath"] = str(Path(resolved_fp).resolve())

            elif action == "export_asset":
                raw_out = str(params.get("filepath", "") or "")
                fmt = str(params.get("format") or Path(raw_out.replace("\\", "/")).suffix.lstrip(".") or "fbx").lower()
                stem = Path(raw_out.replace("\\", "/")).stem or "RED_AI_Asset"
                safe_stem = self.core.files.sanitize_filename(stem, fallback="RED_AI_Asset")
                params["format"] = fmt
                params["filepath"] = str((local_export_dir / f"{safe_stem}.{fmt}").resolve())

            elif action == "bake_textures":
                bake_dir = self.core.config.path("exports_dir") / "Baked"
                bake_dir.mkdir(parents=True, exist_ok=True)
                params["output_dir"] = str(bake_dir.resolve())

            elif action == "render_preview":
                render_dir = self.core.config.path("exports_dir") / "Renders"
                render_dir.mkdir(parents=True, exist_ok=True)
                fname = Path(str(params.get("filepath", "") or "preview.png").replace("\\", "/")).name or "preview.png"
                params["filepath"] = str((render_dir / fname).resolve())

            remapped.append(op)
        return remapped

    def execute_batch(
        self,
        operations: List[Dict[str, Any]],
        confirm_destructive: bool = False,
        save_bundle_if_offline: bool = True,
        local_mesh_path: Optional[Path | str] = None,
    ) -> Dict[str, Any]:
        remapped_ops = self.remap_cross_machine_operations(operations, local_mesh_path=local_mesh_path)
        ping = self.client.ping(connect_timeout=1.5)
        if ping is None and not self.detect_blender()["detected"]:
            bundle_path = None
            if save_bundle_if_offline:
                bundle_path = self.core.blender_intelligence.save_instruction_bundle({"operations": remapped_ops})
            return {
                "executed_live": False,
                "reason": "Blender 5.1 bridge is not reachable and Blender is not installed in this runtime.",
                "operation_count": len(remapped_ops),
                "bundle_path": str(bundle_path) if bundle_path else None,
                "operations": remapped_ops,
            }

        results = []
        for op in remapped_ops:
            results.append(self.execute_operation(op, confirm_destructive=confirm_destructive))
        return {
            "executed_live": True,
            "runtime": "kaggle_local" if self.core.config.environment == "kaggle" else "local",
            "operation_count": len(results),
            "results": results,
        }

    def execute_plan(
        self,
        task_plan: Any,
        context: Any = None,
        *,
        confirm_destructive: bool = False,
        save_bundle_if_offline: bool = True,
        local_mesh_path: Optional[Path | str] = None,
    ) -> Dict[str, Any]:
        """Execute a Stage-9 TaskPlan step-by-step with verification and bounded self-correction."""
        from blender.operations.planner import ConversationContextManager, ExecutionFeedbackEngine

        ctx = context if context is not None else getattr(getattr(self.core, "blender_intelligence", None), "context", None)
        if ctx is None:
            ctx = ConversationContextManager()

        res = ExecutionFeedbackEngine.execute(
            task_plan,
            self,
            ctx,
            confirm_destructive=confirm_destructive,
            local_mesh_path=local_mesh_path,
        )
        if not res.get("executed_live") and res.get("status") == "offline_planned" and save_bundle_if_offline and getattr(task_plan, "operations", None):
            bundle_path = self.core.blender_intelligence.save_instruction_bundle(task_plan.to_dict())
            res["bundle_path"] = str(bundle_path)
        return res

    def inspect_scene(self) -> Dict[str, Any]:
        return self.execute_operation({"action": "inspect_scene", "params": {}})
