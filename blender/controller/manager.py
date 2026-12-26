"""Stage 9: Blender 5.1 Controller — detection, connection, command queue, execution, recovery."""
from __future__ import annotations

from collections import deque
import base64
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import platform
import shutil
import subprocess
import time
from typing import Any, Deque, Dict, List, Optional

from blender.communication.client import BlenderSocketClient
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
        # Environment overrides let a Kaggle runtime connect to a private
        # VPN/tunnel address without editing tracked project configuration.
        self.host = str(os.environ.get("RED_AI_BLENDER_HOST") or core.config.get("blender.host", "127.0.0.1"))
        self.port = int(os.environ.get("RED_AI_BLENDER_PORT") or core.config.get("blender.port", 9876))
        self.connect_timeout = float(os.environ.get("RED_AI_BLENDER_CONNECT_TIMEOUT") or core.config.get("blender.connect_timeout_sec", 5.0))
        self.command_timeout = float(os.environ.get("RED_AI_BLENDER_COMMAND_TIMEOUT") or core.config.get("blender.command_timeout_sec", 120.0))
        self.token = os.environ.get("RED_AI_BLENDER_TOKEN", "")
        self.client = BlenderSocketClient(self.host, self.port, timeout=self.command_timeout, token=self.token)
        self._process: Optional[subprocess.Popen] = None
        self._history: Deque[BlenderCommandRecord] = deque(maxlen=200)
        self._counter = 0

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

        bridge_script = self.core.config.path("repo_root") / "blender" / "communication" / "bridge_server.py"
        cmd = [detect["executable"]]
        if headless:
            cmd.append("--background")
        cmd.extend(["--python", str(bridge_script)])

        env = os.environ.copy()
        env["RED_AI_BLENDER_HOST"] = self.host
        env["RED_AI_BLENDER_PORT"] = str(self.port)
        if self.token:
            env["RED_AI_BLENDER_TOKEN"] = self.token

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

        rec.status = "executed"
        rec.result = resp
        self._history.append(rec)
        if resp.get("object_name"):
            self.core.understanding.context.active_blender_object = resp["object_name"]
        self.core.logs.record_event("blender", validated["action"], "ok", resp)
        return resp

    def remap_cross_machine_operations(
        self,
        operations: List[Dict[str, Any]],
        local_mesh_path: Optional[Path | str] = None,
    ) -> List[Dict[str, Any]]:
        """Remap Kaggle/remote Linux paths inside downloaded blender_ops_bundle.json to local PC paths."""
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
                            f"Imported bundle references '{raw_fp}' which is missing on this PC; upload/select your local .glb first.",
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
        remote_transport = bool(os.environ.get("RED_AI_BLENDER_SOCKS5")) or self.host not in {"127.0.0.1", "localhost", "::1"}
        if remote_transport:
            # Remote Blender has a different filesystem. Transfer the selected
            # model and retrieve exports instead of sending Kaggle file paths.
            mesh_path = Path(str(local_mesh_path or self.core.understanding.context.active_mesh_path or ""))
            if mesh_path.is_file() and not any(op.get("action") == "import_asset" for op in remapped_ops):
                remapped_ops.insert(0, {
                    "action": "import_asset",
                    "params": {"filepath": str(mesh_path.resolve())},
                })
        for op in remapped_ops:
            action = op.get("action")
            params = dict(op.get("params") or {})
            if remote_transport and action == "import_asset":
                validated = validate_blender_operation(
                    {"action": action, "params": params},
                    allowed_roots=[
                        self.core.config.path("workspace"),
                        self.core.config.path("exports_dir"),
                        self.core.config.path("output_dir"),
                    ],
                    confirm_destructive=confirm_destructive,
                )
                source = Path(str(validated["params"].get("filepath") or ""))
                if not source.is_file():
                    raise BlenderConnectionError(
                        f"Cannot transfer mesh to remote Blender; local file is missing: {source}",
                        code="REMOTE_BLENDER_ASSET_MISSING",
                        recoverable=True,
                    )
                if source.stat().st_size > 42 * 1024 * 1024:
                    raise BlenderConnectionError(
                        "Mesh exceeds the 42 MiB remote Blender transfer limit.",
                        code="REMOTE_BLENDER_ASSET_TOO_LARGE",
                        recoverable=True,
                    )
                resp = self.client.send({
                    "action": "import_asset",
                    "params": {
                        "filename": source.name,
                        "file_data_base64": base64.b64encode(source.read_bytes()).decode("ascii"),
                    },
                    "confirmed": True,
                }, connect_timeout=self.connect_timeout)
                if not resp.get("ok"):
                    raise BlenderConnectionError(str(resp.get("error") or "Remote Blender import failed."), code="REMOTE_BLENDER_IMPORT_FAILED", recoverable=True)
                results.append(resp)
                continue
            if remote_transport and action == "export_asset":
                validated = validate_blender_operation(
                    {"action": action, "params": params},
                    allowed_roots=[
                        self.core.config.path("workspace"),
                        self.core.config.path("exports_dir"),
                        self.core.config.path("output_dir"),
                    ],
                    confirm_destructive=confirm_destructive,
                )
                local_target = Path(str(params.get("filepath") or "RED_AI_Asset.glb"))
                remote_params = dict(validated["params"])
                remote_params["filepath"] = local_target.name
                remote_params["return_base64"] = True
                resp = self.client.send(
                    {"action": action, "params": remote_params, "confirmed": True},
                    connect_timeout=self.command_timeout,
                )
                if not resp.get("ok") or not resp.get("file_data_base64"):
                    raise BlenderConnectionError(str(resp.get("error") or "Remote Blender export transfer failed."), code="REMOTE_BLENDER_EXPORT_FAILED", recoverable=True)
                local_target.parent.mkdir(parents=True, exist_ok=True)
                local_target.write_bytes(base64.b64decode(resp["file_data_base64"], validate=True))
                resp["filepath"] = str(local_target)
                resp["transferred_to_redai"] = True
                results.append(resp)
                continue
            results.append(self.execute_operation(op, confirm_destructive=confirm_destructive))
        return {
            "executed_live": True,
            "remote_transport": remote_transport,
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
