"""TCP JSON client communicating between RED AI CORE and the Blender 5.1 bridge server."""
from __future__ import annotations

import json
import socket
from typing import Any, Dict, Optional

from core.exceptions import BlenderConnectionError


class BlenderSocketClient:
    """Thread-safe newline-delimited JSON TCP client for Blender bridge communication."""

    def __init__(self, host: str = "127.0.0.1", port: int = 9876, timeout: float = 120.0, token: str = ""):
        self.host = host
        self.port = int(port)
        self.timeout = float(timeout)
        self.token = token

    def send(self, payload: Dict[str, Any], connect_timeout: float = 5.0) -> Dict[str, Any]:
        req = dict(payload)
        if self.token:
            req["token"] = self.token
        encoded = (json.dumps(req) + "\n").encode("utf-8")

        try:
            with socket.create_connection((self.host, self.port), timeout=connect_timeout) as sock:
                sock.settimeout(self.timeout)
                sock.sendall(encoded)
                chunks = []
                while True:
                    data = sock.recv(65536)
                    if not data:
                        break
                    chunks.append(data)
                    if b"\n" in data:
                        break
        except OSError as exc:
            raise BlenderConnectionError(
                f"Cannot reach Blender bridge at {self.host}:{self.port} ({exc}).",
                code="BLENDER_UNREACHABLE",
                recoverable=True,
            ) from exc

        raw = b"".join(chunks).decode("utf-8").strip()
        if not raw:
            raise BlenderConnectionError("Empty response from Blender bridge.", code="BLENDER_EMPTY_RESPONSE", recoverable=True)
        try:
            return json.loads(raw)
        except json.JSONDecodeError as exc:
            raise BlenderConnectionError(
                f"Malformed JSON response from Blender bridge: {exc}",
                code="BLENDER_BAD_RESPONSE",
            ) from exc

    def bake_export_character_animation(
        self,
        *,
        target: str,
        tracks: Dict[str, Any],
        filepath: str,
        fps: int = 30,
        frame_start: int = 1,
        format: str = "glb",
        action_name: str = "RED_AI_Retargeted",
        connect_timeout: float = 5.0,
    ) -> Dict[str, Any]:
        """Bake RED AI bone tracks onto a named Blender armature and export its skinned meshes.

        Track samples use RED AI's seven-value layout: [tx, ty, tz, qx, qy, qz, qw].
        The Blender bridge converts quaternion ordering to Blender's WXYZ convention.
        """
        if not isinstance(target, str) or not target.strip():
            raise ValueError("A non-empty Blender armature object name is required.")
        if not isinstance(tracks, dict) or not tracks:
            raise ValueError("At least one bone animation track is required.")
        if not isinstance(filepath, str) or not filepath.strip():
            raise ValueError("An output filepath is required.")
        if isinstance(fps, bool) or not 1 <= int(fps) <= 120:
            raise ValueError("FPS must be an integer from 1 to 120.")
        if isinstance(frame_start, bool) or int(frame_start) < 1:
            raise ValueError("Frame start must be a positive integer.")
        export_format = str(format).lower()
        if export_format not in {"glb", "fbx"}:
            raise ValueError("Character animation export format must be GLB or FBX.")
        params = {
            "target": target.strip(),
            "tracks": tracks,
            "filepath": filepath,
            "fps": int(fps),
            "frame_start": int(frame_start),
            "format": export_format,
            "action_name": str(action_name or "RED_AI_Retargeted")[:64],
        }
        response = self.send(
            {"action": "bake_export_character_animation", "params": params},
            connect_timeout=connect_timeout,
        )
        if not response.get("ok"):
            raise BlenderConnectionError(
                str(response.get("error") or "Blender character animation export failed."),
                code="BLENDER_CHARACTER_ANIMATION_EXPORT_FAILED",
                recoverable=True,
            )
        return response

    def ping(self, connect_timeout: float = 2.0) -> Optional[Dict[str, Any]]:
        try:
            resp = self.send({"action": "ping", "params": {}}, connect_timeout=connect_timeout)
            return resp if resp.get("ok") else None
        except BlenderConnectionError:
            return None
