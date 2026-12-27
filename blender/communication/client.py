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

    def ping(self, connect_timeout: float = 2.0) -> Optional[Dict[str, Any]]:
        try:
            resp = self.send({"action": "ping", "params": {}}, connect_timeout=connect_timeout)
            return resp if resp.get("ok") else None
        except BlenderConnectionError:
            return None
