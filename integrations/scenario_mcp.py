"""Optional Scenario MCP Streamable HTTP client.

Scenario is an optional integration. It is never required for Hunyuan3D or
Blender operation, and its tool names/schemas are discovered at runtime.
"""
from __future__ import annotations

import itertools
import json
import os
from typing import Any, Dict, Iterable, Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class ScenarioMCPError(RuntimeError):
    """Raised for Scenario MCP transport, protocol, or tool errors."""


class ScenarioMCPClient:
    """Small MCP Streamable HTTP client with runtime tool discovery."""

    def __init__(
        self,
        endpoint: Optional[str] = None,
        timeout: float = 30.0,
        protocol_version: str = "2024-11-05",
    ) -> None:
        self.endpoint = (endpoint or os.environ.get("RED_AI_SCENARIO_MCP_URL", "")).strip()
        self.timeout = max(1.0, float(timeout))
        self.protocol_version = protocol_version
        self.session_id: Optional[str] = None
        self.server_info: Dict[str, Any] = {}
        self._initialized = False
        self._tools: Dict[str, Dict[str, Any]] = {}
        self._ids = itertools.count(1)

    @property
    def configured(self) -> bool:
        return bool(self.endpoint)

    def _decode_response(self, body: bytes, content_type: str) -> Any:
        if not body:
            return None
        text = body.decode("utf-8", errors="replace")
        if "text/event-stream" not in content_type.lower():
            try:
                return json.loads(text)
            except json.JSONDecodeError as exc:
                raise ScenarioMCPError("Scenario MCP returned invalid JSON.") from exc
        messages = []
        data_lines = []
        for line in text.splitlines() + [""]:
            if line.startswith("data:"):
                data_lines.append(line[5:].strip())
            elif not line and data_lines:
                data = "\n".join(data_lines)
                data_lines = []
                if data and data != "[DONE]":
                    try:
                        messages.append(json.loads(data))
                    except json.JSONDecodeError as exc:
                        raise ScenarioMCPError("Scenario MCP returned malformed SSE JSON.") from exc
        return messages[-1] if messages else None

    def _post(self, payload: Dict[str, Any], *, notification: bool = False) -> Any:
        if not self.configured:
            raise ScenarioMCPError(
                "Scenario is not configured. Set RED_AI_SCENARIO_MCP_URL to a reachable MCP endpoint."
            )
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        request = Request(
            self.endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                session = response.headers.get("Mcp-Session-Id")
                if session:
                    self.session_id = session
                content_type = response.headers.get("Content-Type", "")
                return self._decode_response(response.read(), content_type)
        except HTTPError as exc:
            detail = exc.read(4096).decode("utf-8", errors="replace")
            raise ScenarioMCPError(f"Scenario MCP HTTP {exc.code}: {detail}") from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise ScenarioMCPError(f"Scenario MCP endpoint is unreachable: {exc}") from exc

    def initialize(self) -> Dict[str, Any]:
        if self._initialized:
            return dict(self.server_info)
        response = self._post({
            "jsonrpc": "2.0",
            "id": next(self._ids),
            "method": "initialize",
            "params": {
                "protocolVersion": self.protocol_version,
                "capabilities": {},
                "clientInfo": {"name": "REDAI", "version": "1.0"},
            },
        })
        if not isinstance(response, dict):
            raise ScenarioMCPError("Scenario MCP initialize returned no JSON-RPC result.")
        if response.get("error"):
            raise ScenarioMCPError(f"Scenario MCP initialize failed: {response['error']}")
        result = response.get("result")
        if not isinstance(result, dict):
            raise ScenarioMCPError("Scenario MCP initialize response is missing result.")
        self.server_info = result
        self._post({
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
            "params": {},
        }, notification=True)
        self._initialized = True
        return dict(result)

    def list_tools(self, *, full: bool = False) -> list[Dict[str, Any]]:
        self.initialize()
        endpoint = self.endpoint
        if full:
            separator = "&" if "?" in endpoint else "?"
            endpoint = endpoint + separator + "toolsets=full"
            original = self.endpoint
            self.endpoint = endpoint
            try:
                response = self._post({
                    "jsonrpc": "2.0", "id": next(self._ids),
                    "method": "tools/list", "params": {},
                })
            finally:
                self.endpoint = original
        else:
            response = self._post({
                "jsonrpc": "2.0", "id": next(self._ids),
                "method": "tools/list", "params": {},
            })
        if not isinstance(response, dict) or response.get("error"):
            raise ScenarioMCPError(f"Scenario tools/list failed: {response}")
        tools = (response.get("result") or {}).get("tools")
        if not isinstance(tools, list):
            raise ScenarioMCPError("Scenario tools/list returned no tools array.")
        self._tools = {
            str(tool.get("name")): tool for tool in tools
            if isinstance(tool, dict) and tool.get("name")
        }
        return list(self._tools.values())

    def call_tool(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        if not self._initialized:
            self.initialize()
        if not self._tools:
            self.list_tools()
        tool = self._tools.get(name)
        if tool is None:
            raise ScenarioMCPError(f"Scenario tool '{name}' was not discovered from the server.")
        args = arguments or {}
        if not isinstance(args, dict):
            raise ScenarioMCPError("Scenario tool arguments must be a dictionary.")
        schema = tool.get("inputSchema") or {}
        required: Iterable[str] = schema.get("required") or []
        missing = [key for key in required if key not in args]
        if missing:
            raise ScenarioMCPError(
                f"Scenario tool '{name}' is missing required argument(s): {', '.join(missing)}."
            )
        response = self._post({
            "jsonrpc": "2.0",
            "id": next(self._ids),
            "method": "tools/call",
            "params": {"name": name, "arguments": args},
        })
        if not isinstance(response, dict) or response.get("error"):
            raise ScenarioMCPError(f"Scenario tool '{name}' failed: {response}")
        result = response.get("result")
        if not isinstance(result, dict):
            raise ScenarioMCPError(f"Scenario tool '{name}' returned an invalid result.")
        if result.get("isError"):
            content = result.get("content") or []
            detail = " ".join(
                str(item.get("text", "")) for item in content
                if isinstance(item, dict) and item.get("type") == "text"
            )
            raise ScenarioMCPError(f"Scenario tool '{name}' returned an error: {detail}")
        return result

    def health_check(self) -> bool:
        try:
            return bool(self.list_tools())
        except ScenarioMCPError:
            return False
