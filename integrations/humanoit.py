"""Safe, optional integration with the Humanoit character editor.

RED AI never clones Humanoit, installs its dependencies, or downloads character
packs automatically. The user supplies an existing checkout and starts the
editor explicitly. Exported GLB files are imported byte-for-byte into the asset
library after validating the GLB 2.0 container and JSON metadata.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
from typing import Any, Dict, Optional
from urllib.parse import urlsplit


DEFAULT_EDITOR_URL = "http://127.0.0.1:5848/editor"
DEFAULT_PORT = 5848
MAX_GLTF_JSON_CHUNK = 64 * 1024 * 1024


def _node_version(node: Optional[str]) -> tuple[Optional[tuple[int, int, int]], Optional[str]]:
    if not node:
        return None, None
    try:
        result = subprocess.run(
            [node, "--version"], capture_output=True, text=True, timeout=5, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None, None
    value = (result.stdout or result.stderr).strip().lstrip("v")
    try:
        parts = value.split(".")
        version = (int(parts[0]), int(parts[1]), int(parts[2].split("-")[0].split("+")[0]))
        return version, value
    except (ValueError, IndexError):
        return None, value or None


def inspect_humanoit(config) -> Dict[str, Any]:
    """Return local, read-only integration status; never starts or installs anything."""
    root_value = str(config.get("humanoit.repository_path", "") or os.environ.get("RED_AI_HUMANOIT_ROOT", "")).strip()
    root = Path(root_value).expanduser().resolve() if root_value else None
    url = str(config.get("humanoit.editor_url", DEFAULT_EDITOR_URL) or DEFAULT_EDITOR_URL).strip()
    port = int(config.get("humanoit.port", DEFAULT_PORT) or DEFAULT_PORT)
    node = shutil.which("node")
    npm = shutil.which("npm")
    version, version_text = _node_version(node)
    package_file = root / "package.json" if root else None
    package_ok = bool(package_file and package_file.is_file())
    dev_script = False
    if package_ok:
        try:
            package = json.loads(package_file.read_text(encoding="utf-8"))
            dev_script = isinstance(package.get("scripts"), dict) and bool(package["scripts"].get("dev"))
        except (OSError, json.JSONDecodeError):
            dev_script = False
    node_ok = bool(version and version >= (22, 12, 0))
    is_kaggle = str(getattr(config, "environment", "local")).lower() == "kaggle"
    return {
        "enabled": bool(config.get("humanoit.enabled", True)),
        "root": str(root) if root else "",
        "repository_exists": bool(root and root.is_dir()),
        "package_json_exists": package_ok,
        "dev_script_exists": dev_script,
        "node_path": node or "",
        "npm_path": npm or "",
        "node_version": version_text or "Not found",
        "node_supported": node_ok,
        "environment": "Kaggle" if is_kaggle else "Local workstation",
        "can_launch": bool(not is_kaggle and root and root.is_dir() and package_ok and dev_script and npm and node_ok),
        "editor_url": url,
        "port": port,
    }


def configure_humanoit(config, repository_path: str, editor_url: str) -> Dict[str, Any]:
    """Persist an existing checkout path and browser URL; no network access occurs."""
    raw_path = (repository_path or "").strip()
    raw_url = (editor_url or DEFAULT_EDITOR_URL).strip()
    parsed = urlsplit(raw_url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password:
        raise ValueError("Humanoit editor URL must be a valid HTTP or HTTPS URL without embedded credentials.")
    if raw_path:
        config.set("humanoit.repository_path", str(Path(raw_path).expanduser().resolve()))
    else:
        config.set("humanoit.repository_path", "")
    config.set("humanoit.editor_url", raw_url)
    config.save_user_config()
    return inspect_humanoit(config)


def launch_humanoit(config) -> Dict[str, Any]:
    """Start an already-installed local Humanoit checkout; never clone or install it."""
    status = inspect_humanoit(config)
    if status["environment"] == "Kaggle":
        from urllib.parse import urlsplit
        parsed = urlsplit(status["editor_url"])
        host = (parsed.hostname or "").lower()
        if parsed.scheme not in {"http", "https"} or not parsed.netloc or host in {"localhost", "127.0.0.1", "::1"}:
            raise RuntimeError(
                "Kaggle cannot launch your desktop editor or expose its localhost. Configure a reachable HTTPS/HTTP URL for a separately hosted Humanoit instance, then open that URL in your browser."
            )
        return {"started": False, "already_running": None, "remote": True, "url": status["editor_url"],
                "note": "Remote editor URL returned; RED AI does not create a tunnel or host Humanoit."}
    if not status["repository_exists"]:
        raise RuntimeError("Set the path to an existing Humanoit checkout first. RED AI will not clone it automatically.")
    if not status["package_json_exists"] or not status["dev_script_exists"]:
        raise RuntimeError("The configured folder is not a Humanoit checkout with an npm 'dev' script.")
    if not status["npm_path"] or not status["node_supported"]:
        raise RuntimeError("Humanoit requires Node.js 22.12 or newer and npm. Install/upgrade Node separately, then refresh status.")

    port = status["port"]
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.25):
            return {"started": False, "already_running": True, "url": status["editor_url"], "pid": None}
    except OSError:
        pass

    log_dir = config.path("logs_dir")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "humanoit-dev.log"
    env = os.environ.copy()
    env.update({"HOST": "127.0.0.1", "PORT": str(port), "CI": "false"})
    with log_path.open("a", encoding="utf-8") as log_handle:
        process = subprocess.Popen(
            [status["npm_path"], "run", "dev"],
            cwd=status["root"],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
        )
    return {
        "started": True,
        "already_running": False,
        "url": status["editor_url"],
        "pid": process.pid,
        "log_path": str(log_path),
    }


def inspect_glb2(path: str | Path) -> Dict[str, Any]:
    """Validate the GLB 2.0 header and JSON chunk without loading mesh buffers."""
    source = Path(path).expanduser().resolve()
    if not source.is_file() or source.suffix.lower() != ".glb":
        raise ValueError("Select a .glb character export from Humanoit.")
    size = source.stat().st_size
    if size < 20:
        raise ValueError("The selected GLB is too small to contain a valid GLB 2.0 document.")
    with source.open("rb") as handle:
        header = handle.read(12)
        magic, version, declared_length = struct.unpack("<4sII", header)
        if magic != b"glTF" or version != 2 or declared_length != size:
            raise ValueError("The file is not a length-consistent GLB 2.0 container.")
        chunk_header = handle.read(8)
        if len(chunk_header) != 8:
            raise ValueError("The GLB is missing its JSON chunk.")
        json_length, chunk_type = struct.unpack("<II", chunk_header)
        if chunk_type != 0x4E4F534A or json_length <= 0 or json_length > MAX_GLTF_JSON_CHUNK or json_length > size - 20:
            raise ValueError("The GLB JSON chunk header is invalid or exceeds the safety limit.")
        try:
            document = json.loads(handle.read(json_length).decode("utf-8").rstrip(" \\t\\r\\n\\0"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("The GLB JSON chunk is invalid.") from exc
    asset = document.get("asset") if isinstance(document, dict) else None
    if not isinstance(asset, dict) or str(asset.get("version", "")) != "2.0":
        raise ValueError("The GLB does not declare glTF asset version 2.0.")
    meshes = document.get("meshes") or []
    if not isinstance(meshes, list) or not meshes:
        raise ValueError("The GLB contains no mesh definitions to register as a character asset.")
    skins = document.get("skins") or []
    nodes = document.get("nodes") or []
    if not isinstance(skins, list) or not skins:
        raise ValueError(
            "This export has no glTF skin. Export Humanoit's Rigged model or Animation rig, not Surface model."
        )
    if not isinstance(nodes, list) or not nodes:
        raise ValueError("The character GLB contains no node hierarchy.")
    joint_count = 0
    for skin in skins:
        joints = skin.get("joints") if isinstance(skin, dict) else None
        if not isinstance(joints, list) or not joints:
            raise ValueError("A character skin has no joint list.")
        if len(joints) > 10000 or any(
            isinstance(index, bool) or not isinstance(index, int) or index < 0 or index >= len(nodes)
            for index in joints
        ):
            raise ValueError("A character skin contains invalid joint-node references.")
        if len(set(joints)) != len(joints):
            raise ValueError("A character skin contains duplicate joint references.")
        joint_count = max(joint_count, len(joints))
    if joint_count < 5:
        raise ValueError("The character skin has too few joints to be treated as a usable rig.")
    animations = document.get("animations") or []
    if not isinstance(animations, list):
        raise ValueError("The character animation list is malformed.")
    return {
        "format": "glTF 2.0 GLB",
        "size_bytes": size,
        "mesh_count": len(meshes),
        "skin_count": len(skins),
        "joint_count": joint_count,
        "animation_count": len(animations),
        "has_rig": True,
        "has_animations": bool(animations),
    }
