"""Optional kimodo.cpp launcher and GLB motion importer for RED AI.

The importer reads the skeleton-only animated GLB emitted by kimodo.cpp and
converts its node transforms into RED AI Skeleton/AnimationClip records. It
never starts inference or downloads model files.
"""
from __future__ import annotations

import json
import os
import shutil
import socket
import struct
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from engines.animation.engine import AnimationClip, Skeleton
from engines.animation.retargeting import BoneMapping

_COMPONENTS = {
    5120: ("b", 1), 5121: ("B", 1), 5122: ("h", 2),
    5123: ("H", 2), 5125: ("I", 4), 5126: ("f", 4),
}
_TYPE_WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def _root(config) -> Path:
    raw = str(config.get("integrations.kimodo_cpp.repository_path", "") or os.environ.get("RED_AI_KIMODO_CPP_ROOT", "")).strip()
    return Path(raw).expanduser().resolve() if raw else config.path("third_party_dir") / "kimodo.cpp"


def inspect_kimodo_cpp(config) -> Dict[str, Any]:
    """Read-only readiness inspection; no downloads or subprocess builds."""
    repo = _root(config)
    raw_models = str(config.get("integrations.kimodo_cpp.models_path", "") or "").strip()
    models = Path(raw_models).expanduser().resolve() if raw_models else repo / "models"
    go = shutil.which("go")
    version = None
    if go:
        try:
            result = subprocess.run([go, "version"], capture_output=True, text=True, timeout=5, check=False)
            version = (result.stdout or result.stderr).strip() if result.returncode == 0 else None
        except (OSError, subprocess.SubprocessError):
            version = None
    ggufs = list(models.glob("*.gguf")) if models.is_dir() else []
    has_tokenizer = any(p.name.lower() == "tokenizer.gguf" for p in ggufs)
    has_motion = any("tokenizer" not in p.name.lower() for p in ggufs)
    port = int(config.get("integrations.kimodo_cpp.port", 8094) or 8094)
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.2):
            port_open = True
    except OSError:
        port_open = False
    return {
        "repository_path": str(repo),
        "repository_exists": repo.is_dir(),
        "go_module_exists": (repo / "go.mod").is_file(),
        "demo_exists": (repo / "demo").is_dir(),
        "go_version": version or "Not found",
        "models_path": str(models),
        "motion_gguf_present": has_motion,
        "tokenizer_gguf_present": has_tokenizer,
        "ready_to_launch": bool(repo.is_dir() and (repo / "go.mod").is_file()
                                and (repo / "demo").is_dir() and version
                                and has_motion and has_tokenizer),
        "port": port,
        "url": f"http://127.0.0.1:{port}/",
        "port_in_use": port_open,
        "upstream": "https://github.com/localai-org/kimodo.cpp",
        "important": "The generated GLB contains an animated skeleton hierarchy, not the skinned character mesh. Retarget it onto a Humanoit character rig before final character export.",
    }


def launch_kimodo_demo(config) -> Dict[str, Any]:
    """Start the upstream Go demo explicitly; never invoke motion generation."""
    status = inspect_kimodo_cpp(config)
    if not status["ready_to_launch"]:
        raise RuntimeError(
            "kimodo.cpp is not ready. Configure an existing checkout, install Go, "
            "and place a motion GGUF plus tokenizer.gguf in its model directory. "
            "RED AI will not clone the repo or download weights automatically."
        )
    if status["port_in_use"]:
        return {"started": False, "already_running": True, "url": status["url"]}
    repo = Path(status["repository_path"])
    go = shutil.which("go")
    log_dir = config.path("logs_dir")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "kimodo-cpp-demo.log"
    with log_path.open("a", encoding="utf-8") as handle:
        process = subprocess.Popen(
            [go, "run", "./demo", "-addr", f"127.0.0.1:{status['port']}"],
            cwd=str(repo), stdin=subprocess.DEVNULL, stdout=handle,
            stderr=subprocess.STDOUT, shell=False, start_new_session=(os.name != "nt"),
            creationflags=(getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if os.name == "nt" else 0),
        )
    return {"started": True, "already_running": False, "pid": process.pid,
            "url": status["url"], "log_path": str(log_path)}


def _read_glb(path: str | Path) -> Tuple[dict, bytes]:
    source = Path(path).expanduser().resolve()
    if not source.is_file() or source.suffix.lower() != ".glb":
        raise ValueError("Select a .glb animation exported by kimodo.cpp.")
    size = source.stat().st_size
    with source.open("rb") as handle:
        header = handle.read(12)
        if len(header) != 12:
            raise ValueError("GLB header is incomplete.")
        magic, version, declared = struct.unpack("<4sII", header)
        if magic != b"glTF" or version != 2 or declared != size:
            raise ValueError("File is not a length-consistent GLB 2.0 document.")
        document, binary = None, b""
        while handle.tell() < size:
            chunk_header = handle.read(8)
            if len(chunk_header) != 8:
                raise ValueError("GLB chunk header is truncated.")
            length, kind = struct.unpack("<II", chunk_header)
            if length > size - handle.tell():
                raise ValueError("GLB chunk exceeds file boundary.")
            payload = handle.read(length)
            if kind == 0x4E4F534A:
                document = json.loads(payload.decode("utf-8").rstrip(" \t\r\n\0"))
            elif kind == 0x004E4942:
                binary = payload
    if not isinstance(document, dict) or document.get("asset", {}).get("version") != "2.0":
        raise ValueError("GLB JSON does not declare glTF 2.0.")
    return document, binary


def _accessor(document: dict, binary: bytes, accessor_index: int) -> np.ndarray:
    accessors = document.get("accessors") or []
    views = document.get("bufferViews") or []
    if isinstance(accessor_index, bool) or not isinstance(accessor_index, int) or not 0 <= accessor_index < len(accessors):
        raise ValueError("Animation references an invalid accessor.")
    accessor = accessors[accessor_index]
    if accessor.get("sparse"):
        raise ValueError("Sparse glTF accessors are not supported by this importer.")
    view_index = accessor.get("bufferView")
    if isinstance(view_index, bool) or not isinstance(view_index, int) or not 0 <= view_index < len(views):
        raise ValueError("Animation accessor has no valid binary buffer view.")
    view = views[view_index]
    if int(view.get("buffer", 0)) != 0:
        raise ValueError("External or non-zero-index GLB buffers are not supported.")
    component = accessor.get("componentType")
    if component not in _COMPONENTS:
        raise ValueError("Unsupported glTF accessor component type.")
    fmt, component_size = _COMPONENTS[component]
    width = _TYPE_WIDTHS.get(accessor.get("type"))
    count = accessor.get("count")
    if not width or not isinstance(count, int) or count < 1 or count > 2_000_000:
        raise ValueError("Animation accessor dimensions are invalid.")
    packed = component_size * width
    stride = int(view.get("byteStride", packed))
    if stride < packed or stride > 252:
        raise ValueError("Animation accessor byte stride is invalid.")
    start = int(view.get("byteOffset", 0)) + int(accessor.get("byteOffset", 0))
    end = start + (count - 1) * stride + packed
    if start < 0 or end > len(binary):
        raise ValueError("Animation accessor points outside the GLB binary chunk.")
    dtype = np.dtype("<" + fmt)
    result = np.empty((count, width), dtype=np.float32)
    for row in range(count):
        offset = start + row * stride
        values = struct.unpack_from("<" + fmt * width, binary, offset)
        result[row] = np.asarray(values, dtype=np.float32)
    if accessor.get("normalized") and component != 5126:
        if component in (5120, 5122):
            maximum = float(2 ** (component_size * 8 - 1) - 1)
            result = np.maximum(result / maximum, -1.0)
        else:
            maximum = float(2 ** (component_size * 8) - 1)
            result = result / maximum
    return result


def _node_hierarchy(document: dict) -> Tuple[List[dict], Dict[int, Optional[int]]]:
    nodes = document.get("nodes") or []
    if not isinstance(nodes, list) or not nodes or len(nodes) > 10000:
        raise ValueError("GLB contains no usable skeleton node hierarchy.")
    parents: Dict[int, Optional[int]] = {i: None for i in range(len(nodes))}
    for parent_index, node in enumerate(nodes):
        for child in node.get("children") or []:
            if not isinstance(child, int) or not 0 <= child < len(nodes):
                raise ValueError("Skeleton contains an invalid child-node index.")
            if parents[child] is not None:
                raise ValueError("Skeleton node has more than one parent.")
            parents[child] = parent_index
    names = []
    used = set()
    for i, node in enumerate(nodes):
        base = str(node.get("name") or f"joint_{i}").strip() or f"joint_{i}"
        name = base
        suffix = 1
        while name in used:
            suffix += 1
            name = f"{base}_{suffix}"
        used.add(name)
        names.append(name)
    for start_index in range(len(nodes)):
        seen = set()
        current = start_index
        while current is not None:
            if current in seen:
                raise ValueError("Skeleton node hierarchy contains a cycle.")
            seen.add(current)
            current = parents[current]
    normalized = []
    for i, node in enumerate(nodes):
        normalized.append({
            "name": names[i],
            "parent": names[parents[i]] if parents[i] is not None else None,
            "bind_pos": list(node.get("translation", [0.0, 0.0, 0.0])),
            "bind_rot": list(node.get("rotation", [0.0, 0.0, 0.0, 1.0])),
            "scale": list(node.get("scale", [1.0, 1.0, 1.0])),
        })
    return normalized, parents


def _sample_channel(times: np.ndarray, values: np.ndarray, sample_times: np.ndarray,
                    path: str, interpolation: str) -> np.ndarray:
    if path == "rotation":
        out = np.empty((len(sample_times), 4), dtype=np.float32)
        values = values.astype(np.float32, copy=False)
        for j, t in enumerate(sample_times):
            right = int(np.searchsorted(times, t, side="right"))
            if interpolation == "STEP":
                q = values[max(0, min(right - 1, len(values) - 1))]
            elif right <= 0:
                q = values[0]
            elif right >= len(times):
                q = values[-1]
            else:
                left = right - 1
                span = max(float(times[right] - times[left]), 1e-8)
                alpha = float((t - times[left]) / span)
                q0, q1 = values[left].copy(), values[right].copy()
                if float(np.dot(q0, q1)) < 0:
                    q1 = -q1
                q = (1.0 - alpha) * q0 + alpha * q1
            norm = float(np.linalg.norm(q))
            if norm <= 1e-8:
                raise ValueError("Animation contains a zero-length rotation quaternion.")
            out[j] = q / norm
        return out
    out = np.empty((len(sample_times), values.shape[1]), dtype=np.float32)
    if interpolation == "STEP":
        for row, t in enumerate(sample_times):
            index = max(0, min(int(np.searchsorted(times, t, side="right")) - 1, len(values) - 1))
            out[row] = values[index]
    else:
        for axis in range(values.shape[1]):
            out[:, axis] = np.interp(sample_times, times, values[:, axis])
    return out


def import_kimodo_glb(path: str | Path, fps: int = 30) -> Dict[str, Any]:
    """Parse a Kimodo skeleton-animation GLB into RED AI skeleton and clip objects."""
    if isinstance(fps, bool) or not 1 <= int(fps) <= 120:
        raise ValueError("Target FPS must be an integer from 1 to 120.")
    document, binary = _read_glb(path)
    bones, _ = _node_hierarchy(document)
    skeleton = Skeleton(
        name=Path(path).stem + "_kimodo_skeleton",
        bones=bones,
        metadata={"source": "kimodo.cpp", "source_format": "glTF 2.0 GLB", "fps": int(fps), "unit": "meters"},
    )
    animations = document.get("animations") or []
    if not animations:
        raise ValueError("The GLB contains no animation clips.")
    clips: List[AnimationClip] = []
    nodes = document["nodes"]
    for anim_index, animation in enumerate(animations):
        channels = animation.get("channels") or []
        samplers = animation.get("samplers") or []
        decoded = []
        all_times = []
        for channel in channels:
            target = channel.get("target") or {}
            node_index = target.get("node")
            path_name = target.get("path")
            sampler_index = channel.get("sampler")
            if path_name not in {"translation", "rotation"}:
                continue
            if isinstance(node_index, bool) or not isinstance(node_index, int) or not 0 <= node_index < len(nodes):
                raise ValueError("Animation channel targets an invalid skeleton node.")
            if isinstance(sampler_index, bool) or not isinstance(sampler_index, int) or not 0 <= sampler_index < len(samplers):
                raise ValueError("Animation channel references an invalid sampler.")
            sampler = samplers[sampler_index]
            if sampler.get("interpolation", "LINEAR") not in {"LINEAR", "STEP"}:
                raise ValueError("CUBICSPLINE animation interpolation is not yet supported.")
            times = _accessor(document, binary, sampler["input"]).reshape(-1)
            values = _accessor(document, binary, sampler["output"])
            expected_width = 4 if path_name == "rotation" else 3
            if values.shape != (len(times), expected_width) or not np.isfinite(times).all() or not np.isfinite(values).all():
                raise ValueError("Animation channel input/output dimensions are invalid.")
            if len(times) < 1 or np.any(np.diff(times) <= 0):
                raise ValueError("Animation keyframe times must be strictly increasing and non-empty.")
            decoded.append((node_index, path_name, times.astype(np.float32), values, sampler.get("interpolation", "LINEAR")))
            all_times.extend(times.tolist())
        if not decoded:
            continue
        start, end = min(all_times), max(all_times)
        duration = max(float(end - start), 1.0 / int(fps))
        frame_count = max(2, int(np.ceil(duration * int(fps))) + 1)
        sample_times = (start + np.arange(frame_count, dtype=np.float32) / int(fps))
        if end > start:
            sample_times = np.minimum(sample_times, end)
        tracks: Dict[str, np.ndarray] = {}
        for bone in bones:
            pos = np.tile(np.asarray(bone["bind_pos"], dtype=np.float32), (frame_count, 1))
            rot = np.tile(np.asarray(bone["bind_rot"], dtype=np.float32), (frame_count, 1))
            tracks[bone["name"]] = np.concatenate([pos, rot], axis=1)
        for node_index, path_name, times, values, interpolation in decoded:
            sampled = _sample_channel(times, values, sample_times, path_name,
                                      sampler.get("interpolation", "LINEAR"))
            track = tracks[bones[node_index]["name"]]
            if path_name == "translation":
                track[:, :3] = sampled
            else:
                track[:, 3:] = sampled
        clips.append(AnimationClip(
            name=str(animation.get("name") or f"kimodo_motion_{anim_index + 1}"),
            duration=float(frame_count) / int(fps),
            fps=int(fps),
            tracks=tracks,
            skeleton_hierarchy=bones,
            metadata={
                "source": "kimodo.cpp",
                "source_animation": animation.get("name") or f"animation_{anim_index}",
                "source_joint_count": len(bones),
                "frame_count": frame_count,
                "root_motion_included": True,
                "interpolation": "sampled_per_channel",
                "source_path": str(Path(path).expanduser().resolve()),
            },
        ))
    if not clips:
        raise ValueError("No supported translation/rotation animation channels were found.")
    return {"skeleton": skeleton, "clips": clips, "source_path": str(Path(path).resolve()),
            "node_count": len(bones), "animation_count": len(clips)}


def import_character_skeleton(path: str | Path) -> Skeleton:
    """Extract the first skinned character hierarchy from a Humanoit GLB."""
    document, _binary = _read_glb(path)
    skins = document.get("skins") or []
    if not skins or not isinstance(skins[0].get("joints"), list):
        raise ValueError("Character GLB must contain at least one glTF skin with joints.")
    all_bones, parents = _node_hierarchy(document)
    joint_indices = skins[0]["joints"]
    if not joint_indices or len(joint_indices) > 10000:
        raise ValueError("Character skin has an invalid joint list.")
    joint_set = set()
    for index in joint_indices:
        if not isinstance(index, int) or not 0 <= index < len(all_bones) or index in joint_set:
            raise ValueError("Character skin contains an invalid or duplicate joint index.")
        joint_set.add(index)
    index_to_name = {index: all_bones[index]["name"] for index in joint_indices}
    bones = []
    for index in joint_indices:
        ancestor = parents[index]
        while ancestor is not None and ancestor not in joint_set:
            ancestor = parents[ancestor]
        source = all_bones[index]
        bones.append({
            "name": source["name"],
            "parent": index_to_name[ancestor] if ancestor is not None else None,
            "bind_pos": source["bind_pos"],
            "bind_rot": source["bind_rot"],
        })
    return Skeleton(
        name=Path(path).stem + "_character_skeleton",
        bones=bones,
        metadata={"source": "Humanoit GLB", "source_path": str(Path(path).resolve())},
    )


def retarget_kimodo_to_character(
    motion_path: str | Path,
    character_path: str | Path,
    core: Any,
    fps: int = 30,
) -> Dict[str, Any]:
    """Import Kimodo motion, map its skeleton to a skinned character, and register the retargeted clip."""
    from engines.animation.retargeting import RetargetConfig

    motion = import_kimodo_glb(motion_path, fps=fps)
    target_skeleton = import_character_skeleton(character_path)
    source_skeleton = motion["skeleton"]
    mappings = core.animation_retargeting.create_bone_mapping(
        source_skeleton, target_skeleton, preset="humanoid"
    )
    # Kimodo's published rigs use names such as pelvis/left_hip/left_knee,
    # while character editors commonly use hips/thigh_l/calf_l. Add a
    # conservative semantic fallback without guessing across left/right sides.
    if len(mappings) < 5:
        aliases = {
            "root": {"root", "armature", "skeleton"},
            "hips": {"hips", "hip", "pelvis"},
            "spine": {"spine", "spine1", "spine_01"},
            "spine_01": {"spine1", "spine_01", "spine"},
            "spine_02": {"spine2", "spine_02"},
            "spine_03": {"spine3", "spine_03", "chest"},
            "neck": {"neck", "neck1", "neck_01"},
            "head": {"head"},
            "clavicle_l": {"leftcollar", "leftclavicle", "claviclel", "shoulderl"},
            "clavicle_r": {"rightcollar", "rightclavicle", "clavicler", "shoulderr"},
            "upperarm_l": {"leftshoulder", "leftupperarm", "upperarml"},
            "upperarm_r": {"rightshoulder", "rightupperarm", "upperarmr"},
            "lowerarm_l": {"leftelbow", "leftlowerarm", "lowerarml"},
            "lowerarm_r": {"rightelbow", "rightlowerarm", "lowerarmr"},
            "hand_l": {"leftwrist", "lefthand", "handl"},
            "hand_r": {"rightwrist", "righthand", "handr"},
            "thigh_l": {"lefthip", "leftupperleg", "thighl"},
            "thigh_r": {"righthip", "rightupperleg", "thighr"},
            "calf_l": {"leftknee", "leftlowerleg", "calfl"},
            "calf_r": {"rightknee", "rightlowerleg", "calfr"},
            "foot_l": {"leftankle", "leftfoot", "footl"},
            "foot_r": {"rightankle", "rightfoot", "footr"},
            "toe_l": {"lefttoe", "lefttoes", "toel"},
            "toe_r": {"righttoe", "righttoes", "toer"},
        }
        def compact(name):
            value = "".join(ch for ch in str(name).lower() if ch.isalnum())
            for prefix in ("mixamorig", "armature"):
                if value.startswith(prefix):
                    value = value[len(prefix):]
            return value
        source_by_name = {compact(b["name"]): b["name"] for b in source_skeleton.bones}
        target_by_name = {compact(b["name"]): b["name"] for b in target_skeleton.bones}
        mapped_source = {m.source_bone for m in mappings}
        mapped_target = {m.target_bone for m in mappings}
        for target_name in (b["name"] for b in target_skeleton.bones):
            target_key = compact(target_name)
            candidates = {target_key}
            for canonical, values in aliases.items():
                if target_key == compact(canonical) or target_key in {compact(v) for v in values}:
                    candidates.add(compact(canonical))
                    candidates.update(compact(v) for v in values)
            source_match = next((source_by_name[k] for k in candidates if k in source_by_name), None)
            if source_match and source_match not in mapped_source and target_name not in mapped_target:
                mappings.append(BoneMapping(source_bone=source_match, target_bone=target_name))
                mapped_source.add(source_match)
                mapped_target.add(target_name)
    if len(mappings) < 5:
        raise ValueError(
            f"Only {len(mappings)} humanoid joints could be mapped automatically. "
            "This character's rig needs an explicit bone-mapping profile; no animation was registered."
        )
    registered_target = core.animation.register_skeleton(target_skeleton)
    core.animation.active_skeleton = registered_target
    retargeted = []
    for source_clip in motion["clips"]:
        clip = core.animation_retargeting.retarget_animation(
            source_clip,
            source_skeleton,
            target_skeleton,
            RetargetConfig(bone_mappings=mappings, root_motion=True, fps_match=True),
        )
        clip.metadata.update({
            "retargeted_from": "kimodo.cpp",
            "target_character": str(Path(character_path).resolve()),
            "mapped_joint_count": len(mappings),
            "target_joint_count": len(target_skeleton.bones),
        })
        clip_id = core.animation.register_clip(clip)
        retargeted.append({"clip_id": clip_id, "name": clip.name, "fps": clip.fps,
                           "duration": clip.duration, "frame_count": clip.num_frames()})
    return {
        "source_joint_count": len(source_skeleton.bones),
        "target_joint_count": len(target_skeleton.bones),
        "mapped_joint_count": len(mappings),
        "target_skeleton_id": registered_target,
        "clips": retargeted,
        "note": "Retargeted animation is registered in RED AI. A skinned GLB/FBX still requires the explicit Blender baking/export stage.",
    }
