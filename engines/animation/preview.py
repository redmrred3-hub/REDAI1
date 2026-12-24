"""Animation Preview — Browser timeline, playback controls, skeleton hierarchy."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from engines.animation.engine import AnimationEngine, AnimationClip, Skeleton

log = logging.getLogger("red_ai.animation.preview")


@dataclass
class Keyframe:
    """Single keyframe for a bone."""
    frame: int
    bone_name: str
    position: List[float]
    rotation: List[float]  # quaternion


@dataclass
class TimelineState:
    """Current timeline state for UI."""
    current_frame: int = 0
    total_frames: int = 0
    fps: int = 30
    playing: bool = False
    loop: bool = True
    speed: float = 1.0
    selected_bones: List[str] = field(default_factory=list)
    keyframes: Dict[str, List[int]] = field(default_factory=dict)  # bone_name -> frame numbers


class AnimationPreview:
    """Animation preview system for browser integration."""

    def __init__(self, core: Any):
        self.core = core
        self.animation_engine = AnimationEngine(core)
        self.timeline = TimelineState()
        self.active_clip: Optional[AnimationClip] = None

    def load_clip(self, clip: AnimationClip):
        """Load an animation clip for preview."""
        self.active_clip = clip
        self.animation_engine.layers = [
            layer for layer in self.animation_engine.layers if layer.name != "preview"
        ]
        clip_id = self.animation_engine.register_clip(clip)
        self.animation_engine.create_layer("preview", clip_id, weight=1.0)
        self.timeline.total_frames = clip.num_frames()
        self.timeline.fps = clip.fps
        self.timeline.current_frame = 0
        self.timeline.playing = False
        log.info(f"Loaded clip for preview: {clip.name} ({clip.duration:.2f}s)")

    def load_skeleton(self, skeleton: Skeleton):
        """Load a skeleton for preview."""
        self.animation_engine.register_skeleton(skeleton)
        log.info(f"Loaded skeleton for preview: {skeleton.name} ({len(skeleton.bones)} bones)")

    def get_timeline_data(self) -> Dict[str, Any]:
        """Get timeline data for UI."""
        return {
            "current_frame": self.timeline.current_frame,
            "total_frames": self.timeline.total_frames,
            "fps": self.timeline.fps,
            "duration": self.timeline.total_frames / self.timeline.fps if self.timeline.fps > 0 else 0,
            "playing": self.timeline.playing,
            "loop": self.timeline.loop,
            "speed": self.timeline.speed,
            "current_time": self.timeline.current_frame / self.timeline.fps if self.timeline.fps > 0 else 0,
        }

    def get_skeleton_hierarchy(self) -> List[Dict[str, Any]]:
        """Get skeleton hierarchy for UI tree view."""
        if not self.animation_engine.active_skeleton:
            return []

        skeleton = self.animation_engine.skeletons[self.animation_engine.active_skeleton]
        return [
            {
                "name": b["name"],
                "parent": b.get("parent"),
                "index": i,
                "has_animation": b["name"] in (self.active_clip.tracks if self.active_clip else {}),
            }
            for i, b in enumerate(skeleton.bones)
        ]

    def get_frame_pose(self, frame: int) -> Dict[str, Any]:
        """Get pose at specific frame."""
        if not self.active_clip:
            return {}

        time = frame / self.active_clip.fps
        pose = self.animation_engine.evaluate(time)

        # Convert to UI-friendly format
        result = {}
        for i, bone_name in enumerate(pose["bone_names"]):
            result[bone_name] = {
                "position": pose["positions"][i].tolist(),
                "rotation": pose["rotations"][i].tolist(),
            }
        return result

    def play(self):
        self.timeline.playing = True
        self.animation_engine.play()

    def pause(self):
        self.timeline.playing = False
        self.animation_engine.pause()

    def stop(self):
        self.timeline.playing = False
        self.timeline.current_frame = 0
        self.animation_engine.stop()

    def seek(self, frame: int):
        self.timeline.current_frame = max(0, min(frame, self.timeline.total_frames))
        self.animation_engine.seek(self.timeline.current_frame / self.timeline.fps)

    def set_speed(self, speed: float):
        self.timeline.speed = speed
        self.animation_engine.set_speed(speed)

    def set_loop(self, loop: bool):
        self.timeline.loop = loop
        self.animation_engine.set_loop(loop)

    def step_forward(self):
        self.seek(self.timeline.current_frame + 1)

    def step_backward(self):
        self.seek(self.timeline.current_frame - 1)

    def goto_start(self):
        self.seek(0)

    def goto_end(self):
        self.seek(self.timeline.total_frames)

    def add_layer(self, name: str, clip_name: str, weight: float = 1.0,
                  mask: Optional[List[str]] = None, additive: bool = False):
        """Add animation layer."""
        self.animation_engine.create_layer(name, clip_name, weight, mask, additive)

    def set_layer_weight(self, layer_name: str, weight: float):
        self.animation_engine.set_layer_weight(layer_name, weight)

    def remove_layer(self, layer_name: str):
        self.animation_engine.layers = [l for l in self.animation_engine.layers if l.name != layer_name]

    def get_layers(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": l.name,
                "clip": l.clip.name if l.clip else None,
                "weight": l.weight,
                "enabled": l.enabled,
                "additive": l.additive,
                "mask": l.mask,
            }
            for l in self.animation_engine.layers
        ]

    def set_keyframe(self, bone_name: str, frame: int, position: List[float], rotation: List[float]):
        """Set a keyframe for a bone at a specific frame."""
        if not self.active_clip:
            return
        if frame < 0 or frame >= self.active_clip.num_frames():
            raise ValueError("Keyframe index is outside the active clip.")
        if len(position) != 3 or len(rotation) != 4:
            raise ValueError("A keyframe requires a 3D position and XYZW quaternion.")
        pos = np.asarray(position, dtype=np.float32)
        rot = np.asarray(rotation, dtype=np.float32)
        if not np.isfinite(pos).all() or not np.isfinite(rot).all():
            raise ValueError("Keyframe transforms must contain finite values.")
        rot_norm = float(np.linalg.norm(rot))
        if rot_norm <= 1e-8:
            raise ValueError("Keyframe quaternion cannot be zero.")
        rot = rot / rot_norm

        if bone_name not in self.active_clip.tracks:
            track = np.zeros((self.active_clip.num_frames(), 7), dtype=np.float32)
            track[:, 6] = 1.0
            self.active_clip.tracks[bone_name] = track
        self.active_clip.tracks[bone_name][frame] = np.concatenate((pos, rot))

        # Update keyframe list
        if bone_name not in self.timeline.keyframes:
            self.timeline.keyframes[bone_name] = []
        if frame not in self.timeline.keyframes[bone_name]:
            self.timeline.keyframes[bone_name].append(frame)
            self.timeline.keyframes[bone_name].sort()

    def delete_keyframe(self, bone_name: str, frame: int):
        """Delete a keyframe."""
        if bone_name in self.timeline.keyframes and frame in self.timeline.keyframes[bone_name]:
            self.timeline.keyframes[bone_name].remove(frame)

    def get_keyframes(self, bone_name: str) -> List[int]:
        return self.timeline.keyframes.get(bone_name, [])

    def copy_pose_to_frame(self, source_frame: int, target_frame: int):
        """Copy pose from one frame to another."""
        if not self.active_clip:
            return

        for bone_name, track in self.active_clip.tracks.items():
            if 0 <= source_frame < len(track) and 0 <= target_frame < len(track):
                track[target_frame] = track[source_frame].copy()
                # Update keyframes
                if bone_name not in self.timeline.keyframes:
                    self.timeline.keyframes[bone_name] = []
                if target_frame not in self.timeline.keyframes[bone_name]:
                    self.timeline.keyframes[bone_name].append(target_frame)
                    self.timeline.keyframes[bone_name].sort()

    def mirror_pose(self, frame: int, left_right_map: Dict[str, str]):
        """Mirror pose across symmetry axis at given frame."""
        if not self.active_clip:
            return

        for left_bone, right_bone in left_right_map.items():
            if left_bone in self.active_clip.tracks and right_bone in self.active_clip.tracks:
                left_track = self.active_clip.tracks[left_bone]
                right_track = self.active_clip.tracks[right_bone]

                if 0 <= frame < len(left_track) and frame < len(right_track):
                    # Mirror position (negate X)
                    pos = left_track[frame, :3].copy()
                    pos[0] = -pos[0]
                    right_track[frame, :3] = pos

                    # Mirror rotation (negate X and W for quaternion)
                    rot = left_track[frame, 3:].copy()
                    rot[0] = -rot[0]  # x
                    rot[3] = -rot[3]  # w
                    right_track[frame, 3:] = rot

    def export_preview_data(self, output_path: Path) -> Dict[str, Any]:
        """Export preview data for saving/loading."""
        data = {
            "timeline": {
                "current_frame": self.timeline.current_frame,
                "total_frames": self.timeline.total_frames,
                "fps": self.timeline.fps,
                "playing": self.timeline.playing,
                "loop": self.timeline.loop,
                "speed": self.timeline.speed,
            },
            "active_clip": self.active_clip.name if self.active_clip else None,
            "active_skeleton": self.animation_engine.active_skeleton,
            "layers": self.get_layers(),
            "keyframes": self.timeline.keyframes,
        }
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return data

    def import_preview_data(self, data: Dict[str, Any]):
        """Import preview data."""
        timeline_data = data.get("timeline", {})
        self.timeline.current_frame = timeline_data.get("current_frame", 0)
        self.timeline.total_frames = timeline_data.get("total_frames", 0)
        self.timeline.fps = timeline_data.get("fps", 30)
        self.timeline.playing = timeline_data.get("playing", False)
        self.timeline.loop = timeline_data.get("loop", True)
        self.timeline.speed = timeline_data.get("speed", 1.0)
        self.timeline.keyframes = data.get("keyframes", {})

        if data.get("active_skeleton"):
            self.animation_engine.active_skeleton = data["active_skeleton"]

        # Layers would need clips to be loaded first
        log.info("Imported preview data")


# Import numpy at the top level for the preview module
import numpy as np