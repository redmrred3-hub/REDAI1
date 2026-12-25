"""Animation Baking — FK/IK baking, animation compression, export optimization."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from engines.animation.engine import AnimationClip, AnimationEngine, Skeleton

log = logging.getLogger("red_ai.animation.baking")


@dataclass
class BakeSettings:
    """Settings for animation baking."""
    bake_fk_to_ik: bool = True
    bake_ik_to_fk: bool = False
    simplify_tolerance: float = 0.001  # Keyframe reduction tolerance
    remove_redundant_keys: bool = True
    resample_fps: Optional[int] = None  # Resample to different FPS
    trim_start: float = 0.0
    trim_end: float = 0.0
    loop_match: bool = True  # Ensure first/last frame match for looping


class AnimationBaking:
    """Animation baking and optimization."""

    def __init__(self, core: Any):
        self.core = core

    def to_blender_operation(
        self, clip: AnimationClip, armature_name: str, frame_start: int = 1
    ) -> Dict[str, Any]:
        """Serialize a validated AnimationClip into a safe Blender bridge action."""
        tracks: Dict[str, List[List[float]]] = {}
        total_samples = 0
        for bone_name, raw_track in clip.tracks.items():
            values = np.asarray(raw_track, dtype=np.float32)
            if values.ndim != 2 or values.shape[1] != 7 or values.shape[0] < 1:
                raise ValueError(f"Animation track '{bone_name}' must have shape (frames, 7).")
            if not np.isfinite(values).all():
                raise ValueError(f"Animation track '{bone_name}' contains non-finite values.")
            norms = np.linalg.norm(values[:, 3:], axis=1)
            if np.any(norms <= 1e-8):
                raise ValueError(f"Animation track '{bone_name}' contains a zero quaternion.")
            normalized = values.copy()
            normalized[:, 3:] /= norms[:, None]
            tracks[str(bone_name)] = normalized.tolist()
            total_samples += len(normalized)
        if not tracks or total_samples > 100000:
            raise ValueError("Animation clip must contain 1..100000 bone samples.")
        return {
            "action": "apply_animation_clip",
            "params": {
                "target": str(armature_name),
                "action_name": str(clip.name)[:64],
                "frame_start": max(1, int(frame_start)),
                "fps": max(12, min(120, int(clip.fps))),
                "interpolation": "LINEAR",
                "tracks": tracks,
            },
        }

    def bake_fk_to_ik(self, clip: AnimationClip, skeleton: Skeleton,
                      ik_chains: List[Dict[str, Any]],
                      settings: Optional[BakeSettings] = None) -> AnimationClip:
        """Bake FK animation to IK targets."""
        settings = settings or BakeSettings()
        log.info(f"Baking FK to IK for clip: {clip.name}")

        # Create IK target tracks for each chain
        new_tracks = dict(clip.tracks)  # Copy existing tracks

        for chain in ik_chains:
            root_name = chain["root"]
            mid_name = chain["mid"]
            tip_name = chain["tip"]
            pole_name = chain.get("pole")

            if not all(n in clip.tracks for n in [root_name, mid_name, tip_name]):
                log.warning(f"Missing bones for IK chain: {chain}")
                continue

            # Compute IK target position from tip bone
            tip_track = clip.tracks[tip_name]
            num_frames = len(tip_track)

            # Create IK target track (position of tip in world space)
            ik_target_name = f"{tip_name}_ik_target"
            ik_target_track = np.zeros((num_frames, 7), dtype=np.float32)
            ik_target_track[:, 3] = 1.0  # identity quaternion

            for frame in range(num_frames):
                # Tip world position becomes IK target
                ik_target_track[frame, :3] = tip_track[frame, :3]

            new_tracks[ik_target_name] = ik_target_track

            # Create pole vector track if pole bone exists
            if pole_name and pole_name in clip.tracks:
                pole_track = clip.tracks[pole_name]
                pole_target_name = f"{tip_name}_pole_target"
                pole_target_track = np.zeros((num_frames, 7), dtype=np.float32)
                pole_target_track[:, 3] = 1.0

                for frame in range(num_frames):
                    pole_target_track[frame, :3] = pole_track[frame, :3]

                new_tracks[pole_target_name] = pole_target_track

        baked_clip = AnimationClip(
            name=f"{clip.name}_ik_baked",
            duration=clip.duration,
            fps=clip.fps,
            tracks=new_tracks,
            skeleton_hierarchy=clip.skeleton_hierarchy,
            events=clip.events,
            metadata={**clip.metadata, "baked": "fk_to_ik"}
        )

        return baked_clip

    def bake_ik_to_fk(self, clip: AnimationClip, skeleton: Skeleton,
                      ik_chains: List[Dict[str, Any]],
                      settings: Optional[BakeSettings] = None) -> AnimationClip:
        """Bake IK animation back to FK (joint rotations)."""
        settings = settings or BakeSettings()
        log.info(f"Baking IK to FK for clip: {clip.name}")

        new_tracks = dict(clip.tracks)

        for chain in ik_chains:
            root_name = chain["root"]
            mid_name = chain["mid"]
            tip_name = chain["tip"]
            pole_name = chain.get("pole")

            ik_target_name = f"{tip_name}_ik_target"
            pole_target_name = f"{tip_name}_pole_target"

            if ik_target_name not in clip.tracks:
                log.warning(f"IK target not found: {ik_target_name}")
                continue

            # For each frame, solve IK to get joint rotations
            ik_target_track = clip.tracks[ik_target_name]
            pole_target_track = clip.tracks.get(pole_target_name)
            num_frames = len(ik_target_track)

            root_track = clip.tracks.get(root_name, np.zeros((num_frames, 7), dtype=np.float32))
            mid_track = clip.tracks.get(mid_name, np.zeros((num_frames, 7), dtype=np.float32))
            tip_track = clip.tracks.get(tip_name, np.zeros((num_frames, 7), dtype=np.float32))

            # Initialize if not present
            for track_name, track in [(root_name, root_track), (mid_name, mid_track), (tip_name, tip_track)]:
                if track_name not in new_tracks:
                    new_tracks[track_name] = np.zeros((num_frames, 7), dtype=np.float32)
                    new_tracks[track_name][:, 3] = 1.0

            for frame in range(num_frames):
                target_pos = ik_target_track[frame, :3]
                pole_pos = pole_target_track[frame, :3] if pole_target_track is not None else None

                # Get bind positions
                root_bind = self._get_bone_bind_pos(skeleton, root_name)
                mid_bind = self._get_bone_bind_pos(skeleton, mid_name)
                tip_bind = self._get_bone_bind_pos(skeleton, tip_name)

                # Solve 2-bone IK
                root_rot, mid_rot, tip_rot = self._solve_two_bone_ik(
                    root_bind, mid_bind, tip_bind,
                    target_pos, pole_pos
                )

                new_tracks[root_name][frame, :3] = root_bind
                new_tracks[root_name][frame, 3:] = root_rot
                new_tracks[mid_name][frame, :3] = mid_bind
                new_tracks[mid_name][frame, 3:] = mid_rot
                new_tracks[tip_name][frame, :3] = tip_bind
                new_tracks[tip_name][frame, 3:] = tip_rot

        baked_clip = AnimationClip(
            name=f"{clip.name}_fk_baked",
            duration=clip.duration,
            fps=clip.fps,
            tracks=new_tracks,
            skeleton_hierarchy=clip.skeleton_hierarchy,
            events=clip.events,
            metadata={**clip.metadata, "baked": "ik_to_fk"}
        )

        return baked_clip

    def _get_bone_bind_pos(self, skeleton: Skeleton, bone_name: str) -> np.ndarray:
        for bone in skeleton.bones:
            if bone["name"] == bone_name:
                return np.array(bone.get("bind_pos", bone.get("pos", [0, 0, 0])), dtype=np.float32)
        return np.zeros(3, dtype=np.float32)

    def _solve_two_bone_ik(self, root_pos: np.ndarray, mid_pos: np.ndarray, tip_pos: np.ndarray,
                           target_pos: np.ndarray, pole_pos: Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Solve 2-bone IK chain analytically."""
        # Bone lengths
        upper_len = np.linalg.norm(mid_pos - root_pos)
        lower_len = np.linalg.norm(tip_pos - mid_pos)
        total_len = upper_len + lower_len

        # Direction from root to target
        to_target = target_pos - root_pos
        target_dist = np.linalg.norm(to_target)

        # Clamp to reachable distance
        if target_dist > total_len * 0.999:
            to_target = to_target / target_dist * total_len * 0.999
            target_dist = np.linalg.norm(to_target)
        if target_dist < 1e-6:
            target_dist = 1e-6

        # Law of cosines for knee/elbow angle
        cos_angle = (upper_len**2 + lower_len**2 - target_dist**2) / (2 * upper_len * lower_len)
        cos_angle = np.clip(cos_angle, -1.0, 1.0)
        knee_angle = np.arccos(cos_angle)

        # Angle at hip/shoulder
        cos_hip = (upper_len**2 + target_dist**2 - lower_len**2) / (2 * upper_len * target_dist)
        cos_hip = np.clip(cos_hip, -1.0, 1.0)
        hip_angle = np.arccos(cos_hip)

        # Build rotation quaternions
        # Default bone direction (along -Z for legs, +X for arms typically)
        bone_dir = (mid_pos - root_pos) / upper_len

        # Rotation axis for hip
        target_dir = to_target / target_dist
        axis = np.cross(bone_dir, target_dir)
        axis_norm = np.linalg.norm(axis)

        if axis_norm > 1e-6:
            axis = axis / axis_norm
            hip_rot = self._axis_angle_to_quat(axis, hip_angle)
        else:
            hip_rot = np.array([0, 0, 0, 1], dtype=np.float32)

        # Knee rotation around local X axis
        knee_rot = self._axis_angle_to_quat(np.array([1, 0, 0], dtype=np.float32), -knee_angle)

        # Tip bone typically doesn't rotate in 2-bone IK
        tip_rot = np.array([0, 0, 0, 1], dtype=np.float32)

        return hip_rot, knee_rot, tip_rot

    def _axis_angle_to_quat(self, axis: np.ndarray, angle: float) -> np.ndarray:
        half = angle * 0.5
        s = np.sin(half)
        return np.array([axis[0] * s, axis[1] * s, axis[2] * s, np.cos(half)], dtype=np.float32)

    def optimize_clip(self, clip: AnimationClip, settings: Optional[BakeSettings] = None) -> AnimationClip:
        """Resample and loop-match a clip without losing uniform frame timing."""
        settings = settings or BakeSettings()
        target_fps = int(settings.resample_fps or clip.fps)
        if target_fps < 1 or target_fps > 240:
            raise ValueError("resample_fps must be between 1 and 240.")
        if settings.trim_start < 0 or settings.trim_end < 0:
            raise ValueError("Animation trim values cannot be negative.")

        new_tracks = {
            bone_name: self._optimize_track(track, settings, src_fps=int(clip.fps), dst_fps=target_fps)
            for bone_name, track in clip.tracks.items()
        }
        if settings.trim_start > 0 or settings.trim_end > 0:
            start_frame = int(round(settings.trim_start * target_fps))
            end_frame = max(0, max((len(track) for track in new_tracks.values()), default=0) - int(round(settings.trim_end * target_fps)))
            if end_frame <= start_frame:
                raise ValueError("Animation trim removes every frame.")
            new_tracks = {name: track[start_frame:end_frame] for name, track in new_tracks.items()}

        if settings.loop_match:
            new_tracks = self._match_loop_frames(new_tracks)

        frame_count = max((len(track) for track in new_tracks.values()), default=clip.num_frames())
        optimized_clip = AnimationClip(
            name=f"{clip.name}_optimized",
            duration=frame_count / target_fps,
            fps=target_fps,
            tracks=new_tracks,
            skeleton_hierarchy=clip.skeleton_hierarchy,
            events=clip.events,
            metadata={
                **clip.metadata,
                "optimized": True,
                "resampled_fps": target_fps,
                "keyframe_reduction_applied": False,
                "keyframe_reduction_note": (
                    "Skipped: tracks use uniform frame sampling and do not store per-key timestamps."
                    if settings.remove_redundant_keys else "Disabled by settings."
                ),
            },
        )
        return optimized_clip

    def _optimize_track(
        self, track: np.ndarray, settings: BakeSettings, src_fps: int = 30, dst_fps: int = 30
    ) -> np.ndarray:
        """Resample a uniformly sampled track without deleting time-bearing frames."""
        data = np.asarray(track, dtype=np.float32)
        if len(data) <= 1 or src_fps == dst_fps:
            return data.copy()
        return self._resample_track(data, src_fps, dst_fps)

    def _remove_redundant_keys(self, track: np.ndarray, tolerance: float) -> np.ndarray:
        """Remove keys that can be linearly interpolated within tolerance."""
        if len(track) <= 2:
            return track

        # Douglas-Peucker style simplification for each channel
        kept_indices = {0, len(track) - 1}

        def simplify_channel(channel_data: np.ndarray, start: int, end: int):
            if end - start <= 1:
                return
            # Line between start and end
            t = np.linspace(0, 1, end - start + 1)
            interp = channel_data[start] * (1 - t) + channel_data[end] * t
            actual = channel_data[start:end+1]
            errors = np.abs(actual - interp)
            max_err_idx = np.argmax(errors) + start
            if errors[max_err_idx - start] > tolerance:
                kept_indices.add(max_err_idx)
                simplify_channel(channel_data, start, max_err_idx)
                simplify_channel(channel_data, max_err_idx, end)

        # Check all 7 channels (pos + rot)
        for ch in range(7):
            simplify_channel(track[:, ch], 0, len(track) - 1)

        # Rebuild track with kept keys
        kept = sorted(kept_indices)
        new_track = track[kept]
        return new_track

    def _resample_track(self, track: np.ndarray, src_fps: int, dst_fps: int) -> np.ndarray:
        """Resample track from src_fps to dst_fps."""
        if len(track) <= 1:
            return np.asarray(track, dtype=np.float32).copy()
        src_duration = len(track) / float(src_fps)
        dst_frames = max(1, int(round(src_duration * dst_fps)))

        if dst_frames == len(track):
            return np.asarray(track, dtype=np.float32).copy()

        new_track = np.zeros((dst_frames, 7), dtype=np.float32)
        src_times = np.arange(len(track), dtype=np.float64) / src_fps
        dst_times = np.minimum(np.arange(dst_frames, dtype=np.float64) / dst_fps, src_times[-1])

        for ch in range(3):
            new_track[:, ch] = np.interp(dst_times, src_times, track[:, ch])
        new_track[:, 3:] = self._slerp_interpolate(dst_times, src_times, np.asarray(track[:, 3:], dtype=np.float32))

        # Renormalize quaternions
        quats = new_track[:, 3:]
        norms = np.linalg.norm(quats, axis=1, keepdims=True)
        new_track[:, 3:] = quats / np.maximum(norms, 1e-8)

        return new_track

    def _slerp_interpolate(self, dst_times: np.ndarray, src_times: np.ndarray, src_quats: np.ndarray) -> np.ndarray:
        """Interpolate quaternion tracks using SciPy's Slerp implementation."""
        if len(src_quats) == 1:
            return np.repeat(np.asarray(src_quats, dtype=np.float32), len(dst_times), axis=0)
        try:
            from scipy.spatial.transform import Rotation, Slerp
            rotations = Rotation.from_quat(np.asarray(src_quats, dtype=np.float64))
            interpolator = Slerp(np.asarray(src_times, dtype=np.float64), rotations)
            return interpolator(np.asarray(dst_times, dtype=np.float64)).as_quat().astype(np.float32)
        except Exception:
            result = np.zeros((len(dst_times), 4), dtype=np.float32)
            for channel in range(4):
                result[:, channel] = np.interp(dst_times, src_times, src_quats[:, channel])
            lengths = np.linalg.norm(result, axis=1, keepdims=True)
            return result / np.maximum(lengths, 1e-8)

    def _match_loop_frames(self, tracks: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Ensure first and last frames match for seamless looping."""
        for bone_name, track in tracks.items():
            if len(track) > 1:
                # Average first and last frame
                avg_pos = (track[0, :3] + track[-1, :3]) * 0.5
                # For rotation, SLERP halfway
                q1 = track[0, 3:]
                q2 = track[-1, 3:]
                avg_rot = self._slerp(q1, q2, 0.5)

                track[0, :3] = avg_pos
                track[0, 3:] = avg_rot
                track[-1, :3] = avg_pos
                track[-1, 3:] = avg_rot

        return tracks

    def _slerp(self, q1: np.ndarray, q2: np.ndarray, t: float) -> np.ndarray:
        dot = np.clip(np.dot(q1, q2), -1.0, 1.0)
        if dot < 0:
            q2 = -q2
            dot = -dot
        if dot > 0.9995:
            return q1 + t * (q2 - q1)
        theta = np.arccos(dot)
        sin_theta = np.sin(theta)
        return (np.sin((1 - t) * theta) * q1 + np.sin(t * theta) * q2) / sin_theta

    def export_for_engine(self, clip: AnimationClip, format: str = "gltf") -> Dict[str, Any]:
        """Export clip in engine-ready format."""
        if format == "gltf":
            return self._export_gltf_animation(clip)
        elif format == "unreal":
            return self._export_unreal_animation(clip)
        elif format == "unity":
            return self._export_unity_animation(clip)
        else:
            raise ValueError(f"Unknown export format: {format}")

    def _export_gltf_animation(self, clip: AnimationClip) -> Dict[str, Any]:
        """Export as glTF animation data."""
        # glTF animation format
        samplers = []
        channels = []
        accessors = []
        buffer_views = []
        buffers = []

        # This is a simplified version - full implementation would create proper glTF buffers
        return {
            "format": "gltf",
            "name": clip.name,
            "duration": clip.duration,
            "data_only_manifest": True,
            "binary_asset_written": False,
            "note": "This is animation data, not a complete glTF buffer/accessor package.",
            "tracks": {
                bone: {
                    "times": (np.arange(len(track), dtype=np.float32) / float(clip.fps)).tolist(),
                    "positions": track[:, :3].tolist(),
                    "rotations": track[:, 3:].tolist(),
                }
                for bone, track in clip.tracks.items()
            }
        }

    def _export_unreal_animation(self, clip: AnimationClip) -> Dict[str, Any]:
        """Export as Unreal Engine animation sequence data."""
        return {
            "format": "unreal",
            "sequence_name": clip.name,
            "frame_rate": clip.fps,
            "num_frames": clip.num_frames(),
            "duration": clip.duration,
            "data_only_manifest": True,
            "binary_asset_written": False,
            "tracks": {
                bone: {
                    "positions": track[:, :3].tolist(),
                    "rotations": track[:, 3:].tolist(),
                }
                for bone, track in clip.tracks.items()
            }
        }

    def _export_unity_animation(self, clip: AnimationClip) -> Dict[str, Any]:
        """Export as Unity animation clip data."""
        return {
            "format": "unity",
            "clip_name": clip.name,
            "frame_rate": clip.fps,
            "length": clip.duration,
            "data_only_manifest": True,
            "binary_asset_written": False,
            "tracks": {
                bone: {
                    "positions": track[:, :3].tolist(),
                    "rotations": track[:, 3:].tolist(),
                }
                for bone, track in clip.tracks.items()
            }
        }