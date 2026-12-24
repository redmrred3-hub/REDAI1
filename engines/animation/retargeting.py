"""Retargeting Engine — Animation retargeting between different skeletons."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from engines.animation.engine import AnimationClip, Skeleton

log = logging.getLogger("red_ai.animation.retargeting")


@dataclass
class BoneMapping:
    """Mapping between source and target bones."""
    source_bone: str
    target_bone: str
    position_scale: float = 1.0
    rotation_offset: Optional[np.ndarray] = None  # quaternion offset
    mirror: bool = False


@dataclass
class RetargetConfig:
    """Configuration for retargeting."""
    bone_mappings: List[BoneMapping]
    root_motion: bool = True  # Transfer root motion
    scale_factor: float = 1.0  # Global scale
    preserve_hip_height: bool = True
    fps_match: bool = True  # Resample to target FPS


class RetargetingEngine:
    """Animation retargeting between different skeletons."""

    def __init__(self, core: Any):
        self.core = core

    def create_bone_mapping(self, source_skeleton: Skeleton, target_skeleton: Skeleton,
                            preset: str = "humanoid") -> List[BoneMapping]:
        """Create automatic bone mapping between two skeletons."""
        mappings = []

        if preset == "humanoid":
            mappings = self._create_humanoid_mapping(source_skeleton, target_skeleton)
        elif preset == "quadruped":
            mappings = self._create_quadruped_mapping(source_skeleton, target_skeleton)
        else:
            # Generic name-based mapping
            mappings = self._create_name_based_mapping(source_skeleton, target_skeleton)

        return mappings

    def _create_humanoid_mapping(self, source: Skeleton, target: Skeleton) -> List[BoneMapping]:
        """Create standard humanoid bone mapping."""
        # Standard humanoid bone name pairs
        humanoid_pairs = [
            # Root/Spine
            ("root", "root"),
            ("hips", "hips"),
            ("spine", "spine_01"),
            ("spine_01", "spine_02"),
            ("spine_02", "spine_03"),
            ("chest", "spine_03"),
            ("neck", "neck_01"),
            ("head", "head"),
            # Left Arm
            ("left_shoulder", "clavicle_l"),
            ("left_upper_arm", "upperarm_l"),
            ("left_lower_arm", "lowerarm_l"),
            ("left_hand", "hand_l"),
            ("left_fingers", "hand_l"),
            # Right Arm
            ("right_shoulder", "clavicle_r"),
            ("right_upper_arm", "upperarm_r"),
            ("right_lower_arm", "lowerarm_r"),
            ("right_hand", "hand_r"),
            ("right_fingers", "hand_r"),
            # Left Leg
            ("left_upper_leg", "thigh_l"),
            ("left_lower_leg", "calf_l"),
            ("left_foot", "foot_l"),
            ("left_toes", "toe_l"),
            # Right Leg
            ("right_upper_leg", "thigh_r"),
            ("right_lower_leg", "calf_r"),
            ("right_foot", "foot_r"),
            ("right_toes", "toe_r"),
        ]

        source_names = {b["name"]: b for b in source.bones}
        target_names = {b["name"]: b for b in target.bones}

        mappings = []
        for src_name, tgt_name in humanoid_pairs:
            if src_name in source_names and tgt_name in target_names:
                mappings.append(BoneMapping(
                    source_bone=src_name,
                    target_bone=tgt_name,
                ))
            # Also try reversed
            elif tgt_name in source_names and src_name in target_names:
                mappings.append(BoneMapping(
                    source_bone=tgt_name,
                    target_bone=src_name,
                ))

        return mappings

    def _create_quadruped_mapping(self, source: Skeleton, target: Skeleton) -> List[BoneMapping]:
        """Create quadruped bone mapping."""
        quadruped_pairs = [
            ("root", "root"),
            ("hips", "hips"),
            ("spine_01", "spine_01"),
            ("spine_02", "spine_02"),
            ("spine_03", "spine_03"),
            ("neck_01", "neck_01"),
            ("head", "head"),
            # Front legs
            ("left_shoulder", "shoulder_fl"),
            ("left_upper_arm", "upperarm_fl"),
            ("left_lower_arm", "lowerarm_fl"),
            ("left_hand", "paw_fl"),
            ("right_shoulder", "shoulder_fr"),
            ("right_upper_arm", "upperarm_fr"),
            ("right_lower_arm", "lowerarm_fr"),
            ("right_hand", "paw_fr"),
            # Hind legs
            ("left_upper_leg", "thigh_bl"),
            ("left_lower_leg", "calf_bl"),
            ("left_foot", "paw_bl"),
            ("right_upper_leg", "thigh_br"),
            ("right_lower_leg", "calf_br"),
            ("right_foot", "paw_br"),
            # Tail
            ("tail_01", "tail_01"),
            ("tail_02", "tail_02"),
        ]

        source_names = {b["name"]: b for b in source.bones}
        target_names = {b["name"]: b for b in target.bones}

        mappings = []
        for src_name, tgt_name in quadruped_pairs:
            if src_name in source_names and tgt_name in target_names:
                mappings.append(BoneMapping(
                    source_bone=src_name,
                    target_bone=tgt_name,
                ))

        return mappings

    def _create_name_based_mapping(self, source: Skeleton, target: Skeleton) -> List[BoneMapping]:
        """Create mapping based on similar bone names."""
        source_names = {b["name"]: b for b in source.bones}
        target_names = {b["name"]: b for b in target.bones}

        mappings = []
        for src_name in source_names:
            # Try exact match
            if src_name in target_names:
                mappings.append(BoneMapping(
                    source_bone=src_name,
                    target_bone=src_name,
                ))
            else:
                # Try fuzzy match
                best_match = self._find_best_name_match(src_name, target_names)
                if best_match:
                    mappings.append(BoneMapping(
                        source_bone=src_name,
                        target_bone=best_match,
                    ))

        return mappings

    def _find_best_name_match(self, name: str, target_names: Dict) -> Optional[str]:
        """Find best matching bone name."""
        name_lower = name.lower()

        # Remove common prefixes/suffixes
        prefixes = ["left_", "right_", "l_", "r_", "lf_", "rf_", "lb_", "rb_"]
        suffixes = ["_l", "_r", "_left", "_right", "_lf", "_rf", "_lb", "_rb"]

        base_name = name_lower
        for p in prefixes:
            if base_name.startswith(p):
                base_name = base_name[len(p):]
                break
        for s in suffixes:
            if base_name.endswith(s):
                base_name = base_name[:-len(s)]
                break

        # Find target with similar base name
        for tgt_name in target_names:
            tgt_lower = tgt_name.lower()
            for p in prefixes:
                if tgt_lower.startswith(p):
                    tgt_base = tgt_lower[len(p):]
                    break
            else:
                tgt_base = tgt_lower
            for s in suffixes:
                if tgt_base.endswith(s):
                    tgt_base = tgt_base[:-len(s)]
                    break

            if base_name == tgt_base or base_name in tgt_base or tgt_base in base_name:
                return tgt_name

        return None

    def retarget_animation(self, source_clip: AnimationClip, source_skeleton: Skeleton,
                           target_skeleton: Skeleton, config: RetargetConfig) -> AnimationClip:
        """Retarget animation from source to target skeleton."""
        log.info(f"Retargeting '{source_clip.name}' from {source_skeleton.name} to {target_skeleton.name}")

        # Create bone mappings if not provided
        bone_mappings = config.bone_mappings
        if not bone_mappings:
            bone_mappings = self.create_bone_mapping(source_skeleton, target_skeleton)

        # Determine target FPS and duration
        target_fps = target_skeleton.metadata.get("fps", source_clip.fps) if config.fps_match else source_clip.fps
        # Retargeting changes sampling rate, not the animation's real-time duration.
        target_duration = float(source_clip.duration)
        target_frames = max(1, int(round(target_duration * target_fps)))

        # Create new tracks for target skeleton
        new_tracks = {}
        target_bone_names = [b["name"] for b in target_skeleton.bones]

        # Initialize all target bones with bind pose
        for bone in target_skeleton.bones:
            bind_pos = np.array(bone.get("bind_pos", bone.get("pos", [0, 0, 0])), dtype=np.float32)
            bind_rot = np.array(bone.get("bind_rot", [0, 0, 0, 1]), dtype=np.float32)
            track = np.zeros((target_frames, 7), dtype=np.float32)
            track[:, :3] = bind_pos
            track[:, 3:] = bind_rot
            new_tracks[bone["name"]] = track

        # Process each bone mapping
        for mapping in bone_mappings:
            if mapping.source_bone not in source_clip.tracks:
                continue
            if mapping.target_bone not in new_tracks:
                continue

            source_track = source_clip.tracks[mapping.source_bone]
            target_track = new_tracks[mapping.target_bone]

            # Resample if FPS differs
            if config.fps_match and source_clip.fps != target_fps:
                source_track = self._resample_track(source_track, source_clip.fps, target_fps)

            # Apply mapping
            for frame in range(min(len(source_track), target_frames)):
                src_pos = source_track[frame, :3]
                src_rot = source_track[frame, 3:]

                # Apply scale
                dst_pos = src_pos * config.scale_factor * mapping.position_scale

                # Apply rotation offset
                dst_rot = src_rot
                if mapping.rotation_offset is not None:
                    dst_rot = self._quat_multiply(src_rot, mapping.rotation_offset)

                # Apply mirror if needed
                if mapping.mirror:
                    dst_pos[0] = -dst_pos[0]
                    dst_rot[0] = -dst_rot[0]
                    dst_rot[3] = -dst_rot[3]

                target_track[frame, :3] = dst_pos
                target_track[frame, 3:] = dst_rot

        # Handle root motion
        if config.root_motion:
            self._transfer_root_motion(source_clip, source_skeleton, target_skeleton,
                                       new_tracks, config)

        # Preserve hip height if configured
        if config.preserve_hip_height:
            self._preserve_hip_height(source_skeleton, target_skeleton, new_tracks, config)

        # Create retargeted clip
        retargeted_clip = AnimationClip(
            name=f"{source_clip.name}_retargeted",
            duration=target_duration,
            fps=target_fps,
            tracks=new_tracks,
            skeleton_hierarchy=[{"name": b["name"], "parent": b.get("parent")} for b in target_skeleton.bones],
            events=source_clip.events,
            metadata={
                **source_clip.metadata,
                "retargeted": True,
                "source_skeleton": source_skeleton.name,
                "target_skeleton": target_skeleton.name,
            }
        )

        return retargeted_clip

    def _transfer_root_motion(self, source_clip: AnimationClip, source_skeleton: Skeleton,
                              target_skeleton: Skeleton, target_tracks: Dict,
                              config: RetargetConfig):
        """Transfer root motion from source to target."""
        source_root_name = self._find_root_bone(source_skeleton)
        target_root_name = self._find_root_bone(target_skeleton)

        if not source_root_name or source_root_name not in source_clip.tracks:
            return
        if not target_root_name or target_root_name not in target_tracks:
            return

        source_root_track = source_clip.tracks[source_root_name]
        target_root_track = target_tracks[target_root_name]

        # Get bind positions
        source_root_bind = self._get_bone_bind_pos(source_skeleton, source_root_name)
        target_root_bind = self._get_bone_bind_pos(target_skeleton, target_root_name)

        # Compute root motion delta
        for frame in range(min(len(source_root_track), len(target_root_track))):
            src_pos = source_root_track[frame, :3]
            motion_delta = src_pos - source_root_bind

            # Apply scaled motion delta to target
            target_root_track[frame, :3] = target_root_bind + motion_delta * config.scale_factor

            # Copy rotation
            target_root_track[frame, 3:] = source_root_track[frame, 3:]

    def _preserve_hip_height(self, source_skeleton: Skeleton, target_skeleton: Skeleton,
                             target_tracks: Dict, config: RetargetConfig):
        """Preserve hip/feet height relative to ground."""
        source_hips = self._find_hip_bones(source_skeleton)
        target_hips = self._find_hip_bones(target_skeleton)
        source_feet = self._find_foot_bones(source_skeleton)
        target_feet = self._find_foot_bones(target_skeleton)

        if not source_hips or not target_hips:
            return

        # Get average hip height in source bind pose
        source_hip_height = np.mean([self._get_bone_bind_pos(source_skeleton, h)[2] for h in source_hips])
        target_hip_height = np.mean([self._get_bone_bind_pos(target_skeleton, h)[2] for h in target_hips])

        height_ratio = target_hip_height / source_hip_height if source_hip_height > 0 else 1.0

        # Apply height scaling to hip bones
        for hip in target_hips:
            if hip in target_tracks:
                target_tracks[hip][:, 2] *= height_ratio

        # Also scale feet
        for foot in target_feet:
            if foot in target_tracks:
                target_tracks[foot][:, 2] *= height_ratio

    def _find_root_bone(self, skeleton: Skeleton) -> Optional[str]:
        for bone in skeleton.bones:
            if bone.get("parent") is None:
                return bone["name"]
        return skeleton.bones[0]["name"] if skeleton.bones else None

    def _find_hip_bones(self, skeleton: Skeleton) -> List[str]:
        hips = []
        for bone in skeleton.bones:
            name = bone["name"].lower()
            if any(k in name for k in ["hip", "pelvis", "thigh"]):
                if bone.get("parent") == self._find_root_bone(skeleton) or "hip" in name:
                    hips.append(bone["name"])
        return hips

    def _find_foot_bones(self, skeleton: Skeleton) -> List[str]:
        feet = []
        for bone in skeleton.bones:
            name = bone["name"].lower()
            if any(k in name for k in ["foot", "paw", "toe", "heel"]):
                feet.append(bone["name"])
        return feet

    def _get_bone_bind_pos(self, skeleton: Skeleton, bone_name: str) -> np.ndarray:
        for bone in skeleton.bones:
            if bone["name"] == bone_name:
                return np.array(bone.get("bind_pos", bone.get("pos", [0, 0, 0])), dtype=np.float32)
        return np.zeros(3, dtype=np.float32)

    def _resample_track(self, track: np.ndarray, src_fps: int, dst_fps: int) -> np.ndarray:
        """Resample track from src_fps to dst_fps."""
        if src_fps == dst_fps:
            return track

        if len(track) <= 1:
            return np.asarray(track, dtype=np.float32).copy()
        src_duration = len(track) / float(src_fps)
        dst_frames = max(1, int(round(src_duration * dst_fps)))

        if dst_frames == len(track):
            return np.asarray(track, dtype=np.float32).copy()

        new_track = np.zeros((dst_frames, 7), dtype=np.float32)
        src_times = np.arange(len(track), dtype=np.float64) / src_fps
        dst_times = np.minimum(np.arange(dst_frames, dtype=np.float64) / dst_fps, src_times[-1])

        for ch in range(7):
            if ch < 3:  # Position - linear
                new_track[:, ch] = np.interp(dst_times, src_times, track[:, ch])
            else:  # Rotation - SLERP
                new_track[:, ch] = self._slerp_interpolate(dst_times, src_times, track[:, ch])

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

    def _quat_multiply(self, q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
        w1, x1, y1, z1 = q1[3], q1[0], q1[1], q1[2]
        w2, x2, y2, z2 = q2[3], q2[0], q2[1], q2[2]
        return np.array([
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
        ], dtype=np.float32)

    def save_mapping(self, mappings: List[BoneMapping], output_path: Path):
        """Save bone mapping to file."""
        import json
        data = [
            {
                "source_bone": m.source_bone,
                "target_bone": m.target_bone,
                "position_scale": m.position_scale,
                "rotation_offset": m.rotation_offset.tolist() if m.rotation_offset is not None else None,
                "mirror": m.mirror,
            }
            for m in mappings
        ]
        output_path.write_text(json.dumps(data, indent=2))

    def load_mapping(self, input_path: Path) -> List[BoneMapping]:
        """Load bone mapping from file."""
        import json
        data = json.loads(input_path.read_text())
        mappings = []
        for m in data:
            rot_offset = np.array(m["rotation_offset"], dtype=np.float32) if m["rotation_offset"] else None
            mappings.append(BoneMapping(
                source_bone=m["source_bone"],
                target_bone=m["target_bone"],
                position_scale=m["position_scale"],
                rotation_offset=rot_offset,
                mirror=m["mirror"],
            ))
        return mappings