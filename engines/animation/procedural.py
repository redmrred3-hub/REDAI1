"""Procedural Animation — Walk cycles, idle variations, motion synthesis."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from engines.animation.engine import AnimationClip, Skeleton
from engines.animation.library import AnimationLibrary

log = logging.getLogger("red_ai.animation.procedural")


@dataclass
class MotionParameters:
    """Parameters for procedural motion generation."""
    # Locomotion
    speed: float = 1.0
    stride_length: float = 1.0
    step_height: float = 0.1
    foot_spacing: float = 0.2

    # Posture
    spine_stiffness: float = 1.0
    arm_swing: float = 1.0
    head_bob: float = 1.0

    # Timing
    duty_cycle: float = 0.5  # Fraction of cycle foot is on ground
    double_support: float = 0.1  # Fraction both feet on ground

    # Style
    bounciness: float = 0.0
    heaviness: float = 0.0
    sneaking: float = 0.0


class ProceduralAnimation:
    """Advanced procedural animation generation."""

    def __init__(self, core: Any):
        self.core = core
        self.library = AnimationLibrary(core)

    def generate_locomotion(self, skeleton: Skeleton, motion_type: str = "walk",
                            params: Optional[MotionParameters] = None) -> AnimationClip:
        """Generate locomotion animation (walk, run, sprint, sneak)."""
        params = params or MotionParameters()
        if not np.isfinite(float(params.speed)) or float(params.speed) <= 0:
            raise ValueError("Motion speed must be finite and greater than zero.")

        if motion_type == "walk":
            return self._generate_walk(skeleton, params)
        elif motion_type == "run":
            return self._generate_run(skeleton, params)
        elif motion_type == "sprint":
            return self._generate_sprint(skeleton, params)
        elif motion_type == "sneak":
            return self._generate_sneak(skeleton, params)
        elif motion_type == "limp":
            return self._generate_limp(skeleton, params)
        else:
            raise ValueError(f"Unknown motion type: {motion_type}")

    def _generate_walk(self, skeleton: Skeleton, params: MotionParameters) -> AnimationClip:
        """Generate walk cycle using biomechanical model."""
        duration = 1.0 / float(params.speed)
        fps = 30
        num_frames = max(2, int(round(duration * fps)))
        duration = num_frames / fps

        tracks = {}
        phase_offset = 0.0

        # Identify bone groups
        leg_bones_l = self._find_bone_chain(skeleton, ["thigh_l", "calf_l", "foot_l", "toe_l"])
        leg_bones_r = self._find_bone_chain(skeleton, ["thigh_r", "calf_r", "foot_r", "toe_r"])
        arm_bones_l = self._find_bone_chain(skeleton, ["clavicle_l", "upperarm_l", "lowerarm_l", "hand_l"])
        arm_bones_r = self._find_bone_chain(skeleton, ["clavicle_r", "upperarm_r", "lowerarm_r", "hand_r"])
        spine_bones = [b["name"] for b in skeleton.bones if "spine" in b["name"] or "neck" in b["name"] or "head" in b["name"]]

        for frame in range(num_frames):
            t = frame / num_frames
            phase = t * 2 * np.pi

            for bone in skeleton.bones:
                bone_name = bone["name"]
                bind_pos = np.array(bone.get("bind_pos", bone.get("pos", [0, 0, 0])), dtype=np.float32)
                bind_rot = np.array(bone.get("bind_rot", [0, 0, 0, 1]), dtype=np.float32)

                pos_offset = np.zeros(3, dtype=np.float32)
                rot_offset = np.array([0, 0, 0, 1], dtype=np.float32)

                # Left leg
                if bone_name in leg_bones_l:
                    idx = leg_bones_l.index(bone_name)
                    pos_offset, rot_offset = self._leg_ik_offset(
                        idx, phase, params, side="left"
                    )
                # Right leg (half phase offset)
                elif bone_name in leg_bones_r:
                    idx = leg_bones_r.index(bone_name)
                    pos_offset, rot_offset = self._leg_ik_offset(
                        idx, phase + np.pi, params, side="right"
                    )
                # Left arm (counter-phase to right leg)
                elif bone_name in arm_bones_l:
                    idx = arm_bones_l.index(bone_name)
                    pos_offset, rot_offset = self._arm_swing_offset(
                        idx, phase + np.pi, params, side="left"
                    )
                # Right arm (counter-phase to left leg)
                elif bone_name in arm_bones_r:
                    idx = arm_bones_r.index(bone_name)
                    pos_offset, rot_offset = self._arm_swing_offset(
                        idx, phase, params, side="right"
                    )
                # Spine
                elif bone_name in spine_bones:
                    pos_offset, rot_offset = self._spine_offset(bone_name, phase, params)

                final_pos = bind_pos + pos_offset * params.stride_length
                final_rot = self._quat_multiply(bind_rot, rot_offset)

                if bone_name not in tracks:
                    tracks[bone_name] = np.zeros((num_frames, 7), dtype=np.float32)
                tracks[bone_name][frame] = np.concatenate([final_pos, final_rot])

        return AnimationClip(
            name=f"walk_{params.speed:.1f}x",
            duration=duration,
            fps=fps,
            tracks=tracks,
            skeleton_hierarchy=[{"name": b["name"], "parent": b.get("parent")} for b in skeleton.bones],
            metadata={"type": "procedural", "motion": "walk", "params": vars(params)}
        )

    def _generate_run(self, skeleton: Skeleton, params: MotionParameters) -> AnimationClip:
        """Generate run cycle - faster, more flight phase."""
        run_params = MotionParameters(
            speed=params.speed * 2.5,
            stride_length=params.stride_length * 1.8,
            step_height=params.step_height * 2.0,
            arm_swing=params.arm_swing * 1.5,
            duty_cycle=0.35,  # Less ground contact
            bounciness=0.3,
        )
        clip = self._generate_walk(skeleton, run_params)
        clip.name = f"run_{params.speed:.1f}x"
        clip.metadata["motion"] = "run"
        return clip

    def _generate_sprint(self, skeleton: Skeleton, params: MotionParameters) -> AnimationClip:
        """Generate sprint cycle - maximum speed."""
        sprint_params = MotionParameters(
            speed=params.speed * 4.0,
            stride_length=params.stride_length * 2.5,
            step_height=params.step_height * 2.5,
            arm_swing=params.arm_swing * 2.0,
            duty_cycle=0.25,
            bounciness=0.5,
        )
        clip = self._generate_walk(skeleton, sprint_params)
        clip.name = f"sprint_{params.speed:.1f}x"
        clip.metadata["motion"] = "sprint"
        return clip

    def _generate_sneak(self, skeleton: Skeleton, params: MotionParameters) -> AnimationClip:
        """Generate sneaking/crouch walk."""
        sneak_params = MotionParameters(
            speed=params.speed * 0.3,
            stride_length=params.stride_length * 0.5,
            step_height=params.step_height * 0.3,
            arm_swing=params.arm_swing * 0.2,
            duty_cycle=0.6,
            heaviness=0.5,
        )
        # Modify base walk for sneaking
        clip = self._generate_walk(skeleton, sneak_params)
        clip.name = f"sneak_{params.speed:.1f}x"
        clip.metadata["motion"] = "sneak"

        # Add crouch offset to all frames
        for bone_name, track in clip.tracks.items():
            bind_pos = np.array([b for b in skeleton.bones if b["name"] == bone_name][0].get("bind_pos", [0,0,0]))
            if "root" in bone_name or "spine" in bone_name or "thigh" in bone_name:
                track[:, 2] -= 0.3  # Lower body
                if "thigh" in bone_name:
                    track[:, 4] += 0.5  # Bend knees more (quat x)
        return clip

    def _generate_limp(self, skeleton: Skeleton, params: MotionParameters) -> AnimationClip:
        """Generate asymmetrical limp walk."""
        clip = self._generate_walk(skeleton, params)
        clip.name = f"limp_{params.speed:.1f}x"
        clip.metadata["motion"] = "limp"

        # Modify right leg to be stiffer/shorter
        leg_bones_r = self._find_bone_chain(skeleton, ["thigh_r", "calf_r", "foot_r", "toe_r"])
        for bone_name in leg_bones_r:
            if bone_name in clip.tracks:
                track = clip.tracks[bone_name]
                # Reduce range of motion for right leg
                track[:, :3] *= 0.5
                track[:, 3:] = self._slerp_towards_identity(track[:, 3:], 0.5)

        return clip

    def _leg_ik_offset(self, joint_idx: int, phase: float, params: MotionParameters,
                       side: str) -> Tuple[np.ndarray, np.ndarray]:
        """Compute leg joint offset for given phase."""
        pos = np.zeros(3, dtype=np.float32)
        rot = np.array([0, 0, 0, 1], dtype=np.float32)

        # Foot contact phase
        contact = self._contact_curve(phase, params.duty_cycle)
        swing = 1.0 - contact

        if joint_idx == 0:  # Thigh
            # Hip flexion/extension
            hip_angle = 0.6 * np.sin(phase) * swing + 0.3 * contact
            rot = self._euler_to_quat([hip_angle, 0, 0])
            pos[2] = -0.05 * contact  # Slight sink on contact
        elif joint_idx == 1:  # Calf
            # Knee flexion
            knee_angle = -1.2 * swing * (1 - contact * 0.5)
            rot = self._euler_to_quat([knee_angle, 0, 0])
        elif joint_idx == 2:  # Foot
            # Ankle rocker
            ankle_angle = 0.3 * contact - 0.2 * swing
            rot = self._euler_to_quat([ankle_angle, 0, 0])
            pos[2] = params.step_height * swing * np.sin(phase * 2)  # Foot lift
        elif joint_idx == 3:  # Toe
            toe_angle = 0.2 * contact
            rot = self._euler_to_quat([toe_angle, 0, 0])

        return pos, rot

    def _arm_swing_offset(self, joint_idx: int, phase: float, params: MotionParameters,
                          side: str) -> Tuple[np.ndarray, np.ndarray]:
        """Compute arm joint offset for given phase."""
        pos = np.zeros(3, dtype=np.float32)
        rot = np.array([0, 0, 0, 1], dtype=np.float32)

        swing_amplitude = 0.8 * params.arm_swing

        if joint_idx == 0:  # Clavicle
            rot = self._euler_to_quat([0, 0.1 * np.sin(phase * 2), 0])
        elif joint_idx == 1:  # Upper arm
            shoulder_angle = -swing_amplitude * np.sin(phase)
            rot = self._euler_to_quat([shoulder_angle, 0, 0])
        elif joint_idx == 2:  # Lower arm
            elbow_angle = 0.5 * swing_amplitude * np.sin(phase + 0.5)
            rot = self._euler_to_quat([elbow_angle, 0, 0])
        elif joint_idx == 3:  # Hand
            rot = self._euler_to_quat([0, 0.1 * np.sin(phase * 3), 0])

        return pos, rot

    def _spine_offset(self, bone_name: str, phase: float, params: MotionParameters) -> Tuple[np.ndarray, np.ndarray]:
        """Compute spine offset for given phase."""
        pos = np.zeros(3, dtype=np.float32)
        rot = np.array([0, 0, 0, 1], dtype=np.float32)

        stiffness = params.spine_stiffness
        bounce = params.bounciness * 0.05 * np.sin(phase * 2)

        if "spine_01" in bone_name:
            rot = self._euler_to_quat([0, 0.08 * stiffness * np.sin(phase * 2), bounce])
        elif "spine_02" in bone_name:
            rot = self._euler_to_quat([0, 0.12 * stiffness * np.sin(phase * 2), bounce * 1.5])
        elif "spine_03" in bone_name:
            rot = self._euler_to_quat([0, 0.15 * stiffness * np.sin(phase * 2), bounce * 2])
        elif "neck" in bone_name:
            rot = self._euler_to_quat([0.05 * stiffness * np.sin(phase * 2), 0, 0.02 * np.sin(phase)])
        elif "head" in bone_name:
            rot = self._euler_to_quat([0.03 * params.head_bob * np.sin(phase * 2), 0, 0])

        pos[2] = bounce
        return pos, rot

    def _contact_curve(self, phase: float, duty_cycle: float) -> float:
        """Compute foot contact (1) / swing (0) curve."""
        # Smooth step function for contact
        phase_mod = phase % (2 * np.pi)
        contact_phase = duty_cycle * 2 * np.pi

        if phase_mod < contact_phase:
            # Contact phase - smooth transition
            t = phase_mod / contact_phase
            return self._smoothstep(t)
        else:
            # Swing phase
            return 0.0

    def _smoothstep(self, t: float) -> float:
        return t * t * (3 - 2 * t)

    def _find_bone_chain(self, skeleton: Skeleton, base_names: List[str]) -> List[str]:
        """Find bones matching base names (with side suffixes)."""
        found = []
        for base in base_names:
            for bone in skeleton.bones:
                if base in bone["name"]:
                    found.append(bone["name"])
                    break
        return found

    def _euler_to_quat(self, euler: List[float]) -> np.ndarray:
        x, y, z = euler
        cx, sx = np.cos(x * 0.5), np.sin(x * 0.5)
        cy, sy = np.cos(y * 0.5), np.sin(y * 0.5)
        cz, sz = np.cos(z * 0.5), np.sin(z * 0.5)
        return np.array([
            sx * cy * cz - cx * sy * sz,
            cx * sy * cz + sx * cy * sz,
            cx * cy * sz - sx * sy * cz,
            cx * cy * cz + sx * sy * sz
        ], dtype=np.float32)

    def _quat_multiply(self, q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
        w1, x1, y1, z1 = q1[3], q1[0], q1[1], q1[2]
        w2, x2, y2, z2 = q2[3], q2[0], q2[1], q2[2]
        return np.array([
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
        ], dtype=np.float32)

    def _slerp_towards_identity(self, quats: np.ndarray, factor: float) -> np.ndarray:
        """SLERP quaternions towards identity."""
        identity = np.array([0, 0, 0, 1], dtype=np.float32)
        result = np.zeros_like(quats)
        for i in range(len(quats)):
            q = quats[i]
            dot = np.clip(np.dot(q, identity), -1.0, 1.0)
            if dot < 0:
                q = -q
                dot = -dot
            if dot > 0.9995:
                result[i] = q + factor * (identity - q)
            else:
                theta = np.arccos(dot)
                sin_theta = np.sin(theta)
                result[i] = (np.sin((1 - factor) * theta) * q + np.sin(factor * theta) * identity) / sin_theta
        return result

    def blend_animations(self, clips: List[AnimationClip], weights: List[float],
                         skeleton: Skeleton) -> AnimationClip:
        """Blend multiple animation clips."""
        if len(clips) != len(weights):
            raise ValueError("Number of clips must match number of weights")

        # Normalize weights
        weights = np.array(weights, dtype=np.float32)
        weights = weights / weights.sum()

        # Use first clip as base for timing
        base_clip = clips[0]
        duration = base_clip.duration
        fps = base_clip.fps
        num_frames = base_clip.num_frames()

        blended_tracks = {}

        # Collect all bone names
        all_bones = set()
        for clip in clips:
            all_bones.update(clip.tracks.keys())

        for bone_name in all_bones:
            blended_track = np.zeros((num_frames, 7), dtype=np.float32)
            blended_track[:, 3] = 1.0

            for clip, weight in zip(clips, weights):
                if bone_name not in clip.tracks:
                    continue
                track = clip.tracks[bone_name]

                # Resample if needed
                if len(track) != num_frames:
                    track = self._resample_track(track, clip.fps, fps)

                # Blend positions
                blended_track[:, :3] += track[:, :3] * weight

                # Blend rotations (SLERP)
                for frame in range(num_frames):
                    if frame == 0:
                        blended_track[frame, 3:] = track[frame, 3:]
                    else:
                        blended_track[frame, 3:] = self._quat_slerp(
                            blended_track[frame, 3:], track[frame, 3:], weight
                        )

            # Renormalize
            quats = blended_track[:, 3:]
            norms = np.linalg.norm(quats, axis=1, keepdims=True)
            blended_track[:, 3:] = quats / np.maximum(norms, 1e-8)

            blended_tracks[bone_name] = blended_track

        return AnimationClip(
            name="blended",
            duration=duration,
            fps=fps,
            tracks=blended_tracks,
            skeleton_hierarchy=base_clip.skeleton_hierarchy,
            metadata={"type": "blended", "source_clips": [c.name for c in clips]}
        )

    def _resample_track(self, track: np.ndarray, src_fps: int, dst_fps: int) -> np.ndarray:
        if src_fps == dst_fps:
            return track
        src_duration = len(track) / src_fps
        dst_frames = int(src_duration * dst_fps)
        new_track = np.zeros((dst_frames, 7), dtype=np.float32)
        src_times = np.arange(len(track)) / src_fps
        dst_times = np.arange(dst_frames) / dst_fps
        for ch in range(7):
            if ch < 3:
                new_track[:, ch] = np.interp(dst_times, src_times, track[:, ch])
            else:
                new_track[:, ch] = self._slerp_interpolate(dst_times, src_times, track[:, ch])
        quats = new_track[:, 3:]
        norms = np.linalg.norm(quats, axis=1, keepdims=True)
        new_track[:, 3:] = quats / np.maximum(norms, 1e-8)
        return new_track

    def _slerp_interpolate(self, dst_times, src_times, src_quats):
        try:
            from scipy.spatial.transform import Rotation as R
            rots = R.from_quat(src_quats[:, [0, 1, 2, 3]])
            slerp = R.from_slerp(src_times, rots)
            interp_rots = slerp(dst_times)
            return interp_rots.as_quat()
        except ImportError:
            result = np.zeros((len(dst_times), 4), dtype=np.float32)
            for ch in range(4):
                result[:, ch] = np.interp(dst_times, src_times, src_quats[:, ch])
            norms = np.linalg.norm(result, axis=1, keepdims=True)
            return result / np.maximum(norms, 1e-8)

    def _quat_slerp(self, q1: np.ndarray, q2: np.ndarray, t: float) -> np.ndarray:
        dot = np.clip(np.dot(q1, q2), -1.0, 1.0)
        if dot < 0:
            q2 = -q2
            dot = -dot
        if dot > 0.9995:
            return q1 + t * (q2 - q1)
        theta = np.arccos(dot)
        sin_theta = np.sin(theta)
        return (np.sin((1 - t) * theta) * q1 + np.sin(t * theta) * q2) / sin_theta