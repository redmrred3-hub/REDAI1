"""Rigging Engine — Auto-rigging, skinning weights, bone hierarchy generation."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import trimesh

from core.exceptions import ValidationError
from engines.animation.engine import AnimationClip, Skeleton

log = logging.getLogger("red_ai.animation.rigging")


@dataclass
class RigPreset:
    """Predefined rig template."""
    name: str
    bone_definitions: List[Dict[str, Any]]  # name, parent, position, rotation, scale
    ik_chains: List[Dict[str, Any]]  # IK chain definitions
    skinning_groups: Dict[str, List[str]]  # bone_name -> vertex group names


# Predefined rig presets
RIG_PRESETS = {
    "biped_simple": RigPreset(
        name="biped_simple",
        bone_definitions=[
            # Root
            {"name": "root", "parent": None, "pos": [0, 0, 0], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            # Spine
            {"name": "spine_01", "parent": "root", "pos": [0, 0, 0.1], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "spine_02", "parent": "spine_01", "pos": [0, 0, 0.15], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "spine_03", "parent": "spine_02", "pos": [0, 0, 0.15], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            # Neck/Head
            {"name": "neck_01", "parent": "spine_03", "pos": [0, 0, 0.12], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "head", "parent": "neck_01", "pos": [0, 0, 0.1], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            # Left Arm
            {"name": "clavicle_l", "parent": "spine_03", "pos": [-0.08, 0, 0.1], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "upperarm_l", "parent": "clavicle_l", "pos": [-0.15, 0, 0], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "lowerarm_l", "parent": "upperarm_l", "pos": [-0.25, 0, 0], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "hand_l", "parent": "lowerarm_l", "pos": [-0.2, 0, 0], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            # Right Arm
            {"name": "clavicle_r", "parent": "spine_03", "pos": [0.08, 0, 0.1], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "upperarm_r", "parent": "clavicle_r", "pos": [0.15, 0, 0], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "lowerarm_r", "parent": "upperarm_r", "pos": [0.25, 0, 0], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "hand_r", "parent": "lowerarm_r", "pos": [0.2, 0, 0], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            # Left Leg
            {"name": "thigh_l", "parent": "root", "pos": [-0.08, 0, -0.1], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "calf_l", "parent": "thigh_l", "pos": [0, 0, -0.4], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "foot_l", "parent": "calf_l", "pos": [0, 0.05, -0.4], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "toe_l", "parent": "foot_l", "pos": [0, 0.15, 0], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            # Right Leg
            {"name": "thigh_r", "parent": "root", "pos": [0.08, 0, -0.1], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "calf_r", "parent": "thigh_r", "pos": [0, 0, -0.4], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "foot_r", "parent": "calf_r", "pos": [0, 0.05, -0.4], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "toe_r", "parent": "foot_r", "pos": [0, 0.15, 0], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
        ],
        ik_chains=[
            {"name": "arm_l", "root": "upperarm_l", "mid": "lowerarm_l", "tip": "hand_l"},
            {"name": "arm_r", "root": "upperarm_r", "mid": "lowerarm_r", "tip": "hand_r"},
            {"name": "leg_l", "root": "thigh_l", "mid": "calf_l", "tip": "foot_l"},
            {"name": "leg_r", "root": "thigh_r", "mid": "calf_r", "tip": "foot_r"},
        ],
        skinning_groups={
            "spine": ["spine_01", "spine_02", "spine_03"],
            "neck": ["neck_01", "head"],
            "arm_l": ["clavicle_l", "upperarm_l", "lowerarm_l", "hand_l"],
            "arm_r": ["clavicle_r", "upperarm_r", "lowerarm_r", "hand_r"],
            "leg_l": ["thigh_l", "calf_l", "foot_l", "toe_l"],
            "leg_r": ["thigh_r", "calf_r", "foot_r", "toe_r"],
        }
    ),
    "quadruped": RigPreset(
        name="quadruped",
        bone_definitions=[
            {"name": "root", "parent": None, "pos": [0, 0, 0], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "spine_01", "parent": "root", "pos": [0, 0.3, 0.1], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "spine_02", "parent": "spine_01", "pos": [0, 0.3, 0], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "spine_03", "parent": "spine_02", "pos": [0, 0.25, 0], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "neck_01", "parent": "spine_03", "pos": [0, 0.2, 0.1], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "head", "parent": "neck_01", "pos": [0, 0.15, 0.1], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            # Front legs
            {"name": "shoulder_fl", "parent": "spine_03", "pos": [-0.1, 0.2, 0.05], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "upperarm_fl", "parent": "shoulder_fl", "pos": [0, 0, -0.25], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "lowerarm_fl", "parent": "upperarm_fl", "pos": [0, 0, -0.25], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "paw_fl", "parent": "lowerarm_fl", "pos": [0, 0.05, -0.1], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "shoulder_fr", "parent": "spine_03", "pos": [0.1, 0.2, 0.05], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "upperarm_fr", "parent": "shoulder_fr", "pos": [0, 0, -0.25], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "lowerarm_fr", "parent": "upperarm_fr", "pos": [0, 0, -0.25], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "paw_fr", "parent": "lowerarm_fr", "pos": [0, 0.05, -0.1], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            # Hind legs
            {"name": "hip_bl", "parent": "root", "pos": [-0.1, -0.3, 0.05], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "thigh_bl", "parent": "hip_bl", "pos": [0, 0, -0.3], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "calf_bl", "parent": "thigh_bl", "pos": [0, 0, -0.3], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "paw_bl", "parent": "calf_bl", "pos": [0, 0.05, -0.1], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "hip_br", "parent": "root", "pos": [0.1, -0.3, 0.05], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "thigh_br", "parent": "hip_br", "pos": [0, 0, -0.3], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "calf_br", "parent": "thigh_br", "pos": [0, 0, -0.3], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "paw_br", "parent": "calf_br", "pos": [0, 0.05, -0.1], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            # Tail
            {"name": "tail_01", "parent": "root", "pos": [0, -0.4, 0.05], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "tail_02", "parent": "tail_01", "pos": [0, -0.15, 0], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "tail_03", "parent": "tail_02", "pos": [0, -0.15, 0], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
        ],
        ik_chains=[
            {"name": "front_leg_l", "root": "upperarm_fl", "mid": "lowerarm_fl", "tip": "paw_fl"},
            {"name": "front_leg_r", "root": "upperarm_fr", "mid": "lowerarm_fr", "tip": "paw_fr"},
            {"name": "hind_leg_l", "root": "thigh_bl", "mid": "calf_bl", "tip": "paw_bl"},
            {"name": "hind_leg_r", "root": "thigh_br", "mid": "calf_br", "tip": "paw_br"},
        ],
        skinning_groups={}
    ),
    "mechanical": RigPreset(
        name="mechanical",
        bone_definitions=[
            {"name": "root", "parent": None, "pos": [0, 0, 0], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "chassis", "parent": "root", "pos": [0, 0, 0.1], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "turret_base", "parent": "chassis", "pos": [0, 0, 0.3], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "turret", "parent": "turret_base", "pos": [0, 0, 0.2], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "gun", "parent": "turret", "pos": [0, 0, 0.5], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "wheel_fl", "parent": "chassis", "pos": [-0.5, 0.6, -0.1], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "wheel_fr", "parent": "chassis", "pos": [0.5, 0.6, -0.1], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "wheel_rl", "parent": "chassis", "pos": [-0.5, -0.6, -0.1], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "wheel_rr", "parent": "chassis", "pos": [0.5, -0.6, -0.1], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "track_fl", "parent": "chassis", "pos": [-0.5, 0.6, -0.1], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "track_fr", "parent": "chassis", "pos": [0.5, 0.6, -0.1], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "track_rl", "parent": "chassis", "pos": [-0.5, -0.6, -0.1], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
            {"name": "track_rr", "parent": "chassis", "pos": [0.5, -0.6, -0.1], "rot": [0, 0, 0, 1], "scale": [1, 1, 1]},
        ],
        ik_chains=[],
        skinning_groups={}
    ),
}


class RiggingEngine:
    """Auto-rigging and skinning engine."""

    def __init__(self, core: Any):
        self.core = core
        self.presets = RIG_PRESETS

    def list_presets(self) -> Dict[str, Dict[str, Any]]:
        """List available rig presets."""
        return {
            name: {
                "bone_count": len(preset.bone_definitions),
                "ik_chains": len(preset.ik_chains),
                "has_skinning_groups": len(preset.skinning_groups) > 0,
            }
            for name, preset in self.presets.items()
        }

    def auto_rig(self, mesh: trimesh.Trimesh, preset_name: str = "biped_simple",
                 scale_to_mesh: bool = True) -> Skeleton:
        """Generate a rig for the given mesh using a preset."""
        preset = self.presets.get(preset_name)
        if not preset:
            raise ValidationError(f"Unknown rig preset: {preset_name}", code="UNKNOWN_RIG_PRESET")

        # Get mesh bounds for scaling
        bounds = mesh.bounds
        extents = bounds[1] - bounds[0] if bounds is not None else np.array([1.0, 1.0, 1.0])
        center = (bounds[0] + bounds[1]) / 2 if bounds is not None else np.array([0.0, 0.0, 0.0])

        # Build bone definitions with mesh-relative positions
        bones = []
        for bone_def in preset.bone_definitions:
            bone = bone_def.copy()
            if scale_to_mesh:
                # Scale positions to mesh extents
                bone["pos"] = np.array(bone["pos"]) * extents + center
            bones.append(bone)

        # Create skeleton
        skeleton = Skeleton(
            name=f"{preset_name}_rig",
            bones=bones,
        )

        # Store IK chain info in bone metadata
        for ik_chain in preset.ik_chains:
            for bone in skeleton.bones:
                # Store each chain once on its end-effector bone; otherwise the
                # Blender operation builder would emit duplicate constraints.
                if bone["name"] == ik_chain["tip"]:
                    bone.setdefault("ik_chains", []).append(ik_chain)

        log.info(f"Auto-rigged mesh with {preset_name} ({len(bones)} bones)")
        return skeleton

    def compute_skinning_weights(self, mesh: trimesh.Trimesh, skeleton: Skeleton,
                                 method: str = "heat_diffusion", max_influences: int = 4) -> Dict[str, np.ndarray]:
        """Compute skinning weights for mesh vertices."""
        vertices = np.asarray(mesh.vertices, dtype=np.float32)
        num_vertices = len(vertices)
        bone_names = [b["name"] for b in skeleton.bones]
        num_bones = len(bone_names)
        max_influences = int(max_influences)
        if num_vertices == 0 or num_bones == 0:
            raise ValidationError("Skinning requires a non-empty mesh and skeleton.", code="EMPTY_SKINNING_INPUT")
        if max_influences < 1:
            raise ValidationError("max_influences must be at least one.", code="INVALID_SKINNING_INFLUENCES")
        max_influences = min(max_influences, num_bones)

        weights = np.zeros((num_vertices, num_bones), dtype=np.float32)

        if method == "heat_diffusion":
            weights = self._heat_diffusion_skinning(vertices, skeleton, max_influences)
        elif method == "distance":
            weights = self._distance_based_skinning(vertices, skeleton, max_influences)
        elif method == "voxel":
            weights = self._voxel_heat_skinning(vertices, skeleton, max_influences)
        else:
            raise ValidationError(f"Unknown skinning method: {method}", code="UNKNOWN_SKINNING_METHOD")

        # Normalize weights per vertex
        row_sums = weights.sum(axis=1, keepdims=True)
        empty_rows = row_sums[:, 0] <= 1e-12
        row_sums[empty_rows] = 1.0
        weights = weights / row_sums
        if np.any(empty_rows):
            bone_positions = np.asarray([bone["pos"] for bone in skeleton.bones], dtype=np.float32)
            nearest = np.argmin(
                np.linalg.norm(vertices[empty_rows, None, :] - bone_positions[None, :, :], axis=2),
                axis=1,
            )
            weights[np.flatnonzero(empty_rows), nearest] = 1.0

        # Convert to dict format
        result = {name: weights[:, i] for i, name in enumerate(bone_names)}
        log.info(f"Computed skinning weights using {method} method")
        return result

    def _heat_diffusion_skinning(self, vertices: np.ndarray, skeleton: Skeleton,
                                 max_influences: int) -> np.ndarray:
        """Heat diffusion skinning (simplified voxel heat method)."""
        num_vertices = len(vertices)
        num_bones = len(skeleton.bones)
        weights = np.zeros((num_vertices, num_bones), dtype=np.float32)

        # Get bone positions
        bone_positions = np.array([b["pos"] for b in skeleton.bones], dtype=np.float32)

        # For each bone, compute geodesic distance approximation (Euclidean for speed)
        for i, bone_pos in enumerate(bone_positions):
            # Euclidean distance
            dists = np.linalg.norm(vertices - bone_pos, axis=1)

            # Convert to weights with falloff
            # Use inverse square with clamping
            bone_weights = 1.0 / (1.0 + dists * dists * 10.0)
            weights[:, i] = bone_weights

        # Keep only top N influences per vertex
        if max_influences < num_bones:
            remove_count = num_bones - max_influences
            remove_indices = np.argpartition(weights, remove_count - 1, axis=1)[:, :remove_count]
            np.put_along_axis(weights, remove_indices, 0.0, axis=1)

        return weights

    def _distance_based_skinning(self, vertices: np.ndarray, skeleton: Skeleton,
                                 max_influences: int) -> np.ndarray:
        """Simple distance-based skinning."""
        num_vertices = len(vertices)
        num_bones = len(skeleton.bones)
        weights = np.zeros((num_vertices, num_bones), dtype=np.float32)

        bone_positions = np.array([b["pos"] for b in skeleton.bones], dtype=np.float32)

        for i, bone_pos in enumerate(bone_positions):
            dists = np.linalg.norm(vertices - bone_pos, axis=1)
            # Gaussian falloff
            sigma = np.mean(dists) * 0.3
            weights[:, i] = np.exp(-(dists ** 2) / (2 * sigma ** 2 + 1e-6))

        if max_influences < num_bones:
            remove_count = num_bones - max_influences
            remove_indices = np.argpartition(weights, remove_count - 1, axis=1)[:, :remove_count]
            np.put_along_axis(weights, remove_indices, 0.0, axis=1)

        return weights

    def _voxel_heat_skinning(self, vertices: np.ndarray, skeleton: Skeleton,
                             max_influences: int) -> np.ndarray:
        """Voxel-based heat diffusion (approximation using KD-tree)."""
        try:
            from scipy.spatial import cKDTree
        except ImportError:
            log.warning("scipy not available, falling back to distance skinning")
            return self._distance_based_skinning(vertices, skeleton, max_influences)

        num_vertices = len(vertices)
        num_bones = len(skeleton.bones)
        weights = np.zeros((num_vertices, num_bones), dtype=np.float32)

        bone_positions = np.array([b["pos"] for b in skeleton.bones], dtype=np.float32)
        tree = cKDTree(vertices)

        # For each bone, diffuse heat from bone position
        for i, bone_pos in enumerate(bone_positions):
            # Find nearby vertices
            radius = np.linalg.norm(vertices.max(axis=0) - vertices.min(axis=0)) * 0.3
            indices = tree.query_ball_point(bone_pos, radius)

            if not indices:
                continue

            # Compute heat diffusion weights
            nearby_verts = vertices[indices]
            dists = np.linalg.norm(nearby_verts - bone_pos, axis=1)
            heat = np.exp(-dists * 5.0)
            weights[indices, i] = heat

        if max_influences < num_bones:
            remove_count = num_bones - max_influences
            remove_indices = np.argpartition(weights, remove_count - 1, axis=1)[:, :remove_count]
            np.put_along_axis(weights, remove_indices, 0.0, axis=1)

        return weights

    def create_rig_in_blender(self, skeleton: Skeleton, mesh_path: str,
                              armature_name: str = "Armature",
                              weights_path: Optional[str] = None) -> Dict[str, Any]:
        """Build a custom Blender armature and optionally transfer computed CPU weights."""
        positions = {
            str(bone["name"]): np.asarray(bone.get("bind_pos", bone.get("pos", [0, 0, 0])), dtype=float)
            for bone in skeleton.bones
        }
        children: Dict[str, List[str]] = {name: [] for name in positions}
        for bone in skeleton.bones:
            parent = bone.get("parent")
            if parent in children:
                children[str(parent)].append(str(bone["name"]))
        bone_definitions = []
        for bone in skeleton.bones:
            name = str(bone["name"])
            head = positions[name]
            child_names = children[name]
            tail = positions[child_names[0]] if child_names else head + np.array([0.0, 0.0, 0.05])
            if np.linalg.norm(tail - head) < 1e-5:
                tail = head + np.array([0.0, 0.0, 0.05])
            bone_definitions.append({
                "name": name,
                "parent": bone.get("parent"),
                "head": head.tolist(),
                "tail": tail.tolist(),
            })
        armature_params = {
            "name": str(armature_name),
            "preset": "custom",
            "bone_definitions": bone_definitions,
            "bind_weights": "NONE" if weights_path else "AUTOMATIC",
        }
        if weights_path:
            armature_params["weights_path"] = str(weights_path)
        operations = [
            {"action": "import_asset", "params": {"filepath": str(mesh_path)}},
            {"action": "create_armature", "params": armature_params},
        ]
        return {
            "operations": operations,
            "armature_name": armature_name,
            "bone_count": len(skeleton.bones),
            "blender_preset": "custom",
            "custom_weights": bool(weights_path),
        }

    def export_rig_bundle(
        self, skeleton: Skeleton, weights: Dict[str, np.ndarray], output_dir: Path
    ) -> Dict[str, Any]:
        """Write a compact skeleton JSON, compressed skinning weights, and manifest."""
        import json

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        skeleton_path = output_dir / "skeleton.json"
        weights_path = output_dir / "skinning_weights.npz"
        manifest_path = output_dir / "rig_manifest.json"

        ik_chains = []
        for bone in skeleton.bones:
            for chain in bone.get("ik_chains", []):
                if chain not in ik_chains:
                    ik_chains.append(chain)
        skeleton_payload = {
            "name": skeleton.name,
            "coordinate_system": "Z-up",
            "ik_chains": ik_chains,
            "bones": [
                {
                    "name": bone["name"],
                    "parent": bone.get("parent"),
                    "bind_pos": np.asarray(bone.get("bind_pos", bone["pos"]), dtype=float).tolist(),
                    "bind_rot": np.asarray(bone.get("bind_rot", bone.get("rot", [0, 0, 0, 1])), dtype=float).tolist(),
                    "scale": np.asarray(bone.get("scale", [1, 1, 1]), dtype=float).tolist(),
                }
                for bone in skeleton.bones
            ],
        }
        np.savez_compressed(weights_path, **{
            name: np.asarray(values, dtype=np.float32) for name, values in weights.items()
        })
        skeleton_path.write_text(json.dumps(skeleton_payload, indent=2), encoding="utf-8")

        vertex_count = len(next(iter(weights.values()))) if weights else 0
        manifest = {
            "skeleton": str(skeleton_path),
            "skinning_weights": str(weights_path),
            "bone_count": len(skeleton.bones),
            "vertex_count": int(vertex_count),
            "weight_format": "compressed_npz",
            "coordinate_system": "Z-up",
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return {
            "skeleton_path": str(skeleton_path),
            "weights_path": str(weights_path),
            "manifest_path": str(manifest_path),
            "bone_count": len(skeleton.bones),
            "vertex_count": int(vertex_count),
        }

    def export_rig_data(self, skeleton: Skeleton, weights: Dict[str, np.ndarray],
                        output_path: Path) -> Dict[str, Any]:
        """Export rig data for runtime use."""
        import json

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "skeleton": {
                "name": skeleton.name,
                "bones": [
                    {
                        "name": b["name"],
                        "parent": b.get("parent"),
                        "bind_pos": np.asarray(b.get("bind_pos", b["pos"]), dtype=float).tolist(),
                        "bind_rot": np.asarray(b.get("bind_rot", b.get("rot", [0, 0, 0, 1])), dtype=float).tolist(),
                        "scale": np.asarray(b.get("scale", [1, 1, 1]), dtype=float).tolist(),
                    }
                    for b in skeleton.bones
                ]
            },
            "skinning_weights": {
                name: w.tolist() for name, w in weights.items()
            }
        }

        output_path.write_text(json.dumps(data, indent=2))
        return {"path": str(output_path), "format": "json"}