"""CPU regression tests for the procedural terrain subsystem."""
from pathlib import Path

import numpy as np
import trimesh

from engines.terrain.engine import TerrainConfig


def _small_terrain(core, seed=123):
    return core.terrain.generate_terrain(
        config=TerrainConfig(
            size=(32, 32),
            world_size=(240.0, 180.0),
            min_height=0.0,
            max_height=80.0,
            seed=seed,
            noise_octaves=4,
            erosion_iterations=0,
            lod_levels=5,
            grass_density=0.02,
            rock_density=0.01,
            tree_density=0.01,
        )
    )


def test_terrain_pipeline_builds_valid_z_up_lods(isolated_core):
    terrain = _small_terrain(isolated_core)

    assert terrain.heightmap.shape == (32, 32)
    assert terrain.splatmap.shape == (32, 32, 5)
    assert np.isfinite(terrain.heightmap).all()
    assert np.isfinite(terrain.normalmap).all()
    assert np.allclose(terrain.splatmap.sum(axis=-1), 1.0, atol=1e-5)
    assert len(terrain.mesh_lods) == 5

    base = terrain.mesh_lods[0]
    assert base["vertices"].shape == (32 * 32, 3)
    assert base["indices"].shape == (2 * 31 * 31, 3)
    assert float(np.mean(base["normals"][:, 2])) > 0.0

    for lod in terrain.mesh_lods:
        assert lod["vertices"].shape[1] == 3
        assert lod["indices"].shape[1] == 3
        assert lod["uvs"].shape == (len(lod["vertices"]), 2)
        assert np.isfinite(lod["vertices"]).all()
        assert np.isfinite(lod["normals"]).all()
        assert np.allclose(lod["vertices"][:, 0].min(), -120.0)
        assert np.allclose(lod["vertices"][:, 0].max(), 120.0)
        assert np.allclose(lod["vertices"][:, 1].min(), -90.0)
        assert np.allclose(lod["vertices"][:, 1].max(), 90.0)
        assert np.all(lod["vertices"][:, 2] >= 0.0)
        assert np.all(lod["vertices"][:, 2] <= 80.0)


def test_terrain_instances_are_reproducible(isolated_core):
    first = _small_terrain(isolated_core, seed=987)
    second = _small_terrain(isolated_core, seed=987)

    for kind in ("grass", "rocks", "trees"):
        a = first.instances[kind]
        b = second.instances[kind]
        assert len(a) == len(b)
        for item_a, item_b in zip(a, b):
            assert item_a.name == item_b.name
            assert np.allclose(item_a.position, item_b.position)
            assert np.allclose(item_a.rotation, item_b.rotation)
            assert np.allclose(item_a.scale, item_b.scale)
            assert -120.0 <= item_a.position[0] <= 120.0
            assert -90.0 <= item_a.position[1] <= 90.0
            assert 0.0 <= item_a.position[2] <= 80.0


def test_terrain_export_package_and_height_queries(isolated_core, tmp_path: Path):
    terrain = _small_terrain(isolated_core, seed=321)
    exports = isolated_core.terrain.export_terrain(terrain, tmp_path / "terrain")

    assert exports["heightmap"]
    assert exports["mesh"]
    assert exports["textures"]
    assert exports["instances"]
    assert exports["collision"]
    assert all(Path(p).is_file() for group in exports.values() for p in group)

    lod_glb = Path(exports["mesh"][0])
    loaded = trimesh.load(str(lod_glb), force="mesh")
    assert len(loaded.vertices) > 0
    assert getattr(loaded.visual, "uv", None) is not None

    center_height = isolated_core.terrain.collision.get_terrain_height_at(terrain, 0.0, 0.0)
    assert np.isfinite(center_height)
    collision = isolated_core.terrain.collision.check_collision_point(
        terrain, np.array([0.0, 0.0, center_height - 1.0], dtype=np.float32)
    )
    assert collision["collision"] is True


def test_terrain_detail_textures_are_deterministic(isolated_core):
    engine = isolated_core.terrain.texturing
    first = engine.generate_detail_textures(base_size=128, seed=77)
    second = engine.generate_detail_textures(base_size=128, seed=77)
    assert first.keys() == second.keys()
    for name in first:
        assert np.array_equal(first[name], second[name])


def test_meshlet_fallback_partitions_every_triangle_within_limits(isolated_core):
    terrain = _small_terrain(isolated_core, seed=444)
    lod = terrain.mesh_lods[0]
    result = isolated_core.terrain.mesher._fallback_meshlets(
        lod["vertices"], lod["indices"], max_vertices=32, max_triangles=24
    )
    assert result["meshlet_count"] > 0
    assert sum(len(chunk) // 3 for chunk in result["meshlet_triangles"]) == len(lod["indices"])
    for vertex_ids, local_triangles in zip(result["meshlet_vertices"], result["meshlet_triangles"]):
        assert len(vertex_ids) <= 32
        assert len(local_triangles) // 3 <= 24
        assert int(local_triangles.max()) < len(vertex_ids)


def test_terrain_position_quantization_preserves_bounds(isolated_core):
    terrain = _small_terrain(isolated_core, seed=555)
    lod = terrain.mesh_lods[0]
    result = isolated_core.terrain.mesher.quantize_mesh(
        lod["vertices"], lod["indices"], pos_bits=14
    )
    assert result["quantization"]["applied"] is True
    assert np.allclose(result["vertices"].min(axis=0), lod["vertices"].min(axis=0))
    assert np.allclose(result["vertices"].max(axis=0), lod["vertices"].max(axis=0))
    assert result["indices"].shape == lod["indices"].shape

def test_biome_prompt_presets_use_stable_seed(isolated_core):
    engine = isolated_core.terrain
    prompts = ("mountain peaks", "dense forest", "swamp wetland", "open plains")
    for prompt in prompts:
        first = engine._apply_prompt_to_config(TerrainConfig(seed=7), prompt)
        second = engine._apply_prompt_to_config(TerrainConfig(seed=7), prompt)
        assert first.seed == second.seed
        assert 0 <= first.seed < 10000
