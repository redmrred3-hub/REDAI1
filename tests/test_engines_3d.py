"""Tests for Stages 3, 4, 5, 6: Text-to-3D, Image-to-3D, Geometry Processing, and PBR Materials."""
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
from PIL import Image
import pygltflib
import pytest
import trimesh

from core.exceptions import GenerationError


def test_text_to_3d_procedural_fallback_exports_glb_and_obj(isolated_core):
    res = isolated_core.text_to_3d.generate(
        prompt="Create a futuristic military vehicle 3m x 5m x 2m",
        allow_procedural_fallback=True,
        export_formats=["glb", "obj"],
    )
    assert res["neural_generation"] is False
    assert res["pipeline"] == "procedural_offline_fallback"
    assert Path(res["exports"]["glb"]["path"]).is_file()
    assert Path(res["exports"]["obj"]["path"]).is_file()
    assert res["geometry"]["valid_geometry"] is True
    assert res["geometry"]["has_uvs"] is True


def test_image_to_3d_input_validation(isolated_core, tmp_path: Path):
    with pytest.raises(GenerationError):
        isolated_core.image_to_3d.generate(tmp_path / "does_not_exist.png")

    bad_ext = tmp_path / "bad.txt"
    bad_ext.write_text("not an image", encoding="utf-8")
    with pytest.raises(GenerationError):
        isolated_core.image_to_3d.generate(bad_ext)


def test_text_to_3d_output_names_do_not_overwrite_existing_assets(tmp_path: Path):
    from engines.text_to_3d.pipeline import _unique_output_stem

    assert _unique_output_stem(tmp_path, "RED_AI_spaceship_42") == "RED_AI_spaceship_42"
    (tmp_path / "RED_AI_spaceship_42.glb").write_bytes(b"existing asset")
    assert _unique_output_stem(tmp_path, "RED_AI_spaceship_42") == "RED_AI_spaceship_42_2"
    (tmp_path / "RED_AI_spaceship_42_2_cutout.png").write_bytes(b"existing sidecar")
    assert _unique_output_stem(tmp_path, "RED_AI_spaceship_42") == "RED_AI_spaceship_42_3"


def test_text_to_3d_rejects_invalid_seed_and_export_formats_before_model_load(isolated_core):
    with patch.object(isolated_core.image_to_3d, "availability", side_effect=AssertionError("availability must not be queried")):
        for bad_seed in (True, -1, 4294967296, 1.5, "not-a-seed"):
            with pytest.raises(GenerationError) as error:
                isolated_core.text_to_3d.generate("A small robot", seed=bad_seed)
            assert error.value.code == "INVALID_GENERATION_PARAMETER"

        for bad_formats in ([], "glb", ["fbx.exe"], ["unsupported"]):
            with pytest.raises(GenerationError) as error:
                isolated_core.text_to_3d.generate("A small robot", export_formats=bad_formats)
            assert error.value.code == "INVALID_EXPORT_FORMAT"


def test_hunyuan_preserves_palette_png_transparency(isolated_core, tmp_path: Path, monkeypatch):
    import sys
    import types

    calls = {"rembg": 0}

    class UnexpectedBackgroundRemover:
        def __init__(self):
            calls["rembg"] += 1

        def __call__(self, image):
            return image.convert("RGBA")

    fake_rembg = types.ModuleType("hy3dshape.rembg")
    fake_rembg.BackgroundRemover = UnexpectedBackgroundRemover
    monkeypatch.setitem(sys.modules, "hy3dshape.rembg", fake_rembg)

    image = Image.new("P", (64, 64), 1)
    image.putpalette([255, 255, 255, 40, 80, 120] + [0, 0, 0] * 254)
    image.putpixel((32, 32), 0)
    path = tmp_path / "palette_transparency.png"
    image.save(path, transparency=0)

    prepared = isolated_core.image_to_3d._prepare_image(path, remove_background=True)
    assert prepared.mode == "RGBA"
    assert prepared.getchannel("A").getextrema()[0] == 0
    assert calls["rembg"] == 0


def test_hunyuan_asset_names_do_not_overwrite_existing_outputs(tmp_path: Path):
    from engines.image_to_3d.hunyuan_adapter import _unique_asset_stem

    assert _unique_asset_stem(tmp_path, "RED_AI_robot_1234") == "RED_AI_robot_1234"
    (tmp_path / "RED_AI_robot_1234.glb").write_bytes(b"existing asset")
    assert _unique_asset_stem(tmp_path, "RED_AI_robot_1234") == "RED_AI_robot_1234_2"
    (tmp_path / "RED_AI_robot_1234_2_cutout.png").write_bytes(b"existing sidecar")
    assert _unique_asset_stem(tmp_path, "RED_AI_robot_1234") == "RED_AI_robot_1234_3"


def test_hunyuan_rejects_corrupt_and_oversized_images_before_model_load(isolated_core, tmp_path: Path):
    from engines.image_to_3d.hunyuan_adapter import _load_validated_input_image

    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"not a real image")
    with pytest.raises(GenerationError) as corrupt_error:
        _load_validated_input_image(corrupt)
    assert corrupt_error.value.code == "INVALID_IMAGE_CONTENT"

    tiny = tmp_path / "tiny.png"
    Image.new("RGB", (8, 8), (10, 20, 30)).save(tiny)
    with pytest.raises(GenerationError) as dimensions_error:
        _load_validated_input_image(tiny)
    assert dimensions_error.value.code == "IMAGE_DIMENSIONS_EXCEEDED"

    # Invalid files are rejected before a heavyweight Hunyuan checkpoint is acquired.
    with patch.object(isolated_core.models, "acquire") as acquire:
        with pytest.raises(GenerationError):
            isolated_core.image_to_3d.generate(corrupt)
        acquire.assert_not_called()


def test_hunyuan_nested_package_import_layout(isolated_core, tmp_path: Path, monkeypatch):
    import sys

    repo_root = tmp_path / "third_party" / "Hunyuan3D-2.1"
    pkg_dir = repo_root / "hy3dshape" / "hy3dshape"
    pkg_dir.mkdir(parents=True)
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "pipelines.py").write_text("class Hunyuan3DDiTFlowMatchingPipeline:\n    pass\n", encoding="utf-8")

    # Purge any previously loaded hy3dshape module and verify real nested import layout works
    for mod_name in [m for m in list(sys.modules) if m == "hy3dshape" or m.startswith("hy3dshape.")]:
        monkeypatch.delitem(sys.modules, mod_name, raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))

    assert isolated_core.image_to_3d.availability()["source_repo"] is True
    cls = isolated_core.image_to_3d._import_pipeline_classes()
    assert cls.__name__ == "Hunyuan3DDiTFlowMatchingPipeline"


def test_image_to_3d_mocked_hunyuan_pipeline_and_oom_recovery(isolated_core, tmp_path: Path, monkeypatch):
    import sys
    import types

    img_path = tmp_path / "robot.png"
    Image.new("RGBA", (128, 128), (220, 40, 60, 255)).save(img_path)

    sample_mesh = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    call_counter = {"n": 0}

    def fake_pipeline(**kwargs):
        call_counter["n"] += 1
        if call_counter["n"] == 1:
            raise RuntimeError("CUDA out of memory during high-res octree")
        return [sample_mesh]

    fake_torch = types.SimpleNamespace(Generator=lambda device=None: types.SimpleNamespace(manual_seed=lambda s: f"gen_{s}"))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    with (
        patch.object(isolated_core.models, "acquire", return_value=fake_pipeline),
        patch.object(isolated_core.models, "clear_cuda_cache"),
    ):
        res = isolated_core.image_to_3d.generate(
            image_path=img_path,
            steps=30,
            octree_resolution=320,
            num_chunks=12000,
            remove_background=False,
        )

    assert call_counter["n"] == 2
    assert res["recovery"]["recovered"] is True
    assert res["recovery"]["fallback_params"]["octree_resolution"] == 192
    assert Path(res["glb_path"]).is_file()
    assert res["geometry"]["valid_geometry"] is True
    assert res["geometry"]["has_uvs"] is True

    gltf = pygltflib.GLTF2().load(res["glb_path"])
    assert gltf.meshes[0].primitives[0].attributes.TEXCOORD_0 is not None


def test_image_to_3d_color_projection_preview(isolated_core, tmp_path: Path, monkeypatch):
    import sys
    import types

    img_path = tmp_path / "wolf.png"
    Image.new("RGBA", (128, 128), (110, 120, 140, 255)).save(img_path)
    sample_mesh = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    fake_torch = types.SimpleNamespace(Generator=lambda device=None: types.SimpleNamespace(manual_seed=lambda s: f"gen_{s}"))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    with (
        patch.object(isolated_core.models, "acquire", return_value=lambda **kw: [sample_mesh]),
        patch.object(isolated_core.models, "clear_cuda_cache"),
    ):
        res = isolated_core.image_to_3d.generate(
            image_path=img_path,
            steps=20,
            remove_background=False,
            project_colors=True,
            export_formats=["glb"],
        )

    assert res["color_mode"] == "image_projection_preview"
    gltf = pygltflib.GLTF2().load(res["glb_path"])
    assert gltf.meshes[0].primitives[0].attributes.TEXCOORD_0 is not None
    assert len(gltf.materials) == 1
    assert gltf.materials[0].pbrMetallicRoughness.baseColorTexture is not None

    import base64
    import io

    tex_idx = gltf.materials[0].pbrMetallicRoughness.baseColorTexture.index
    img_info = gltf.images[gltf.textures[tex_idx].source]
    if img_info.bufferView is not None:
        bv = gltf.bufferViews[img_info.bufferView]
        raw = gltf.binary_blob()[bv.byteOffset : bv.byteOffset + bv.byteLength]
    else:
        raw = base64.b64decode(img_info.uri.split(",", 1)[1])
    atlas = Image.open(io.BytesIO(raw))
    assert atlas.size == (1024, 512)

    loaded = trimesh.load(res["glb_path"], force="mesh")
    uvs = np.asarray(loaded.visual.uv)
    assert bool((uvs[:, 0] < 0.5).any()) and bool((uvs[:, 0] > 0.5).any())


def test_geometry_repair_uv_and_decimation(isolated_core, tmp_path: Path):
    # Create mesh with a NaN vertex + high poly sphere + floater
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=1.0)
    tiny_floater = trimesh.creation.box(extents=(0.01, 0.01, 0.01))
    tiny_floater.apply_translation((5.0, 5.0, 5.0))
    dirty = trimesh.util.concatenate([sphere, tiny_floater])
    src = tmp_path / "dirty_sphere.glb"
    dirty.export(str(src))

    res = isolated_core.geometry.process(mesh_path=src, optimize=True, target_faces=180, generate_uvs=True)
    assert res["after_stats"]["valid_geometry"] is True
    assert res["after_stats"]["has_uvs"] is True
    assert res["after_stats"]["faces"] < res["before_stats"]["faces"]
    assert Path(res["mesh_path"]).is_file()


def test_pbr_material_generation_and_gltf_packing(isolated_core, tmp_path: Path):
    box = trimesh.creation.box(extents=(1.2, 1.2, 1.2))
    src = tmp_path / "crate.glb"
    box.export(str(src))

    res = isolated_core.texture.apply_material(
        mesh_path=src,
        prompt="weathered military armor",
        resolution=256,
        prefer_hunyuan_paint=False,
    )
    assert res["paint_used"] is False
    assert res["preset"] == "military_armor"
    out_glb = Path(res["glb_path"])
    assert out_glb.is_file()

    gltf = pygltflib.GLTF2().load(str(out_glb))
    assert len(gltf.materials) == 1
    assert len(gltf.textures) == 3  # Albedo, ORM, Normal
    assert gltf.materials[0].pbrMetallicRoughness.baseColorTexture is not None
    assert gltf.materials[0].pbrMetallicRoughness.metallicRoughnessTexture is not None
    assert gltf.materials[0].normalTexture is not None

    alb_img = np.asarray(Image.open(res["texture_maps"]["albedo"]))
    nrm_img = np.asarray(Image.open(res["texture_maps"]["normal"]))
    assert float(alb_img.std()) > 5.0
    assert float(nrm_img.std()) > 5.0

    from engines.texture.pbr_generator import generate_pbr_texture_maps

    for extra_preset in ("oak_wood", "carbon_fiber", "cyber_neon_metal", "gold_brass", "titanium_scifi"):
        sub_dir = tmp_path / f"pbr_{extra_preset}"
        sub_dir.mkdir()
        extra = generate_pbr_texture_maps(extra_preset, sub_dir, resolution=128)
        assert Path(extra["maps"]["albedo"]).is_file()
        assert Path(extra["maps"]["orm"]).is_file()
        assert Path(extra["maps"]["normal"]).is_file()

    # Prompt-driven red tint modulation shifts red channel above blue/green
    red_dir = tmp_path / "pbr_red_tint"
    red_dir.mkdir()
    red_maps = generate_pbr_texture_maps("titanium_scifi", red_dir, resolution=128, prompt="red glossy titanium armor")
    red_arr = np.asarray(Image.open(red_maps["maps"]["albedo"]), dtype=np.float32)
    assert float(red_arr[..., 0].mean()) > float(red_arr[..., 2].mean()) + 20.0


def test_studio_background_matte_and_expanded_procedural_archetypes():
    from engines.image_to_3d.hunyuan_adapter import _center_and_pad_square, _extract_studio_matte
    from engines.text_to_3d.pipeline import build_procedural_mesh

    arr = np.full((128, 128, 3), 248, dtype=np.uint8)
    arr[32:96, 36:92] = (50, 75, 110)
    matted = _extract_studio_matte(Image.fromarray(arr, mode="RGB"))
    m_arr = np.asarray(matted)
    assert int(m_arr[2, 2, 3]) < 16
    assert int(m_arr[64, 64, 3]) > 220

    squared = _center_and_pad_square(matted, margin_ratio=0.12)
    assert squared.size[0] == squared.size[1]

    for archetype, prompt in [
        ("weapon", "medieval sword"),
        ("character_mech", "sci-fi bipedal mech robot"),
        ("nature", "stylized pine tree"),
        ("prop", "industrial metal barrel"),
    ]:
        mesh = build_procedural_mesh(prompt=prompt, archetype=archetype)
        assert len(mesh.vertices) > 16 and len(mesh.faces) > 16


def test_hunyuan_low_vram_cpu_offload_after_inference(isolated_core, tmp_path: Path, monkeypatch):
    import sys
    import types

    img_path = tmp_path / "obj.png"
    Image.new("RGBA", (64, 64), (180, 50, 50, 255)).save(img_path)
    sample_mesh = trimesh.creation.icosphere(subdivisions=1, radius=0.8)
    device_moves = []

    class FakePipeline:
        def to(self, dev):
            device_moves.append(dev)
            return self

        def __call__(self, **kwargs):
            return [sample_mesh]

    fake_pipe = FakePipeline()
    fake_torch = types.SimpleNamespace(Generator=lambda device=None: types.SimpleNamespace(manual_seed=lambda s: f"gen_{s}"))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    with (
        patch.object(isolated_core.models, "acquire", return_value=fake_pipe),
        patch.object(isolated_core.models, "clear_cuda_cache") as clear_mock,
    ):
        isolated_core.image_to_3d.generate(
            image_path=img_path,
            steps=10,
            remove_background=False,
            process_geometry=False,
            project_colors=False,
        )

    assert device_moves == ["cuda", "cpu"]
    assert clear_mock.called


def test_chamfered_spaceship_and_cpu_geometry_ao_curvature_baking(isolated_core):
    from engines.text_to_3d.pipeline import build_procedural_mesh

    ship = build_procedural_mesh(prompt="futuristic sleek spaceship starfighter", archetype="vehicle")
    assert len(ship.faces) > 80
    assert float(ship.bounds[0][2]) >= -1e-4  # grounded pivot at Z=0

    baked = isolated_core.geometry.bake_vertex_ao_and_curvature(ship)
    assert len(baked["vertex_ao"]) == len(ship.vertices)
    assert len(baked["vertex_curvature"]) == len(ship.vertices)
    assert float(baked["vertex_ao"].min()) >= 0.15 and float(baked["vertex_ao"].max()) <= 1.0

    # End-to-end CPU bake_maps produces baked PBR texture set + valid GLB
    src_glb = isolated_core.config.path("output_dir") / "ship_src.glb"
    ship.export(str(src_glb))
    bake_res = isolated_core.texture.bake_textures(
        mesh_path=src_glb,
        resolution=256,
        preset="titanium_scifi",
        prompt="red scratched titanium starfighter",
        use_blender_bridge=False,
    )
    assert bake_res["baked_ao_curvature"] is True
    assert Path(bake_res["glb_path"]).is_file()
    for map_key in ("albedo", "roughness", "metallic", "normal", "ao", "orm"):
        assert Path(bake_res["texture_maps"][map_key]).is_file()


def test_text_to_image_model_is_unloaded_when_prompt_preparation_fails(isolated_core, monkeypatch):
    import sys
    import types

    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace())
    with (
        patch.object(isolated_core.models, "acquire", return_value=object()),
        patch.object(isolated_core.models, "unload") as unload_mock,
        patch.object(isolated_core.models, "clear_cuda_cache") as clear_mock,
        patch("engines.text_to_3d.pipeline.enhance_3d_prompt", side_effect=RuntimeError("prompt enhancer failed")),
    ):
        with pytest.raises(RuntimeError, match="prompt enhancer failed"):
            isolated_core.text_to_3d._generate_reference_image(
                prompt="A small robot",
                style=None,
                seed=7,
                enhance_prompt=True,
            )

    unload_mock.assert_called_once_with(isolated_core.text_to_3d.T2I_MODEL_NAME)
    clear_mock.assert_called_once()


def test_export_textured_glb_uses_canonical_material_pipeline(isolated_core, tmp_path):
    source = tmp_path / "source.glb"
    source.write_bytes(b"source mesh")
    destination = tmp_path / "final.glb"
    destination.write_bytes(b"\x00" * 512)
    expected = {
        "engine": "RED_AI_PBR_Engine",
        "preset": "brushed_steel",
        "glb_path": str(destination),
        "mesh_path": str(destination),
        "texture_maps": {},
    }
    with patch.object(isolated_core.texture, "apply_material", return_value=expected) as apply:
        result = isolated_core.texture.export_textured_glb(
            mesh_path=source,
            prompt="red brushed steel",
            preset="brushed_steel",
            output_path=destination,
        )

    apply.assert_called_once_with(
        mesh_path=source,
        prompt="red brushed steel",
        preset="brushed_steel",
        image_path=None,
        output_path=destination,
        project_image_colors=False,
        use_blender_bridge=False,
    )
    assert result["glb_path"] == str(destination)
    assert result["size_bytes"] == 512


def test_export_textured_glb_rejects_missing_source(isolated_core, tmp_path):
    with pytest.raises(FileNotFoundError, match="Mesh not found"):
        isolated_core.texture.export_textured_glb(tmp_path / "missing.glb")


def test_export_textured_glb_rejects_missing_output(isolated_core, tmp_path):
    source = tmp_path / "source.glb"
    source.write_bytes(b"source mesh")
    with patch.object(
        isolated_core.texture,
        "apply_material",
        return_value={"glb_path": str(tmp_path / "missing_output.glb")},
    ):
        with pytest.raises(GenerationError, match="did not produce a valid GLB"):
            isolated_core.texture.export_textured_glb(source)



def test_texture_bake_rejects_missing_blender_outputs_and_uses_cpu_fallback(isolated_core, tmp_path):
    source = tmp_path / "source.glb"
    trimesh.creation.box().export(str(source))

    controller = MagicMock()
    controller.client.ping.return_value = {"ok": True}
    controller.execute_batch.return_value = {
        "executed_live": True,
        "operation_count": 2,
        "results": [
            {"status": "ok"},
            {"status": "ok", "saved_files": {"AO": str(tmp_path / "missing_ao.png")}},
        ],
    }
    isolated_core._blender_controller = controller
    fallback = {
        "engine": "RED_AI_PBR_Engine",
        "glb_path": str(tmp_path / "cpu_fallback.glb"),
        "texture_maps": {},
    }
    with patch.object(isolated_core.texture, "apply_material", return_value=fallback) as cpu_apply:
        result = isolated_core.texture.bake_textures(
            mesh_path=source,
            output_dir=tmp_path / "baked",
            use_blender_bridge=True,
        )

    cpu_apply.assert_called_once()
    assert result["engine"] == "RED_AI_CPU_PBR_Baker"
    assert result["glb_path"] == fallback["glb_path"]



def test_hunyuan_paint_constructor_failure_still_clears_cuda_cache(isolated_core, tmp_path, monkeypatch):
    import sys
    import types

    package = types.ModuleType("hy3dpaint")
    package.__path__ = []
    module = types.ModuleType("hy3dpaint.textureGenPipeline")

    class FakeConfig:
        def __init__(self, **kwargs):
            pass

    class BrokenPipeline:
        def __init__(self, config):
            raise RuntimeError("paint pipeline initialization failed")

    module.Hunyuan3DPaintConfig = FakeConfig
    module.Hunyuan3DPaintPipeline = BrokenPipeline
    monkeypatch.setitem(sys.modules, "hy3dpaint", package)
    monkeypatch.setitem(sys.modules, "hy3dpaint.textureGenPipeline", module)

    repo = tmp_path / "hunyuan"
    repo.mkdir()
    monkeypatch.setattr(
        isolated_core.config,
        "dataset_paths",
        lambda: {"hunyuan_repo": repo, "dataset_root": tmp_path},
    )
    with (
        patch.object(isolated_core.models, "unload_all"),
        patch.object(isolated_core.models, "clear_cuda_cache") as clear_cache,
        pytest.raises(RuntimeError, match="paint pipeline initialization failed"),
    ):
        isolated_core.texture._run_hunyuan_paint(
            tmp_path / "input.glb",
            tmp_path / "reference.png",
            tmp_path / "output.glb",
        )

    clear_cache.assert_called_once()


def test_hunyuan_rejects_invalid_generation_parameters_before_model_load(isolated_core, tmp_path: Path):
    image_path = tmp_path / "valid.png"
    Image.new("RGB", (64, 64), (80, 90, 100)).save(image_path)

    invalid_cases = [
        ({"steps": True}, "steps"),
        ({"steps": 0}, "steps"),
        ({"steps": 1.5}, "steps"),
        ({"guidance": float("nan")}, "guidance"),
        ({"guidance": 21.0}, "guidance"),
        ({"octree_resolution": 32}, "octree_resolution"),
        ({"num_chunks": 0}, "num_chunks"),
        ({"seed": -1}, "seed"),
        ({"seed": 1.25}, "seed"),
        ({"export_formats": ["not-a-format"]}, "export format"),
    ]
    with patch.object(isolated_core.models, "acquire") as acquire:
        for params, expected in invalid_cases:
            with pytest.raises(GenerationError) as error:
                isolated_core.image_to_3d.generate(image_path, **params)
            assert expected in str(error.value).lower()
        acquire.assert_not_called()



def test_text_to_3d_rejects_invalid_numeric_options_before_availability(isolated_core):
    invalid = [
        ({"steps": 0}, "steps"),
        ({"steps": True}, "steps"),
        ({"steps": 1.5}, "steps"),
        ({"steps": 101}, "steps"),
        ({"guidance": float("nan")}, "guidance"),
        ({"guidance": 20.1}, "guidance"),
        ({"octree_resolution": 32}, "octree_resolution"),
        ({"octree_resolution": 513}, "octree_resolution"),
        ({"allow_procedural_fallback": "yes"}, "boolean"),
    ]
    with patch.object(isolated_core.image_to_3d, "availability", side_effect=AssertionError("availability must not run")):
        for options, expected in invalid:
            with pytest.raises(GenerationError) as error:
                isolated_core.text_to_3d.generate("A small robot", **options)
            assert expected in str(error.value).lower()


def test_hunyuan_rejects_unknown_profile_before_model_load(isolated_core, tmp_path: Path):
    image_path = tmp_path / "valid_profile.png"
    Image.new("RGB", (64, 64), (90, 100, 110)).save(image_path)
    with patch.object(isolated_core.models, "acquire") as acquire:
        with pytest.raises(GenerationError) as error:
            isolated_core.image_to_3d.generate(image_path, profile="cinematic")
        assert error.value.code == "INVALID_GENERATION_PROFILE"
        acquire.assert_not_called()


def test_text_to_3d_rejects_unknown_profile_before_availability(isolated_core):
    with patch.object(isolated_core.image_to_3d, "availability", side_effect=AssertionError("availability must not run")):
        with pytest.raises(GenerationError) as error:
            isolated_core.text_to_3d.generate("A small lamp", profile="ultra_max")
        assert error.value.code == "INVALID_GENERATION_PROFILE"
