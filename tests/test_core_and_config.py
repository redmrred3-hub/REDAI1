"""Tests for Stage 1: Core initialization, configuration, GPU/dataset detection, and staged model loading."""
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from config import ConfigManager

from core.exceptions import GPUConstraintError, SecurityError
from core.hardware import HardwareMonitor
from core.model_manager import ModelManager


def test_core_initialization_and_directories(isolated_core, tmp_path: Path):
    assert isolated_core.config.environment == "local"
    for key in ("workspace", "assets_dir", "model_library_dir", "exports_dir", "storage_dir", "logs_dir", "backups_dir", "output_dir"):
        assert isolated_core.config.path(key).is_dir()

    diag = isolated_core.diagnostics()
    assert diag["app"] == "RED AI"
    assert diag["workspace"] == str(tmp_path.resolve())
    assert "dependencies" in diag


def test_config_overrides_and_persistence(isolated_core, tmp_path: Path):
    isolated_core.config.set("generation.default_steps", 45)
    assert isolated_core.config.get("generation.default_steps") == 45
    saved = isolated_core.config.save_user_config()
    assert saved.is_file()


def test_dataset_detection_and_missing_checkpoint(isolated_core, tmp_path: Path):
    avail = isolated_core.image_to_3d.availability()
    assert avail["dataset"] is False
    assert avail["shape_checkpoint"] is False

    ds_dir = tmp_path / "fake_dataset" / "Hunyuan3D-2.1" / "hunyuan3d-dit-v2-1"
    ds_dir.mkdir(parents=True)
    (ds_dir / "model.fp16.ckpt").write_bytes(b"ckpt")
    (ds_dir / "config.yaml").write_text("model: {}\n", encoding="utf-8")

    avail_after = isolated_core.image_to_3d.availability()
    assert avail_after["dataset"] is True
    assert avail_after["shape_checkpoint"] is True
    assert avail_after["shape_config"] is True


def test_gpu_and_memory_monitoring_snapshot(isolated_core):
    snap = isolated_core.hardware.snapshot()
    assert "gpu" in snap and "memory" in snap and "disk" in snap
    assert snap["memory"]["ram_total_gb"] > 0
    assert snap["disk"]["kaggle_budget_gb"] == 20.0


def test_lazy_model_loading_and_staged_swap(tmp_path: Path):
    hw = MagicMock(spec=HardwareMonitor)
    hw.gpu_status.return_value = {"cuda_available": True, "free_vram_gb": 14.5}

    mgr = ModelManager(hw, staged_execution=True, clear_cache_between_stages=False)
    unloaded = []
    mgr.register("stage_a", "t2i", loader=lambda: {"model": "A"}, unloader=lambda m: unloaded.append("A"), min_vram_gb=5.0)
    mgr.register("stage_b", "shape", loader=lambda: {"model": "B"}, unloader=lambda m: unloaded.append("B"), min_vram_gb=9.5)

    # Initially lazy
    assert mgr.status()["stage_a"]["loaded"] is False
    assert mgr.status()["stage_b"]["loaded"] is False

    assert mgr.acquire("stage_a")["model"] == "A"
    assert mgr.status()["stage_a"]["loaded"] is True

    # Acquiring stage_b must unload stage_a first!
    assert mgr.acquire("stage_b")["model"] == "B"
    assert unloaded == ["A"]
    assert mgr.status()["stage_a"]["loaded"] is False
    assert mgr.status()["stage_b"]["loaded"] is True


def test_model_manager_blocks_insufficient_vram(tmp_path: Path):
    hw = MagicMock(spec=HardwareMonitor)
    hw.gpu_status.return_value = {"cuda_available": True, "free_vram_gb": 4.0}
    mgr = ModelManager(hw, staged_execution=True, clear_cache_between_stages=False)
    mgr.register("heavy_shape", "shape", loader=lambda: "never", min_vram_gb=9.5)

    with pytest.raises(GPUConstraintError):
        mgr.acquire("heavy_shape", require_cuda=True)


def test_file_manager_blocks_path_traversal(isolated_core, tmp_path: Path):
    outside = tmp_path.parent / "outside_secret.txt"
    with pytest.raises(SecurityError):
        isolated_core.files.ensure_safe_path(outside)


def test_kaggle_workspace_is_separate_from_git_checkout(tmp_path: Path, monkeypatch):
    import config as config_module

    checkout = tmp_path / "REDAI1"
    monkeypatch.setattr(config_module, "REPO_ROOT", checkout)
    monkeypatch.setattr(config_module, "detect_environment", lambda: "kaggle")

    cfg = ConfigManager(overrides={"app": {"environment": "auto"}})
    assert cfg.path("workspace") == Path("/kaggle/working/RED_AI_CORE")
    assert cfg.path("repo_root") == checkout
    assert cfg.path("third_party_dir") == Path("/kaggle/working/RED_AI_CORE/third_party")


def test_hunyuan_shape_subfolder_environment_override(monkeypatch, tmp_path):
    from config import ConfigManager

    monkeypatch.setenv("RED_AI_HUNYUAN_DATASET", str(tmp_path))
    monkeypatch.setenv("RED_AI_HUNYUAN_SHAPE_SUBFOLDER", "ckpt/DiT")
    cfg = ConfigManager()
    paths = cfg.dataset_paths()
    assert paths["dataset_root"] == tmp_path.resolve()
    assert paths["shape_checkpoint"] == (tmp_path / "ckpt" / "DiT" / "model.fp16.ckpt")
    assert paths["shape_config"] == (tmp_path / "ckpt" / "DiT" / "config.yaml")


def test_model_manager_keep_warm_retains_models_when_vram_allows():
    hw = MagicMock(spec=HardwareMonitor)
    hw.gpu_status.return_value = {"cuda_available": True, "free_vram_gb": 14.5}
    mgr = ModelManager(hw, staged_execution=True, clear_cache_between_stages=False, keep_warm=True, keep_warm_reserve_gb=0.5)
    unloaded = []
    mgr.register("stage_a", "t2i", loader=lambda: {"model": "A"}, unloader=lambda m: unloaded.append("A"), min_vram_gb=5.0)
    mgr.register("stage_b", "shape", loader=lambda: {"model": "B"}, unloader=lambda m: unloaded.append("B"), min_vram_gb=9.5)

    assert mgr.acquire("stage_a")["model"] == "A"
    assert mgr.acquire("stage_b")["model"] == "B"

    assert unloaded == []
    assert mgr.status()["stage_a"]["loaded"] is True
    assert mgr.status()["stage_b"]["loaded"] is True


def test_model_manager_keep_warm_unloads_when_vram_is_tight():
    hw = MagicMock(spec=HardwareMonitor)
    hw.gpu_status.return_value = {"cuda_available": True, "free_vram_gb": 9.7}
    mgr = ModelManager(hw, staged_execution=True, clear_cache_between_stages=False, keep_warm=True, keep_warm_reserve_gb=0.5)
    unloaded = []
    mgr.register("stage_a", "t2i", loader=lambda: {"model": "A"}, unloader=lambda m: unloaded.append("A"), min_vram_gb=5.0)
    mgr.register("stage_b", "shape", loader=lambda: {"model": "B"}, unloader=lambda m: unloaded.append("B"), min_vram_gb=9.5)

    assert mgr.acquire("stage_a")["model"] == "A"
    assert mgr.acquire("stage_b")["model"] == "B"

    assert unloaded == ["A"]
    assert mgr.status()["stage_a"]["loaded"] is False
    assert mgr.status()["stage_b"]["loaded"] is True


def test_model_manager_reports_load_timing_and_count():
    hw = MagicMock(spec=HardwareMonitor)
    hw.gpu_status.return_value = {"cuda_available": True, "free_vram_gb": 16.0}
    mgr = ModelManager(hw, staged_execution=False, clear_cache_between_stages=False)
    mgr.register("tiny", "shape", loader=lambda: {"model": "T"}, min_vram_gb=0.0)

    mgr.acquire("tiny")
    mgr.acquire("tiny")
    status = mgr.status()["tiny"]
    assert status["load_count"] == 1
    assert status["load_seconds"] is not None and status["load_seconds"] >= 0.0
