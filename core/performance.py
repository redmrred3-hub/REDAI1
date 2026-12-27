"""Performance reporting: GPU memory snapshots and per-stage summaries."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

log = logging.getLogger("red_ai.performance")

PERFORMANCE_LOG_NAME = "performance.jsonl"


def reset_gpu_peak() -> None:
    """Reset CUDA peak-memory counters before a measured stage (no-op without CUDA)."""
    try:
        import torch

        if torch.cuda.is_available() and hasattr(torch.cuda, "reset_peak_memory_stats"):
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


def gpu_memory_stats() -> Dict[str, Any]:
    """Current and peak CUDA memory usage in MiB, or zeros when CUDA is unavailable."""
    stats: Dict[str, Any] = {
        "cuda_available": False,
        "allocated_mb": 0.0,
        "reserved_mb": 0.0,
        "peak_allocated_mb": 0.0,
        "peak_reserved_mb": 0.0,
    }
    try:
        import torch

        if not torch.cuda.is_available():
            return stats
        stats["cuda_available"] = True
        hi = float(1024 * 1024)
        stats["allocated_mb"] = round(torch.cuda.memory_allocated() / hi, 1)
        stats["reserved_mb"] = round(torch.cuda.memory_reserved() / hi, 1)
        if hasattr(torch.cuda, "max_memory_allocated"):
            stats["peak_allocated_mb"] = round(torch.cuda.max_memory_allocated() / hi, 1)
        if hasattr(torch.cuda, "max_memory_reserved"):
            stats["peak_reserved_mb"] = round(torch.cuda.max_memory_reserved() / hi, 1)
    except Exception:
        pass
    return stats


def performance_summary(
    duration_sec: Optional[float] = None,
    timings: Optional[Dict[str, Any]] = None,
    output: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a JSON-serializable performance record for a generation or processing result."""
    summary: Dict[str, Any] = {
        "duration_sec": round(float(duration_sec), 2) if duration_sec is not None else None,
        "timings": dict(timings or {}),
        "gpu_memory": gpu_memory_stats(),
    }
    if output is not None:
        summary["output"] = dict(output)
    return summary


def _performance_log_path(core: Any) -> Path:
    workspace = Path(core.config.path("workspace"))
    log_dir = workspace / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    return log_dir / PERFORMANCE_LOG_NAME


def record_performance(core: Any, stage: str, record: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Append one performance entry (stage, timings, GPU memory, output summary) to the workspace log."""
    entry: Dict[str, Any] = {"timestamp": datetime.now(timezone.utc).isoformat(), "stage": str(stage)}
    if isinstance(record, dict):
        entry.update(record)
    try:
        path = _performance_log_path(core)
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, default=str) + "\n")
    except Exception as exc:  # reporting must never break generation
        log.warning("Could not append performance record: %s", exc)
    return entry


def recent_performance(core: Any, limit: int = 20) -> List[Dict[str, Any]]:
    """Return the most recent performance records (newest first)."""
    try:
        path = _performance_log_path(core)
        if not path.is_file():
            return []
        lines = path.read_text(encoding="utf-8").splitlines()
    except Exception:
        return []
    records: List[Dict[str, Any]] = []
    for line in lines[-max(1, int(limit)):]:
        try:
            parsed = json.loads(line)
            if isinstance(parsed, dict):
                records.append(parsed)
        except Exception:
            continue
    return list(reversed(records))
