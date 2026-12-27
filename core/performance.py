"""Performance reporting: GPU memory snapshots and per-stage summaries."""
from __future__ import annotations

from typing import Any, Dict, Optional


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
