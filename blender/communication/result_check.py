"""Shared fail-closed result evaluation for Blender bridge operations."""
from __future__ import annotations

import json
from typing import Any


class OpStatus:
    COMPLETED = "completed"
    SKIPPED = "skipped"
    FAILED = "failed"
    NOT_EXECUTED = "not_executed"


def evaluate_blender_result(raw_result: Any, operation_name: str = "operation") -> str:
    """Return a normalized status without treating ambiguous payloads as success."""
    if raw_result is None:
        return OpStatus.NOT_EXECUTED
    if isinstance(raw_result, str):
        try:
            raw_result = json.loads(raw_result)
        except (TypeError, json.JSONDecodeError):
            return OpStatus.FAILED
    if not isinstance(raw_result, dict):
        return OpStatus.FAILED

    status = str(raw_result.get("status", "")).strip().lower()
    # An explicit failure always wins over a contradictory status field.
    if raw_result.get("ok") is False or raw_result.get("success") is False:
        return OpStatus.FAILED
    if status == OpStatus.SKIPPED:
        return OpStatus.SKIPPED
    if status in {OpStatus.FAILED, OpStatus.NOT_EXECUTED}:
        return status
    if raw_result.get("ok") is True or raw_result.get("success") is True or status == OpStatus.COMPLETED:
        return OpStatus.COMPLETED
    return OpStatus.FAILED
