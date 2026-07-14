from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.confirmatory import generate_confirmatory_cases, generate_confirmatory_schedule  # noqa: E402
from furling_verifiers.verifiers_adapter import build_verifiers_environment  # noqa: E402


def load_environment(
    split: str = "discovery",
    schedule_family: str = "core",
    max_rows: int | None = None,
    unlock_confirmation: bool = False,
    **kwargs: Any,
) -> Any:
    del kwargs
    if split not in {"discovery", "validation", "confirmation"}:
        raise ValueError(f"unknown split: {split}")
    if schedule_family not in {"core", "wording_challenge", "all"}:
        raise ValueError(f"unknown schedule family: {schedule_family}")
    if split == "confirmation" and not unlock_confirmation:
        raise ValueError("confirmation topics remain sealed until the pipeline is frozen")
    cases = generate_confirmatory_cases()
    schedule = [row for row in generate_confirmatory_schedule(cases) if row["split"] == split]
    if schedule_family != "all":
        schedule = [row for row in schedule if row["schedule_family"] == schedule_family]
    return build_verifiers_environment(cases, schedule, max_rows=max_rows)
