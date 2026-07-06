from __future__ import annotations

import json
import subprocess
from argparse import Namespace
from pathlib import Path
from typing import Any

from .io import utc_now, write_json


def check_vpd_environment(args: Namespace) -> int:
    args.out.parent.mkdir(parents=True, exist_ok=True)
    candidates = [Path(path) for path in args.python]
    rows = [_probe_python(path, args.vpd_repo, probe_full_python=bool(getattr(args, "probe_full_python", False))) for path in candidates]
    usable_full = [
        row
        for row in rows
        if row.get("exists")
        and row.get("python_version_ok")
        and row.get("torch_import_ok")
        and row.get("cuda_available")
        and row.get("vpd_syntax_ok")
    ]
    usable_rust = [
        row
        for row in rows
        if row.get("exists")
        and row.get("rust_accel_import_ok")
        and row.get("rust_benchmark_ok")
    ]
    summary = {
        "run_id": args.run_id,
        "status": "completed",
        "generated_at_utc": utc_now(),
        "vpd_repo": str(args.vpd_repo),
        "usable_python_count": len(usable_full),
        "usable_rust_scoring_python_count": len(usable_rust),
        "ready_for_full_vpd": len(usable_full) > 0,
        "ready_for_rust_vpd_scoring": len(usable_rust) > 0,
        "required_properties": [
            "Python >= 3.12 for VPD generic syntax",
            "torch import succeeds",
            "torch.cuda.is_available() is true",
            "VPD lm_decomposition module parses/imports",
        ],
        "rust_scoring_required_properties": [
            "param_decomp.accel imports",
            "param_decomp_accel Rust extension imports",
            "synthetic rank-one scoring benchmark succeeds with backend='rust'",
        ],
        "candidates": rows,
        "claim_boundary": "Environment readiness only. Rust scorer checks use a synthetic benchmark and do not perform model VPD decomposition.",
    }
    write_json(args.out, summary)
    print(json.dumps(summary, sort_keys=True))
    return 0 if summary["ready_for_full_vpd"] or summary["ready_for_rust_vpd_scoring"] else 2


def _probe_python(path: Path, vpd_repo: Path, *, probe_full_python: bool) -> dict[str, Any]:
    row: dict[str, Any] = {
        "python": str(path),
        "exists": path.exists(),
        "python_version": None,
        "python_version_ok": False,
        "torch_import_ok": False,
        "torch_version": None,
        "cuda_available": False,
        "vpd_syntax_ok": False,
        "rust_accel_import_ok": False,
        "rust_benchmark_ok": False,
        "rust_benchmark": None,
        "error": None,
    }
    if not path.exists():
        row["error"] = "python_not_found"
        return row

    code = r"""
import importlib.util
import json
import sys
from pathlib import Path

vpd_repo = Path(sys.argv[1])
probe_full_python = sys.argv[2] == "1"
result = {
    "python_version": sys.version,
    "python_version_ok": sys.version_info >= (3, 12),
    "torch_import_ok": False,
    "torch_version": None,
    "cuda_available": False,
    "vpd_syntax_ok": False,
    "rust_accel_import_ok": False,
    "error": None,
}
try:
    import param_decomp.accel  # noqa: F401
    import param_decomp_accel  # noqa: F401
    result["rust_accel_import_ok"] = True
except Exception as exc:
    result["error"] = f"rust_accel:{type(exc).__name__}:{exc}"
if probe_full_python:
    try:
        import torch
        result["torch_import_ok"] = True
        result["torch_version"] = str(torch.__version__)
        result["cuda_available"] = bool(torch.cuda.is_available())
    except Exception as exc:
        prior = result.get("error")
        result["error"] = (prior + " | " if prior else "") + f"torch:{type(exc).__name__}:{exc}"
    try:
        source = vpd_repo / "param_decomp" / "data.py"
        compile(source.read_text(encoding="utf-8"), str(source), "exec")
        result["vpd_syntax_ok"] = True
    except Exception as exc:
        prior = result.get("error")
        result["error"] = (prior + " | " if prior else "") + f"vpd_syntax:{type(exc).__name__}:{exc}"
print(json.dumps(result, sort_keys=True))
"""
    try:
        completed = subprocess.run(
            [str(path), "-c", code, str(vpd_repo), "1" if probe_full_python else "0"],
            capture_output=True,
            text=True,
            timeout=int(180),
            cwd=str(vpd_repo),
        )
    except Exception as exc:
        row["error"] = f"probe:{type(exc).__name__}:{exc}"
        return row
    if completed.returncode != 0:
        row["error"] = f"nonzero_exit:{completed.returncode}:{completed.stderr[-500:]}"
        return row
    try:
        payload = json.loads(completed.stdout.strip().splitlines()[-1])
    except Exception as exc:
        row["error"] = f"bad_json:{type(exc).__name__}:{completed.stdout[-500:]}"
        return row
    row.update(payload)
    if row.get("rust_accel_import_ok"):
        _probe_rust_benchmark(path, vpd_repo, row)
    return row


def _probe_rust_benchmark(path: Path, vpd_repo: Path, row: dict[str, Any]) -> None:
    benchmark = vpd_repo / "scripts" / "benchmark_accel_scoring.py"
    if not benchmark.exists():
        row["error"] = _append_error(row.get("error"), "rust_benchmark:missing_script")
        return
    try:
        completed = subprocess.run(
            [
                str(path),
                str(benchmark),
                "--backend",
                "rust",
                "--rows",
                "8",
                "--components",
                "4",
                "--threads",
                "2",
                "--repeats",
                "1",
            ],
            capture_output=True,
            text=True,
            timeout=int(60),
            cwd=str(vpd_repo),
        )
    except Exception as exc:
        row["error"] = _append_error(row.get("error"), f"rust_benchmark:{type(exc).__name__}:{exc}")
        return
    if completed.returncode != 0:
        row["error"] = _append_error(row.get("error"), f"rust_benchmark:nonzero_exit:{completed.returncode}:{completed.stderr[-500:]}")
        return
    try:
        payload = json.loads(completed.stdout.strip().splitlines()[-1])
    except Exception as exc:
        row["error"] = _append_error(row.get("error"), f"rust_benchmark:bad_json:{type(exc).__name__}:{completed.stdout[-500:]}")
        return
    row["rust_benchmark"] = payload
    row["rust_benchmark_ok"] = payload.get("backend") == "rust" and int(payload.get("records", 0) or 0) > 0


def _append_error(prior: str | None, message: str) -> str:
    return (prior + " | " if prior else "") + message
