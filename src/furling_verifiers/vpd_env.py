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
    rows = [_probe_python(path, args.vpd_repo) for path in candidates]
    usable = [
        row
        for row in rows
        if row.get("exists")
        and row.get("python_version_ok")
        and row.get("torch_import_ok")
        and row.get("cuda_available")
        and row.get("vpd_syntax_ok")
    ]
    summary = {
        "run_id": args.run_id,
        "status": "completed",
        "generated_at_utc": utc_now(),
        "vpd_repo": str(args.vpd_repo),
        "usable_python_count": len(usable),
        "ready_for_full_vpd": len(usable) > 0,
        "required_properties": [
            "Python >= 3.12 for VPD generic syntax",
            "torch import succeeds",
            "torch.cuda.is_available() is true",
            "VPD lm_decomposition module parses/imports",
        ],
        "candidates": rows,
        "claim_boundary": "Environment readiness only; no VPD decomposition or parameter scoring is performed.",
    }
    write_json(args.out, summary)
    print(json.dumps(summary, sort_keys=True))
    return 0 if summary["ready_for_full_vpd"] else 2


def _probe_python(path: Path, vpd_repo: Path) -> dict[str, Any]:
    row: dict[str, Any] = {
        "python": str(path),
        "exists": path.exists(),
        "python_version": None,
        "python_version_ok": False,
        "torch_import_ok": False,
        "torch_version": None,
        "cuda_available": False,
        "vpd_syntax_ok": False,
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
result = {
    "python_version": sys.version,
    "python_version_ok": sys.version_info >= (3, 12),
    "torch_import_ok": False,
    "torch_version": None,
    "cuda_available": False,
    "vpd_syntax_ok": False,
    "error": None,
}
try:
    import torch
    result["torch_import_ok"] = True
    result["torch_version"] = str(torch.__version__)
    result["cuda_available"] = bool(torch.cuda.is_available())
except Exception as exc:
    result["error"] = f"torch:{type(exc).__name__}:{exc}"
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
            [str(path), "-c", code, str(vpd_repo)],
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
    return row
