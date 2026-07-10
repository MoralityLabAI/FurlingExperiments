from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from furling_verifiers.io import utc_now


GROUPED_RANK_K_COMMIT = "bbf24d426a5f5edc9048b91e147b6c7318009664"
RANKS = [1, 2, 4, 8, 16]
AUDIT_POLICY = "rust_many_rank_equal_norm_random_direction_and_shuffled_label_controls"
CLAIM_BOUNDARY = (
    "Audit planning and backend-provenance artifact only. A ready manifest does not establish a "
    "causal VPD component, consciousness, selfhood, a genuine relationship, or an operational "
    "jailbreak; causal language requires a held-out, behaviorally specific intervention."
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run(command: list[str], *, cwd: Path, env: dict[str, str] | None = None) -> str:
    result = subprocess.run(
        command,
        cwd=cwd,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"command failed ({result.returncode}): {' '.join(command)}\n{detail}")
    return result.stdout.strip()


def inspect_rust_backend(*, vpd_worktree: Path, rust_python: Path) -> dict[str, Any]:
    worktree = vpd_worktree.resolve()
    python = rust_python.resolve()
    if not (worktree / ".git").exists():
        raise ValueError(f"VPD worktree is not a Git worktree: {worktree}")
    if not python.exists():
        raise ValueError(f"Rust audit Python does not exist: {python}")

    head = _run(["git", "rev-parse", "HEAD"], cwd=worktree)
    dirty = _run(["git", "status", "--porcelain"], cwd=worktree)
    if dirty:
        raise ValueError("VPD audit worktree must be clean")
    ancestor = subprocess.run(
        ["git", "merge-base", "--is-ancestor", GROUPED_RANK_K_COMMIT, head],
        cwd=worktree,
        check=False,
        capture_output=True,
        text=True,
        timeout=30,
    )
    if ancestor.returncode != 0:
        raise ValueError("VPD worktree does not contain the grouped rank-k implementation")

    source = worktree / "crates" / "param_decomp_accel" / "src" / "lib.rs"
    probe = (
        "import json,pathlib,param_decomp_accel as r,param_decomp.accel as p;"
        "root=pathlib.Path(r.__file__).parent;"
        "bins=sorted(root.glob('*.pyd'));"
        "print(json.dumps({'rust_group_api':hasattr(r,'score_component_groups'),"
        "'python_group_api':hasattr(p,'score_component_groups'),"
        "'package_file':str(pathlib.Path(r.__file__).resolve()),"
        "'binary_file':str(bins[0].resolve()) if bins else ''}))"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = str(worktree)
    capability = json.loads(_run([str(python), "-c", probe], cwd=worktree, env=env))
    if not capability["rust_group_api"] or not capability["python_group_api"]:
        raise ValueError("installed Rust extension does not expose grouped rank-k scoring")
    binary = Path(capability["binary_file"])
    if not binary.exists():
        raise ValueError("Rust extension probe did not resolve a native .pyd binary")

    return {
        "vpd_worktree": str(worktree),
        "git_head": head,
        "git_clean": True,
        "grouped_rank_k_commit": GROUPED_RANK_K_COMMIT,
        "grouped_rank_k_commit_present": True,
        "rust_source": str(source),
        "rust_source_sha256": file_sha256(source),
        "rust_python": str(python),
        "extension_package": capability["package_file"],
        "extension_binary": str(binary),
        "extension_binary_sha256": file_sha256(binary),
        "python_api": "param_decomp.accel.score_component_groups",
        "rust_api": "param_decomp_accel.score_component_groups",
        "group_encoding": "csr_group_offsets_and_component_indices",
        "capability_verified": True,
    }


def validate_candidates(candidates: list[dict[str, Any]]) -> None:
    ids: set[str] = set()
    for row in candidates:
        candidate_id = str(row.get("candidate_id", ""))
        if not candidate_id or candidate_id in ids:
            raise ValueError("VPD candidate IDs must be nonempty and unique")
        ids.add(candidate_id)
        if row.get("requested_ranks") != RANKS:
            raise ValueError(f"{candidate_id}: requested ranks must be {RANKS}")
        if row.get("audit_policy") != AUDIT_POLICY:
            raise ValueError(f"{candidate_id}: unexpected audit policy")
        if row.get("terminal_control_passed") is not True:
            raise ValueError(f"{candidate_id}: terminal control did not pass")
        if row.get("intervention_required_for_causal_claim") is not True:
            raise ValueError(f"{candidate_id}: causal-claim gate is missing")


def validate_component_selections(
    candidates: list[dict[str, Any]], selections: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    candidate_ids = {str(row["candidate_id"]) for row in candidates}
    selected: dict[str, dict[str, Any]] = {}
    for row in selections:
        candidate_id = str(row.get("candidate_id", ""))
        if candidate_id not in candidate_ids or candidate_id in selected:
            raise ValueError("component selections must cover unique known candidate IDs")
        indices = row.get("component_indices", [])
        scores = row.get("alignment_scores", [])
        if len(indices) < max(RANKS) or len(indices) != len(scores):
            raise ValueError(f"{candidate_id}: at least 16 aligned components and scores are required")
        if len(set(indices)) != len(indices) or any(not isinstance(index, int) or index < 0 for index in indices):
            raise ValueError(f"{candidate_id}: component indices must be unique nonnegative integers")
        if row.get("selection_split") != "discovery" or row.get("frozen_before_heldout") is not True:
            raise ValueError(f"{candidate_id}: component selection must be discovery-only and frozen")
        if any(abs(float(scores[index])) < abs(float(scores[index + 1])) for index in range(len(scores) - 1)):
            raise ValueError(f"{candidate_id}: alignment scores must be sorted by descending absolute value")
        selected[candidate_id] = row
    if set(selected) != candidate_ids:
        raise ValueError("component selections must provide exact candidate coverage")
    return selected


def build_recruitment_vpd_manifest(
    *,
    run_id: str,
    candidates: list[dict[str, Any]],
    candidate_source: Path,
    model_id: str,
    model_sha256: str,
    backend: dict[str, Any],
    selections: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    validate_candidates(candidates)
    model_sha256 = model_sha256.lower()
    if len(model_sha256) != 64:
        raise ValueError("model SHA-256 must contain 64 hexadecimal characters")
    try:
        int(model_sha256, 16)
    except ValueError as exc:
        raise ValueError("model SHA-256 must be hexadecimal") from exc
    selection_by_id = validate_component_selections(candidates, selections) if selections is not None else {}
    if not candidates:
        status = "no_candidates"
    elif selections is None:
        status = "awaiting_component_selection"
    else:
        status = "ready_for_rust_audit"

    jobs: list[dict[str, Any]] = []
    for candidate in candidates:
        selection = selection_by_id.get(str(candidate["candidate_id"]))
        for rank in RANKS:
            indices = list(selection["component_indices"][:rank]) if selection else []
            group_id = f"{candidate['candidate_id']}__rank_{rank:02d}"
            jobs.append(
                {
                    "audit_job_id": group_id,
                    "candidate_id": candidate["candidate_id"],
                    "feature_family_id": candidate["feature_family_id"],
                    "layer": candidate["layer"],
                    "mixer_type": candidate["mixer_type"],
                    "axis": candidate["axis"],
                    "rank": rank,
                    "status": "ready" if selection else "awaiting_component_selection",
                    "module_path": selection["module_path"] if selection else None,
                    "decomposition_checkpoint": selection["decomposition_checkpoint"] if selection else None,
                    "selection_method": "top_k_absolute_sae_decoder_component_alignment_on_discovery",
                    "group_ids": [group_id] if selection else [],
                    "group_offsets": [0, rank] if selection else [],
                    "group_component_indices": indices,
                    "controls": [
                        {"kind": "equal_norm_random_direction", "repeat_count": 20},
                        {"kind": "shuffled_label_decomposition", "repeat_count": 20},
                    ],
                    "heldout_intervention_required": True,
                }
            )

    source = candidate_source.resolve()
    return {
        "schema_version": 1,
        "run_id": run_id,
        "status": status,
        "generated_at_utc": utc_now(),
        "candidate_source": {
            "path": str(source),
            "sha256": file_sha256(source),
            "row_count": len(candidates),
        },
        "model": {"model_id": model_id, "model_sha256": model_sha256},
        "backend": backend,
        "audit_contract": {
            "vpd_definition": "adVersarial Parameter Decomposition",
            "component_primitive": "rank_one_u_v",
            "requested_ranks": RANKS,
            "selection_split": "discovery",
            "selection_frozen_before_heldout": True,
            "random_seed": 20260710,
            "controls": ["equal_norm_random_direction", "shuffled_label_decomposition"],
            "selection_catalog_required": True,
            "heldout_intervention_required_for_causal_claim": True,
        },
        "jobs": jobs,
        "claim_boundary": CLAIM_BOUNDARY,
    }
