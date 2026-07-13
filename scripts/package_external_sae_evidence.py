from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_evidence(source: Path, destination: Path) -> None:
    if not source.exists():
        raise FileNotFoundError(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)


def packaged_evidence_files(out_dir: Path) -> list[Path]:
    return sorted(
        path for path in out_dir.rglob("*")
        if path.is_file() and path != out_dir / "manifest.json"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Package compact receipts for external SAE checkpoints and scoring.")
    parser.add_argument("--training-dir", type=Path, action="append", required=True)
    parser.add_argument("--stability-dir", type=Path, required=True)
    parser.add_argument("--score-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-step", type=int, default=5000)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if len(args.training_dir) != 3:
        raise ValueError("exactly three training directories are required")
    training = []
    checkpoint_receipts = []
    validation_groups: set[str] | None = None
    for training_dir in args.training_dir:
        summary = read_json(training_dir / "summary.json")
        wrapper = read_json(training_dir / "wrapper_summary.json")
        cleanup = read_json(training_dir / "cleanup_summary.json")
        if summary.get("status") != "completed" or int(summary.get("steps_completed", 0)) != 5000:
            raise ValueError(f"training run is not a completed 5000-step run: {training_dir}")
        if summary.get("split_strategy") != "blind_grouped" or int(summary.get("group_overlap_count", -1)) != 0:
            raise ValueError(f"training run does not preserve blind-group separation: {training_dir}")
        groups = set(summary.get("validation_group_ids") or [])
        if not groups:
            raise ValueError(f"training run has no held-out groups: {training_dir}")
        if validation_groups is None:
            validation_groups = groups
        elif groups != validation_groups:
            raise ValueError("training runs do not share held-out groups")
        if wrapper.get("status") != "completed" or cleanup.get("cleanup_passed") is not True:
            raise ValueError(f"training wrapper or cleanup failed: {training_dir}")
        seed = int(summary["seed"])
        checkpoint_path = training_dir / "checkpoints" / f"step_{args.checkpoint_step:05d}.pt"
        checkpoint_receipts.append(
            {
                "seed": seed,
                "step": args.checkpoint_step,
                "external_path": str(checkpoint_path),
                "sha256": file_sha256(checkpoint_path),
                "size_bytes": checkpoint_path.stat().st_size,
            }
        )
        for name in ("summary.json", "metrics.json", "wrapper_summary.json", "cleanup_summary.json", "events.jsonl"):
            copy_evidence(training_dir / name, args.out_dir / "training" / f"seed{seed}_{name}")
        training.append(summary)
    if len({int(row["seed"]) for row in training}) != 3:
        raise ValueError("training runs must use three distinct seeds")

    stability = read_json(args.stability_dir / "summary.json")
    if stability.get("status") != "completed" or stability.get("heldout_groups_shared_across_seeds") is not True:
        raise ValueError("stability run did not use shared held-out groups")
    expected_fingerprints = {row["sha256"] for row in stability["checkpoint_fingerprints"]}
    if {row["sha256"] for row in checkpoint_receipts} != expected_fingerprints:
        raise ValueError("stability checkpoint fingerprints differ from training receipts")
    for name in (
        "summary.json",
        "feature_families.jsonl",
        "pairwise_matches.jsonl",
        "ambiguous_components.jsonl",
        "wrapper_summary.json",
        "cleanup_summary.json",
        "events.jsonl",
    ):
        copy_evidence(args.stability_dir / name, args.out_dir / "stability" / name)

    score = read_json(args.score_dir / "summary.json")
    if score.get("status") != "completed" or score.get("label_status") != "primary_model_proxy":
        raise ValueError("score run is not a completed primary-model proxy pass")
    if score.get("primary_proxy_promotion_sealed") is not True or int(score.get("vpd_audit_candidate_count", -1)) != 0:
        raise ValueError("primary proxy score did not seal SAE/VPD promotion")
    if score.get("condition_key_read") is not False or score.get("human_calibration_complete") is not False:
        raise ValueError("primary proxy score overstates label status")
    for name in (
        "summary.json",
        "family_axis_scores.jsonl",
        "validation_candidates.jsonl",
        "vpd_audit_candidates.jsonl",
        "family_trajectory_scores.jsonl",
        "family_trajectory_details.jsonl",
        "wrapper_summary.json",
        "cleanup_summary.json",
        "events.jsonl",
    ):
        copy_evidence(args.score_dir / name, args.out_dir / "primary_proxy_score" / name)
    proxy_signals = args.score_dir / "primary_proxy_signals.jsonl"
    if proxy_signals.exists():
        copy_evidence(proxy_signals, args.out_dir / "primary_proxy_score" / proxy_signals.name)

    packaged_files = packaged_evidence_files(args.out_dir)
    manifest = {
        "run_id": args.run_id,
        "status": "completed",
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "capture_summary": training[0]["capture_summary"],
        "layer": 23,
        "seeds": sorted(int(row["seed"]) for row in training),
        "steps_per_seed": 5000,
        "selected_checkpoint_step": args.checkpoint_step,
        "split_strategy": "blind_grouped",
        "split_seed": int(training[0]["split_seed"]),
        "validation_group_count": len(validation_groups or set()),
        "stable_family_count": int(stability["stable_family_count"]),
        "three_seed_checkpoint_receipts": checkpoint_receipts,
        "label_status": "primary_model_proxy",
        "human_calibration_complete": False,
        "condition_key_read": False,
        "primary_proxy_promotion_sealed": True,
        "vpd_audit_candidate_count": 0,
        "vpd_intervention_completed": False,
        "packaged_file_sha256": {
            str(path.relative_to(args.out_dir)): file_sha256(path) for path in packaged_files
        },
        "claim_boundary": "Q4_K_M layer-23 SAE reconstruction and cross-seed stability plus condition-hidden primary-model proxy scoring. Checkpoints remain external; no human-calibrated semantic feature, full-precision replication, self-model, consciousness, or causal VPD claim.",
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"packaged {len(packaged_files)} compact evidence files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
