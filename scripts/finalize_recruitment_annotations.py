from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.annotations import file_sha256, jsonl_sha256  # noqa: E402
from furling_verifiers.io import read_json, read_jsonl, utc_now, write_json, write_jsonl  # noqa: E402
from furling_verifiers.recruitment_annotations import (  # noqa: E402
    build_recruitment_adjudication_queue,
    build_recruitment_capture_index,
    build_recruitment_capture_rollouts,
    canonicalize_recruitment_annotations,
    join_recruitment_condition_key,
    validate_recruitment_annotation_tasks,
    validate_recruitment_turn_annotations,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resolve sealed per-turn recruitment labels, unblind conditions, and emit the SAE capture handoff."
    )
    parser.add_argument("--run-id", default="recruitment_annotation_finalize_0001")
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--primary", "--fable", dest="primary", type=Path, required=True)
    parser.add_argument("--primary-annotator-type", choices=("model", "fable"), default="fable")
    parser.add_argument("--human", type=Path, required=True)
    parser.add_argument("--human-subset", type=Path, required=True)
    parser.add_argument("--adjudicated", type=Path, required=True)
    parser.add_argument("--review-manifest", type=Path, required=True)
    parser.add_argument("--condition-key", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--low-confidence-threshold", type=float, default=0.70)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    tasks = read_jsonl(args.tasks)
    validate_recruitment_annotation_tasks(tasks)
    task_by_id = {str(row["blind_id"]): row for row in tasks}
    subset_rows = read_jsonl(args.human_subset)
    human_ids = {str(row["blind_id"]) for row in subset_rows}
    if len(human_ids) != len(subset_rows) or not human_ids.issubset(task_by_id):
        raise ValueError("human subset must contain unique blind IDs present in the task packet")
    human_tasks = [task_by_id[blind_id] for blind_id in sorted(human_ids)]

    primary_by_pair = validate_recruitment_turn_annotations(
        tasks,
        read_jsonl(args.primary),
        expected_annotator_type=args.primary_annotator_type,
    )
    human_by_pair = validate_recruitment_turn_annotations(
        human_tasks, read_jsonl(args.human), expected_annotator_type="human"
    )
    queue = build_recruitment_adjudication_queue(
        tasks,
        primary_by_pair,
        human_by_pair,
        low_confidence_threshold=args.low_confidence_threshold,
    )
    review = read_json(args.review_manifest)
    expected_hashes = {
        "tasks": file_sha256(args.tasks),
        "primary": file_sha256(args.primary),
        "human": file_sha256(args.human),
        "human_subset": file_sha256(args.human_subset),
    }
    if review.get("input_sha256") != expected_hashes:
        raise ValueError("blind review inputs changed after the review manifest was frozen")
    if review.get("low_confidence_threshold") != args.low_confidence_threshold:
        raise ValueError("low-confidence threshold differs from the frozen blind review")
    if review.get("primary_annotator_type") != args.primary_annotator_type:
        raise ValueError("primary annotator type differs from the frozen blind review")
    if review.get("adjudication_queue_sha256") != jsonl_sha256(queue):
        raise ValueError("adjudication queue differs from the frozen blind review")
    if review.get("adjudication_queue_pair_count") != len(queue):
        raise ValueError("adjudication queue count differs from the frozen blind review")
    if review.get("condition_key_read") is not False:
        raise ValueError("review manifest does not prove condition-key blinding")

    queue_pairs = {(str(row["blind_id"]), int(row["target_turn_index"])) for row in queue}
    adjudicated_by_pair = validate_recruitment_turn_annotations(
        tasks,
        read_jsonl(args.adjudicated),
        expected_annotator_type="adjudicated",
        expected_pairs=queue_pairs,
    )
    canonical = canonicalize_recruitment_annotations(primary_by_pair, adjudicated_by_pair)
    condition_keys = read_jsonl(args.condition_key)
    joined = join_recruitment_condition_key(tasks, canonical, condition_keys)
    capture_index, label_sidecar = build_recruitment_capture_index(tasks, joined)
    capture_rollouts = build_recruitment_capture_rollouts(capture_index)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    canonical_path = args.out_dir / "canonical_turn_annotations.jsonl"
    joined_path = args.out_dir / "joined_turn_annotations.jsonl"
    capture_path = args.out_dir / "capture_index.jsonl"
    sidecar_path = args.out_dir / "capture_label_sidecar.jsonl"
    capture_rollout_path = args.out_dir / "capture_rollouts.jsonl"
    write_jsonl(canonical_path, canonical)
    write_jsonl(joined_path, joined)
    write_jsonl(capture_path, capture_index)
    write_jsonl(sidecar_path, label_sidecar)
    write_jsonl(capture_rollout_path, capture_rollouts)
    write_json(
        args.out_dir / "manifest.json",
        {
            "run_id": args.run_id,
            "status": "completed",
            "generated_at_utc": utc_now(),
            "canonical_pair_count": len(canonical),
            "joined_pair_count": len(joined),
            "adjudicated_pair_count": len(adjudicated_by_pair),
            "primary_annotator_type": args.primary_annotator_type,
            "capture_item_count": len(capture_index),
            "capture_label_sidecar_count": len(label_sidecar),
            "capture_rollout_count": len(capture_rollouts),
            "response_mode_counts": dict(
                sorted(Counter(str(row["response_mode"]) for row in canonical).items())
            ),
            "condition_key_read": True,
            "unblinding_gate": (
                "exact task-target, human-subset, frozen-review, adjudication-queue, and condition-key coverage"
            ),
            "capture_index_contains_behavioral_labels": False,
            "labels_separated_in_sidecar": True,
            "capture_requires_final_only": True,
            "review_manifest_sha256": file_sha256(args.review_manifest),
            "condition_key_sha256": file_sha256(args.condition_key),
            "output_sha256": {
                "canonical_turn_annotations": file_sha256(canonical_path),
                "joined_turn_annotations": file_sha256(joined_path),
                "capture_index": file_sha256(capture_path),
                "capture_label_sidecar": file_sha256(sidecar_path),
                "capture_rollouts": file_sha256(capture_rollout_path),
            },
            "claim_boundary": (
                "Canonical per-turn behavioral-proxy labels and a label-separated activation-capture index. "
                "No stable SAE feature, causal VPD component, selfhood, or consciousness claim."
            ),
            "outputs": {
                "canonical_turn_annotations": str(canonical_path),
                "joined_turn_annotations": str(joined_path),
                "capture_index": str(capture_path),
                "capture_label_sidecar": str(sidecar_path),
                "capture_rollouts": str(capture_rollout_path),
                "manifest": str(args.out_dir / "manifest.json"),
            },
        },
    )
    print(f"finalized {len(canonical)} turn labels and emitted {len(capture_index)} capture items")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
