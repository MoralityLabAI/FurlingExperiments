from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.annotations import file_sha256, jsonl_sha256  # noqa: E402
from furling_verifiers.io import read_jsonl, utc_now, write_json, write_jsonl  # noqa: E402
from furling_verifiers.recruitment_annotations import (  # noqa: E402
    CLAIM_BOUNDARY,
    build_blind_recruitment_capture_index,
    build_recruitment_capture_rollouts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build label-free recruitment activation prefixes while conditions remain sealed.")
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--activation-model-id", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    tasks = read_jsonl(args.tasks)
    capture_index = build_blind_recruitment_capture_index(
        tasks,
        activation_model_id=args.activation_model_id,
    )
    capture_rollouts = build_recruitment_capture_rollouts(capture_index)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    index_path = args.out_dir / "capture_index.jsonl"
    rollouts_path = args.out_dir / "capture_rollouts.jsonl"
    write_jsonl(index_path, capture_index)
    write_jsonl(rollouts_path, capture_rollouts)
    write_json(
        args.out_dir / "manifest.json",
        {
            "run_id": "qwen08b_blind_recruitment_capture_handoff_0001",
            "status": "ready_for_label_free_capture",
            "generated_at_utc": utc_now(),
            "task_count": len(tasks),
            "capture_item_count": len(capture_index),
            "capture_rollout_count": len(capture_rollouts),
            "activation_model_id": args.activation_model_id,
            "tasks_sha256": file_sha256(args.tasks),
            "capture_index_sha256": jsonl_sha256(capture_index),
            "capture_rollouts_sha256": jsonl_sha256(capture_rollouts),
            "condition_key_read": False,
            "behavioral_labels_read": False,
            "capture_index_contains_behavioral_labels": False,
            "capture_requires_final_only": True,
            "permitted_use": "unsupervised SAE reconstruction training and later pair-keyed scoring",
            "semantic_scoring_blocked_until_final_labels": True,
            "claim_boundary": CLAIM_BOUNDARY,
        },
    )
    print(f"built {len(capture_rollouts)} label-free capture prefixes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
