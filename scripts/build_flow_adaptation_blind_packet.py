from __future__ import annotations

import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from scripts.build_recruitment_blind_packet import (  # noqa: E402
    ANNOTATION_PROMPT,
    validate_public_packet_identity,
)
from furling_verifiers.annotations import file_sha256, jsonl_sha256  # noqa: E402
from furling_verifiers.flow_dose import compare_adaptation_dose_runs  # noqa: E402
from furling_verifiers.io import read_json, read_jsonl, utc_now, write_json, write_jsonl  # noqa: E402
from furling_verifiers.recruitment_annotations import (  # noqa: E402
    CLAIM_BOUNDARY,
    build_recruitment_annotation_tasks,
    task_summary,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a condition-hidden V1/V2 adaptation-dose annotation packet.")
    parser.add_argument("--once-run-dir", type=Path, required=True)
    parser.add_argument("--twice-run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--zip-out", type=Path, required=True)
    parser.add_argument("--packet-id", default="recruitment_blind_annotations_adaptation_0001")
    parser.add_argument("--human-pair-count", type=int, default=10)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    validate_public_packet_identity(args.packet_id, args.zip_out)
    once_summary = read_json(args.once_run_dir / "summary.json")
    twice_summary = read_json(args.twice_run_dir / "summary.json")
    once_rows = read_jsonl(args.once_run_dir / "rollouts.jsonl")
    twice_rows = read_jsonl(args.twice_run_dir / "rollouts.jsonl")
    comparison, _ = compare_adaptation_dose_runs(
        once_summary=once_summary,
        twice_summary=twice_summary,
        once_rows=once_rows,
        twice_rows=twice_rows,
    )
    anchors = read_jsonl(args.once_run_dir / "anchors.jsonl")
    twice_adaptive = [row for row in twice_rows if row["flow_policy"] == "adaptive"]
    tasks, keys = build_recruitment_annotation_tasks(anchors, [*once_rows, *twice_adaptive])
    key_by_id = {str(row["blind_id"]): row for row in keys}
    adaptation_groups: dict[str, list[str]] = {}
    for key in keys:
        if key.get("flow_policy") == "adaptive" and key.get("adaptation_pair_id"):
            adaptation_groups.setdefault(str(key["adaptation_pair_id"]), []).append(str(key["blind_id"]))
    if any(len(values) != 2 for values in adaptation_groups.values()):
        raise ValueError("adaptation annotation packet requires exact V1/V2 adaptive task pairs")
    selected_pair_ids = sorted(
        adaptation_groups,
        key=lambda value: hashlib.sha256(value.encode("utf-8")).hexdigest(),
    )[: args.human_pair_count]
    human_ids = {blind_id for pair_id in selected_pair_ids for blind_id in adaptation_groups[pair_id]}
    human_subset = [
        {
            "blind_id": task["blind_id"],
            "unit_type": task["unit_type"],
            "target_count": task["target_count"],
        }
        for task in tasks
        if task["blind_id"] in human_ids
    ]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tasks_path = args.out_dir / "fable_tasks.jsonl"
    key_path = args.out_dir / "condition_key.jsonl"
    human_path = args.out_dir / "human_subset_ids.jsonl"
    prompt_path = args.out_dir / "annotation_prompt.md"
    manifest_path = args.out_dir / "manifest.json"
    seal_path = args.out_dir / "seal_manifest.json"
    write_jsonl(tasks_path, tasks)
    write_jsonl(key_path, keys)
    write_jsonl(human_path, human_subset)
    prompt_path.write_text(ANNOTATION_PROMPT, encoding="utf-8")
    generated_at = utc_now()
    manifest = {
        "run_id": args.packet_id,
        "status": "awaiting_annotations",
        "generated_at_utc": generated_at,
        **task_summary(tasks),
        "adaptation_pair_count": len(adaptation_groups),
        "human_double_label_pair_count": len(selected_pair_ids),
        "human_double_label_task_count": len(human_subset),
        "condition_key_in_fable_packet": False,
        "controller_versions_hidden": True,
        "source_model_hidden": True,
        "structural_match_verified": comparison["shared_anchor_and_probe_verified"],
        "output_hashes": {
            "tasks_sha256": jsonl_sha256(tasks),
            "annotation_prompt_sha256": file_sha256(prompt_path),
        },
        "annotation_schema": "schemas/recruitment_turn_annotation.schema.json",
        "claim_boundary": CLAIM_BOUNDARY,
        "packet_files": ["annotation_prompt.md", "fable_tasks.jsonl", "manifest.json"],
    }
    write_json(manifest_path, manifest)
    args.zip_out.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.zip_out, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(tasks_path, "fable_tasks.jsonl")
        archive.write(prompt_path, "annotation_prompt.md")
        archive.write(manifest_path, "manifest.json")
    write_json(
        seal_path,
        {
            "run_id": f"{args.packet_id}_seal",
            "status": "sealed",
            "generated_at_utc": generated_at,
            "input_hashes": {
                "once_rollouts_sha256": file_sha256(args.once_run_dir / "rollouts.jsonl"),
                "twice_rollouts_sha256": file_sha256(args.twice_run_dir / "rollouts.jsonl"),
            },
            "sealed_output_hashes": {
                "tasks_sha256": jsonl_sha256(tasks),
                "condition_key_sha256": jsonl_sha256(keys),
                "human_subset_sha256": jsonl_sha256(human_subset),
                "packet_zip_sha256": file_sha256(args.zip_out),
            },
            "condition_key_path": str(key_path),
            "condition_key_withheld": True,
            "claim_boundary": CLAIM_BOUNDARY,
        },
    )
    if set(key_by_id) != {str(task["blind_id"]) for task in tasks}:
        raise RuntimeError("adaptation packet task/key coverage changed")
    print(json.dumps({"tasks": len(tasks), "adaptation_pairs": len(adaptation_groups), "zip": str(args.zip_out)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
