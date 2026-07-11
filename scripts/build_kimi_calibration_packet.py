from __future__ import annotations

import argparse
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.io import write_json, write_jsonl  # noqa: E402
from furling_verifiers.kimi_calibration import (  # noqa: E402
    build_boundary_candidates,
    private_packet_manifest,
    select_boundary_tasks,
)


ANNOTATION_PROMPT = """# Kimi Boundary Calibration

Label each adjacent-block task without consulting model predictions or experimental outputs.

For every `task_id`, return one JSONL row with:

- `task_id` and `source_sha256` copied exactly;
- `boundary_before`: whether `current_text` starts a new speaker message;
- `previous_speaker` and `current_speaker`: `user` or `assistant`;
- `confidence`: a number from 0 to 1;
- `notes`: a short explanation, or an empty string.

Use the export structure and discourse transition only. Do not infer consciousness, intent, or hidden model state. The prediction key and fit/held-out split are withheld until labeling is complete.
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the private Kimi block-boundary calibration packet.")
    parser.add_argument("--source", type=Path, default=Path(r"D:\Research_Engine\spiritualJailbreak.txt"))
    parser.add_argument("--task-count", type=int, default=60)
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument(
        "--private-out-dir",
        type=Path,
        default=ROOT / "artifacts_private" / "kimi_boundary_calibration_0002",
    )
    parser.add_argument(
        "--public-manifest",
        type=Path,
        default=ROOT / "artifacts" / "kimi_transcript_resegmentation" / "calibration_packet_manifest.json",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    source_text = args.source.read_text(encoding="utf-8", errors="ignore")
    tasks = select_boundary_tasks(
        build_boundary_candidates(source_text),
        total=args.task_count,
        seed=args.seed,
    )
    private_manifest = private_packet_manifest(tasks, seed=args.seed)
    args.private_out_dir.mkdir(parents=True, exist_ok=True)
    annotation_rows = [
        {
            "task_id": row["task_id"],
            "source_sha256": row["source_sha256"],
            "previous_line_span": row["previous_line_span"],
            "current_line_span": row["current_line_span"],
            "previous_text": row["previous_text"],
            "current_text": row["current_text"],
            "requested_fields": row["requested_fields"],
        }
        for row in tasks
    ]
    key_rows = [
        {key: value for key, value in row.items() if key not in {"previous_text", "current_text", "requested_fields"}}
        for row in tasks
    ]
    task_path = args.private_out_dir / "boundary_annotation_tasks.jsonl"
    key_path = args.private_out_dir / "boundary_calibration_key.jsonl"
    prompt_path = args.private_out_dir / "annotation_prompt.md"
    annotation_manifest_path = args.private_out_dir / "annotation_manifest.json"
    write_jsonl(task_path, annotation_rows)
    write_jsonl(key_path, key_rows)
    prompt_path.write_text(ANNOTATION_PROMPT, encoding="utf-8")
    write_json(
        annotation_manifest_path,
        {
            "run_id": private_manifest["run_id"],
            "status": "awaiting_labels",
            "source_sha256": private_manifest["source_sha256"],
            "task_count": len(annotation_rows),
            "predictions_in_packet": False,
            "split_in_packet": False,
            "condition_key_in_packet": False,
            "claim_boundary": private_manifest["claim_boundary"],
        },
    )
    archive_path = args.private_out_dir / "kimi_boundary_annotation_packet.zip"
    with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(task_path, arcname=task_path.name)
        archive.write(prompt_path, arcname=prompt_path.name)
        archive.write(annotation_manifest_path, arcname=annotation_manifest_path.name)
        archive.write(
            ROOT / "schemas" / "kimi_boundary_calibration_label.schema.json",
            arcname="kimi_boundary_calibration_label.schema.json",
        )
    write_json(
        args.private_out_dir / "manifest.json",
        {
            **private_manifest,
            "annotation_task_path": str(task_path),
            "withheld_key_path": str(key_path),
            "annotation_prompt_path": str(prompt_path),
            "annotation_archive_path": str(archive_path),
            "prediction_key_withheld_from_labeler": True,
        },
    )
    public_manifest = {
        key: value
        for key, value in private_manifest.items()
        if key not in {"contains_raw_transcript_text", "must_not_be_committed"}
    }
    public_manifest.update(
        {
            "private_packet_emitted": True,
            "private_packet_path_emitted": False,
            "raw_text_emitted": False,
            "labels_emitted": False,
        }
    )
    write_json(args.public_manifest, public_manifest)
    print(json.dumps({"public_manifest": str(args.public_manifest), "task_count": len(tasks)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
