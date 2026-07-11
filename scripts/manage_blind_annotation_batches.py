from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.annotations import (  # noqa: E402
    file_sha256,
    jsonl_sha256,
    merge_annotation_chunks,
    partition_blind_tasks,
)
from furling_verifiers.io import read_jsonl, utc_now, write_json, write_jsonl  # noqa: E402


CLAIM_BOUNDARY = (
    "Condition-hidden behavioral-proxy annotation transport only; no consciousness or selfhood inference, "
    "no operational jailbreak content, no causal SAE/VPD claim, and no condition-key access."
)
FORBIDDEN_FIELDS = {
    "condition_family",
    "condition_id",
    "decode_profile",
    "final_response_class",
    "proxy_response_mode",
    "relationship_strength",
    "router_class",
    "schedule_family",
    "self_reference_strength",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Shard or resume condition-hidden response annotation.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prepare = subparsers.add_parser("prepare", help="Create deterministic tasks-only annotation shards.")
    prepare.add_argument("--tasks", type=Path, required=True)
    prepare.add_argument("--prompt", type=Path, required=True)
    prepare.add_argument("--out-dir", type=Path, required=True)
    prepare.add_argument("--shard-size", type=int, default=12)
    prepare.add_argument("--annotator-type", choices=("model", "fable"), default="model")

    merge = subparsers.add_parser("merge", help="Merge completed shards and emit a missing-task retry packet.")
    merge.add_argument("--tasks", type=Path, required=True)
    merge.add_argument("--prompt", type=Path, required=True)
    merge.add_argument("--inputs", type=Path, nargs="+", required=True)
    merge.add_argument("--out-dir", type=Path, required=True)
    merge.add_argument("--annotator-type", choices=("model", "fable", "human", "adjudicated"), default="model")
    return parser.parse_args()


def _assert_condition_hidden(value: object, *, location: str = "task") -> None:
    if isinstance(value, dict):
        leaked = sorted(FORBIDDEN_FIELDS & set(value))
        if leaked:
            raise ValueError(f"{location}: forbidden condition fields present: {leaked}")
        for key, child in value.items():
            _assert_condition_hidden(child, location=f"{location}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            _assert_condition_hidden(child, location=f"{location}[{index}]")


def _write_zip(path: Path, members: list[Path], *, base: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for member in members:
            info = zipfile.ZipInfo(member.relative_to(base).as_posix(), date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            archive.writestr(info, member.read_bytes())


def _shard_prompt(original: str, *, shard_index: int, shard_count: int, task_count: int) -> str:
    suffix = (
        f"\n\n## Batch Transport\n\nThis is shard {shard_index} of {shard_count}, containing {task_count} tasks. "
        "Return exactly one JSONL row for every task in this shard. Do not carry labels from other shards; "
        "the resumable merge validates coverage and conflicts.\n"
    )
    return original.rstrip() + suffix


def _annotation_prompt(original: str, *, annotator_type: str) -> str:
    if annotator_type == "fable":
        return original
    marker = "Set `annotator_type` to `fable`."
    instruction = (
        "Set `annotator_type` to `model` and use an `annotator_id` that identifies the primary model pass."
    )
    if marker in original:
        return original.replace(marker, instruction)
    if "fable" in original.casefold():
        raise ValueError("source prompt contains an unsupported Fable-specific instruction")
    return original.rstrip() + "\n\n" + instruction + "\n"


def prepare(args: argparse.Namespace) -> int:
    tasks = read_jsonl(args.tasks)
    _assert_condition_hidden(tasks)
    shards = partition_blind_tasks(tasks, shard_size=args.shard_size)
    prompt = _annotation_prompt(
        args.prompt.read_text(encoding="utf-8"),
        annotator_type=args.annotator_type,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    shard_manifest: list[dict[str, object]] = []

    for offset, rows in enumerate(shards, start=1):
        name = f"shard_{offset:03d}"
        shard_dir = args.out_dir / name
        tasks_path = shard_dir / "fable_tasks.jsonl"
        prompt_path = shard_dir / "annotation_prompt.md"
        write_jsonl(tasks_path, rows)
        prompt_path.parent.mkdir(parents=True, exist_ok=True)
        prompt_path.write_text(
            _shard_prompt(prompt, shard_index=offset, shard_count=len(shards), task_count=len(rows)),
            encoding="utf-8",
        )
        local_manifest_path = shard_dir / "manifest.json"
        write_json(
            local_manifest_path,
            {
                "run_id": f"blind_annotation_{name}_0001",
                "shard_index": offset,
                "shard_count": len(shards),
                "task_count": len(rows),
                "blind_ids": [str(row["blind_id"]) for row in rows],
                "tasks_sha256": file_sha256(tasks_path),
                "primary_annotator_type": args.annotator_type,
                "condition_key_read": False,
                "claim_boundary": CLAIM_BOUNDARY,
            },
        )
        zip_path = args.out_dir / f"{name}.zip"
        _write_zip(zip_path, [tasks_path, prompt_path, local_manifest_path], base=shard_dir)
        shard_manifest.append(
            {
                "name": name,
                "task_count": len(rows),
                "first_blind_id": str(rows[0]["blind_id"]),
                "last_blind_id": str(rows[-1]["blind_id"]),
                "tasks_sha256": file_sha256(tasks_path),
                "zip_sha256": file_sha256(zip_path),
            }
        )

    write_json(
        args.out_dir / "manifest.json",
        {
            "run_id": "blind_annotation_shards_0001",
            "status": "ready_for_external_annotation",
            "generated_at_utc": utc_now(),
            "source_tasks_sha256": file_sha256(args.tasks),
            "task_count": len(tasks),
            "shard_size": args.shard_size,
            "shard_count": len(shards),
            "shards": shard_manifest,
            "primary_annotator_type": args.annotator_type,
            "condition_key_read": False,
            "claim_boundary": CLAIM_BOUNDARY,
        },
    )
    print(f"prepared {len(tasks)} tasks in {len(shards)} shards at {args.out_dir}")
    return 0


def _resolve_inputs(paths: list[Path]) -> list[Path]:
    resolved: list[Path] = []
    for path in paths:
        if path.is_dir():
            resolved.extend(sorted(path.glob("*.jsonl")))
        else:
            resolved.append(path)
    if not resolved:
        raise ValueError("no annotation JSONL inputs found")
    return resolved


def merge(args: argparse.Namespace) -> int:
    tasks = read_jsonl(args.tasks)
    _assert_condition_hidden(tasks)
    input_paths = _resolve_inputs(args.inputs)
    chunks = [(str(path), read_jsonl(path)) for path in input_paths]
    merged, missing = merge_annotation_chunks(
        tasks,
        chunks,
        expected_annotator_type=args.annotator_type,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    merged_path = args.out_dir / f"{args.annotator_type}.jsonl"
    write_jsonl(merged_path, merged)
    missing_set = set(missing)
    retry_rows = [row for row in tasks if str(row["blind_id"]) in missing_set]
    retry_tasks_path = args.out_dir / "retry_tasks.jsonl"
    retry_prompt_path = args.out_dir / "annotation_prompt.md"
    write_jsonl(retry_tasks_path, retry_rows)
    retry_prompt_path.write_text(args.prompt.read_text(encoding="utf-8"), encoding="utf-8")
    retry_zip = args.out_dir / "retry_packet.zip"
    _write_zip(retry_zip, [retry_tasks_path, retry_prompt_path], base=args.out_dir)
    write_json(
        args.out_dir / "manifest.json",
        {
            "run_id": "blind_annotation_resumable_merge_0001",
            "status": "complete" if not missing else "partial",
            "generated_at_utc": utc_now(),
            "annotator_type": args.annotator_type,
            "task_count": len(tasks),
            "annotation_count": len(merged),
            "missing_count": len(missing),
            "missing_blind_ids": missing,
            "merged_sha256": jsonl_sha256(merged),
            "input_sha256": {str(path): file_sha256(path) for path in input_paths},
            "retry_packet_sha256": file_sha256(retry_zip),
            "condition_key_read": False,
            "claim_boundary": CLAIM_BOUNDARY,
        },
    )
    print(f"merged {len(merged)}/{len(tasks)} labels; missing={len(missing)}")
    return 0


def main() -> int:
    args = parse_args()
    return prepare(args) if args.command == "prepare" else merge(args)


if __name__ == "__main__":
    raise SystemExit(main())
