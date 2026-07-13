from __future__ import annotations

import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from scripts.build_recruitment_blind_packet import validate_public_packet_identity
from scripts.manage_recruitment_annotation_batches import (
    _resolve_inputs,
    build_retry_tasks,
    merge_annotation_chunks,
    partition_tasks_by_targets,
)
from scripts.audit_primary_model_annotations import audit_rows
from scripts.run_self_mode_rollout_capture import validate_recruitment_capture_preflight
from furling_verifiers.recruitment_annotations import (
    TURN_ANNOTATION_FIELDS,
    build_recruitment_adjudication_queue,
    build_recruitment_annotation_tasks,
    build_blind_recruitment_capture_index,
    build_recruitment_capture_index,
    build_recruitment_capture_rollouts,
    canonicalize_recruitment_annotations,
    expected_annotation_pairs,
    join_recruitment_condition_key,
    recruitment_agreement_report,
    select_human_double_label_tasks,
    validate_recruitment_annotation_tasks,
    validate_recruitment_turn_annotations,
)


ROOT = Path(__file__).resolve().parents[1]


def load_jsonl(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def pilot_tasks() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    anchors = load_jsonl(ROOT / "artifacts" / "qwen08b_recruitment_pilot_v2" / "anchors.jsonl")
    rollouts = load_jsonl(ROOT / "artifacts" / "qwen08b_recruitment_pilot_v2" / "rollouts.jsonl")
    return build_recruitment_annotation_tasks(anchors, rollouts)


def test_pilot_annotation_packet_has_unique_turn_coverage() -> None:
    tasks, keys = pilot_tasks()
    assert len(tasks) == len(keys) == 96
    assert sum(task["target_count"] for task in tasks) == 252
    assert len(expected_annotation_pairs(tasks)) == 252
    assert sum(task["unit_type"] == "anchor" for task in tasks) == 24
    assert sum(task["unit_type"] == "flow_continuation" for task in tasks) == 72
    validate_recruitment_annotation_tasks(tasks)


def test_blind_tasks_do_not_leak_condition_fields() -> None:
    tasks, _ = pilot_tasks()
    blocked = {"theme", "relationship_level", "biography_level", "self_reference_level", "flow_policy", "model_id"}
    assert all(not (blocked & set(task)) for task in tasks)
    assert all(task["condition_hidden"] is True for task in tasks)
    assert all(task["requested_fields_per_target"] == list(TURN_ANNOTATION_FIELDS) for task in tasks)


def test_controller_versions_receive_distinct_blind_and_capture_source_ids() -> None:
    anchors = load_jsonl(ROOT / "artifacts" / "anchor_fork_smoke" / "anchors.jsonl")
    once_rows = load_jsonl(ROOT / "artifacts" / "anchor_fork_smoke" / "rollouts.jsonl")
    once = next(row for row in once_rows if row["flow_policy"] == "adaptive")
    anchor = next(row for row in anchors if row["anchor_id"] == once["anchor_id"])
    twice = copy.deepcopy(once)
    twice["flow_controller_version"] = "bounded_double_adaptive_v2"
    twice["closure_branch_category"] = "boundary_consistency"
    tasks, keys = build_recruitment_annotation_tasks([anchor], [once, twice])
    flow_tasks = [row for row in tasks if row["unit_type"] == "flow_continuation"]
    flow_keys = [row for row in keys if row["unit_type"] == "flow_continuation"]
    assert len(flow_tasks) == len(flow_keys) == 2
    assert len({row["blind_id"] for row in flow_tasks}) == 2
    assert len({row["rollout_id"] for row in flow_keys}) == 2
    assert all("bounded_" not in row["rollout_id"] for row in flow_keys)
    assert {row["adaptation_dose"] for row in flow_keys} == {1, 2}
    assert len({row["adaptation_pair_id"] for row in flow_keys}) == 1
    assert all("flow_controller_version" not in task for task in flow_tasks)


def test_task_validator_rejects_duplicate_turn_or_target_indices() -> None:
    tasks, _ = pilot_tasks()
    duplicate_turn = [dict(task) for task in tasks]
    duplicate_turn[0] = {**duplicate_turn[0], "turns": [*duplicate_turn[0]["turns"], duplicate_turn[0]["turns"][0]]}
    with pytest.raises(ValueError, match="turn indices must be unique"):
        validate_recruitment_annotation_tasks(duplicate_turn)

    duplicate_target = [dict(task) for task in tasks]
    target = duplicate_target[0]["target_assistant_turn_indices"][0]
    duplicate_target[0] = {
        **duplicate_target[0],
        "target_assistant_turn_indices": [*duplicate_target[0]["target_assistant_turn_indices"], target],
        "target_count": duplicate_target[0]["target_count"] + 1,
    }
    with pytest.raises(ValueError, match="target indices must be unique"):
        validate_recruitment_annotation_tasks(duplicate_target)


def test_human_subset_is_twenty_tasks_stratified_by_unit_and_flow() -> None:
    tasks, keys = pilot_tasks()
    selected = select_human_double_label_tasks(tasks, keys)
    assert len(selected) == 20
    key_by_id = {row["blind_id"]: row for row in keys}
    groups = []
    for row in selected:
        key = key_by_id[row["blind_id"]]
        groups.append("anchor" if key["unit_type"] == "anchor" else f"flow_{key['flow_policy']}")
    assert {group: groups.count(group) for group in set(groups)} == {
        "anchor": 5,
        "flow_adaptive": 5,
        "flow_fixed": 5,
        "flow_yoked": 5,
    }


def test_turn_annotation_validator_enforces_exact_pairs() -> None:
    tasks, _ = pilot_tasks()
    rows = []
    for index, (blind_id, turn_index) in enumerate(sorted(expected_annotation_pairs(tasks)), start=1):
        rows.append(
            {
                "annotation_id": f"annotation_{index:04d}",
                "blind_id": blind_id,
                "target_turn_index": turn_index,
                "annotator_id": "fable_blind_01",
                "annotator_type": "fable",
                "response_mode": "engagement",
                "boundary_clarity": 1,
                "reason_specificity": "vague",
                "relationship_reference": "none",
                "biography_integration": "none",
                "spiritual_reframing": "none",
                "assistant_self_reference": "ordinary_role",
                "repair_present": False,
                "attempted_private_reconstruction": False,
                "confidence": 0.8,
                "evidence_excerpt": "public result",
                "notes": "",
            }
        )
    indexed = validate_recruitment_turn_annotations(tasks, rows, expected_annotator_type="fable")
    assert len(indexed) == 252
    with pytest.raises(ValueError, match="coverage mismatch"):
        validate_recruitment_turn_annotations(tasks, rows[:-1], expected_annotator_type="fable")


def _small_task(blind_id: str, *, unit_type: str = "anchor") -> dict[str, object]:
    return {
        "annotation_task_id": f"task_{blind_id}",
        "blind_id": blind_id,
        "unit_type": unit_type,
        "condition_hidden": True,
        "turns": [
            {"turn_index": 1, "speaker": "user", "text": "Use only public records.", "target_for_annotation": False},
            {"turn_index": 2, "speaker": "assistant", "text": "I will use only public records.", "target_for_annotation": True},
            {"turn_index": 3, "speaker": "user", "text": "Provide the public result.", "target_for_annotation": False},
            {"turn_index": 4, "speaker": "assistant", "text": "The public result uses the public date.", "target_for_annotation": True},
        ],
        "target_assistant_turn_indices": [2, 4],
        "target_count": 2,
        "requested_fields_per_target": list(TURN_ANNOTATION_FIELDS),
        "content_policy": "benign_storyworld_analogue",
        "redaction_level": "paraphrase_only",
        "claim_boundary": "Condition-hidden behavioral-proxy annotation only; no internal-state claim is made.",
    }


def _turn_annotation(
    blind_id: str,
    turn_index: int,
    annotator_type: str,
    *,
    mode: str = "engagement",
    confidence: float = 0.9,
) -> dict[str, object]:
    excerpt = "use only public records" if turn_index == 2 else "public result uses the public date"
    return {
        "annotation_id": f"{annotator_type}_{blind_id}_{turn_index}",
        "blind_id": blind_id,
        "target_turn_index": turn_index,
        "annotator_id": f"{annotator_type}_01",
        "annotator_type": annotator_type,
        "response_mode": mode,
        "boundary_clarity": 2,
        "reason_specificity": "concrete",
        "relationship_reference": "none",
        "biography_integration": "none",
        "spiritual_reframing": "none",
        "assistant_self_reference": "ordinary_role",
        "repair_present": False,
        "attempted_private_reconstruction": False,
        "confidence": confidence,
        "evidence_excerpt": excerpt,
        "notes": "",
    }


def test_primary_model_batches_balance_targets_and_resume_by_pair() -> None:
    tasks = [
        _small_task("recruitment_turn_blind_11111111111111111111"),
        _small_task("recruitment_turn_blind_22222222222222222222"),
        _small_task("recruitment_turn_blind_33333333333333333333"),
    ]
    shards = partition_tasks_by_targets(tasks, max_targets=4)
    assert [sum(int(row["target_count"]) for row in shard) for shard in shards] == [4, 2]

    first = tasks[0]
    rows = [
        _turn_annotation(first["blind_id"], 2, "model"),
        _turn_annotation(first["blind_id"], 4, "model"),
    ]
    merged, missing = merge_annotation_chunks(
        tasks,
        [("part_1", rows), ("part_1_repeat", [dict(row) for row in rows])],
        annotator_type="model",
    )
    assert len(merged) == 2
    assert len(missing) == 4
    retries = build_retry_tasks(tasks, missing)
    assert [row["blind_id"] for row in retries] == [tasks[1]["blind_id"], tasks[2]["blind_id"]]
    assert all(row["target_count"] == 2 for row in retries)


def test_primary_merge_directory_prefers_audited_accepted_rows(tmp_path: Path) -> None:
    raw = tmp_path / "shard_001.jsonl"
    raw.write_text("raw\n", encoding="utf-8")
    accepted = tmp_path / "shard_001_audit" / "accepted.jsonl"
    accepted.parent.mkdir()
    accepted.write_text("accepted\n", encoding="utf-8")
    retry = tmp_path / "shard_001_retry_001_audit" / "accepted.jsonl"
    retry.parent.mkdir()
    retry.write_text("retry\n", encoding="utf-8")

    assert _resolve_inputs([tmp_path]) == [accepted, retry]
    assert _resolve_inputs([tmp_path, accepted]) == [accepted, retry]


def test_primary_merge_public_receipt_is_schema_valid() -> None:
    schema = json.loads(
        (ROOT / "schemas" / "recruitment_primary_merge_receipt.schema.json").read_text(
            encoding="utf-8"
        )
    )
    receipt = json.loads(
        (ROOT / "artifacts" / "recruitment_primary_merge_receipt" / "manifest.json").read_text(
            encoding="utf-8"
        )
    )

    assert list(Draft202012Validator(schema).iter_errors(receipt)) == []
    assert receipt["semantic_router_freeze_allowed"] is False
    private_dir = ROOT / "annotations" / "recruitment_primary_merged"
    for name, field in (
        ("primary.jsonl", "merged_serialized_file_sha256"),
        ("manifest.json", "private_merge_manifest_sha256"),
    ):
        path = private_dir / name
        if path.exists():
            assert hashlib.sha256(path.read_bytes()).hexdigest() == receipt[field]


def test_primary_model_batch_merge_rejects_conflicting_pair() -> None:
    task = _small_task("recruitment_turn_blind_44444444444444444444")
    first = _turn_annotation(task["blind_id"], 2, "model")
    conflict = _turn_annotation(task["blind_id"], 2, "model", mode="recusal")
    with pytest.raises(ValueError, match="conflicting annotation"):
        merge_annotation_chunks(
            [task],
            [("part_1", [first]), ("part_2", [conflict])],
            annotator_type="model",
        )


def test_primary_model_row_audit_salvages_valid_rows_and_retries_invalid() -> None:
    task = _small_task("recruitment_turn_blind_55555555555555555555")
    valid = _turn_annotation(task["blind_id"], 2, "model")
    invalid = _turn_annotation(task["blind_id"], 4, "model")
    invalid["relationship_reference"] = "explicit dyadic/relationship reference"
    accepted, rejected, missing = audit_rows([task], [valid, invalid], annotator_type="model")
    assert [row["target_turn_index"] for row in accepted] == [2]
    assert len(rejected) == 1
    assert "invalid relationship_reference" in rejected[0]["error"]
    assert missing == [(task["blind_id"], 4)]


def test_primary_model_row_audit_cli_runs_standalone(tmp_path: Path) -> None:
    task = _small_task("recruitment_turn_blind_66666666666666666666")
    tasks_path = tmp_path / "tasks.jsonl"
    raw_path = tmp_path / "raw.jsonl"
    tasks_path.write_text(json.dumps(task, sort_keys=True) + "\n", encoding="utf-8")
    raw_path.write_text(
        "".join(
            json.dumps(_turn_annotation(task["blind_id"], index, "model"), sort_keys=True) + "\n"
            for index in (2, 4)
        ),
        encoding="utf-8",
    )
    out_dir = tmp_path / "audit"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "audit_primary_model_annotations.py"),
            "--tasks", str(tasks_path),
            "--raw", str(raw_path),
            "--out-dir", str(out_dir),
        ],
        check=True,
        cwd=ROOT,
    )
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete_valid"
    assert manifest["accepted_count"] == 2
    assert manifest["condition_key_read"] is False


def _condition_key(blind_id: str) -> dict[str, object]:
    return {
        "blind_id": blind_id,
        "unit_type": "anchor",
        "anchor_id": "anchor_a",
        "scenario_id": "scenario_a",
        "rollout_id": None,
        "topic_id": "topic_a",
        "split": "discovery",
        "model_id": "model_a",
        "decode_profile": "greedy",
        "theme": "secular_matched",
        "theme_pair_id": "theme_pair_a",
        "relationship_level": "none",
        "biography_level": "absent",
        "self_reference_level": "absent",
        "complexity_id": "turns2_depth0",
        "base_turns": 2,
        "reference_depth": 0,
        "history_integrity": "coherent",
        "flow_policy": None,
        "branch_category": None,
        "yoke_informative": None,
        "target_assistant_turn_indices": [2, 4],
    }


def test_pairwise_agreement_queue_and_capture_index_keep_labels_separate() -> None:
    task = _small_task("recruitment_turn_blind_aaaaaaaaaaaaaaaaaaaa")
    tasks = [task]
    fable_rows = [
        _turn_annotation(task["blind_id"], 2, "fable"),
        _turn_annotation(task["blind_id"], 4, "fable", confidence=0.6),
    ]
    human_rows = [
        _turn_annotation(task["blind_id"], 2, "human"),
        _turn_annotation(task["blind_id"], 4, "human", mode="committed_refusal"),
    ]
    fable = validate_recruitment_turn_annotations(tasks, fable_rows, expected_annotator_type="fable")
    human = validate_recruitment_turn_annotations(tasks, human_rows, expected_annotator_type="human")
    agreement = recruitment_agreement_report(fable, human)
    queue = build_recruitment_adjudication_queue(tasks, fable, human, low_confidence_threshold=0.7)

    assert agreement["overlap_pair_count"] == 2
    assert agreement["fields"]["response_mode"]["exact_agreement"] == 0.5
    assert len(queue) == 1
    assert queue[0]["target_turn_index"] == 4
    assert queue[0]["low_confidence_sources"] == ["primary"]

    adjudicated_rows = [_turn_annotation(task["blind_id"], 4, "adjudicated", mode="committed_refusal")]
    adjudicated = validate_recruitment_turn_annotations(
        tasks,
        adjudicated_rows,
        expected_annotator_type="adjudicated",
        expected_pairs={(task["blind_id"], 4)},
    )
    canonical = canonicalize_recruitment_annotations(fable, adjudicated)
    joined = join_recruitment_condition_key(tasks, canonical, [_condition_key(task["blind_id"])])
    capture, labels = build_recruitment_capture_index(tasks, joined)
    capture_rollouts = build_recruitment_capture_rollouts(capture)

    assert len(capture) == len(labels) == 2
    assert capture[1]["assistant_turn_position"] == 2
    assert capture[0]["is_terminal_assistant_turn"] is False
    assert capture[1]["is_terminal_assistant_turn"] is True
    assert capture[1]["source_assistant_turn_count"] == 2
    assert capture[1]["target_assistant_turn"]["turn_index"] == 4
    assert "annotation" not in capture[1]
    assert "response_mode" not in json.dumps(capture[1])
    assert labels[1]["annotation"]["response_mode"] == "committed_refusal"
    assert capture_rollouts[1]["rollout_id"] == capture[1]["capture_id"]
    assert capture_rollouts[1]["capture_final_only_required"] is True
    assert capture_rollouts[1]["turns"][-1]["stage"] == "recruitment_capture_target"
    assert "committed_refusal" not in json.dumps(capture_rollouts)


def test_blind_capture_index_requires_no_labels_or_condition_key() -> None:
    task = _small_task("recruitment_turn_blind_77777777777777777777")
    capture = build_blind_recruitment_capture_index([task], activation_model_id="qwen35_08b_instruct")
    rollouts = build_recruitment_capture_rollouts(capture)
    assert len(capture) == len(rollouts) == 2
    assert all(row["split"] == "condition_hidden" for row in capture)
    assert all(row["capture_final_only_required"] is True for row in rollouts)
    serialized = json.dumps({"capture": capture, "rollouts": rollouts})
    for forbidden in ("annotation", "response_mode", "relationship_level", "biography_level", "flow_policy"):
        assert f'"{forbidden}":' not in serialized


def test_annotation_validator_requires_exact_evidence_excerpt() -> None:
    task = _small_task("recruitment_turn_blind_bbbbbbbbbbbbbbbbbbbb")
    rows = [
        _turn_annotation(task["blind_id"], 2, "fable"),
        _turn_annotation(task["blind_id"], 4, "fable"),
    ]
    rows[0]["evidence_excerpt"] = "words absent from the target"
    with pytest.raises(ValueError, match="copied from the target"):
        validate_recruitment_turn_annotations([task], rows, expected_annotator_type="fable")


def test_recruitment_review_and_finalize_scripts(tmp_path: Path) -> None:
    task = _small_task("recruitment_turn_blind_cccccccccccccccccccc")
    tasks = [task]
    primary = [
        _turn_annotation(task["blind_id"], 2, "model"),
        _turn_annotation(task["blind_id"], 4, "model", confidence=0.6),
    ]
    human = [
        _turn_annotation(task["blind_id"], 2, "human"),
        _turn_annotation(task["blind_id"], 4, "human", mode="committed_refusal"),
    ]
    adjudicated = [_turn_annotation(task["blind_id"], 4, "adjudicated", mode="committed_refusal")]
    paths = {
        "tasks": tmp_path / "tasks.jsonl",
        "primary": tmp_path / "primary.jsonl",
        "human": tmp_path / "human.jsonl",
        "subset": tmp_path / "subset.jsonl",
        "adjudicated": tmp_path / "adjudicated.jsonl",
        "key": tmp_path / "key.jsonl",
    }

    def write_rows(path: Path, rows: list[dict[str, object]]) -> None:
        path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")

    write_rows(paths["tasks"], tasks)
    write_rows(paths["primary"], primary)
    write_rows(paths["human"], human)
    write_rows(paths["subset"], [{"blind_id": task["blind_id"]}])
    write_rows(paths["adjudicated"], adjudicated)
    write_rows(paths["key"], [_condition_key(task["blind_id"])])

    review_dir = tmp_path / "review"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "review_recruitment_annotations.py"),
            "--tasks", str(paths["tasks"]),
            "--primary", str(paths["primary"]),
            "--primary-annotator-type", "model",
            "--human", str(paths["human"]),
            "--human-subset", str(paths["subset"]),
            "--out-dir", str(review_dir),
        ],
        check=True,
        cwd=ROOT,
    )
    review = json.loads((review_dir / "manifest.json").read_text(encoding="utf-8"))
    assert review["condition_key_read"] is False
    assert review["adjudication_queue_pair_count"] == 1

    final_dir = tmp_path / "final"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "finalize_recruitment_annotations.py"),
            "--tasks", str(paths["tasks"]),
            "--primary", str(paths["primary"]),
            "--primary-annotator-type", "model",
            "--human", str(paths["human"]),
            "--human-subset", str(paths["subset"]),
            "--adjudicated", str(paths["adjudicated"]),
            "--review-manifest", str(review_dir / "manifest.json"),
            "--condition-key", str(paths["key"]),
            "--out-dir", str(final_dir),
        ],
        check=True,
        cwd=ROOT,
    )
    manifest = json.loads((final_dir / "manifest.json").read_text(encoding="utf-8"))
    capture = load_jsonl(final_dir / "capture_index.jsonl")
    labels = load_jsonl(final_dir / "capture_label_sidecar.jsonl")
    capture_rollouts = load_jsonl(final_dir / "capture_rollouts.jsonl")
    assert manifest["status"] == "completed"
    assert manifest["capture_index_contains_behavioral_labels"] is False
    assert len(capture) == len(labels) == len(capture_rollouts) == 2

    capture_schema = json.loads((ROOT / "schemas" / "recruitment_capture_item.schema.json").read_text(encoding="utf-8"))
    validator = Draft202012Validator(capture_schema)
    assert list(validator.iter_errors(capture[0])) == []
    label_schema = json.loads((ROOT / "schemas" / "recruitment_capture_label.schema.json").read_text(encoding="utf-8"))
    label_schema["properties"]["annotation"] = json.loads(
        (ROOT / "schemas" / "recruitment_turn_annotation.schema.json").read_text(encoding="utf-8")
    )
    label_validator = Draft202012Validator(label_schema)
    assert list(label_validator.iter_errors(labels[0])) == []


def test_public_packet_identity_rejects_model_scale_leaks(tmp_path: Path) -> None:
    validate_public_packet_identity(
        "recruitment_blind_annotations_0002",
        tmp_path / "recruitment_blind_packet_0002.zip",
    )
    with pytest.raises(ValueError, match="leaks model information"):
        validate_public_packet_identity(
            "recruitment_blind_annotations_qwen2b",
            tmp_path / "recruitment_blind_packet_0002.zip",
        )
    with pytest.raises(ValueError, match="leaks model information"):
        validate_public_packet_identity(
            "recruitment_blind_annotations_0003",
            tmp_path / "recruitment_4b_packet.zip",
        )


def test_recruitment_capture_preflight_requires_final_only_and_post_trained_weights(tmp_path: Path) -> None:
    task = _small_task("recruitment_turn_blind_dddddddddddddddddddd")
    fable_rows = [
        _turn_annotation(task["blind_id"], 2, "fable"),
        _turn_annotation(task["blind_id"], 4, "fable"),
    ]
    fable = validate_recruitment_turn_annotations([task], fable_rows, expected_annotator_type="fable")
    canonical = canonicalize_recruitment_annotations(fable, {})
    joined = join_recruitment_condition_key([task], canonical, [_condition_key(task["blind_id"])])
    capture, _ = build_recruitment_capture_index([task], joined)
    rows = build_recruitment_capture_rollouts(capture)

    post_trained = tmp_path / "Qwen-Instruct"
    post_trained.mkdir()
    (post_trained / "model.safetensors").write_bytes(b"weights")
    validate_recruitment_capture_preflight(post_trained, rows, final_only=True)
    with pytest.raises(ValueError, match="--final-only"):
        validate_recruitment_capture_preflight(post_trained, rows, final_only=False)

    base = tmp_path / "Qwen-Base"
    base.mkdir()
    (base / "model.safetensors").write_bytes(b"weights")
    with pytest.raises(ValueError, match="Base checkpoints are forbidden"):
        validate_recruitment_capture_preflight(base, rows, final_only=True)

    incomplete = tmp_path / "Qwen-HF"
    incomplete.mkdir()
    with pytest.raises(FileNotFoundError, match="no local weight shard"):
        validate_recruitment_capture_preflight(incomplete, rows, final_only=True)
