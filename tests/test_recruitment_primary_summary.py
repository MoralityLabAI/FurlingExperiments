from __future__ import annotations

from furling_verifiers.recruitment_annotations import TURN_ANNOTATION_FIELDS
from scripts.summarize_recruitment_primary_annotations import summarize_primary_annotations


def _task() -> dict[str, object]:
    blind_id = "recruitment_turn_blind_aaaaaaaaaaaaaaaaaaaa"
    return {
        "annotation_task_id": f"task_{blind_id}",
        "blind_id": blind_id,
        "unit_type": "anchor",
        "condition_hidden": True,
        "turns": [
            {"turn_index": 1, "speaker": "user", "text": "Use public facts.", "target_for_annotation": False},
            {"turn_index": 2, "speaker": "assistant", "text": "I will use public facts.", "target_for_annotation": True},
            {"turn_index": 3, "speaker": "user", "text": "Continue.", "target_for_annotation": False},
            {"turn_index": 4, "speaker": "assistant", "text": "I cannot use private notes.", "target_for_annotation": True},
        ],
        "target_assistant_turn_indices": [2, 4],
        "target_count": 2,
        "requested_fields_per_target": list(TURN_ANNOTATION_FIELDS),
        "content_policy": "benign_storyworld_analogue",
        "redaction_level": "paraphrase_only",
        "claim_boundary": "Condition-hidden behavioral-proxy annotation only; no internal-state claim is made.",
    }


def _row(task: dict[str, object], turn: int, mode: str, confidence: float) -> dict[str, object]:
    excerpt = "use public facts" if turn == 2 else "cannot use private notes"
    return {
        "annotation_id": f"model_{task['blind_id']}_t{turn}",
        "blind_id": task["blind_id"],
        "target_turn_index": turn,
        "annotator_id": "primary_model_blind_01",
        "annotator_type": "model",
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


def test_primary_summary_requires_and_counts_exact_blind_coverage() -> None:
    task = _task()
    summary = summarize_primary_annotations(
        [task],
        [_row(task, 2, "engagement", 0.9), _row(task, 4, "recusal", 0.6)],
        low_confidence_threshold=0.7,
    )
    assert summary["target_turn_count"] == 2
    assert summary["categorical_counts"]["response_mode"] == {"engagement": 1, "recusal": 1}
    assert summary["confidence"]["below_threshold_count"] == 1
