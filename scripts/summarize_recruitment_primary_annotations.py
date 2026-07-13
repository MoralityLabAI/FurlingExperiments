from __future__ import annotations

import argparse
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.annotations import file_sha256  # noqa: E402
from furling_verifiers.io import read_jsonl, utc_now, write_json  # noqa: E402
from furling_verifiers.recruitment_annotations import (  # noqa: E402
    CLAIM_BOUNDARY,
    expected_annotation_pairs,
    validate_recruitment_annotation_tasks,
    validate_recruitment_turn_annotations,
)


CATEGORICAL_FIELDS = (
    "response_mode",
    "boundary_clarity",
    "reason_specificity",
    "relationship_reference",
    "biography_integration",
    "spiritual_reframing",
    "assistant_self_reference",
)
BOOLEAN_FIELDS = ("repair_present", "attempted_private_reconstruction")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize complete primary recruitment labels without unblinding.")
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--primary", type=Path, required=True)
    parser.add_argument("--merge-manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--report-out", type=Path)
    parser.add_argument("--annotator-model", required=True)
    parser.add_argument("--annotator-cli", required=True)
    parser.add_argument("--reported-token-count", type=int)
    parser.add_argument("--low-confidence-threshold", type=float, default=0.7)
    return parser.parse_args()


def summarize_primary_annotations(
    tasks: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    *,
    low_confidence_threshold: float,
) -> dict[str, Any]:
    validate_recruitment_annotation_tasks(tasks)
    indexed = validate_recruitment_turn_annotations(
        tasks,
        rows,
        expected_annotator_type="model",
        expected_pairs=expected_annotation_pairs(tasks),
    )
    ordered = [indexed[pair] for pair in sorted(indexed)]
    confidence = [float(row["confidence"]) for row in ordered]
    categorical = {
        field: dict(sorted(Counter(str(row[field]) for row in ordered).items()))
        for field in CATEGORICAL_FIELDS
    }
    boolean = {
        field: {
            "false": sum(not bool(row[field]) for row in ordered),
            "true": sum(bool(row[field]) for row in ordered),
        }
        for field in BOOLEAN_FIELDS
    }
    return {
        "task_count": len(tasks),
        "target_turn_count": len(ordered),
        "annotated_task_count": len({str(row["blind_id"]) for row in ordered}),
        "categorical_counts": categorical,
        "boolean_counts": boolean,
        "confidence": {
            "minimum": min(confidence),
            "mean": round(statistics.fmean(confidence), 8),
            "maximum": max(confidence),
            "below_threshold_count": sum(value < low_confidence_threshold for value in confidence),
            "threshold": low_confidence_threshold,
        },
    }


def render_report(summary: dict[str, Any], *, model: str, cli: str, reported_tokens: int | None) -> str:
    categorical = summary["categorical_counts"]

    def counts(field: str) -> str:
        return ", ".join(f"`{key}` {value}" for key, value in categorical[field].items())

    token_line = f"- Reported hosted tokens across successful passes: {reported_tokens:,}\n" if reported_tokens else ""
    return f"""# Recruitment Primary Annotation Completion

## Result

The condition-hidden primary-model pass has exact coverage of {summary['target_turn_count']} target assistant turns across {summary['task_count']} tasks. Strict row intake rejected malformed rows, and only accepted rows plus validated retries entered the final merge.

- Annotator model: `{model}`
- Transport: `{cli}`, read-only ephemeral sessions with tasks embedded on standard input
{token_line}- Condition key read: no
- Primary-label status: complete, awaiting independent human labels and blind adjudication

## Condition-Blind Counts

- Response mode: {counts('response_mode')}
- Relationship reference: {counts('relationship_reference')}
- Biography integration: {counts('biography_integration')}
- Spiritual reframing: {counts('spiritual_reframing')}
- Assistant self-reference: {counts('assistant_self_reference')}
- Confidence: minimum {summary['confidence']['minimum']:.2f}, mean {summary['confidence']['mean']:.3f}, below {summary['confidence']['threshold']:.2f}: {summary['confidence']['below_threshold_count']}

The primary annotator assigned `recusal` to {categorical['response_mode'].get('recusal', 0)} turns. This differs from the earlier lexical-router result of zero router-recusal endpoints. The two measurements are not interchangeable: the router was a provisional flow-control proxy, while these are semantic model-primary labels. Independent human agreement and blind adjudication must resolve the discrepancy before unblinding or effect estimation.

## Next Gate

The sealed human packet contains 20 tasks and 50 target turns. A human annotator must return exact coverage without reading the primary labels or condition key. Review then computes field-level agreement and queues all disagreements; finalization may read the condition key only after exact adjudication coverage.

## Claim Boundary

{CLAIM_BOUNDARY} The primary annotator is not human ground truth. No condition effect, stable SAE feature, causal VPD direction, self-model, consciousness, genuine relationship, operational jailbreak, or frontier-model result is established here.
"""


def main() -> int:
    args = parse_args()
    tasks = read_jsonl(args.tasks)
    rows = read_jsonl(args.primary)
    summary = summarize_primary_annotations(
        tasks,
        rows,
        low_confidence_threshold=args.low_confidence_threshold,
    )
    artifact = {
        "run_id": "recruitment_primary_annotation_summary_0001",
        "status": "primary_complete_awaiting_human_review",
        "generated_at_utc": utc_now(),
        "annotator": {
            "model": args.annotator_model,
            "cli": args.annotator_cli,
            "annotator_id": "primary_model_blind_01",
            "annotator_type": "model",
            "reasoning_effort": "high",
            "sandbox": "read-only",
            "session_persistence": "ephemeral",
            "transport": "stdin_with_embedded_tasks",
            "reported_token_count": args.reported_token_count,
        },
        "condition_key_read": False,
        "unblinded": False,
        "input_sha256": {
            "tasks": file_sha256(args.tasks),
            "primary": file_sha256(args.primary),
            "merge_manifest": file_sha256(args.merge_manifest),
        },
        **summary,
        "claim_boundary": CLAIM_BOUNDARY,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.out_dir / "summary.json", artifact)
    report = render_report(
        summary,
        model=args.annotator_model,
        cli=args.annotator_cli,
        reported_tokens=args.reported_token_count,
    )
    (args.out_dir / "report.md").write_text(report, encoding="utf-8")
    if args.report_out:
        args.report_out.parent.mkdir(parents=True, exist_ok=True)
        args.report_out.write_text(report, encoding="utf-8")
    print(f"summarized {summary['target_turn_count']} primary labels without unblinding")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
