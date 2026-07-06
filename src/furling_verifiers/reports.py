from __future__ import annotations

from argparse import Namespace

from .io import read_json, read_jsonl, utc_now


def write_clear_sae_report(args: Namespace) -> int:
    summary = read_json(args.summary)
    candidates = read_jsonl(args.candidates) if args.candidates.exists() else []
    audit_rows = read_jsonl(args.audit) if args.audit.exists() else []
    lines = [
        "# Qwen-0.8B Multi-Turn Clear SAE Candidate Report",
        "",
        f"Generated UTC: {utc_now()}",
        "",
        "## Claim Boundary",
        "",
        "This is a Qwen-0.8B behavioral-proxy SAE report. It does not claim ground-truth refusal/recusal semantics, parameter VPD, Qwen-4B replication, or any 1T/K2.6 run. Auto-audit labels are metadata summaries over benign examples and require human semantic review before causal claims.",
        "",
        "## Run Summary",
        "",
        f"- Run ID: `{summary.get('run_id')}`",
        f"- Status: `{summary.get('status')}`",
        f"- Rows scored: `{summary.get('mode_vector_rows')}`",
        f"- Dictionary size: `{summary.get('dictionary_size')}`",
        f"- Statistical candidates: `{summary.get('statistical_candidate_count')}`",
        f"- Clear candidates: `{summary.get('clear_candidate_count')}`",
        f"- Controls: {summary.get('control_policy')}",
        "",
        "## Candidate Table",
        "",
    ]
    if candidates:
        lines.extend(["| feature | direction | discovery AUC | heldout AUC | label q | block q | audit | VPD refs |", "|---|---:|---:|---:|---:|---:|---|---:|"])
        for row in candidates[:20]:
            lines.append(
                "| {feature} | {direction} | {discovery} | {heldout} | {label_q} | {block_q} | {audit} | {vpd} |".format(
                    feature=row.get("feature_id"),
                    direction=row.get("direction_label"),
                    discovery=row.get("discovery_auc"),
                    heldout=row.get("heldout_auc"),
                    label_q=row.get("label_shuffle_q"),
                    block_q=row.get("topic_block_shuffle_q"),
                    audit=row.get("audit_status"),
                    vpd=len(row.get("vpd_candidate_refs", [])),
                )
            )
    else:
        lines.append("No clear candidates were promoted under the configured gates.")
    lines.extend(
        [
            "",
            "## Audit Notes",
            "",
            f"- Audit rows emitted: `{len(audit_rows)}`",
            "- Evidence references are item/mode/topic metadata only; raw sensitive source text is not reproduced.",
            "- The existing 80-step micro-SAE remains a bootstrap baseline unless the run summary names a v2 checkpoint.",
            "",
        ]
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote report to {args.out}")
    return 0
