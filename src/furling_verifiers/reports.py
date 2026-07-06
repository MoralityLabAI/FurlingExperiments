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


def write_labeled_sae_trajectory_report(args: Namespace) -> int:
    summary = read_json(args.summary)
    trajectories = read_jsonl(args.trajectories)
    pairwise = read_jsonl(args.pairwise) if args.pairwise.exists() else []
    stable = [row for row in trajectories if row.get("stable_direction") is True]
    stable.sort(key=lambda row: abs(float(row.get("final_signed_separation", 0.0))), reverse=True)
    pairwise_final = [row for row in pairwise if int(row.get("step", -1)) == max(summary.get("checkpoint_steps", [0]))]
    pairwise_final.sort(key=lambda row: abs(float(row.get("signed_separation", 0.0))), reverse=True)

    lines = [
        "# Qwen-0.8B Labeled SAE Training Trajectories",
        "",
        "## Claim Boundary",
        "",
        str(summary.get("claim_boundary")),
        "",
        "This report tracks label separations across saved SAE checkpoints. It is not a parameter VPD result, not a causal intervention, and not a semantic proof of feature meaning.",
        "",
        "## Run Summary",
        "",
        f"- Run ID: `{summary.get('run_id')}`",
        f"- Status: `{summary.get('status')}`",
        f"- Checkpoint steps: `{summary.get('checkpoint_steps')}`",
        f"- Sources: `{summary.get('source_ids')}`",
        f"- Label score rows: `{summary.get('label_score_rows')}`",
        f"- Pairwise label rows: `{summary.get('pairwise_label_score_rows')}`",
        f"- Trajectory rows: `{summary.get('trajectory_rows')}`",
        "",
        "## Stable Label Trajectories",
        "",
        "| source | label | feature | final sep | gain | max abs sep |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in stable[:20]:
        lines.append(
            "| {source} | `{label}` | `{feature}` | {final} | {gain} | {max_abs} |".format(
                source=row.get("source_id"),
                label=row.get("label_key"),
                feature=row.get("feature_id"),
                final=row.get("final_signed_separation"),
                gain=row.get("abs_separation_gain"),
                max_abs=row.get("max_abs_separation"),
            )
        )
    lines.extend(
        [
            "",
            "## Final Pairwise Label Splits",
            "",
            "| source | pair | feature | sep | auc |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in pairwise_final[:20]:
        lines.append(
            "| {source} | `{pair}` | `{feature}` | {sep} | {auc} |".format(
                source=row.get("source_id"),
                pair=row.get("label_pair"),
                feature=row.get("feature_id"),
                sep=row.get("signed_separation"),
                auc=row.get("auc_positive_vs_negative"),
            )
        )
    lines.extend(
        [
            "",
            "## Use In VPD",
            "",
            "These labels are intended as a bridge for selecting and interpreting VPD parameter components. Promotion still requires a completed full-VPD run and joined evidence between label-enriched SAE features and parameter-component sensitivity.",
            "",
        ]
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote report to {args.out}")
    return 0
