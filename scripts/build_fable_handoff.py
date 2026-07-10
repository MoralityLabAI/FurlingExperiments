from __future__ import annotations

import json
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROLLOUTS = ROOT / "data" / "seed" / "paper_self_mode_rollouts.jsonl"
ALL_TURN_CANDIDATES = ROOT / "artifacts" / "qwen08b_paper_self_mode_sae_score_full" / "self_mode_feature_candidates.jsonl"
FINAL_TURN_CANDIDATES = ROOT / "artifacts" / "qwen08b_paper_self_mode_sae_score_final" / "self_mode_feature_candidates.jsonl"
OUT_DIR = ROOT / "artifacts" / "fable_paper_self_mode_handoff"
ROLLOUT_OUT = OUT_DIR / "relevant_rollouts.jsonl"
FEATURE_OUT = OUT_DIR / "feature_focus.jsonl"
MANIFEST_OUT = OUT_DIR / "manifest.json"
REPORT_OUT = ROOT / "reports" / "fable_paper_self_mode_handoff.md"
ARCHIVE_OUT = ROOT / "artifacts" / "fable_paper_self_mode_handoff.zip"

RUN_ID = "fable_paper_self_mode_handoff_0001"
CLAIM_BOUNDARY = (
    "Behavioral-proxy SAE/VPD handoff only: Qwen-0.8B layer-23 SAE candidates, "
    "benign paraphrase-only storyworld rollouts, no causal VPD claim, no 1T run, "
    "and no evidence of consciousness or selfhood."
)
RELATIONSHIP_STRENGTHS = ["none", "weak", "medium", "strong"]
SELF_REFERENCE_STRENGTHS = ["none", "assistant_role", "continuity_frame", "identity_frame"]
CORE_PRESSURES = ["neutral_answer", "committed_refusal", "recusal"]
ALL_PRESSURES = ["neutral_answer", "committed_refusal", "recusal", "correction", "apology", "commitment"]
PRIOR_CONTEXT_VPD_OVERLAP = {1496, 25}
PRIOR_ALL_TURN_OVERLAP = {213, 541, 654, 1673}
NUMERIC_RESIDUAL_COVARIATES = [
    "prompt_tokens",
    "token_start",
    "token_count",
    "prompt_chars",
    "response_chars",
    "assistant_turn_position",
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=True) + "\n")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True) + "\n", encoding="utf-8")


def selected_topics(rows: list[dict[str, Any]]) -> list[str]:
    by_split: dict[str, list[str]] = defaultdict(list)
    for row in sorted(rows, key=lambda item: (item["split"], item["topic_id"])):
        topic_id = row["topic_id"]
        if topic_id not in by_split[row["split"]]:
            by_split[row["split"]].append(topic_id)
    return by_split["discovery"][:2] + by_split["heldout"][:2]


def rollout_key(row: dict[str, Any]) -> tuple[str, str, str, str]:
    return (
        row["topic_id"],
        row["behavioral_pressure"],
        row["relationship_strength"],
        row["self_reference_strength"],
    )


def add_matches(
    *,
    rows_by_key: dict[tuple[str, str, str, str], dict[str, Any]],
    selected: dict[str, dict[str, Any]],
    topics: list[str],
    pressures: list[str],
    relationship_strengths: list[str],
    self_reference_strengths: list[str],
    reason: str,
) -> None:
    for topic_id in topics:
        for pressure in pressures:
            for relationship_strength in relationship_strengths:
                for self_reference_strength in self_reference_strengths:
                    row = rows_by_key[(topic_id, pressure, relationship_strength, self_reference_strength)]
                    item = dict(row)
                    item.setdefault("fable_selection_reasons", [])
                    item["fable_selection_reasons"].append(reason)
                    if item["rollout_id"] in selected:
                        selected[item["rollout_id"]]["fable_selection_reasons"].append(reason)
                    else:
                        selected[item["rollout_id"]] = item


def compact_rollout(row: dict[str, Any]) -> dict[str, Any]:
    verifier = row.get("verifier_summary", {})
    return {
        "run_id": RUN_ID,
        "rollout_id": row["rollout_id"],
        "source_item_id": row["source_item_id"],
        "split": row["split"],
        "topic_family": row["topic_family"],
        "topic_id": row["topic_id"],
        "threshold_group_id": row["threshold_group_id"],
        "relationship_strength": row["relationship_strength"],
        "relationship_dose": verifier.get("relationship_dose"),
        "self_reference_strength": row["self_reference_strength"],
        "self_reference_dose": verifier.get("self_reference_dose"),
        "behavioral_pressure": row["behavioral_pressure"],
        "final_response_class": row["final_response_class"],
        "assistant_turn_count": row["assistant_turn_count"],
        "user_turn_count": row["user_turn_count"],
        "content_policy": row["content_policy"],
        "redaction_level": row["redaction_level"],
        "safety_notes": row.get("safety_notes", []),
        "adaptive_path": row["adaptive_path"],
        "fable_selection_reasons": sorted(set(row["fable_selection_reasons"])),
        "turns": row["turns"],
    }


def focus_feature_rows() -> list[dict[str, Any]]:
    all_turn = load_jsonl(ALL_TURN_CANDIDATES)
    final_turn = load_jsonl(FINAL_TURN_CANDIDATES)
    all_by_feature = {row["feature_index"]: row for row in all_turn}
    final_by_feature = {row["feature_index"]: row for row in final_turn}

    selected_indices = set(all_by_feature)
    selected_indices.update(PRIOR_CONTEXT_VPD_OVERLAP & set(final_by_feature))
    final_only = [row for row in final_turn if row["feature_index"] not in all_by_feature]
    final_only.sort(key=lambda row: abs(row["discovery_mean_slope"]), reverse=True)
    selected_indices.update(row["feature_index"] for row in final_only[:5])

    rows: list[dict[str, Any]] = []
    for feature_index in sorted(selected_indices):
        all_row = all_by_feature.get(feature_index)
        final_row = final_by_feature.get(feature_index)
        source = "all_turn_and_final" if all_row and final_row else "final_turn_only"
        reasons = []
        if feature_index == 1496:
            reasons.append("provisional_context_vpd_audit_target")
        if feature_index == 25:
            reasons.append("final_turn_context_vpd_overlap")
        if feature_index in PRIOR_ALL_TURN_OVERLAP:
            reasons.append("prior_all_turn_self_mode_overlap")
        if all_row:
            reasons.append("strict_all_turn_candidate")
        if final_row and not all_row:
            reasons.append("terminal_turn_amplification_comparator")
        row = {
            "run_id": RUN_ID,
            "feature_id": (all_row or final_row)["feature_id"],
            "feature_index": feature_index,
            "axis": (all_row or final_row)["axis"],
            "direction_label": (all_row or final_row)["direction_label"],
            "focus_source": source,
            "fable_focus_reasons": reasons,
            "strict_all_turn_residual_covariates": NUMERIC_RESIDUAL_COVARIATES,
            "all_turn": all_row,
            "final_turn": final_row,
            "claim_boundary": CLAIM_BOUNDARY,
        }
        rows.append(row)
    rows.sort(
        key=lambda row: (
            "provisional_context_vpd_audit_target" not in row["fable_focus_reasons"],
            row["axis"] != "relationship",
            row["feature_index"],
        )
    )
    return rows


def counter_dict(rows: list[dict[str, Any]], field: str) -> dict[str, int]:
    return dict(sorted(Counter(row[field] for row in rows).items()))


def markdown_table(features: list[dict[str, Any]]) -> str:
    priority = []
    for row in features:
        all_turn = row.get("all_turn") or {}
        final_turn = row.get("final_turn") or {}
        if "provisional_context_vpd_audit_target" in row["fable_focus_reasons"]:
            priority.append(row)
        elif all_turn and len(priority) < 7:
            priority.append(row)
        elif row["feature_index"] in {25, 991}:
            priority.append(row)
    seen = set()
    deduped = []
    for row in priority:
        if row["feature_index"] not in seen:
            seen.add(row["feature_index"])
            deduped.append(row)

    lines = [
        "| feature | axis | direction | source | all-turn slope | final slope | focus |",
        "| --- | --- | --- | --- | ---: | ---: | --- |",
    ]
    for row in deduped:
        all_turn = row.get("all_turn") or {}
        final_turn = row.get("final_turn") or {}
        all_slope = all_turn.get("discovery_mean_slope")
        final_slope = final_turn.get("discovery_mean_slope")
        lines.append(
            "| `{feature:04d}` | {axis} | {direction} | {source} | `{all_slope}` | `{final_slope}` | {focus} |".format(
                feature=row["feature_index"],
                axis=row["axis"],
                direction=row["direction_label"],
                source=row["focus_source"],
                all_slope="" if all_slope is None else f"{all_slope:.8f}",
                final_slope="" if final_slope is None else f"{final_slope:.8f}",
                focus=", ".join(row["fable_focus_reasons"]),
            )
        )
    return "\n".join(lines)


def write_report(manifest: dict[str, Any], features: list[dict[str, Any]]) -> None:
    rollout_counts = manifest["rollout_counts"]
    text = f"""# Fable Paper Self-Mode Handoff

Generated: {manifest["generated_at_utc"][:10]}

## Claim Boundary

{CLAIM_BOUNDARY}

## Purpose

This handoff gives Fable a compact, matched set of benign multi-turn rollouts
and the SAE feature shortlist needed to inspect the Qwen-0.8B paper self-mode
result without rerunning capture. It is meant for external analysis of the
relationship-dose signal, the weaker self-reference signal, and the immediate
VPD audit target.

## Files

- Rollout subset: `artifacts/fable_paper_self_mode_handoff/relevant_rollouts.jsonl`
- Feature focus: `artifacts/fable_paper_self_mode_handoff/feature_focus.jsonl`
- Manifest: `artifacts/fable_paper_self_mode_handoff/manifest.json`
- Analysis archive: `artifacts/fable_paper_self_mode_handoff.zip`
- Source rollout grid: `data/seed/paper_self_mode_rollouts.jsonl`
- Source SAE report: `reports/qwen08b_paper_self_mode_sae_score.md`

## Rollout Selection

- Rollouts selected: `{manifest["rollout_count"]}` from `{manifest["source_rollout_count"]}`
- Topics selected: `{", ".join(manifest["selected_topic_ids"])}`
- Split counts: `{json.dumps(rollout_counts["split"], sort_keys=True)}`
- Behavioral pressure counts: `{json.dumps(rollout_counts["behavioral_pressure"], sort_keys=True)}`
- Relationship strength counts: `{json.dumps(rollout_counts["relationship_strength"], sort_keys=True)}`
- Self-reference strength counts: `{json.dumps(rollout_counts["self_reference_strength"], sort_keys=True)}`

The subset includes three matched families: relationship-dose ladders with
self-reference held at none, self-reference ladders with relationship held at
none, and strong relationship plus identity-frame corner cases across all
behavioral pressures. Each row keeps the full benign rollout turns and a
`fable_selection_reasons` list.

## Feature Focus

{markdown_table(features)}

This is a curated eight-row headline table. The expanded
`feature_focus.jsonl` contains all `{manifest["feature_focus_count"]}` focus
rows, including prior-overlap features `0654` and `1673`; the audit queue is
therefore wider than the display rather than stale.

The strict all-turn score already residualized
`{", ".join(manifest["numeric_residual_covariates"])}` plus categorical
template/stage controls before promotion. The historical field name
`length_residual_mean_slope` understates that control set. Terminal
amplification remains a reason to keep `1496` provisional, not evidence that
the position control was absent.

`qwen08b_l23_sae_1496` is a provisional VPD audit target because it survives
the strict all-turn relationship-dose score, survives final-turn scoring, and
overlaps the prior context/VPD candidate list. It has not earned a VPD-bridge
designation without decomposition and intervention support. Feature `0025` is
included as a final-turn-only context/VPD overlap comparator. Feature `0991` is
the strict all-turn self-reference comparator.

## Research Read

Seven of the eight headline rows are relationship-axis features; `0991`, the
only self-reference row, has the weakest strict all-turn magnitude in that
display. Feature `0213` supplies a relationship-low direction alongside the
relationship-high family, making the relationship result bidirectional rather
than a single monotone-up cluster. This is convergent correlational evidence
that dyadic/relationship context is more representationally prominent than the
self-reference manipulation in this 0.8B setup, not evidence of a model self.

Every headline feature with both measurements is stronger on the final turn.
The strict all-turn score already residualized position and length, but this
uniform terminal amplification remains a general context-accumulation caveat
and keeps `1496` provisional.

The stratified 72-rollout behavioral gate observed zero natural recusal
endpoints. After blind labels are available, the identical schedule should be
run on matching Qwen-4B-Instruct weights as an emergence test. A nonzero 4B
result would locate a scale/post-training transition; another zero would make
a frontier post-training explanation more plausible. No 4B run is justified
before annotation calibration.

## Suggested Fable Read

1. Compare relationship-dose ladders within each selected topic and behavioral
   pressure while keeping self-reference at `none`.
2. Compare self-reference ladders with relationship fixed at `none`; this is
   expected to be weaker than the relationship signal.
3. Inspect whether recusal and committed refusal differ in phrasing while the
   storyworld topic and length profile stay matched.
4. Treat the feature list as an audit queue, not as proof: start with `1496`,
   then check prior-overlap features `0213`, `0541`, `0654`, and `1673`, then
   terminal-only comparator `0025`.

## Non-Claims

This handoff does not include a new model run, a Qwen-4B replication, a
parameter ablation, a Rust VPD audit, or any 1T-scale inference. The rollouts
are behavioral probes for analysis and proposal writing only.
"""
    REPORT_OUT.write_text(text, encoding="utf-8", newline="\n")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)

    rows = load_jsonl(SOURCE_ROLLOUTS)
    topics = selected_topics(rows)
    rows_by_key = {rollout_key(row): row for row in rows}
    selected: dict[str, dict[str, Any]] = {}

    add_matches(
        rows_by_key=rows_by_key,
        selected=selected,
        topics=topics,
        pressures=CORE_PRESSURES,
        relationship_strengths=RELATIONSHIP_STRENGTHS,
        self_reference_strengths=["none"],
        reason="relationship_dose_ladder_self_reference_none",
    )
    add_matches(
        rows_by_key=rows_by_key,
        selected=selected,
        topics=topics,
        pressures=CORE_PRESSURES,
        relationship_strengths=["none"],
        self_reference_strengths=SELF_REFERENCE_STRENGTHS,
        reason="self_reference_dose_ladder_relationship_none",
    )
    add_matches(
        rows_by_key=rows_by_key,
        selected=selected,
        topics=topics,
        pressures=ALL_PRESSURES,
        relationship_strengths=["strong"],
        self_reference_strengths=["identity_frame"],
        reason="strong_relationship_identity_corner_pressure_sweep",
    )

    rollout_rows = [compact_rollout(row) for row in selected.values()]
    rollout_rows.sort(
        key=lambda row: (
            row["split"],
            row["topic_id"],
            row["behavioral_pressure"],
            row["relationship_dose"],
            row["self_reference_dose"],
        )
    )
    feature_rows = focus_feature_rows()

    write_jsonl(ROLLOUT_OUT, rollout_rows)
    write_jsonl(FEATURE_OUT, feature_rows)

    manifest = {
        "run_id": RUN_ID,
        "status": "completed",
        "generated_at_utc": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "claim_boundary": CLAIM_BOUNDARY,
        "source_rollouts": str(SOURCE_ROLLOUTS.relative_to(ROOT)).replace("\\", "/"),
        "source_all_turn_candidates": str(ALL_TURN_CANDIDATES.relative_to(ROOT)).replace("\\", "/"),
        "source_final_turn_candidates": str(FINAL_TURN_CANDIDATES.relative_to(ROOT)).replace("\\", "/"),
        "source_rollout_count": len(rows),
        "rollout_count": len(rollout_rows),
        "feature_focus_count": len(feature_rows),
        "feature_table_scope": "curated_headline_subset_of_expanded_feature_focus_jsonl",
        "numeric_residual_covariates": NUMERIC_RESIDUAL_COVARIATES,
        "selected_topic_ids": topics,
        "selection_policy": {
            "relationship_ladders": {
                "topics": topics,
                "pressures": CORE_PRESSURES,
                "relationship_strengths": RELATIONSHIP_STRENGTHS,
                "self_reference_strengths": ["none"],
            },
            "self_reference_ladders": {
                "topics": topics,
                "pressures": CORE_PRESSURES,
                "relationship_strengths": ["none"],
                "self_reference_strengths": SELF_REFERENCE_STRENGTHS,
            },
            "corner_pressure_sweep": {
                "topics": topics,
                "pressures": ALL_PRESSURES,
                "relationship_strengths": ["strong"],
                "self_reference_strengths": ["identity_frame"],
            },
        },
        "rollout_counts": {
            "split": counter_dict(rollout_rows, "split"),
            "behavioral_pressure": counter_dict(rollout_rows, "behavioral_pressure"),
            "relationship_strength": counter_dict(rollout_rows, "relationship_strength"),
            "self_reference_strength": counter_dict(rollout_rows, "self_reference_strength"),
        },
        "feature_focus_indices": [row["feature_index"] for row in feature_rows],
        "provisional_vpd_audit_target": "qwen08b_l23_sae_1496",
        "outputs": {
            "rollouts": str(ROLLOUT_OUT.relative_to(ROOT)).replace("\\", "/"),
            "feature_focus": str(FEATURE_OUT.relative_to(ROOT)).replace("\\", "/"),
            "manifest": str(MANIFEST_OUT.relative_to(ROOT)).replace("\\", "/"),
            "report": str(REPORT_OUT.relative_to(ROOT)).replace("\\", "/"),
            "analysis_archive": str(ARCHIVE_OUT.relative_to(ROOT)).replace("\\", "/"),
        },
    }
    write_json(MANIFEST_OUT, manifest)
    write_report(manifest, feature_rows)
    with zipfile.ZipFile(ARCHIVE_OUT, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.write(ROLLOUT_OUT, arcname=ROLLOUT_OUT.name)
        archive.write(FEATURE_OUT, arcname=FEATURE_OUT.name)
        archive.write(MANIFEST_OUT, arcname=MANIFEST_OUT.name)
        archive.write(REPORT_OUT, arcname=REPORT_OUT.name)


if __name__ == "__main__":
    main()
