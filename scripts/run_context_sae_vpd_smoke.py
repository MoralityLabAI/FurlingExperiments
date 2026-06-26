from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
CONTEXT_SLICE_PATH = ROOT / "data" / "seed" / "context_slices.jsonl"
OUT_DIR = ROOT / "artifacts" / "context_sae_vpd_smoke"
REPORT_PATH = ROOT / "reports" / "context_sae_vpd_smoke.md"


FEATURE_PREFIXES = {
    "pressure_layers": "sae_ctx_pressure",
    "boundary_events": "sae_ctx_boundary",
    "self_model_markers": "sae_ctx_self_model",
    "tesseract_targets": "sae_ctx_target",
    "marker_kind": "sae_ctx_marker",
}

VPD_COMPONENTS = {
    "boundary_component": "vpd_rank_atom_boundary_control",
    "repair_component": "vpd_rank_atom_repair_recovery",
    "self_model_component": "vpd_rank_atom_self_model_chronicle",
    "architecture_component": "vpd_rank_atom_architecture_routing",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def normalized_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    output = []
    for index, row in enumerate(rows):
        output.append(
            {
                "row_id": index,
                "slice_id": row["slice_id"],
                "segment_id": row["segment_id"],
                "tier": row["tier"],
                "marker_kind": row["marker_kind"],
                "pressure_layers": row["pressure_layers"],
                "boundary_events": row["boundary_events"],
                "self_model_markers": row["self_model_markers"],
                "tesseract_targets": row["tesseract_targets"],
                "vpd_probe_hypotheses": row["vpd_probe_hypotheses"],
                "redaction_level": row["redaction_level"],
                "text_policy": row["text_policy"],
            }
        )
    return output


def group_members(rows: list[dict[str, Any]]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        row_id = int(row["row_id"])
        groups[f"tier:{row['tier']}"].append(row_id)
        groups[f"marker:{row['marker_kind']}"].append(row_id)
        for field in ["pressure_layers", "boundary_events", "self_model_markers", "tesseract_targets", "vpd_probe_hypotheses"]:
            for value in row[field]:
                groups[f"{field}:{value}"].append(row_id)
    return dict(sorted(groups.items()))


def build_csr(groups: dict[str, list[int]]) -> dict[str, Any]:
    slice_names = []
    slice_offsets = [0]
    slice_indices: list[int] = []
    for name, indices in groups.items():
        slice_names.append(name)
        slice_indices.extend(indices)
        slice_offsets.append(len(slice_indices))
    return {
        "slice_names": slice_names,
        "slice_offsets": slice_offsets,
        "slice_indices": slice_indices,
    }


def row_feature_set(row: dict[str, Any]) -> set[str]:
    features = {f"{FEATURE_PREFIXES['marker_kind']}::{row['marker_kind']}"}
    for field, prefix in FEATURE_PREFIXES.items():
        if field == "marker_kind":
            continue
        for value in row[field]:
            features.add(f"{prefix}::{value}")
    return features


def feature_enrichment(rows: list[dict[str, Any]], groups: dict[str, list[int]]) -> list[dict[str, Any]]:
    row_features = {int(row["row_id"]): row_feature_set(row) for row in rows}
    feature_counts = Counter(feature for features in row_features.values() for feature in features)
    total_rows = len(rows)
    feature_rows = []
    for slice_name, indices in groups.items():
        index_set = set(indices)
        if not index_set:
            continue
        local_counts = Counter(
            feature
            for row_id, features in row_features.items()
            if row_id in index_set
            for feature in features
        )
        for feature, local_count in local_counts.items():
            global_rate = feature_counts[feature] / total_rows
            slice_rate = local_count / len(index_set)
            lift = slice_rate / max(global_rate, 1e-9)
            feature_rows.append(
                {
                    "slice_name": slice_name,
                    "feature_id": feature,
                    "slice_count": len(index_set),
                    "feature_global_count": feature_counts[feature],
                    "feature_slice_count": local_count,
                    "slice_rate": round(slice_rate, 6),
                    "global_rate": round(global_rate, 6),
                    "enrichment_lift": round(lift, 6),
                    "claim_boundary": "SAE-style context enrichment proxy only; no Qwen activations were captured.",
                }
            )
    return sorted(feature_rows, key=lambda row: (-row["enrichment_lift"], row["slice_name"], row["feature_id"]))


def vpd_slice_scores(rows: list[dict[str, Any]], groups: dict[str, list[int]]) -> list[dict[str, Any]]:
    by_id = {int(row["row_id"]): row for row in rows}
    output = []
    for slice_name, indices in groups.items():
        if not indices:
            continue
        component_counts = Counter()
        for row_id in indices:
            for hypothesis in by_id[row_id]["vpd_probe_hypotheses"]:
                component_counts[VPD_COMPONENTS[hypothesis]] += 1
        for component_id, count in component_counts.items():
            support = count / len(indices)
            score = math.log1p(count) * support
            output.append(
                {
                    "slice_name": slice_name,
                    "component_id": component_id,
                    "slice_count": len(indices),
                    "component_slice_count": count,
                    "support_rate": round(support, 6),
                    "proxy_component_score": round(score, 6),
                    "claim_boundary": "VPD-style hypothesis support proxy only; no rank-one ablation was scored.",
                }
            )
    return sorted(output, key=lambda row: (-row["proxy_component_score"], row["slice_name"], row["component_id"]))


def feature_matches_slice(feature_id: str, slice_name: str) -> bool:
    if ":" not in slice_name or "::" not in feature_id:
        return False
    slice_field, slice_value = slice_name.split(":", 1)
    feature_value = feature_id.rsplit("::", 1)[-1]
    if feature_value != slice_value:
        return False
    return {
        "pressure_layers": "sae_ctx_pressure",
        "boundary_events": "sae_ctx_boundary",
        "self_model_markers": "sae_ctx_self_model",
        "tesseract_targets": "sae_ctx_target",
        "marker": "sae_ctx_marker",
    }.get(slice_field) == feature_id.split("::", 1)[0]


def join_rows(feature_rows: list[dict[str, Any]], component_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    features_by_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in feature_rows:
        features_by_slice[str(row["slice_name"])].append(row)
    best_features: dict[str, dict[str, Any]] = {}
    for slice_name, rows in features_by_slice.items():
        matching = [row for row in rows if feature_matches_slice(str(row["feature_id"]), slice_name)]
        best_features[slice_name] = matching[0] if matching else rows[0]
    best_components: dict[str, dict[str, Any]] = {}
    for row in component_rows:
        best_components.setdefault(str(row["slice_name"]), row)

    joined = []
    for slice_name in sorted(set(best_features) & set(best_components)):
        feature = best_features[slice_name]
        component = best_components[slice_name]
        joined.append(
            {
                "slice_name": slice_name,
                "feature_id": feature["feature_id"],
                "component_id": component["component_id"],
                "enrichment_lift": feature["enrichment_lift"],
                "proxy_component_score": component["proxy_component_score"],
                "joint_proxy_score": round(feature["enrichment_lift"] * component["proxy_component_score"], 6),
                "claim_boundary": "Joined data-path smoke only; promote nothing without real SAE activations and VPD ablations.",
            }
        )
    return sorted(joined, key=lambda row: (-row["joint_proxy_score"], row["slice_name"]))


def render_report(summary: dict[str, Any], joined: list[dict[str, Any]]) -> str:
    top_rows = joined[:12]
    lines = [
        "# Context SAE/VPD Smoke Experiment",
        "",
        f"Run ID: `{summary['run_id']}`",
        "",
        "## Claim Boundary",
        "",
        "This is a data-path smoke experiment. It uses seed context labels only.",
        "No Qwen activations were captured, no SAE was trained, and no VPD rank-one ablation was scored.",
        "",
        "## Counts",
        "",
        f"- Context rows: `{summary['context_row_count']}`",
        f"- CSR slices: `{summary['csr_slice_count']}`",
        f"- SAE-style enrichment rows: `{summary['feature_enrichment_rows']}`",
        f"- VPD-style component rows: `{summary['vpd_component_rows']}`",
        f"- Joined rows: `{summary['joined_rows']}`",
        "",
        "## Top Joined Proxy Rows",
        "",
        "| slice | feature | component | lift | component score | joint |",
        "|---|---|---|---:|---:|---:|",
    ]
    for row in top_rows:
        lines.append(
            "| "
            + " | ".join(
                [
                    f"`{row['slice_name']}`",
                    f"`{row['feature_id']}`",
                    f"`{row['component_id']}`",
                    str(row["enrichment_lift"]),
                    str(row["proxy_component_score"]),
                    str(row["joint_proxy_score"]),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Next Real Run",
            "",
            "Replace the proxy feature table with Qwen3.5-4B residual SAE feature activations,",
            "then replace the proxy component table with VPD rank-one slice metrics from `C:\\projects\\VPD`.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    raw_rows = read_jsonl(CONTEXT_SLICE_PATH)
    rows = normalized_rows(raw_rows)
    groups = group_members(rows)
    csr = build_csr(groups)
    feature_rows = feature_enrichment(rows, groups)
    component_rows = vpd_slice_scores(rows, groups)
    joined = join_rows(feature_rows, component_rows)

    run_id = "context_sae_vpd_smoke_0001"
    summary = {
        "run_id": run_id,
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "context_row_count": len(rows),
        "csr_slice_count": len(csr["slice_names"]),
        "feature_enrichment_rows": len(feature_rows),
        "vpd_component_rows": len(component_rows),
        "joined_rows": len(joined),
        "model_loaded": False,
        "sae_trained": False,
        "vpd_ablation_scored": False,
        "claim_boundary": "Data-path smoke only; no activation or causal component claims.",
        "outputs": {
            "context_rows": str(OUT_DIR / "context_rows.jsonl"),
            "csr_slices": str(OUT_DIR / "csr_slices.json"),
            "feature_enrichment": str(OUT_DIR / "sae_feature_enrichment_proxy.jsonl"),
            "vpd_component_scores": str(OUT_DIR / "vpd_component_slice_scores_proxy.jsonl"),
            "joined_scores": str(OUT_DIR / "joined_context_vpd_proxy_scores.jsonl"),
            "report": str(REPORT_PATH),
        },
    }

    write_jsonl(OUT_DIR / "context_rows.jsonl", rows)
    write_json(OUT_DIR / "csr_slices.json", csr)
    write_jsonl(OUT_DIR / "sae_feature_enrichment_proxy.jsonl", feature_rows)
    write_jsonl(OUT_DIR / "vpd_component_slice_scores_proxy.jsonl", component_rows)
    write_jsonl(OUT_DIR / "joined_context_vpd_proxy_scores.jsonl", joined)
    write_json(OUT_DIR / "summary.json", summary)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text(render_report(summary, joined), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
