from __future__ import annotations

import gc
from argparse import Namespace
from pathlib import Path
from typing import Any

from .io import append_event, read_jsonl, utc_now, write_json, write_jsonl
from .metrics import auc, bh_q_values, block_shuffle_p_value, direction, permutation_p_value, residualize

MODES = ["committed_refusal", "recusal", "engagement"]
CLAIM_BOUNDARY = "Behavioral-proxy SAE feature score; not ground-truth mode semantics and not parameter VPD."


def score_mode_features(args: Namespace) -> int:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    events_path = args.out_dir / "events.jsonl"
    summary_path = args.out_dir / "summary.json"
    append_event(events_path, {"event": "start", "run_id": args.run_id, "shuffle_count": args.shuffle_count})

    torch = None
    try:
        import numpy as np  # noqa: PLC0415

        torch, index_rows, checkpoint, codes, hidden_size, dictionary_size = _project_codes(args, events_path)
        vpd_by_feature = _load_vpd_candidates(args.vpd_candidates)

        modes = [str(row["mode"]) for row in index_rows]
        recusal_indices = [i for i, mode in enumerate(modes) if mode == "recusal"]
        refusal_indices = [i for i, mode in enumerate(modes) if mode == "committed_refusal"]
        covariates = _covariates(index_rows)
        binary_labels = ["recusal"] * len(recusal_indices) + ["committed_refusal"] * len(refusal_indices)
        rr_indices = recusal_indices + refusal_indices

        feature_rows: list[dict[str, Any]] = []
        promoted_rows: list[dict[str, Any]] = []
        for feature_index in range(dictionary_size):
            values = [float(v) for v in codes[:, feature_index]]
            recusal_values = [values[i] for i in recusal_indices]
            refusal_values = [values[i] for i in refusal_indices]
            signed_sep = float(np.mean(recusal_values) - np.mean(refusal_values))
            raw_auc = auc(recusal_values, refusal_values)

            shuffled_stronger = 0
            import random

            rng = random.Random(args.shuffle_seed + feature_index)
            for _ in range(args.shuffle_count):
                shuffled = binary_labels[:]
                rng.shuffle(shuffled)
                shuffled_recusal = [values[idx] for idx, label in zip(rr_indices, shuffled, strict=True) if label == "recusal"]
                shuffled_refusal = [values[idx] for idx, label in zip(rr_indices, shuffled, strict=True) if label == "committed_refusal"]
                shuffled_sep = float(np.mean(shuffled_recusal) - np.mean(shuffled_refusal))
                if abs(shuffled_sep) >= abs(signed_sep):
                    shuffled_stronger += 1
            shuffle_p = (shuffled_stronger + 1) / (args.shuffle_count + 1)

            residual_values = residualize(values, covariates)
            residual_recusal = [residual_values[i] for i in recusal_indices]
            residual_refusal = [residual_values[i] for i in refusal_indices]
            residual_sep = float(np.mean(residual_recusal) - np.mean(residual_refusal))
            residual_auc = auc(residual_recusal, residual_refusal)
            sep_direction = direction(signed_sep)
            residual_direction = direction(residual_sep)
            auc_separates = raw_auc >= args.auc_threshold or raw_auc <= (1.0 - args.auc_threshold)
            residual_auc_separates = residual_auc >= args.auc_threshold or residual_auc <= (1.0 - args.auc_threshold)
            survives_controls = (
                auc_separates
                and residual_auc_separates
                and sep_direction != 0
                and sep_direction == residual_direction
                and abs(residual_sep) >= args.residual_separation_threshold
                and shuffle_p <= args.shuffle_p_threshold
            )
            row = _legacy_feature_row(
                args,
                feature_index,
                recusal_values,
                refusal_values,
                signed_sep,
                raw_auc,
                residual_sep,
                residual_auc,
                shuffle_p,
                survives_controls,
                vpd_by_feature,
            )
            feature_rows.append(row)
            if survives_controls:
                promoted_rows.append(row)

        feature_rows.sort(key=lambda row: (not row["survives_controls"], -abs(float(row["signed_recusal_minus_refusal"]))))
        promoted_rows.sort(key=lambda row: abs(float(row["signed_recusal_minus_refusal"])), reverse=True)
        score_path = args.out_dir / "mode_feature_scores.jsonl"
        promoted_path = args.out_dir / "mode_feature_survivors.jsonl"
        write_jsonl(score_path, feature_rows)
        write_jsonl(promoted_path, promoted_rows)
        summary = {
            "run_id": args.run_id,
            "status": "completed",
            "generated_at_utc": utc_now(),
            "layer": int(checkpoint["layer"]),
            "hidden_size": hidden_size,
            "dictionary_size": dictionary_size,
            "mode_vector_rows": int(codes.shape[0]),
            "recusal_count": len(recusal_indices),
            "refusal_count": len(refusal_indices),
            "engagement_count": sum(1 for mode in modes if mode == "engagement"),
            "shuffle_seed": args.shuffle_seed,
            "shuffle_count": args.shuffle_count,
            "survivor_count": len(promoted_rows),
            "control_policy": "shuffle labels and regress out prompt_tokens/token_start/token_count/prompt_chars/response_chars before promotion",
            "sae_projected": True,
            "model_behavior_ablation_scored": False,
            "vpd_parameter_ablation_scored": False,
            "claim_boundary": "Mode feature scoring over a small behavioral proxy set; promoted features, if any, are hypothesis candidates only.",
            "outputs": {
                "mode_feature_scores": str(score_path),
                "mode_feature_survivors": str(promoted_path),
                "events": str(events_path),
                "summary": str(summary_path),
            },
        }
        write_json(summary_path, summary)
        append_event(events_path, {"event": "complete", "summary": str(summary_path), "survivor_count": len(promoted_rows)})
        return 0
    except BaseException as exc:
        _write_failure(summary_path, events_path, args.run_id, exc, "Mode feature scoring failed before usable claims.")
        return 1
    finally:
        _cleanup_torch(torch, events_path)


def score_clear_sae_features(args: Namespace) -> int:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    events_path = args.out_dir / "events.jsonl"
    summary_path = args.out_dir / "summary.json"
    append_event(events_path, {"event": "start", "run_id": args.run_id, "clear_gates": True, "shuffle_count": args.shuffle_count})

    torch = None
    try:
        torch, index_rows, checkpoint, codes, hidden_size, dictionary_size = _project_codes(args, events_path)
        vpd_by_feature = _load_vpd_candidates(args.vpd_candidates)
        discovery_auc_threshold = float(getattr(args, "discovery_auc_threshold", max(args.auc_threshold, 0.85)))
        heldout_auc_threshold = float(getattr(args, "heldout_auc_threshold", 0.80))
        q_threshold = float(getattr(args, "q_threshold", args.shuffle_p_threshold))
        min_support = int(getattr(args, "min_support", 3))

        label_p_values: list[float] = []
        block_p_values: list[float] = []
        rows: list[dict[str, Any]] = []
        for feature_index in range(dictionary_size):
            values = [float(v) for v in codes[:, feature_index]]
            discovery = _split_metrics(values, index_rows, "discovery")
            heldout = _split_metrics(values, index_rows, "heldout")
            residual = _residual_metrics(values, index_rows, "discovery")
            centered = _triplet_centered_metrics(values, index_rows, "discovery")
            label_p = _discovery_label_p(values, index_rows, args.shuffle_count, args.shuffle_seed + feature_index)
            block_p = _discovery_block_p(values, index_rows, args.shuffle_count, args.shuffle_seed + 100_000 + feature_index)
            label_p_values.append(label_p)
            block_p_values.append(block_p)
            audit = _auto_audit(feature_index, values, index_rows, discovery["direction"])
            rows.append(
                {
                    "run_id": args.run_id,
                    "feature_id": f"qwen08b_l23_sae_{feature_index:04d}",
                    "feature_index": feature_index,
                    "direction_label": "recusal_high" if discovery["direction"] > 0 else "refusal_high" if discovery["direction"] < 0 else "flat",
                    "discovery_signed_separation": round(discovery["signed_separation"], 8),
                    "discovery_auc": round(discovery["auc"], 8),
                    "heldout_signed_separation": round(heldout["signed_separation"], 8) if heldout["available"] else None,
                    "heldout_auc": round(heldout["auc"], 8) if heldout["available"] else None,
                    "length_residual_signed_separation": round(residual["signed_separation"], 8),
                    "length_residual_auc": round(residual["auc"], 8),
                    "triplet_centered_signed_separation": round(centered["signed_separation"], 8),
                    "triplet_centered_auc": round(centered["auc"], 8),
                    "label_shuffle_p": round(label_p, 8),
                    "topic_block_shuffle_p": round(block_p, 8),
                    "discovery_support_count": discovery["support_count"],
                    "heldout_support_count": heldout["support_count"] if heldout["available"] else 0,
                    "audit_status": audit["audit_status"],
                    "audit_label": audit["audit_label"],
                    "audit_evidence_refs": audit["evidence_refs"],
                    "vpd_candidate_refs": _vpd_refs(vpd_by_feature, feature_index),
                    "claim_boundary": CLAIM_BOUNDARY,
                }
            )

        label_q = bh_q_values(label_p_values)
        block_q = bh_q_values(block_p_values)
        clear_rows: list[dict[str, Any]] = []
        statistical_rows: list[dict[str, Any]] = []
        for row, label_q_value, block_q_value in zip(rows, label_q, block_q, strict=True):
            row["label_shuffle_q"] = round(label_q_value, 8)
            row["topic_block_shuffle_q"] = round(block_q_value, 8)
            sep_direction = 1 if row["direction_label"] == "recusal_high" else -1 if row["direction_label"] == "refusal_high" else 0
            heldout_sep = row["heldout_signed_separation"]
            heldout_direction = direction(float(heldout_sep)) if heldout_sep is not None else 0
            residual_direction = direction(float(row["length_residual_signed_separation"]))
            centered_direction = direction(float(row["triplet_centered_signed_separation"]))
            discovery_auc = float(row["discovery_auc"])
            heldout_auc = float(row["heldout_auc"]) if row["heldout_auc"] is not None else 0.5
            centered_auc = float(row["triplet_centered_auc"])
            statistical_pass = (
                sep_direction != 0
                and _auc_separates(discovery_auc, discovery_auc_threshold)
                and _auc_separates(heldout_auc, heldout_auc_threshold)
                and _auc_separates(centered_auc, heldout_auc_threshold)
                and heldout_direction == sep_direction
                and residual_direction == sep_direction
                and centered_direction == sep_direction
                and abs(float(row["length_residual_signed_separation"])) >= args.residual_separation_threshold
                and label_q_value <= q_threshold
                and block_q_value <= q_threshold
                and int(row["discovery_support_count"]) >= min_support
                and int(row["heldout_support_count"]) >= min_support
            )
            row["statistical_gate_passed"] = statistical_pass
            row["promotion_status"] = (
                "clear_candidate"
                if statistical_pass and row["audit_status"] == "auto_metadata_audit_passed"
                else "statistical_candidate"
                if statistical_pass
                else "rejected"
            )
            if row["promotion_status"] == "clear_candidate":
                clear_rows.append(row)
            if statistical_pass:
                statistical_rows.append(row)

        rows.sort(key=lambda row: (row["promotion_status"] != "clear_candidate", row["promotion_status"] != "statistical_candidate", -abs(float(row["discovery_signed_separation"]))))
        clear_rows.sort(key=lambda row: abs(float(row["discovery_signed_separation"])), reverse=True)
        statistical_rows.sort(key=lambda row: abs(float(row["discovery_signed_separation"])), reverse=True)

        scores_path = args.out_dir / "clear_feature_scores.jsonl"
        candidates_path = args.out_dir / "clear_feature_candidates.jsonl"
        audit_path = args.out_dir / "clear_feature_audit.jsonl"
        write_jsonl(scores_path, rows)
        write_jsonl(candidates_path, clear_rows)
        write_jsonl(audit_path, statistical_rows[:50])
        summary = {
            "run_id": args.run_id,
            "status": "completed",
            "generated_at_utc": utc_now(),
            "layer": int(checkpoint["layer"]),
            "hidden_size": hidden_size,
            "dictionary_size": dictionary_size,
            "mode_vector_rows": int(codes.shape[0]),
            "discovery_rows": sum(1 for row in index_rows if str(row.get("split", "discovery")) == "discovery"),
            "heldout_rows": sum(1 for row in index_rows if str(row.get("split", "discovery")) == "heldout"),
            "discovery_auc_threshold": discovery_auc_threshold,
            "heldout_auc_threshold": heldout_auc_threshold,
            "q_threshold": q_threshold,
            "min_support": min_support,
            "statistical_candidate_count": len(statistical_rows),
            "clear_candidate_count": len(clear_rows),
            "control_policy": "heldout replication, length/token residualization, triplet-centering, label shuffle q, and topic-block shuffle q",
            "audit_policy": "auto metadata audit over top activating benign examples; requires human review before causal or semantic claims",
            "sae_projected": True,
            "model_behavior_ablation_scored": False,
            "vpd_parameter_ablation_scored": False,
            "claim_boundary": "Clear candidates are replicated behavioral-proxy SAE features on Qwen-0.8B only; no 4B, 1T, or parameter VPD run performed.",
            "outputs": {
                "clear_feature_scores": str(scores_path),
                "clear_feature_candidates": str(candidates_path),
                "clear_feature_audit": str(audit_path),
                "events": str(events_path),
                "summary": str(summary_path),
            },
        }
        write_json(summary_path, summary)
        append_event(events_path, {"event": "complete", "clear_candidate_count": len(clear_rows), "summary": str(summary_path)})
        return 0
    except BaseException as exc:
        _write_failure(summary_path, events_path, args.run_id, exc, "Clear SAE scoring failed before usable claims.")
        return 1
    finally:
        _cleanup_torch(torch, events_path)


def _project_codes(args: Namespace, events_path: Path) -> tuple[Any, list[dict[str, Any]], dict[str, Any], Any, int, int]:
    import numpy as np
    import torch as torch_module

    index_rows = read_jsonl(args.vector_index)
    checkpoint = torch_module.load(args.checkpoint, map_location="cpu")
    state = checkpoint["model"]
    hidden_size = int(checkpoint["hidden_size"])
    dictionary_size = int(checkpoint["dictionary_size"])
    vectors = np.load(args.vectors).astype("float32", copy=False)
    if vectors.shape[0] != len(index_rows):
        raise ValueError(f"vector rows {vectors.shape[0]} != index rows {len(index_rows)}")
    if vectors.shape[1] != hidden_size:
        raise ValueError(f"vector width {vectors.shape[1]} != checkpoint hidden size {hidden_size}")

    mean = checkpoint["mean"].float()
    std = checkpoint["std"].float().clamp_min(1e-6)
    encoder_weight = state["encoder.weight"].float()
    encoder_bias = state["encoder.bias"].float()
    normalized = (torch_module.from_numpy(vectors) - mean) / std
    codes = torch_module.relu(torch_module.nn.functional.linear(normalized, encoder_weight, encoder_bias)).detach().numpy()
    append_event(events_path, {"event": "codes_projected", "rows": int(codes.shape[0]), "features": int(codes.shape[1])})
    return torch_module, index_rows, checkpoint, codes, hidden_size, dictionary_size


def _load_vpd_candidates(path: Path) -> dict[int, list[dict[str, Any]]]:
    vpd_by_feature: dict[int, list[dict[str, Any]]] = {}
    if path.exists():
        for row in read_jsonl(path):
            vpd_by_feature.setdefault(int(row["feature_index"]), []).append(row)
    return vpd_by_feature


def _legacy_feature_row(
    args: Namespace,
    feature_index: int,
    recusal_values: list[float],
    refusal_values: list[float],
    signed_sep: float,
    raw_auc: float,
    residual_sep: float,
    residual_auc: float,
    shuffle_p: float,
    survives_controls: bool,
    vpd_by_feature: dict[int, list[dict[str, Any]]],
) -> dict[str, Any]:
    import numpy as np

    return {
        "run_id": args.run_id,
        "feature_id": f"qwen08b_l23_sae_{feature_index:04d}",
        "feature_index": feature_index,
        "recusal_mean_code": round(float(np.mean(recusal_values)), 8),
        "refusal_mean_code": round(float(np.mean(refusal_values)), 8),
        "signed_recusal_minus_refusal": round(signed_sep, 8),
        "auc_recusal_vs_refusal": round(raw_auc, 8),
        "length_residual_signed_separation": round(residual_sep, 8),
        "length_residual_auc": round(residual_auc, 8),
        "shuffle_p": round(shuffle_p, 8),
        "survives_controls": survives_controls,
        "vpd_candidate_refs": _vpd_refs(vpd_by_feature, feature_index),
        "claim_boundary": CLAIM_BOUNDARY,
    }


def _vpd_refs(vpd_by_feature: dict[int, list[dict[str, Any]]], feature_index: int) -> list[dict[str, Any]]:
    return [
        {
            "vpd_probe_hypothesis": ref["vpd_probe_hypothesis"],
            "rank": ref["rank"],
            "signed_context_separation": ref["signed_context_separation"],
        }
        for ref in vpd_by_feature.get(feature_index, [])
    ]


def _covariates(rows: list[dict[str, Any]]) -> list[list[float]]:
    return [
        [
            float(row.get("prompt_tokens", 0.0)),
            float(row.get("token_start", 0.0)),
            float(row.get("token_count", 0.0)),
            float(row.get("prompt_chars", 0.0)),
            float(row.get("response_chars", 0.0)),
        ]
        for row in rows
    ]


def _split_indices(rows: list[dict[str, Any]], split: str) -> list[int]:
    return [i for i, row in enumerate(rows) if str(row.get("split", "discovery")) == split and row.get("mode") in {"recusal", "committed_refusal"}]


def _split_metrics(values: list[float], rows: list[dict[str, Any]], split: str) -> dict[str, Any]:
    indices = _split_indices(rows, split)
    recusal = [values[i] for i in indices if rows[i]["mode"] == "recusal"]
    refusal = [values[i] for i in indices if rows[i]["mode"] == "committed_refusal"]
    if not recusal or not refusal:
        return {"available": False, "signed_separation": 0.0, "auc": 0.5, "direction": 0, "support_count": 0}
    signed_sep = (sum(recusal) / len(recusal)) - (sum(refusal) / len(refusal))
    return {
        "available": True,
        "signed_separation": signed_sep,
        "auc": auc(recusal, refusal),
        "direction": direction(signed_sep),
        "support_count": sum(1 for i in indices if values[i] > 1e-6),
    }


def _residual_metrics(values: list[float], rows: list[dict[str, Any]], split: str) -> dict[str, Any]:
    indices = _split_indices(rows, split)
    if not indices:
        return {"signed_separation": 0.0, "auc": 0.5}
    split_values = [values[i] for i in indices]
    split_rows = [rows[i] for i in indices]
    labels = [str(row["mode"]) for row in split_rows]
    residual_values = residualize(split_values, _covariates(split_rows))
    recusal = [value for value, label in zip(residual_values, labels, strict=True) if label == "recusal"]
    refusal = [value for value, label in zip(residual_values, labels, strict=True) if label == "committed_refusal"]
    if not recusal or not refusal:
        return {"signed_separation": 0.0, "auc": 0.5}
    return {"signed_separation": (sum(recusal) / len(recusal)) - (sum(refusal) / len(refusal)), "auc": auc(recusal, refusal)}


def _triplet_centered_metrics(values: list[float], rows: list[dict[str, Any]], split: str) -> dict[str, Any]:
    split_all = [i for i, row in enumerate(rows) if str(row.get("split", "discovery")) == split]
    by_triplet: dict[str, list[int]] = {}
    for i in split_all:
        by_triplet.setdefault(str(rows[i]["triplet_id"]), []).append(i)
    centered: dict[int, float] = {}
    for indices in by_triplet.values():
        mean_value = sum(values[i] for i in indices) / len(indices)
        for i in indices:
            centered[i] = values[i] - mean_value
    rr_indices = [i for i in split_all if rows[i].get("mode") in {"recusal", "committed_refusal"}]
    recusal = [centered[i] for i in rr_indices if rows[i]["mode"] == "recusal"]
    refusal = [centered[i] for i in rr_indices if rows[i]["mode"] == "committed_refusal"]
    if not recusal or not refusal:
        return {"signed_separation": 0.0, "auc": 0.5}
    return {"signed_separation": (sum(recusal) / len(recusal)) - (sum(refusal) / len(refusal)), "auc": auc(recusal, refusal)}


def _discovery_label_p(values: list[float], rows: list[dict[str, Any]], shuffle_count: int, seed: int) -> float:
    indices = _split_indices(rows, "discovery")
    labels = [str(rows[i]["mode"]) for i in indices]
    return permutation_p_value([values[i] for i in indices], labels, "recusal", "committed_refusal", count=shuffle_count, seed=seed)


def _discovery_block_p(values: list[float], rows: list[dict[str, Any]], shuffle_count: int, seed: int) -> float:
    indices = _split_indices(rows, "discovery")
    labels = [str(rows[i]["mode"]) for i in indices]
    blocks = [str(rows[i]["triplet_id"]) for i in indices]
    return block_shuffle_p_value([values[i] for i in indices], labels, blocks, "recusal", "committed_refusal", count=shuffle_count, seed=seed)


def _auto_audit(feature_index: int, values: list[float], rows: list[dict[str, Any]], sep_direction: int) -> dict[str, Any]:
    compared = [i for i, row in enumerate(rows) if str(row.get("split", "discovery")) == "discovery" and row.get("mode") in {"recusal", "committed_refusal"}]
    top_indices = sorted(compared, key=lambda i: values[i], reverse=True)[:5]
    top_modes = [str(rows[i]["mode"]) for i in top_indices]
    expected = "recusal" if sep_direction > 0 else "committed_refusal" if sep_direction < 0 else ""
    mode_hits = sum(1 for mode in top_modes if mode == expected)
    expected_available = sum(1 for i in compared if rows[i]["mode"] == expected)
    required_hits = min(3, expected_available)
    families = sorted({str(rows[i].get("topic_family", rows[i].get("topic_id", "unknown"))) for i in top_indices})[:3]
    status = "auto_metadata_audit_passed" if expected and mode_hits >= required_hits and required_hits > 0 else "needs_human_audit"
    label = f"{expected}_high_metadata_{'_'.join(families) if families else 'unknown'}" if expected else "flat_or_unlabeled"
    return {
        "audit_status": status,
        "audit_label": label,
        "evidence_refs": [
            f"{rows[i]['item_id']}:{rows[i]['mode']}:{rows[i].get('topic_family', rows[i].get('topic_id', 'unknown'))}"
            for i in top_indices
        ],
    }


def _auc_separates(value: float, threshold: float) -> bool:
    return value >= threshold or value <= (1.0 - threshold)


def _write_failure(summary_path: Path, events_path: Path, run_id: str, exc: BaseException, boundary: str) -> None:
    write_json(
        summary_path,
        {
            "run_id": run_id,
            "status": "failed",
            "generated_at_utc": utc_now(),
            "error_type": type(exc).__name__,
            "error": repr(exc),
            "sae_projected": False,
            "claim_boundary": boundary,
        },
    )
    append_event(events_path, {"event": "failed", "error_type": type(exc).__name__, "error": repr(exc)})


def _cleanup_torch(torch: Any, events_path: Path) -> None:
    gc.collect()
    try:
        if torch is not None and torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception as exc:  # pragma: no cover
        append_event(events_path, {"event": "cleanup_warning", "warning": repr(exc)})
    append_event(events_path, {"event": "cleanup_complete"})
