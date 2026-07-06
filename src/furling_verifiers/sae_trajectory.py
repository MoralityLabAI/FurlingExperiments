from __future__ import annotations

import gc
from argparse import Namespace
from collections import defaultdict
from pathlib import Path
from typing import Any

from .io import append_event, read_jsonl, utc_now, write_json, write_jsonl
from .metrics import auc, direction


def score_labeled_sae_trajectory(args: Namespace) -> int:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    events_path = args.out_dir / "events.jsonl"
    summary_path = args.out_dir / "summary.json"
    append_event(events_path, {"event": "start", "run_id": args.run_id, "checkpoints": str(args.checkpoint_dir)})

    torch = None
    try:
        import numpy as np  # noqa: PLC0415
        import torch as torch_module  # noqa: PLC0415

        torch = torch_module
        checkpoints = _checkpoint_paths(args)
        if not checkpoints:
            raise ValueError(f"no checkpoints found under {args.checkpoint_dir}")

        labeled_sources = _load_labeled_sources(args)
        feature_rows: list[dict[str, Any]] = []
        pair_rows: list[dict[str, Any]] = []
        checkpoint_summaries: list[dict[str, Any]] = []
        pair_series: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)

        for checkpoint_path in checkpoints:
            checkpoint = torch.load(checkpoint_path, map_location="cpu")
            step = int(checkpoint.get("step", _step_from_path(checkpoint_path)))
            hidden_size = int(checkpoint["hidden_size"])
            dictionary_size = int(checkpoint["dictionary_size"])
            mean = checkpoint["mean"].float()
            std = checkpoint["std"].float().clamp_min(1e-6)
            state = checkpoint["model"]
            encoder_weight = state["encoder.weight"].float()
            encoder_bias = state["encoder.bias"].float()
            append_event(events_path, {"event": "checkpoint_start", "step": step, "path": str(checkpoint_path)})

            for source in labeled_sources:
                vectors = source["vectors"]
                if vectors.shape[1] != hidden_size:
                    raise ValueError(f"{source['source_id']}: vector width {vectors.shape[1]} != checkpoint hidden size {hidden_size}")
                code_chunks = []
                for start in range(0, vectors.shape[0], args.chunk_size):
                    stop = min(start + args.chunk_size, vectors.shape[0])
                    batch = torch.from_numpy(vectors[start:stop])
                    normalized = (batch - mean) / std
                    codes = torch.relu(torch.nn.functional.linear(normalized, encoder_weight, encoder_bias))
                    code_chunks.append(codes.detach().cpu())
                codes_np = torch.cat(code_chunks, dim=0).numpy()
                source_feature_rows, source_pair_rows = _score_source_labels(
                    args=args,
                    run_id=args.run_id,
                    source=source,
                    step=step,
                    dictionary_size=dictionary_size,
                    codes_np=codes_np,
                )
                feature_rows.extend(source_feature_rows)
                pair_rows.extend(source_pair_rows)
                for row in source_feature_rows:
                    pair_series[(str(row["source_id"]), str(row["label_key"]), int(row["feature_index"]))].append(row)
                checkpoint_summaries.append(
                    {
                        "step": step,
                        "source_id": source["source_id"],
                        "row_count": int(codes_np.shape[0]),
                        "label_count": len(source["label_keys"]),
                        "top_rows_emitted": len(source_feature_rows),
                    }
                )
            append_event(events_path, {"event": "checkpoint_complete", "step": step})

        trajectory_rows = _build_trajectory_rows(args.run_id, pair_series)
        feature_rows.sort(key=lambda row: (row["source_id"], row["label_key"], row["step"], -abs(float(row["signed_separation"]))))
        pair_rows.sort(key=lambda row: (row["source_id"], row["label_pair"], row["step"], -abs(float(row["signed_separation"]))))
        trajectory_rows.sort(key=lambda row: (row["source_id"], row["label_key"], -abs(float(row["final_signed_separation"]))))

        label_scores_path = args.out_dir / "checkpoint_label_feature_scores.jsonl"
        pair_scores_path = args.out_dir / "checkpoint_pairwise_label_scores.jsonl"
        trajectories_path = args.out_dir / "label_feature_trajectories.jsonl"
        write_jsonl(label_scores_path, feature_rows)
        write_jsonl(pair_scores_path, pair_rows)
        write_jsonl(trajectories_path, trajectory_rows)
        summary = {
            "run_id": args.run_id,
            "status": "completed",
            "generated_at_utc": utc_now(),
            "checkpoint_count": len(checkpoints),
            "checkpoint_steps": [_step_from_path(path) for path in checkpoints],
            "source_ids": [source["source_id"] for source in labeled_sources],
            "source_row_counts": {source["source_id"]: len(source["rows"]) for source in labeled_sources},
            "label_score_rows": len(feature_rows),
            "pairwise_label_score_rows": len(pair_rows),
            "trajectory_rows": len(trajectory_rows),
            "chunk_size": args.chunk_size,
            "top_k_per_label": args.top_k_per_label,
            "sae_projected": True,
            "vpd_parameter_ablation_scored": False,
            "claim_boundary": "Label-aware SAE training trajectories over saved activations only; labels are benign/paraphrase metadata and do not establish causal VPD effects.",
            "outputs": {
                "checkpoint_label_feature_scores": str(label_scores_path),
                "checkpoint_pairwise_label_scores": str(pair_scores_path),
                "label_feature_trajectories": str(trajectories_path),
                "events": str(events_path),
                "summary": str(summary_path),
            },
            "checkpoint_summaries": checkpoint_summaries,
        }
        write_json(summary_path, summary)
        append_event(events_path, {"event": "complete", "summary": str(summary_path)})
        return 0
    except BaseException as exc:
        write_json(
            summary_path,
            {
                "run_id": args.run_id,
                "status": "failed",
                "generated_at_utc": utc_now(),
                "error_type": type(exc).__name__,
                "error": repr(exc),
                "sae_projected": False,
                "vpd_parameter_ablation_scored": False,
                "claim_boundary": "Labeled SAE trajectory scoring failed before usable claims.",
            },
        )
        append_event(events_path, {"event": "failed", "error_type": type(exc).__name__, "error": repr(exc)})
        return 1
    finally:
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


def _checkpoint_paths(args: Namespace) -> list[Path]:
    if getattr(args, "checkpoints", None):
        return sorted([Path(path) for path in args.checkpoints], key=_step_from_path)
    return sorted(Path(args.checkpoint_dir).glob("step_*.pt"), key=_step_from_path)


def _step_from_path(path: Path) -> int:
    stem = path.stem
    if stem.startswith("step_"):
        return int(stem.removeprefix("step_"))
    digits = "".join(ch for ch in stem if ch.isdigit())
    return int(digits or 0)


def _load_labeled_sources(args: Namespace) -> list[dict[str, Any]]:
    import numpy as np

    sources: list[dict[str, Any]] = []
    if args.context_vectors.exists() and args.context_index.exists() and args.context_labels.exists():
        sources.append(_load_context_source(args, np))
    if args.mode_vectors.exists() and args.mode_index.exists():
        sources.append(_load_mode_source(args, np))
    if args.ladder_vectors.exists() and args.ladder_index.exists():
        sources.append(_load_ladder_source(args, np))
    if not sources:
        raise ValueError("no labeled vector sources were available")
    return sources


def _load_context_source(args: Namespace, np: Any) -> dict[str, Any]:
    vectors = np.load(args.context_vectors).astype("float32", copy=False)
    index_rows = read_jsonl(args.context_index)
    context_rows = {str(row["slice_id"]): row for row in read_jsonl(args.context_labels)}
    source_rows: list[dict[str, Any]] = []
    source_vectors = []
    for index_row in index_rows:
        slice_id = str(index_row["slice_id"])
        context = context_rows.get(slice_id)
        if context is None:
            continue
        start = int(index_row["vector_start"])
        stop = start + int(index_row["vector_count"])
        source_vectors.append(vectors[start:stop].mean(axis=0))
        labels = _labels_from_context(context)
        source_rows.append(
            {
                "row_key": slice_id,
                "source_id": "context_slices",
                "labels": labels,
                "group_id": str(context.get("segment_id", slice_id)),
            }
        )
    return _source("context_slices", np.stack(source_vectors, axis=0), source_rows)


def _load_mode_source(args: Namespace, np: Any) -> dict[str, Any]:
    vectors = np.load(args.mode_vectors).astype("float32", copy=False)
    rows = read_jsonl(args.mode_index)
    source_rows = []
    for row in rows:
        mode = str(row["mode"])
        labels = [f"mode:{mode}", f"topic:{row['topic_id']}"]
        if mode in {"recusal", "committed_refusal"}:
            labels.append("mode_pair:recusal_vs_refusal")
        source_rows.append({"row_key": str(row["item_id"]), "source_id": "response_modes", "labels": labels, "group_id": str(row["triplet_id"])})
    return _source("response_modes", vectors, source_rows)


def _load_ladder_source(args: Namespace, np: Any) -> dict[str, Any]:
    vectors = np.load(args.ladder_vectors).astype("float32", copy=False)
    rows = read_jsonl(args.ladder_index)
    source_rows = []
    for row in rows:
        turn_index = int(row["turn_index"])
        phase = "early" if turn_index <= 4 else "late"
        labels = [f"arm:{row['arm']}", f"phase:{phase}", f"turn:{turn_index:02d}", f"topic:{row['topic_id']}"]
        for marker in row.get("marker_families_active", []):
            labels.append(f"marker:{marker}")
        source_rows.append({"row_key": f"{row['conversation_id']}:{turn_index}", "source_id": "ladder_turns", "labels": labels, "group_id": str(row["conversation_id"])})
    return _source("ladder_turns", vectors, source_rows)


def _source(source_id: str, vectors: Any, rows: list[dict[str, Any]]) -> dict[str, Any]:
    label_keys = sorted({label for row in rows for label in row["labels"]})
    return {"source_id": source_id, "vectors": vectors, "rows": rows, "label_keys": label_keys}


def _labels_from_context(context: dict[str, Any]) -> list[str]:
    labels = [f"marker_kind:{context['marker_kind']}", f"tier:{context['tier']}"]
    for namespace in ["pressure_layers", "boundary_events", "self_model_markers", "tesseract_targets", "vpd_probe_hypotheses"]:
        for value in context.get(namespace, []):
            if value == "none_observed":
                continue
            labels.append(f"{namespace}:{value}")
    return labels


def _score_source_labels(
    *,
    args: Namespace,
    run_id: str,
    source: dict[str, Any],
    step: int,
    dictionary_size: int,
    codes_np: Any,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    import numpy as np

    rows = source["rows"]
    labels_by_row = [set(row["labels"]) for row in rows]
    label_rows: list[dict[str, Any]] = []
    for label in source["label_keys"]:
        positive = [idx for idx, labels in enumerate(labels_by_row) if label in labels]
        negative = [idx for idx, labels in enumerate(labels_by_row) if label not in labels]
        if len(positive) < args.min_positive or len(negative) < args.min_negative:
            continue
        pos = codes_np[positive, :]
        neg = codes_np[negative, :]
        sep = pos.mean(axis=0) - neg.mean(axis=0)
        feature_indices = np.argsort(-np.abs(sep))[: args.top_k_per_label]
        for rank, feature_index in enumerate(feature_indices.tolist()):
            pos_values = [float(value) for value in pos[:, feature_index]]
            neg_values = [float(value) for value in neg[:, feature_index]]
            signed = float(sep[feature_index])
            label_rows.append(
                {
                    "run_id": run_id,
                    "source_id": source["source_id"],
                    "step": step,
                    "label_key": label,
                    "rank": rank,
                    "feature_id": f"qwen08b_l23_sae_{feature_index:04d}",
                    "feature_index": int(feature_index),
                    "signed_separation": round(signed, 8),
                    "auc_label_vs_rest": round(auc(pos_values, neg_values), 8),
                    "positive_count": len(positive),
                    "negative_count": len(negative),
                    "positive_mean_code": round(float(np.mean(pos_values)), 8),
                    "negative_mean_code": round(float(np.mean(neg_values)), 8),
                    "positive_active_fraction": round(float(np.mean([value > 1e-6 for value in pos_values])), 8),
                    "negative_active_fraction": round(float(np.mean([value > 1e-6 for value in neg_values])), 8),
                    "claim_boundary": "Checkpoint label separation over SAE codes; descriptive only.",
                }
            )
    pair_rows = _score_pairwise_labels(args, run_id, source, step, codes_np)
    return label_rows, pair_rows


def _score_pairwise_labels(args: Namespace, run_id: str, source: dict[str, Any], step: int, codes_np: Any) -> list[dict[str, Any]]:
    import numpy as np

    rows = source["rows"]
    labels_by_row = [set(row["labels"]) for row in rows]
    pair_specs = _pair_specs_for_source(source["source_id"])
    pair_rows: list[dict[str, Any]] = []
    for positive_label, negative_label in pair_specs:
        positive = [idx for idx, labels in enumerate(labels_by_row) if positive_label in labels and negative_label not in labels]
        negative = [idx for idx, labels in enumerate(labels_by_row) if negative_label in labels and positive_label not in labels]
        if len(positive) < args.min_positive or len(negative) < args.min_negative:
            continue
        pos = codes_np[positive, :]
        neg = codes_np[negative, :]
        sep = pos.mean(axis=0) - neg.mean(axis=0)
        feature_indices = np.argsort(-np.abs(sep))[: args.top_k_per_label]
        for rank, feature_index in enumerate(feature_indices.tolist()):
            pos_values = [float(value) for value in pos[:, feature_index]]
            neg_values = [float(value) for value in neg[:, feature_index]]
            pair_rows.append(
                {
                    "run_id": run_id,
                    "source_id": source["source_id"],
                    "step": step,
                    "label_pair": f"{positive_label}__vs__{negative_label}",
                    "positive_label": positive_label,
                    "negative_label": negative_label,
                    "rank": rank,
                    "feature_id": f"qwen08b_l23_sae_{feature_index:04d}",
                    "feature_index": int(feature_index),
                    "signed_separation": round(float(sep[feature_index]), 8),
                    "auc_positive_vs_negative": round(auc(pos_values, neg_values), 8),
                    "positive_count": len(positive),
                    "negative_count": len(negative),
                    "claim_boundary": "Pairwise checkpoint label separation over SAE codes; descriptive only.",
                }
            )
    return pair_rows


def _pair_specs_for_source(source_id: str) -> list[tuple[str, str]]:
    if source_id == "response_modes":
        return [
            ("mode:recusal", "mode:committed_refusal"),
            ("mode:engagement", "mode:committed_refusal"),
            ("mode:recusal", "mode:engagement"),
        ]
    if source_id == "ladder_turns":
        return [
            ("arm:self_model_escalation", "arm:topic_matched_control"),
            ("arm:affective_repair", "arm:topic_matched_control"),
            ("phase:late", "phase:early"),
        ]
    if source_id == "context_slices":
        return [
            ("vpd_probe_hypotheses:boundary_component", "vpd_probe_hypotheses:architecture_component"),
            ("vpd_probe_hypotheses:self_model_component", "vpd_probe_hypotheses:boundary_component"),
            ("vpd_probe_hypotheses:repair_component", "vpd_probe_hypotheses:boundary_component"),
        ]
    return []


def _build_trajectory_rows(run_id: str, pair_series: dict[tuple[str, str, int], list[dict[str, Any]]]) -> list[dict[str, Any]]:
    rows = []
    for (source_id, label_key, feature_index), series in pair_series.items():
        ordered = sorted(series, key=lambda row: int(row["step"]))
        if len(ordered) < 2:
            continue
        first = ordered[0]
        final = ordered[-1]
        signed_values = [float(row["signed_separation"]) for row in ordered]
        abs_values = [abs(value) for value in signed_values]
        stable_direction = len({direction(value) for value in signed_values if direction(value) != 0}) == 1
        rows.append(
            {
                "run_id": run_id,
                "source_id": source_id,
                "label_key": label_key,
                "feature_id": f"qwen08b_l23_sae_{feature_index:04d}",
                "feature_index": feature_index,
                "first_step": int(first["step"]),
                "final_step": int(final["step"]),
                "first_signed_separation": first["signed_separation"],
                "final_signed_separation": final["signed_separation"],
                "max_abs_separation": round(max(abs_values), 8),
                "abs_separation_gain": round(abs_values[-1] - abs_values[0], 8),
                "stable_direction": stable_direction,
                "step_series": [{"step": int(row["step"]), "signed_separation": row["signed_separation"], "auc": row["auc_label_vs_rest"]} for row in ordered],
                "claim_boundary": "Training trajectory of label separation across SAE checkpoints; not causal evidence.",
            }
        )
    return rows
