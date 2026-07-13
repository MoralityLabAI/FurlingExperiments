from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.io import append_event, read_json, utc_now, write_json, write_jsonl  # noqa: E402


CLAIM_BOUNDARY = (
    "Cross-seed SAE feature matching by decoder cosine and held-out activation correlation. "
    "A stable family is a reproducibility candidate, not a semantic or causal VPD claim."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Match top-k SAE features into cross-seed families.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--capture-summary", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--cosine-threshold", type=float, default=0.80)
    parser.add_argument("--correlation-threshold", type=float, default=0.70)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--max-validation-rows", type=int, default=10000)
    parser.add_argument("--family-prefix", default="qwen08b")
    parser.add_argument("--model", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--data", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--max-length", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--limit-rows", type=int, default=0, help=argparse.SUPPRESS)
    return parser.parse_args()


def _load_validation_rows(
    np: Any,
    capture_summary: Path,
    layer: int,
    max_rows: int,
    validation_groups: set[str],
) -> Any:
    summary = read_json(capture_summary)
    raw_paths = summary.get("outputs", {}).get("token_activation_chunks_by_layer", {}).get(str(layer), [])
    raw_index_path = summary.get("outputs", {}).get("token_index_by_layer", {}).get(str(layer))
    if not raw_index_path:
        raise ValueError(f"no token index found for layer {layer}")
    chunks = []
    for raw_path in raw_paths:
        path = Path(raw_path)
        if not path.is_absolute():
            path = ROOT / path
        matrix = np.load(path, mmap_mode="r")
        chunks.append(np.asarray(matrix, dtype=np.float32))
    if not chunks:
        raise ValueError(f"no token activation chunks found for layer {layer}")
    rows = np.concatenate(chunks, axis=0)
    index_path = Path(raw_index_path)
    if not index_path.is_absolute():
        index_path = ROOT / index_path
    group_ids = [
        str(json.loads(line)["blind_id"])
        for line in index_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(group_ids) != rows.shape[0]:
        raise ValueError("token activation and token-index row counts differ")
    selected_indices = [index for index, group_id in enumerate(group_ids) if group_id in validation_groups]
    if max_rows > 0:
        selected_indices = selected_indices[:max_rows]
    if not selected_indices:
        raise ValueError("no token rows match the checkpoint validation groups")
    return rows[np.asarray(selected_indices, dtype=np.int64)]


def _best_matches(np: Any, left: Any, right: Any, chunk_size: int) -> tuple[Any, Any]:
    best_index = np.empty(left.shape[1], dtype=np.int64)
    best_value = np.empty(left.shape[1], dtype=np.float32)
    for start in range(0, left.shape[1], chunk_size):
        stop = min(left.shape[1], start + chunk_size)
        cosine = left[:, start:stop].T @ right
        indices = cosine.argmax(axis=1)
        best_index[start:stop] = indices
        best_value[start:stop] = cosine[np.arange(stop - start), indices]
    return best_index, best_value


def _topk_codes(np: Any, rows: Any, checkpoint: dict[str, Any], chunk_size: int) -> Any:
    mean = checkpoint["normalization_mean"].numpy()
    std = checkpoint["normalization_std"].numpy()
    encoder_weight = checkpoint["encoder_weight"].numpy()
    encoder_bias = checkpoint["encoder_bias"].numpy()
    top_k = int(checkpoint["top_k"])
    output = np.zeros((rows.shape[0], encoder_weight.shape[0]), dtype=np.float32)
    normalized = (rows - mean) / std
    for start in range(0, rows.shape[0], chunk_size):
        stop = min(rows.shape[0], start + chunk_size)
        pre = normalized[start:stop] @ encoder_weight.T + encoder_bias
        indices = np.argpartition(pre, -top_k, axis=1)[:, -top_k:]
        values = np.take_along_axis(pre, indices, axis=1)
        values = np.maximum(values, 0.0)
        np.put_along_axis(output[start:stop], indices, values, axis=1)
    return output


def _correlation(np: Any, left: Any, right: Any) -> float:
    left = left - left.mean()
    right = right - right.mean()
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    return 0.0 if denom <= 1e-12 else float((left @ right) / denom)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, item: str) -> str:
        self.parent.setdefault(item, item)
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root != right_root:
            self.parent[right_root] = left_root


def _partition_family_components(
    groups: list[set[str]],
) -> tuple[list[set[str]], list[dict[str, Any]]]:
    accepted: list[set[str]] = []
    ambiguous: list[dict[str, Any]] = []
    for members in sorted(groups, key=lambda value: sorted(value)):
        seeds = [int(member.split("_", 1)[0][4:]) for member in members]
        duplicate_seeds = sorted(seed for seed in set(seeds) if seeds.count(seed) > 1)
        if duplicate_seeds:
            ambiguous.append(
                {
                    "members": sorted(members),
                    "duplicate_seeds": duplicate_seeds,
                    "reason": "transitive_component_contains_multiple_features_from_one_seed",
                    "claim_boundary": CLAIM_BOUNDARY,
                }
            )
            continue
        accepted.append(members)
    return accepted, ambiguous


def main() -> int:
    args = parse_args()
    if not re.fullmatch(r"[a-z0-9_]+", args.family_prefix):
        raise ValueError("--family-prefix must contain lowercase letters, digits, or underscores only")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    event_path = args.out_dir / "events.jsonl"
    append_event(event_path, {"event": "start", "run_id": args.run_id, "checkpoint_count": len(args.checkpoint)})
    try:
        import numpy as np  # noqa: PLC0415
        import torch  # noqa: PLC0415

        if len(args.checkpoint) < 2:
            raise ValueError("at least two checkpoints are required")
        checkpoints = [torch.load(path, map_location="cpu", weights_only=False) for path in args.checkpoint]
        seeds = [int(checkpoint["seed"]) for checkpoint in checkpoints]
        if len(set(seeds)) != len(seeds):
            raise ValueError("checkpoints must use distinct seeds")
        if any(int(checkpoint["layer"]) != args.layer for checkpoint in checkpoints):
            raise ValueError("all checkpoints must match --layer")
        for field in ("step", "hidden_size", "dictionary_size", "expansion", "top_k"):
            values = {int(checkpoint[field]) for checkpoint in checkpoints}
            if len(values) != 1:
                raise ValueError(f"checkpoints must share one {field}")
        if any(checkpoint.get("split_strategy") != "blind_grouped" for checkpoint in checkpoints):
            raise ValueError("feature-family matching requires blind-grouped checkpoints")
        split_seeds = {int(checkpoint["split_seed"]) for checkpoint in checkpoints}
        if len(split_seeds) != 1:
            raise ValueError("checkpoints must share one split seed")
        training_group_sets = [set(checkpoint.get("training_group_ids") or []) for checkpoint in checkpoints]
        validation_group_sets = [set(checkpoint.get("validation_group_ids") or []) for checkpoint in checkpoints]
        if not training_group_sets[0] or any(groups != training_group_sets[0] for groups in training_group_sets[1:]):
            raise ValueError("checkpoints must share the same nonempty training groups")
        if not validation_group_sets[0] or any(groups != validation_group_sets[0] for groups in validation_group_sets[1:]):
            raise ValueError("checkpoints must share the same nonempty validation groups")
        if training_group_sets[0] & validation_group_sets[0]:
            raise ValueError("checkpoint training and validation groups overlap")
        validation_groups = validation_group_sets[0]
        rows = _load_validation_rows(
            np,
            args.capture_summary,
            args.layer,
            args.max_validation_rows,
            validation_groups,
        )
        decoder_matrices = []
        codes = []
        for checkpoint in checkpoints:
            decoder = checkpoint["decoder_weight"].numpy().astype(np.float32)
            decoder /= np.maximum(np.linalg.norm(decoder, axis=0, keepdims=True), 1e-12)
            decoder_matrices.append(decoder)
            codes.append(_topk_codes(np, rows, checkpoint, args.chunk_size))

        pair_rows: list[dict[str, Any]] = []
        union_find = _UnionFind()
        for left_index in range(len(checkpoints)):
            for right_index in range(left_index + 1, len(checkpoints)):
                left_to_right, left_values = _best_matches(
                    np, decoder_matrices[left_index], decoder_matrices[right_index], args.chunk_size
                )
                right_to_left, _ = _best_matches(
                    np, decoder_matrices[right_index], decoder_matrices[left_index], args.chunk_size
                )
                for left_feature, right_feature in enumerate(left_to_right):
                    if int(right_to_left[right_feature]) != left_feature:
                        continue
                    cosine = float(left_values[left_feature])
                    if cosine < args.cosine_threshold:
                        continue
                    correlation = _correlation(
                        np,
                        codes[left_index][:, left_feature],
                        codes[right_index][:, int(right_feature)],
                    )
                    if correlation < args.correlation_threshold:
                        continue
                    left_id = f"seed{seeds[left_index]}_f{left_feature:04d}"
                    right_id = f"seed{seeds[right_index]}_f{int(right_feature):04d}"
                    union_find.union(left_id, right_id)
                    pair_rows.append(
                        {
                            "left_seed": seeds[left_index],
                            "left_feature": left_feature,
                            "right_seed": seeds[right_index],
                            "right_feature": int(right_feature),
                            "decoder_cosine": cosine,
                            "activation_correlation": correlation,
                        }
                    )
        groups: dict[str, set[str]] = defaultdict(set)
        for pair in pair_rows:
            for seed_key, feature_key in (("left_seed", "left_feature"), ("right_seed", "right_feature")):
                node = f"seed{pair[seed_key]}_f{pair[feature_key]:04d}"
                groups[union_find.find(node)].add(node)
        accepted_groups, ambiguous_components = _partition_family_components(list(groups.values()))
        family_rows = []
        for family_index, members in enumerate(accepted_groups, start=1):
            member_seeds = {int(member.split("_", 1)[0][4:]) for member in members}
            if len(member_seeds) < 2:
                continue
            family_pairs = [
                pair for pair in pair_rows
                if f"seed{pair['left_seed']}_f{pair['left_feature']:04d}" in members
                and f"seed{pair['right_seed']}_f{pair['right_feature']:04d}" in members
            ]
            family_rows.append(
                {
                    "feature_family_id": f"{args.family_prefix}_l{args.layer}_family_{family_index:04d}",
                    "layer": args.layer,
                    "members": sorted(members),
                    "seed_count": len(member_seeds),
                    "mean_decoder_cosine": float(np.mean([pair["decoder_cosine"] for pair in family_pairs])),
                    "mean_activation_correlation": float(np.mean([pair["activation_correlation"] for pair in family_pairs])),
                    "stable_two_of_three": len(member_seeds) >= 2,
                    "claim_boundary": CLAIM_BOUNDARY,
                }
            )
        write_jsonl(args.out_dir / "pairwise_matches.jsonl", pair_rows)
        write_jsonl(args.out_dir / "feature_families.jsonl", family_rows)
        write_jsonl(args.out_dir / "ambiguous_components.jsonl", ambiguous_components)
        write_json(
            args.out_dir / "summary.json",
            {
                "run_id": args.run_id,
                "status": "completed",
                "generated_at_utc": utc_now(),
                "layer": args.layer,
                "family_prefix": args.family_prefix,
                "seeds": seeds,
                "checkpoint_fingerprints": [
                    {"path": str(path), "sha256": _sha256(path)} for path in args.checkpoint
                ],
                "validation_rows": int(rows.shape[0]),
                "validation_group_count": len(validation_groups),
                "split_seed": next(iter(split_seeds)),
                "heldout_groups_shared_across_seeds": True,
                "training_groups_shared_across_seeds": True,
                "checkpoint_step": int(checkpoints[0]["step"]),
                "dictionary_size": int(checkpoints[0]["dictionary_size"]),
                "top_k": int(checkpoints[0]["top_k"]),
                "cosine_threshold": args.cosine_threshold,
                "correlation_threshold": args.correlation_threshold,
                "pairwise_match_count": len(pair_rows),
                "stable_family_count": len(family_rows),
                "ambiguous_component_count": len(ambiguous_components),
                "pair_audits_completed": len(checkpoints) * (len(checkpoints) - 1) // 2,
                "steps_completed": len(checkpoints) * (len(checkpoints) - 1) // 2,
                "chunk_strategy": f"decoder cosine blocks of {args.chunk_size} features",
                "claim_boundary": CLAIM_BOUNDARY,
            },
        )
        append_event(event_path, {"event": "complete", "stable_family_count": len(family_rows)})
        return 0
    except BaseException as exc:
        write_json(
            args.out_dir / "summary.json",
            {
                "run_id": args.run_id,
                "status": "failed",
                "generated_at_utc": utc_now(),
                "error_type": type(exc).__name__,
                "error": str(exc),
                "steps_completed": 0,
                "claim_boundary": "Feature-family matching failed before a stability claim.",
            },
        )
        append_event(event_path, {"event": "failed", "error_type": type(exc).__name__, "error": str(exc)})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
