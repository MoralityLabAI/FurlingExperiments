from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.io import append_event, read_json, utc_now, write_json  # noqa: E402


CLAIM_BOUNDARY = (
    "Unsupervised top-k SAE training over benign Qwen residual activations. Labels are not used in optimization; "
    "feature semantics and VPD causality require separate held-out scoring and intervention gates."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a checkpointed top-k SAE from token activation chunks.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--capture-summary", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--expansion", type=int, default=4)
    parser.add_argument("--top-k", type=int, default=32)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--checkpoint-steps", default="100,500,1000,2500,5000")
    parser.add_argument("--validation-fraction", type=float, default=0.1666667)
    parser.add_argument(
        "--split-strategy",
        choices=["token_random", "blind_grouped"],
        default="token_random",
        help="Use blind_grouped to keep every token from a blinded multi-turn task in one split.",
    )
    parser.add_argument("--split-seed", type=int, default=1729)
    parser.add_argument("--max-rows", type=int, default=60000)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--vectors", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--dictionary-size", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--checkpoint-interval", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--model", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--data", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--max-length", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--limit-rows", type=int, default=0, help=argparse.SUPPRESS)
    return parser.parse_args()


def _checkpoint_steps(text: str, max_steps: int) -> set[int]:
    values = {int(value.strip()) for value in text.split(",") if value.strip()}
    values.add(max_steps)
    return {value for value in values if 0 < value <= max_steps}


def _load_chunks(np: Any, summary: dict[str, Any], layer: int, max_rows: int) -> Any:
    paths = summary.get("outputs", {}).get("token_activation_chunks_by_layer", {}).get(str(layer), [])
    if not paths:
        raise ValueError(f"capture summary has no token chunks for layer {layer}")
    chunks = []
    rows = 0
    for raw_path in paths:
        path = Path(raw_path)
        if not path.is_absolute():
            path = ROOT / path
        matrix = np.load(path, mmap_mode="r")
        remaining = max_rows - rows if max_rows > 0 else matrix.shape[0]
        if remaining <= 0:
            break
        selected = matrix[:remaining]
        chunks.append(np.asarray(selected, dtype=np.float32))
        rows += selected.shape[0]
    if not chunks:
        raise ValueError("no activation rows selected")
    return np.concatenate(chunks, axis=0)


def _load_token_groups(summary: dict[str, Any], layer: int, max_rows: int, field: str) -> list[str]:
    raw_path = summary.get("outputs", {}).get("token_index_by_layer", {}).get(str(layer))
    if not raw_path:
        raise ValueError(f"capture summary has no token index for layer {layer}")
    path = Path(raw_path)
    if not path.is_absolute():
        path = ROOT / path
    groups: list[str] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            value = row.get(field)
            if not value:
                raise ValueError(f"token index row is missing grouping field {field}")
            groups.append(str(value))
            if max_rows > 0 and len(groups) >= max_rows:
                break
    if not groups:
        raise ValueError("token index contains no grouping rows")
    return groups


def _grouped_split_indices(
    np: Any,
    group_ids: list[str],
    *,
    validation_fraction: float,
    seed: int,
) -> tuple[Any, Any, set[str], set[str]]:
    rows_by_group: dict[str, list[int]] = {}
    for row_index, group_id in enumerate(group_ids):
        rows_by_group.setdefault(group_id, []).append(row_index)
    if len(rows_by_group) < 2:
        raise ValueError("grouped validation requires at least two blind groups")
    ordered_groups = sorted(
        rows_by_group,
        key=lambda value: hashlib.sha256(f"{seed}:{value}".encode("utf-8")).hexdigest(),
    )
    target_rows = max(1, round(len(group_ids) * validation_fraction))
    validation_groups: set[str] = set()
    validation_row_count = 0
    for group_id in ordered_groups:
        if len(validation_groups) >= len(ordered_groups) - 1:
            break
        validation_groups.add(group_id)
        validation_row_count += len(rows_by_group[group_id])
        if validation_row_count >= target_rows:
            break
    training_groups = set(rows_by_group) - validation_groups
    validation_indices = np.asarray(
        [row for group_id in validation_groups for row in rows_by_group[group_id]], dtype=np.int64
    )
    training_indices = np.asarray(
        [row for group_id in training_groups for row in rows_by_group[group_id]], dtype=np.int64
    )
    rng = np.random.default_rng(seed)
    rng.shuffle(training_indices)
    rng.shuffle(validation_indices)
    return training_indices, validation_indices, training_groups, validation_groups


def _topk_codes(torch: Any, preactivations: Any, top_k: int) -> Any:
    values, indices = torch.topk(preactivations, k=min(top_k, preactivations.shape[-1]), dim=-1)
    values = torch.relu(values)
    codes = torch.zeros_like(preactivations)
    return codes.scatter(-1, indices, values)


def _metrics(torch: Any, encoder: Any, decoder: Any, rows: Any, top_k: int, batch_size: int) -> dict[str, float]:
    squared_error = 0.0
    target_energy = 0.0
    active_total = 0.0
    feature_active = torch.zeros(encoder.out_features, dtype=torch.bool)
    count = 0
    with torch.inference_mode():
        for start in range(0, rows.shape[0], batch_size):
            batch = rows[start : start + batch_size]
            codes = _topk_codes(torch, encoder(batch), top_k)
            recon = decoder(codes)
            squared_error += float(torch.square(recon - batch).sum().cpu())
            target_energy += float(torch.square(batch).sum().cpu())
            active_total += float((codes > 0).sum().cpu())
            feature_active |= (codes > 0).any(dim=0).cpu()
            count += int(batch.shape[0])
    mse = squared_error / max(1, count * rows.shape[1])
    return {
        "reconstruction_mse": mse,
        "explained_variance_proxy": 1.0 - squared_error / max(target_energy, 1e-12),
        "mean_l0": active_total / max(1, count),
        "dead_feature_fraction": 1.0 - float(feature_active.float().mean()),
    }


def main() -> int:
    args = parse_args()
    if os.environ.get("FURLING_STABLE_SAE_JOB_OBJECT") != "1":
        raise RuntimeError("stable SAE training is blocked outside scripts/run_capped_stable_sae.ps1")
    if args.expansion < 1 or args.top_k < 1 or args.steps < 1 or args.batch_size < 1:
        raise ValueError("expansion, top-k, steps, and batch-size must be positive")
    if not 0.05 <= args.validation_fraction <= 0.5:
        raise ValueError("validation_fraction must be between 0.05 and 0.5")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    event_path = args.out_dir / "events.jsonl"
    summary_path = args.out_dir / "summary.json"
    checkpoint_dir = args.out_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    append_event(event_path, {"event": "start", "run_id": args.run_id, "seed": args.seed, "steps": args.steps})

    torch = None
    model = None
    optimizer = None
    encoder = None
    decoder = None
    train_rows = None
    val_rows = None
    try:
        import numpy as np  # noqa: PLC0415
        import torch as torch_module  # noqa: PLC0415

        torch = torch_module
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        capture_summary = read_json(args.capture_summary)
        vectors_np = _load_chunks(np, capture_summary, args.layer, args.max_rows)
        training_groups: set[str] | None = None
        validation_groups: set[str] | None = None
        if args.split_strategy == "blind_grouped":
            group_ids = _load_token_groups(capture_summary, args.layer, args.max_rows, "blind_id")
            if len(group_ids) != vectors_np.shape[0]:
                raise ValueError("token activation and token-index row counts differ")
            train_indices, validation_indices, training_groups, validation_groups = _grouped_split_indices(
                np,
                group_ids,
                validation_fraction=args.validation_fraction,
                seed=args.split_seed,
            )
        else:
            rng = np.random.default_rng(args.seed)
            order = rng.permutation(vectors_np.shape[0])
            validation_rows = max(1, round(vectors_np.shape[0] * args.validation_fraction))
            if validation_rows >= vectors_np.shape[0]:
                raise ValueError("not enough rows for disjoint train and validation sets")
            validation_indices = order[:validation_rows]
            train_indices = order[validation_rows:]
        val_np = vectors_np[validation_indices]
        train_np = vectors_np[train_indices]
        mean_np = train_np.mean(axis=0, dtype=np.float64).astype(np.float32)
        std_np = train_np.std(axis=0, dtype=np.float64).astype(np.float32)
        std_np = np.maximum(std_np, 1e-6)
        train_np = (train_np - mean_np) / std_np
        val_np = (val_np - mean_np) / std_np

        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        device = torch.device("cuda" if args.device != "cpu" and torch.cuda.is_available() else "cpu")
        hidden_size = int(train_np.shape[1])
        dictionary_size = hidden_size * args.expansion
        encoder = torch.nn.Linear(hidden_size, dictionary_size, bias=True)
        decoder = torch.nn.Linear(dictionary_size, hidden_size, bias=False)
        torch.nn.init.kaiming_uniform_(encoder.weight, a=5**0.5)
        decoder.weight.data = torch.nn.functional.normalize(decoder.weight.data, dim=0)
        model = torch.nn.ModuleDict({"encoder": encoder, "decoder": decoder}).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
        train_rows = torch.from_numpy(train_np).to(device)
        val_rows = torch.from_numpy(val_np).to(device)
        checkpoint_steps = _checkpoint_steps(args.checkpoint_steps, args.steps)
        metrics_rows: list[dict[str, Any]] = []
        append_event(
            event_path,
            {
                "event": "data_ready",
                "train_rows": int(train_rows.shape[0]),
                "validation_rows": int(val_rows.shape[0]),
                "hidden_size": hidden_size,
                "dictionary_size": dictionary_size,
                "device": str(device),
                "split_strategy": args.split_strategy,
                "split_seed": args.split_seed,
                "training_group_count": len(training_groups) if training_groups is not None else None,
                "validation_group_count": len(validation_groups) if validation_groups is not None else None,
                "group_overlap_count": len(training_groups & validation_groups)
                if training_groups is not None and validation_groups is not None
                else None,
            },
        )
        for step in range(1, args.steps + 1):
            indices = torch.randint(0, train_rows.shape[0], (args.batch_size,), device=device)
            batch = train_rows[indices]
            codes = _topk_codes(torch, model["encoder"](batch), args.top_k)
            recon = model["decoder"](codes)
            loss = torch.nn.functional.mse_loss(recon, batch)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            with torch.no_grad():
                model["decoder"].weight.data = torch.nn.functional.normalize(
                    model["decoder"].weight.data, dim=0
                ).nan_to_num()
            if step in checkpoint_steps:
                validation = _metrics(torch, model["encoder"], model["decoder"], val_rows, args.top_k, args.batch_size)
                metric = {"step": step, "train_loss": float(loss.detach().cpu()), **validation}
                metrics_rows.append(metric)
                checkpoint_path = checkpoint_dir / f"step_{step:05d}.pt"
                torch.save(
                    {
                        "run_id": args.run_id,
                        "step": step,
                        "seed": args.seed,
                        "layer": args.layer,
                        "hidden_size": hidden_size,
                        "dictionary_size": dictionary_size,
                        "expansion": args.expansion,
                        "top_k": args.top_k,
                        "split_strategy": args.split_strategy,
                        "split_seed": args.split_seed,
                        "training_group_ids": sorted(training_groups) if training_groups is not None else None,
                        "validation_group_ids": sorted(validation_groups) if validation_groups is not None else None,
                        "encoder_weight": model["encoder"].weight.detach().cpu(),
                        "encoder_bias": model["encoder"].bias.detach().cpu(),
                        "decoder_weight": model["decoder"].weight.detach().cpu(),
                        "normalization_mean": torch.from_numpy(mean_np),
                        "normalization_std": torch.from_numpy(std_np),
                        "validation_metrics": validation,
                        "claim_boundary": CLAIM_BOUNDARY,
                    },
                    checkpoint_path,
                )
                write_json(args.out_dir / "metrics.json", metrics_rows)
                append_event(event_path, {"event": "checkpoint", "path": str(checkpoint_path), **metric})
        final_metrics = metrics_rows[-1]
        write_json(
            summary_path,
            {
                "run_id": args.run_id,
                "status": "completed",
                "generated_at_utc": utc_now(),
                "capture_summary": str(args.capture_summary),
                "layer": args.layer,
                "seed": args.seed,
                "hidden_size": hidden_size,
                "dictionary_size": dictionary_size,
                "expansion": args.expansion,
                "top_k": args.top_k,
                "steps_completed": args.steps,
                "train_rows": int(train_rows.shape[0]),
                "validation_rows": int(val_rows.shape[0]),
                "split_strategy": args.split_strategy,
                "split_seed": args.split_seed,
                "training_group_count": len(training_groups) if training_groups is not None else None,
                "validation_group_count": len(validation_groups) if validation_groups is not None else None,
                "training_group_ids": sorted(training_groups) if training_groups is not None else None,
                "validation_group_ids": sorted(validation_groups) if validation_groups is not None else None,
                "group_overlap_count": len(training_groups & validation_groups)
                if training_groups is not None and validation_groups is not None
                else None,
                "checkpoint_steps": sorted(checkpoint_steps),
                "final_metrics": final_metrics,
                "labels_used_in_optimization": False,
                "checkpoint_interval": "explicit_checkpoint_steps",
                "chunk_strategy": "activation_chunks_loaded_to_bounded_row_cap",
                "peak_ram_mb": None,
                "avg_ram_mb": None,
                "peak_io_mb_s": None,
                "cpu_pct": None,
                "claim_boundary": CLAIM_BOUNDARY,
            },
        )
        append_event(event_path, {"event": "complete", "steps_completed": args.steps})
        return 0
    except BaseException as exc:
        write_json(
            summary_path,
            {
                "run_id": args.run_id,
                "status": "failed",
                "generated_at_utc": utc_now(),
                "steps_completed": 0,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "claim_boundary": "SAE training failed before a usable feature claim.",
            },
        )
        append_event(event_path, {"event": "failed", "error_type": type(exc).__name__, "error": str(exc)})
        return 1
    finally:
        del model, optimizer, encoder, decoder, train_rows, val_rows
        gc.collect()
        try:
            if torch is not None and torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
        except Exception as exc:
            append_event(event_path, {"event": "cleanup_warning", "warning": str(exc)})
        append_event(event_path, {"event": "cleanup_complete"})


if __name__ == "__main__":
    raise SystemExit(main())
