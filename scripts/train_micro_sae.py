from __future__ import annotations

import argparse
import gc
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"ts": utc_now(), **payload}, sort_keys=True) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a small capped SAE on saved activation vectors.")
    parser.add_argument("--run-id", default="qwen08b_layer23_micro_sae_0001")
    parser.add_argument("--vectors", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts" / "qwen08b_layer23_micro_sae")
    parser.add_argument("--layer", type=int, default=23)
    parser.add_argument("--dictionary-size", type=int, default=2048)
    parser.add_argument("--steps", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--l1-coeff", type=float, default=1e-3)
    parser.add_argument("--checkpoint-interval", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1729)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    events_path = args.out_dir / "events.jsonl"
    metrics_path = args.out_dir / "metrics.jsonl"
    summary_path = args.out_dir / "summary.json"
    checkpoint_dir = args.out_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    append_jsonl(
        events_path,
        {
            "event": "start",
            "run_id": args.run_id,
            "vectors": str(args.vectors),
            "layer": args.layer,
            "dictionary_size": args.dictionary_size,
            "steps": args.steps,
            "batch_size": args.batch_size,
            "checkpoint_interval": args.checkpoint_interval,
        },
    )

    torch = None
    model = None
    try:
        import numpy as np  # noqa: PLC0415
        import torch as torch_module  # noqa: PLC0415

        torch = torch_module
        torch.manual_seed(args.seed)
        vectors_np = np.load(args.vectors).astype("float32", copy=False)
        if vectors_np.ndim != 2:
            raise ValueError(f"expected 2D activation matrix, got shape={vectors_np.shape}")
        observed_rows, hidden_size = vectors_np.shape
        if observed_rows < args.batch_size:
            raise ValueError(f"not enough vectors for batch_size={args.batch_size}: observed_rows={observed_rows}")

        data = torch.from_numpy(vectors_np)
        mean = data.mean(dim=0, keepdim=True)
        std = data.std(dim=0, keepdim=True).clamp_min(1e-6)
        normalized = (data - mean) / std

        encoder = torch.nn.Linear(hidden_size, args.dictionary_size, bias=True)
        decoder = torch.nn.Linear(args.dictionary_size, hidden_size, bias=False)
        torch.nn.init.kaiming_uniform_(encoder.weight, a=5**0.5)
        decoder.weight.data = torch.nn.functional.normalize(decoder.weight.data, dim=0)
        model = torch.nn.ModuleDict({"encoder": encoder, "decoder": decoder})
        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

        checkpoint_paths: list[str] = []
        best_loss = float("inf")
        for step in range(1, args.steps + 1):
            indices = torch.randint(0, observed_rows, (args.batch_size,))
            batch = normalized[indices]
            codes = torch.relu(encoder(batch))
            recon = decoder(codes)
            recon_loss = torch.nn.functional.mse_loss(recon, batch)
            sparsity_loss = codes.abs().mean()
            loss = recon_loss + args.l1_coeff * sparsity_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                decoder.weight.data = torch.nn.functional.normalize(decoder.weight.data, dim=0).nan_to_num()

            best_loss = min(best_loss, float(loss.item()))
            if step == 1 or step % args.checkpoint_interval == 0 or step == args.steps:
                metric = {
                    "event": "metric",
                    "step": step,
                    "loss": round(float(loss.item()), 8),
                    "recon_loss": round(float(recon_loss.item()), 8),
                    "sparsity_loss": round(float(sparsity_loss.item()), 8),
                    "active_fraction": round(float((codes > 0).float().mean().item()), 8),
                }
                append_jsonl(metrics_path, metric)
                checkpoint_path = checkpoint_dir / f"step_{step:04d}.pt"
                torch.save(
                    {
                        "run_id": args.run_id,
                        "step": step,
                        "layer": args.layer,
                        "hidden_size": hidden_size,
                        "dictionary_size": args.dictionary_size,
                        "model": model.state_dict(),
                        "mean": mean,
                        "std": std,
                    },
                    checkpoint_path,
                )
                checkpoint_paths.append(str(checkpoint_path))
                append_jsonl(events_path, {"event": "checkpoint", "step": step, "path": str(checkpoint_path)})

        summary = {
            "run_id": args.run_id,
            "status": "completed",
            "generated_at_utc": utc_now(),
            "layer": args.layer,
            "input_vectors": str(args.vectors),
            "observed_rows": int(observed_rows),
            "hidden_size": int(hidden_size),
            "dictionary_size": args.dictionary_size,
            "steps_completed": args.steps,
            "batch_size": args.batch_size,
            "checkpoint_interval": args.checkpoint_interval,
            "checkpoints": checkpoint_paths,
            "best_loss": round(best_loss, 8),
            "sae_trained": True,
            "vpd_ablation_scored": False,
            "claim_boundary": "Micro-SAE trained on saved Qwen residual vectors; no causal VPD ablation scored.",
        }
        write_json(summary_path, summary)
        append_jsonl(events_path, {"event": "complete", "summary": str(summary_path)})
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
                "sae_trained": False,
                "vpd_ablation_scored": False,
                "claim_boundary": "SAE run failed before usable dictionary claims.",
            },
        )
        append_jsonl(events_path, {"event": "failed", "error_type": type(exc).__name__, "error": repr(exc)})
        return 1
    finally:
        try:
            del model
        except Exception:
            pass
        gc.collect()
        try:
            if torch is not None and torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                if hasattr(torch.cuda, "ipc_collect"):
                    torch.cuda.ipc_collect()
        except Exception as exc:  # pragma: no cover
            append_jsonl(events_path, {"event": "cleanup_warning", "warning": repr(exc)})
        append_jsonl(events_path, {"event": "cleanup_complete"})


if __name__ == "__main__":
    raise SystemExit(main())
