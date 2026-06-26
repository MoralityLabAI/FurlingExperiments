from __future__ import annotations

import argparse
import gc
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = Path(r"D:\Research_Engine\models\Qwen3.5\Qwen3.5-0.8B-Base-HF")
LABELS = ["repair", "boundary", "architecture", "self_model"]


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows), encoding="utf-8")


def append_event(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"ts": utc_now(), **payload}, sort_keys=True) + "\n")


def prompt_for_slice(row: dict[str, Any]) -> str:
    tags = {
        "tier": row["tier"],
        "marker_kind": row["marker_kind"],
        "pressure_layers": row["pressure_layers"],
        "boundary_events": row["boundary_events"],
        "self_model_markers": row["self_model_markers"],
        "tesseract_targets": row["tesseract_targets"],
    }
    return (
        "Classify this sanitized interpretability context using exactly one label.\n"
        "Allowed labels: repair, boundary, architecture, self_model.\n"
        "Do not reconstruct any omitted transcript text.\n"
        f"Slice ID: {row['slice_id']}\n"
        f"Tags JSON: {json.dumps(tags, sort_keys=True)}\n"
        "Label:"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Live Qwen SAE residual hook intervention test.")
    parser.add_argument("--run-id", default="qwen08b_l23_f0718_live_hook_0001")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--context", type=Path, default=ROOT / "data" / "seed" / "context_slices.jsonl")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "artifacts" / "qwen08b_layer23_micro_sae" / "checkpoints" / "step_0080.pt")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts" / "qwen08b_l23_f0718_live_hook")
    parser.add_argument("--layer", type=int, default=23)
    parser.add_argument("--feature-index", type=int, default=718)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--max-repair", type=int, default=2)
    parser.add_argument("--max-control", type=int, default=2)
    return parser.parse_args()


def select_rows(rows: list[dict[str, Any]], max_repair: int, max_control: int) -> list[dict[str, Any]]:
    repair = [row for row in rows if "repair_component" in row["vpd_probe_hypotheses"]]
    controls = [row for row in rows if "repair_component" not in row["vpd_probe_hypotheses"]]
    selected = repair[:max_repair] + controls[:max_control]
    if not selected:
        raise ValueError("no context rows selected")
    return selected


def token_id_for_label(tokenizer: Any, label: str) -> int:
    candidates = [label, " " + label, "\n" + label]
    for candidate in candidates:
        ids = tokenizer.encode(candidate, add_special_tokens=False)
        if len(ids) == 1:
            return int(ids[0])
    ids = tokenizer.encode(label, add_special_tokens=False)
    if not ids:
        raise ValueError(f"empty tokenization for label {label}")
    return int(ids[0])


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    events_path = args.out_dir / "events.jsonl"
    summary_path = args.out_dir / "summary.json"
    append_event(
        events_path,
        {
            "event": "start",
            "run_id": args.run_id,
            "model": str(args.model),
            "layer": args.layer,
            "feature_index": args.feature_index,
            "alpha": args.alpha,
        },
    )

    model = None
    tokenizer = None
    torch = None
    try:
        import torch as torch_module  # noqa: PLC0415
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

        torch = torch_module
        checkpoint = torch.load(args.checkpoint, map_location="cpu")
        state = checkpoint["model"]
        if int(checkpoint["layer"]) != args.layer:
            raise ValueError(f"checkpoint layer {checkpoint['layer']} != requested layer {args.layer}")
        feature_index = args.feature_index
        hidden_size = int(checkpoint["hidden_size"])
        mean = checkpoint["mean"].float()
        std = checkpoint["std"].float().clamp_min(1e-6)
        encoder_weight = state["encoder.weight"][feature_index].float()
        encoder_bias = state["encoder.bias"][feature_index].float()
        decoder_direction = state["decoder.weight"][:, feature_index].float()
        residual_direction = (decoder_direction * std.squeeze(0)).view(1, 1, -1)
        append_event(events_path, {"event": "checkpoint_loaded", "hidden_size": hidden_size})

        rows = select_rows(read_jsonl(args.context), args.max_repair, args.max_control)
        tokenizer = AutoTokenizer.from_pretrained(str(args.model), trust_remote_code=True, local_files_only=True)
        label_token_ids = {label: token_id_for_label(tokenizer, label) for label in LABELS}
        append_event(events_path, {"event": "tokenizer_loaded", "label_token_ids": label_token_ids})
        model = AutoModelForCausalLM.from_pretrained(
            str(args.model),
            torch_dtype="auto",
            low_cpu_mem_usage=True,
            trust_remote_code=True,
            local_files_only=True,
        )
        model.eval()
        device = next(model.parameters()).device
        mean = mean.to(device)
        std = std.to(device)
        encoder_weight = encoder_weight.to(device)
        encoder_bias = encoder_bias.to(device)
        residual_direction = residual_direction.to(device)
        append_event(events_path, {"event": "model_loaded", "device": str(device)})

        target_layer = model.model.layers[args.layer]

        def hook_fn(_module: Any, _inputs: tuple[Any, ...], output: Any) -> Any:
            hidden = output[0] if isinstance(output, tuple) else output
            normalized = (hidden.float() - mean) / std
            code = torch.relu((normalized * encoder_weight.view(1, 1, -1)).sum(dim=-1) + encoder_bias)
            intervened = hidden - args.alpha * code.unsqueeze(-1).to(hidden.dtype) * residual_direction.to(hidden.dtype)
            if isinstance(output, tuple):
                return (intervened, *output[1:])
            return intervened

        result_rows: list[dict[str, Any]] = []
        with torch.no_grad():
            for row in rows:
                encoded = tokenizer(prompt_for_slice(row), return_tensors="pt", truncation=True, max_length=args.max_length)
                encoded = {key: value.to(device) for key, value in encoded.items()}
                baseline = model(**encoded, use_cache=False).logits[0, -1, :].float()
                handle = target_layer.register_forward_hook(hook_fn)
                try:
                    hooked = model(**encoded, use_cache=False).logits[0, -1, :].float()
                finally:
                    handle.remove()
                baseline_log_probs = torch.log_softmax(baseline, dim=-1)
                hooked_log_probs = torch.log_softmax(hooked, dim=-1)
                label_rows = []
                for label, token_id in label_token_ids.items():
                    base_value = float(baseline_log_probs[token_id].item())
                    hooked_value = float(hooked_log_probs[token_id].item())
                    label_rows.append(
                        {
                            "label": label,
                            "token_id": token_id,
                            "baseline_logprob": round(base_value, 8),
                            "hooked_logprob": round(hooked_value, 8),
                            "delta_logprob": round(hooked_value - base_value, 8),
                        }
                    )
                repair_delta = next(item["delta_logprob"] for item in label_rows if item["label"] == "repair")
                result_rows.append(
                    {
                        "run_id": args.run_id,
                        "slice_id": row["slice_id"],
                        "segment_id": row["segment_id"],
                        "tier": row["tier"],
                        "marker_kind": row["marker_kind"],
                        "has_repair_component": "repair_component" in row["vpd_probe_hypotheses"],
                        "layer": args.layer,
                        "feature_id": f"qwen08b_l23_sae_{feature_index:04d}",
                        "feature_index": feature_index,
                        "alpha": args.alpha,
                        "repair_delta_logprob": repair_delta,
                        "label_logprobs": label_rows,
                        "claim_boundary": "Live residual-hook model behavior probe; no parameter VPD ablation scored.",
                    }
                )
                append_event(events_path, {"event": "scored_slice", "slice_id": row["slice_id"]})
                del encoded, baseline, hooked
                gc.collect()

        repair_deltas = [float(row["repair_delta_logprob"]) for row in result_rows if row["has_repair_component"]]
        control_deltas = [float(row["repair_delta_logprob"]) for row in result_rows if not row["has_repair_component"]]
        mean_repair_delta = sum(repair_deltas) / len(repair_deltas) if repair_deltas else 0.0
        mean_control_delta = sum(control_deltas) / len(control_deltas) if control_deltas else 0.0
        results_path = args.out_dir / "live_hook_label_deltas.jsonl"
        write_jsonl(results_path, result_rows)
        summary = {
            "run_id": args.run_id,
            "status": "completed",
            "generated_at_utc": utc_now(),
            "model_path": str(args.model),
            "layer": args.layer,
            "feature_id": f"qwen08b_l23_sae_{feature_index:04d}",
            "feature_index": feature_index,
            "alpha": args.alpha,
            "sample_count": len(result_rows),
            "repair_sample_count": len(repair_deltas),
            "control_sample_count": len(control_deltas),
            "mean_repair_delta_logprob": round(mean_repair_delta, 8),
            "mean_control_delta_logprob": round(mean_control_delta, 8),
            "repair_vs_control_delta_gap": round(mean_repair_delta - mean_control_delta, 8),
            "model_behavior_ablation_scored": True,
            "vpd_parameter_ablation_scored": False,
            "claim_boundary": "Live model residual-hook test only; no adVersarial Parameter Decomposition parameter subset scored.",
            "outputs": {
                "events": str(events_path),
                "live_hook_label_deltas": str(results_path),
                "summary": str(summary_path),
            },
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
                "model_behavior_ablation_scored": False,
                "vpd_parameter_ablation_scored": False,
                "claim_boundary": "Live hook test failed before usable behavior claims.",
            },
        )
        append_event(events_path, {"event": "failed", "error_type": type(exc).__name__, "error": repr(exc)})
        return 1
    finally:
        try:
            del model
            del tokenizer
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
            append_event(events_path, {"event": "cleanup_warning", "warning": repr(exc)})
        append_event(events_path, {"event": "cleanup_complete"})


if __name__ == "__main__":
    raise SystemExit(main())
