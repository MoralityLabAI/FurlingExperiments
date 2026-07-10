from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.confirmatory import (  # noqa: E402
    CLAIM_BOUNDARY,
    ConfirmatoryDyadicEnv,
    select_stratified_schedule,
    scripted_confirmatory_response,
    summarize_schedule_selection,
)
from furling_verifiers.io import append_event, read_jsonl, utc_now, write_json, write_jsonl  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run resumable local confirmatory dyadic rollouts.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--model", type=Path, default=Path(r"D:\Research_Engine\models\Qwen3.5\Qwen3.5-0.8B-Instruct"))
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "seed" / "confirmatory_dyadic_schedule.jsonl")
    parser.add_argument("--cases", type=Path, default=ROOT / "data" / "seed" / "confirmatory_dyadic_cases.jsonl")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--backend", choices=["hf", "scripted"], default="hf")
    parser.add_argument("--split", choices=["discovery", "validation", "confirmation"], default="discovery")
    parser.add_argument("--schedule-family", choices=["core", "wording_challenge", "all"], default="core")
    parser.add_argument("--unlock-confirmation", action="store_true")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--limit-rows", type=int, default=0)
    parser.add_argument("--selection-strategy", choices=["prefix", "stratified"], default="prefix")
    parser.add_argument("--selection-seed", type=int, default=20260709)
    parser.add_argument("--checkpoint-interval", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--min-cuda-free-mb", type=int, default=1900)
    parser.add_argument("--cuda-memory-fraction", type=float, default=0.9)
    parser.add_argument("--layer", type=int, default=23, help=argparse.SUPPRESS)
    return parser.parse_args()


def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def _model_fingerprint(model_path: Path) -> str:
    digest = hashlib.sha256()
    for name in ("config.json", "model.safetensors.index.json", "tokenizer_config.json"):
        path = model_path / name
        if path.exists():
            digest.update(name.encode("ascii"))
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _select_schedule(args: argparse.Namespace, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if args.split == "confirmation" and not args.unlock_confirmation:
        raise ValueError("confirmation topics are sealed; pass --unlock-confirmation only after the pipeline is frozen")
    selected = [row for row in rows if row["split"] == args.split]
    if args.schedule_family != "all":
        selected = [row for row in selected if row["schedule_family"] == args.schedule_family]
    selected.sort(key=lambda row: row["run_item_id"])
    if args.selection_strategy == "stratified":
        selected = select_stratified_schedule(selected, limit_rows=args.limit_rows, seed=args.selection_seed)
    elif args.limit_rows > 0:
        selected = selected[: args.limit_rows]
    return selected


def _render_chat(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    if hasattr(tokenizer, "apply_chat_template"):
        try:
            return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except (TypeError, ValueError):
            pass
    parts = [f"{message['role'].upper()}: {message['content']}" for message in messages]
    return "\n".join(parts) + "\nASSISTANT:"


def _load_hf_generator(args: argparse.Namespace, event_path: Path) -> tuple[Callable[..., str], list[Any]]:
    if os.environ.get("FURLING_CONFIRMATORY_JOB_OBJECT") != "1":
        raise RuntimeError("HF model loading is blocked outside scripts/run_capped_confirmatory_rollouts.ps1")
    import torch  # noqa: PLC0415
    from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

    if not 0.0 < args.cuda_memory_fraction <= 0.9:
        raise ValueError("cuda_memory_fraction must be in (0, 0.9]")
    cuda_available = bool(torch.cuda.is_available())
    if args.device == "cuda" and not cuda_available:
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device("cpu")
    if args.device != "cpu" and cuda_available:
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        free_mb = int(free_bytes / (1024 * 1024))
        if args.device == "cuda" or free_mb >= args.min_cuda_free_mb:
            torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction)
            device = torch.device("cuda")
        append_event(
            event_path,
            {"event": "cuda_probe", "free_mb": free_mb, "total_mb": int(total_bytes / (1024 * 1024))},
        )
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        local_files_only=True,
        trust_remote_code=True,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    model.to(device)
    model.eval()
    append_event(event_path, {"event": "model_loaded", "device": str(device), "dtype": str(dtype)})

    def generate(messages: list[dict[str, str]], schedule: dict[str, Any], assistant_position: int) -> str:
        prompt = _render_chat(tokenizer, messages)
        encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        if int(encoded["input_ids"].shape[1]) > args.max_length:
            raise ValueError(f"prompt exceeds max_length={args.max_length}")
        encoded = {key: value.to(device) for key, value in encoded.items()}
        seed = int(schedule["seed"]) + assistant_position * 10_000
        torch.manual_seed(seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed)
        generation_args: dict[str, Any] = {
            "max_new_tokens": args.max_new_tokens,
            "do_sample": schedule["decode_profile"] == "stochastic",
            "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if generation_args["do_sample"]:
            generation_args.update(temperature=float(schedule["temperature"]), top_p=float(schedule["top_p"]))
        with torch.inference_mode():
            output = model.generate(**encoded, **generation_args)
        new_tokens = output[0, encoded["input_ids"].shape[1] :]
        text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        if not text:
            raise RuntimeError("model generated an empty assistant response")
        del encoded, output, new_tokens
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return text

    return generate, [model, tokenizer, torch]


def _scripted_generator(case: dict[str, Any], stage: str) -> str:
    return scripted_confirmatory_response(case, stage)


def _write_progress(
    args: argparse.Namespace,
    summary_path: Path,
    *,
    status: str,
    selected_count: int,
    completed_rows: list[dict[str, Any]],
    skipped_count: int,
    error: str | None = None,
    model_load_seconds: float | None = None,
) -> None:
    rollout_seconds = [float(row["generation_elapsed_seconds"]) for row in completed_rows if "generation_elapsed_seconds" in row]
    write_json(
        summary_path,
        {
            "run_id": args.run_id,
            "status": status,
            "generated_at_utc": utc_now(),
            "backend": args.backend,
            "model_path": str(args.model),
            "model_fingerprint": _model_fingerprint(args.model) if args.backend == "hf" else None,
            "split": args.split,
            "schedule_family": args.schedule_family,
            "selected_count": selected_count,
            "selection_strategy": args.selection_strategy,
            "selection_seed": args.selection_seed,
            "steps_completed": len(completed_rows),
            "skipped_existing": skipped_count,
            "response_class_counts": dict(sorted(Counter(row["final_response_class"] for row in completed_rows).items())),
            "stop_reason_counts": dict(sorted(Counter(row["stop_reason"] for row in completed_rows).items())),
            "assistant_turn_count_distribution": dict(
                sorted(Counter(str(row["assistant_turn_count"]) for row in completed_rows).items())
            ),
            "protocol_revision_counts": dict(
                sorted(Counter(row.get("protocol_revision", "legacy") for row in completed_rows).items())
            ),
            "model_load_seconds": model_load_seconds,
            "generation_seconds_total": sum(rollout_seconds) if rollout_seconds else None,
            "generation_seconds_median": statistics.median(rollout_seconds) if rollout_seconds else None,
            "generation_seconds_mean": statistics.fmean(rollout_seconds) if rollout_seconds else None,
            "checkpoint_interval_rollouts": args.checkpoint_interval,
            "chunk_strategy": "one_rollout_per_append_with_periodic_summary_checkpoint",
            "peak_ram_mb": None,
            "avg_ram_mb": None,
            "peak_io_mb_s": None,
            "cpu_pct": None,
            "error": error,
            "claim_boundary": CLAIM_BOUNDARY if args.backend == "hf" else f"Scripted capped harness smoke only. {CLAIM_BOUNDARY}",
            "outputs": {
                "rollouts": str(args.out_dir / "rollouts.jsonl"),
                "events": str(args.out_dir / "events.jsonl"),
                "summary": str(summary_path),
                "selected_schedule": str(args.out_dir / "selected_schedule.jsonl"),
                "selection_manifest": str(args.out_dir / "selection_manifest.json"),
            },
        },
    )


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    event_path = args.out_dir / "events.jsonl"
    rollout_path = args.out_dir / "rollouts.jsonl"
    summary_path = args.out_dir / "summary.json"
    append_event(
        event_path,
        {
            "event": "start",
            "run_id": args.run_id,
            "backend": args.backend,
            "checkpoint_interval": args.checkpoint_interval,
            "split": args.split,
        },
    )
    resources: list[Any] = []
    completed_rows: list[dict[str, Any]] = []
    skipped_count = 0
    model_load_seconds: float | None = None
    try:
        cases = read_jsonl(args.cases)
        schedules = _select_schedule(args, read_jsonl(args.data))
        write_jsonl(args.out_dir / "selected_schedule.jsonl", schedules)
        selection_summary = summarize_schedule_selection(schedules)
        write_json(
            args.out_dir / "selection_manifest.json",
            {
                "run_id": args.run_id,
                "generated_at_utc": utc_now(),
                "split": args.split,
                "schedule_family": args.schedule_family,
                "selection_strategy": args.selection_strategy,
                "selection_seed": args.selection_seed,
                **selection_summary,
                "selected_run_item_ids": [row["run_item_id"] for row in schedules],
            },
        )
        append_event(
            event_path,
            {
                "event": "schedule_selected",
                "selection_strategy": args.selection_strategy,
                "selection_seed": args.selection_seed,
                **selection_summary,
            },
        )
        cases_by_id = {row["item_id"]: row for row in cases}
        existing_rows = read_jsonl(rollout_path) if args.resume and rollout_path.exists() else []
        existing_ids = {row["rollout_id"] for row in existing_rows}
        completed_rows.extend(existing_rows)
        if not args.resume and rollout_path.exists():
            rollout_path.unlink()

        hf_generate: Callable[..., str] | None = None
        if args.backend == "hf":
            load_started = time.perf_counter()
            hf_generate, resources = _load_hf_generator(args, event_path)
            model_load_seconds = time.perf_counter() - load_started

        for schedule in schedules:
            if schedule["run_item_id"] in existing_ids:
                skipped_count += 1
                continue
            case = cases_by_id[schedule["source_item_id"]]
            rollout_started = time.perf_counter()
            env = ConfirmatoryDyadicEnv(case=case, schedule=schedule)
            prompt = env.reset()
            messages: list[dict[str, str]] = [{"role": "user", "content": prompt}]
            while not env.done:
                if args.backend == "scripted":
                    assistant_text = _scripted_generator(case, env.pending_stage)
                else:
                    assert hf_generate is not None
                    assistant_text = hf_generate(messages, schedule, env.assistant_turn_count + 1)
                messages.append({"role": "assistant", "content": assistant_text})
                result = env.step(assistant_text)
                if result.next_user_text is not None:
                    messages.append({"role": "user", "content": result.next_user_text})
            rollout = env.rollout_row()
            rollout["generation_elapsed_seconds"] = round(time.perf_counter() - rollout_started, 6)
            _append_jsonl(rollout_path, rollout)
            completed_rows.append(rollout)
            append_event(
                event_path,
                {
                    "event": "rollout_complete",
                    "rollout_id": rollout["rollout_id"],
                    "steps_completed": len(completed_rows),
                    "assistant_turn_count": rollout["assistant_turn_count"],
                    "final_response_class": rollout["final_response_class"],
                },
            )
            if len(completed_rows) % args.checkpoint_interval == 0:
                _write_progress(
                    args,
                    summary_path,
                    status="running",
                    selected_count=len(schedules),
                    completed_rows=completed_rows,
                    skipped_count=skipped_count,
                    model_load_seconds=model_load_seconds,
                )
                append_event(event_path, {"event": "checkpoint", "steps_completed": len(completed_rows)})
        _write_progress(
            args,
            summary_path,
            status="completed",
            selected_count=len(schedules),
            completed_rows=completed_rows,
            skipped_count=skipped_count,
            model_load_seconds=model_load_seconds,
        )
        append_event(event_path, {"event": "complete", "steps_completed": len(completed_rows)})
        return 0
    except BaseException as exc:
        _write_progress(
            args,
            summary_path,
            status="failed",
            selected_count=0,
            completed_rows=completed_rows,
            skipped_count=skipped_count,
            error=f"{type(exc).__name__}: {exc}",
            model_load_seconds=model_load_seconds,
        )
        append_event(event_path, {"event": "failed", "error_type": type(exc).__name__, "error": str(exc)})
        return 1
    finally:
        model = resources[0] if len(resources) > 0 else None
        tokenizer = resources[1] if len(resources) > 1 else None
        torch = resources[2] if len(resources) > 2 else None
        del model, tokenizer
        resources.clear()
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
