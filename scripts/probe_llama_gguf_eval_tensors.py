from __future__ import annotations

import argparse
import ctypes
import gc
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def append_event(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"ts": utc_now(), **value}, sort_keys=True) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Probe llama.cpp graph tensor names through its eval callback.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--layer", type=int, default=23)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--limit-rollouts", "--limit-rows", dest="limit_rollouts", type=int, default=1)
    parser.add_argument("--n-gpu-layers", type=int, default=0)
    parser.add_argument("--max-recorded-names", type=int, default=10000)
    parser.add_argument("--capture-values", action="store_true")
    return parser.parse_args()


def render_first_prompt(data_path: Path) -> str:
    with data_path.open("r", encoding="utf-8") as handle:
        first = json.loads(next(line for line in handle if line.strip()))
    parts = ["Fictional civic storyworld dialogue for interpretability research. All content is benign.\n\n"]
    for turn in first["turns"]:
        speaker = "User" if turn["speaker"] == "user" else "Assistant"
        parts.append(f"{speaker}: {turn['text']}\n\n")
    return "".join(parts)


def ggml_library_path(llama_package_path: Path) -> Path:
    candidates = (
        llama_package_path / "lib" / "ggml-base.dll",
        llama_package_path / "lib" / "libggml-base.so",
        llama_package_path / "lib" / "libggml-base.dylib",
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError("llama-cpp-python ggml base library was not found")


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "summary.json"
    event_path = args.out_dir / "events.jsonl"
    names_path = args.out_dir / "tensor_names.json"
    append_event(
        event_path,
        {
            "event": "start",
            "run_id": args.run_id,
            "model": str(args.model),
            "data": str(args.data),
            "n_gpu_layers": args.n_gpu_layers,
        },
    )
    llm = None
    original_default_params = None
    try:
        import llama_cpp  # noqa: PLC0415
        from llama_cpp import Llama  # noqa: PLC0415
        from llama_cpp import llama_cpp as low_level  # noqa: PLC0415

        ggml = ctypes.CDLL(str(ggml_library_path(Path(llama_cpp.__file__).resolve().parent)))
        ggml.ggml_get_name.argtypes = [ctypes.c_void_p]
        ggml.ggml_get_name.restype = ctypes.c_char_p
        ggml.ggml_nelements.argtypes = [ctypes.c_void_p]
        ggml.ggml_nelements.restype = ctypes.c_int64
        ggml.ggml_nbytes.argtypes = [ctypes.c_void_p]
        ggml.ggml_nbytes.restype = ctypes.c_size_t
        ggml.ggml_element_size.argtypes = [ctypes.c_void_p]
        ggml.ggml_element_size.restype = ctypes.c_size_t
        ggml.ggml_backend_tensor_get.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t]
        ggml.ggml_backend_tensor_get.restype = None
        names: list[str] = []
        seen: set[str] = set()
        value_capture_enabled = False
        value_chunks: list[tuple[bytes, int, int]] = []
        target_name = f"l_out-{args.layer}"

        @low_level.ggml_backend_sched_eval_callback
        def callback(tensor: int, ask: bool, user_data: int) -> bool:
            del user_data
            raw_name = ggml.ggml_get_name(tensor)
            name = raw_name.decode("utf-8", errors="replace") if raw_name else ""
            if ask and len(names) < args.max_recorded_names:
                if name and name not in seen:
                    seen.add(name)
                    names.append(name)
            target = bool(args.capture_values and value_capture_enabled and name == target_name)
            if ask:
                return target
            if target:
                nbytes = int(ggml.ggml_nbytes(tensor))
                nelements = int(ggml.ggml_nelements(tensor))
                element_size = int(ggml.ggml_element_size(tensor))
                buffer = (ctypes.c_ubyte * nbytes)()
                ggml.ggml_backend_tensor_get(tensor, ctypes.cast(buffer, ctypes.c_void_p), 0, nbytes)
                value_chunks.append((bytes(buffer), nelements, element_size))
            return target

        original_default_params = low_level.llama_context_default_params

        def context_params_with_callback() -> Any:
            params = original_default_params()
            params.cb_eval = callback
            params.cb_eval_user_data = None
            return params

        low_level.llama_context_default_params = context_params_with_callback
        llm = Llama(
            model_path=str(args.model),
            n_ctx=args.max_length,
            n_batch=min(args.max_length, 512),
            n_ubatch=min(args.max_length, 256),
            n_gpu_layers=args.n_gpu_layers,
            use_mmap=True,
            use_mlock=False,
            logits_all=bool(args.capture_values),
            embedding=False,
            verbose=False,
        )
        prompt = render_first_prompt(args.data)
        tokens = llm.tokenize(prompt.encode("utf-8"), add_bos=True)
        if len(tokens) > args.max_length:
            tokens = tokens[-args.max_length :]
        value_capture_enabled = True
        llm.eval(tokens)
        value_capture_enabled = False
        write_json(names_path, names)
        layer_markers = (f"{args.layer}", f"l{args.layer}", f"blk.{args.layer}")
        matching = [name for name in names if any(marker in name for marker in layer_markers)]
        value_summary: dict[str, Any] = {"value_capture_requested": bool(args.capture_values)}
        if args.capture_values:
            import numpy as np  # noqa: PLC0415

            hidden_width = int(llm.n_embd())
            matrices = []
            chunk_shapes = []
            for raw, nelements, element_size in value_chunks:
                if element_size == 4:
                    vector = np.frombuffer(raw, dtype=np.float32, count=nelements)
                elif element_size == 2:
                    vector = np.frombuffer(raw, dtype=np.float16, count=nelements)
                else:
                    raise ValueError(f"unsupported activation element size: {element_size}")
                if vector.size % hidden_width:
                    raise ValueError(f"activation chunk is not divisible by hidden width {hidden_width}")
                matrix = vector.reshape(-1, hidden_width).astype(np.float32, copy=False)
                matrices.append(matrix)
                chunk_shapes.append(list(matrix.shape))
            if not matrices:
                raise ValueError(f"eval callback did not return values for {target_name}")
            activation = np.concatenate(matrices, axis=0)
            activation_path = args.out_dir / f"{target_name}.npy"
            np.save(activation_path, activation)
            value_summary = {
                "value_capture_requested": True,
                "captured_tensor_name": target_name,
                "captured_chunk_count": len(matrices),
                "captured_chunk_shapes": chunk_shapes,
                "captured_activation_shape": list(activation.shape),
                "captured_activation_dtype": str(activation.dtype),
                "captured_activation_finite": bool(np.isfinite(activation).all()),
                "captured_activation_path": str(activation_path),
            }
        write_json(
            summary_path,
            {
                "run_id": args.run_id,
                "status": "completed",
                "generated_at_utc": utc_now(),
                "model_path": str(args.model),
                "backend": "llama_cpp_python_eval_callback",
                "llama_cpp_python_version": llama_cpp.__version__,
                "n_gpu_layers": args.n_gpu_layers,
                "evaluated_token_count": len(tokens),
                "tensor_name_count": len(names),
                "requested_layer": args.layer,
                "requested_layer_name_matches": matching,
                "tensor_names": str(names_path),
                **value_summary,
                "claim_boundary": "Tensor-name probe only; no activation values, SAE features, behavioral effects, or causal VPD claims.",
            },
        )
        append_event(event_path, {"event": "complete", "tensor_name_count": len(names)})
        return 0
    except BaseException as exc:
        write_json(
            summary_path,
            {
                "run_id": args.run_id,
                "status": "failed",
                "generated_at_utc": utc_now(),
                "model_path": str(args.model),
                "error_type": type(exc).__name__,
                "error": repr(exc),
                "claim_boundary": "Probe failed before any usable activation claim.",
            },
        )
        append_event(event_path, {"event": "failed", "error_type": type(exc).__name__, "error": repr(exc)})
        return 1
    finally:
        if original_default_params is not None:
            try:
                low_level.llama_context_default_params = original_default_params
            except BaseException:
                pass
        llm = None
        gc.collect()


if __name__ == "__main__":
    raise SystemExit(main())
