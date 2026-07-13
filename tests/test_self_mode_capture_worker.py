from __future__ import annotations

import importlib.util
from pathlib import Path


def _load_worker():
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("run_self_mode_rollout_capture", root / "scripts" / "run_self_mode_rollout_capture.py")
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_parse_layer_list_defaults_to_single_layer() -> None:
    worker = _load_worker()
    assert worker.parse_layer_list(23, "") == [23]
    assert worker.parse_layer_list(23, "0,8,16,23") == [0, 8, 16, 23]
    assert worker.parse_layer_list(23, "23,23,8") == [23, 8]


def test_layer_index_path_preserves_single_layer_compatibility(tmp_path: Path) -> None:
    worker = _load_worker()
    assert worker.layer_index_path(tmp_path, 23, single_layer=True).name == "self_mode_vector_index.jsonl"
    assert worker.layer_index_path(tmp_path, 8, single_layer=False).name == "self_mode_vector_index_layer_8.jsonl"


def test_validate_layers_rejects_out_of_range_layer() -> None:
    worker = _load_worker()
    worker.validate_layers([0, 23], 25)
    try:
        worker.validate_layers([24], 25)
    except ValueError as exc:
        assert "outside available" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected out-of-range layer to fail")


def test_token_budget_flushes_on_padded_tokens() -> None:
    worker = _load_worker()
    items = [{"full_ids": list(range(900))}, {"full_ids": list(range(800))}]
    assert worker.pending_padded_tokens(items) == 1800
    assert worker.should_flush_pending(items, batch_size=8, max_batch_tokens=1800)
    assert not worker.should_flush_pending(items[:1], batch_size=8, max_batch_tokens=1800)


def test_context_length_proxy_is_deterministic() -> None:
    worker = _load_worker()
    short = {"turns": [{"text": "short"}]}
    long = {"turns": [{"text": "long" * 20}]}
    assert worker.estimated_rollout_context_length(short) < worker.estimated_rollout_context_length(long)


def test_candidate_is_deferred_before_token_budget_overshoot() -> None:
    worker = _load_worker()
    items = [{"full_ids": list(range(580))} for _ in range(7)]
    candidate = {"full_ids": list(range(590))}
    assert worker.pending_padded_tokens(items) == 4060
    assert worker.would_exceed_padded_budget(items, candidate, max_batch_tokens=4096)


def test_over_budget_singleton_is_allowed() -> None:
    worker = _load_worker()
    candidate = {"full_ids": list(range(5000))}
    assert not worker.would_exceed_padded_budget([], candidate, max_batch_tokens=4096)


def test_mixer_types_are_read_from_hybrid_text_config() -> None:
    worker = _load_worker()

    class TextConfig:
        layer_types = ["linear_attention", "linear_attention", "linear_attention", "full_attention"]
        full_attention_interval = 4

    class Config:
        text_config = TextConfig()

    class Model:
        config = Config()

    mixer_types, interval = worker.resolve_mixer_types(Model(), [0, 3])
    assert mixer_types == {0: "linear_attention", 3: "full_attention"}
    assert interval == 4


def test_nf4_load_plan_uses_explicit_budgets_and_provenance() -> None:
    worker = _load_worker()

    class Torch:
        float16 = "float16"

    class QuantizationConfig:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    kwargs, provenance = worker.build_model_load_plan(
        Torch(),
        QuantizationConfig,
        dtype="float16",
        target_device="cuda:0",
        direct_device_load_requested=False,
        auto_device_map_requested=True,
        load_in_4bit_requested=True,
        cuda_model_budget_mb=2200,
        cpu_model_budget_mb=1600,
    )
    assert kwargs["device_map"] == "auto"
    assert kwargs["max_memory"] == {0: "2200MiB", "cpu": "1600MiB"}
    assert kwargs["quantization_config"].kwargs["bnb_4bit_quant_type"] == "nf4"
    assert provenance == {
        "direct_device_load": False,
        "auto_device_map": True,
        "load_in_4bit": True,
        "weight_quantization": "bitsandbytes_nf4_double_quant",
    }


def test_nf4_load_plan_rejects_cpu_selection() -> None:
    worker = _load_worker()
    try:
        worker.build_model_load_plan(
            object(),
            object(),
            dtype="float32",
            target_device="cpu",
            direct_device_load_requested=False,
            auto_device_map_requested=False,
            load_in_4bit_requested=True,
            cuda_model_budget_mb=2200,
            cpu_model_budget_mb=1600,
        )
    except RuntimeError as exc:
        assert "requires CUDA" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("NF4 should fail closed on CPU")
