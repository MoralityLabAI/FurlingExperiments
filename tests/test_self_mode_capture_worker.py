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
