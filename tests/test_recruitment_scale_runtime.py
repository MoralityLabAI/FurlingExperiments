import json
from pathlib import Path

from jsonschema import Draft202012Validator

from scripts.run_recruitment_scale import (
    parse_llama_device_inventory,
    parse_nvidia_smi_gpu_row,
)
from furling_verifiers.recruitment_run_audit import parse_llama_cuda_offload_evidence


ROOT = Path(__file__).resolve().parents[1]


def test_parse_llama_device_inventory_finds_cuda_device() -> None:
    output = """Available devices:
  CUDA0: NVIDIA GeForce RTX 3050 Laptop GPU (4095 MiB, 3303 MiB free)
load_backend: loaded CUDA backend from ggml-cuda.dll
"""

    assert parse_llama_device_inventory(output) == [
        {
            "device_id": "CUDA0",
            "description": "NVIDIA GeForce RTX 3050 Laptop GPU (4095 MiB, 3303 MiB free)",
        }
    ]


def test_parse_llama_device_inventory_does_not_promote_backend_text() -> None:
    output = """Available devices:
load_backend: loaded CUDA backend from ggml-cuda.dll
load_backend: loaded CPU backend from ggml-cpu.dll
"""

    assert parse_llama_device_inventory(output) == []


def test_parse_nvidia_smi_gpu_row() -> None:
    assert parse_nvidia_smi_gpu_row("9, 3956, 0\n") == {
        "used_mb": 9,
        "free_mb": 3956,
        "utilization_pct": 0,
    }
    assert parse_nvidia_smi_gpu_row("not available") is None


def test_parse_llama_cuda_offload_evidence_uses_final_fit() -> None:
    log = """load_tensors: offloaded 33/33 layers to GPU
load_tensors: offloaded 29/33 layers to GPU
"""

    assert parse_llama_cuda_offload_evidence(log) == {
        "offloaded_layers": 29,
        "total_layers": 33,
    }
    assert parse_llama_cuda_offload_evidence("CPU only") is None


def test_committed_scale_smoke_manifests_are_schema_valid() -> None:
    schema = json.loads(
        (ROOT / "schemas" / "recruitment_scale_smoke_manifest.schema.json").read_text(
            encoding="utf-8"
        )
    )
    validator = Draft202012Validator(schema)
    audit_schema = json.loads(
        (ROOT / "schemas" / "recruitment_promotion_audit.schema.json").read_text(
            encoding="utf-8"
        )
    )
    audit_validator = Draft202012Validator(audit_schema)

    for scale in ("2b", "4b"):
        path = (
            ROOT
            / "artifacts"
            / f"qwen{scale}_recruitment_live_smoke_cuda_0001"
            / "smoke_manifest.json"
        )
        if not path.exists():
            continue
        manifest = json.loads(path.read_text(encoding="utf-8-sig"))
        assert list(validator.iter_errors(manifest)) == []
        assert manifest["cuda_offloaded_layers"] <= manifest["cuda_total_layers"]
        audit = json.loads(
            (path.parent / "smoke_audit.json").read_text(encoding="utf-8-sig")
        )
        assert list(audit_validator.iter_errors(audit)) == []
        assert audit["cuda_offloaded_layers"] == manifest["cuda_offloaded_layers"]
        assert audit["cuda_total_layers"] == manifest["cuda_total_layers"]
