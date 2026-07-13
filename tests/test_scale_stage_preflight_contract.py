from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "run_recruitment_scale_stage.ps1"


def test_preflight_returns_before_router_validation() -> None:
    source = SCRIPT.read_text(encoding="utf-8")

    preflight_return = source.index("if ($PreflightOnly)")
    router_requirement = source.index(
        'foreach ($path in @($RouterArtifact, $RouterValidator))'
    )
    router_validation = source.index(
        "& $PythonPath $RouterValidator --artifact $RouterArtifact"
    )

    assert preflight_return < router_requirement < router_validation
    common_requirements = source[
        source.index("$requiredPaths = @(") : source.index(
            "foreach ($path in $requiredPaths)"
        )
    ]
    assert "$RouterArtifact" not in common_requirements
    assert "$RouterValidator" not in common_requirements


def test_preflight_records_router_gate_without_claiming_validation() -> None:
    source = SCRIPT.read_text(encoding="utf-8")

    assert '"not_required_for_preflight_missing"' in source
    assert '"present_not_validated"' in source
    assert "model_size_bytes = $modelFile.Length" in source
    assert "model_sha256 = $modelSha256" in source
    assert '$preflight.router_gate_status = "validated_for_scale"' in source


def test_scale_stage_requires_cuda_runtime_and_post_load_allocation() -> None:
    source = SCRIPT.read_text(encoding="utf-8")

    assert '"cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll"' in source
    assert "cuda_runtime_dll_sha256 = $cudaRuntimeDlls" in source
    assert '"-RequireCuda"' in source
    assert '"-MinimumGpuMemoryDeltaMb", "512"' in source
    assert '"--require-cuda-memory-delta-mb", "512"' in source


def test_engineering_smoke_is_router_free_but_never_exports_labels() -> None:
    source = SCRIPT.read_text(encoding="utf-8")

    assert "[switch]$SmokeOnly" in source
    assert '$preflight.router_gate_status = "not_used_engineering_smoke"' in source
    assert '$runnerArgs += @("-LimitRows", "1", "-NoResume")' in source
    assert 'if (-not $SmokeOnly) { $auditArgs += @("--require-semantic-router", $RouterArtifact) }' in source
    assert "semantic_labels_produced = $false" in source
    assert "condition_hidden_packet_produced = $false" in source
