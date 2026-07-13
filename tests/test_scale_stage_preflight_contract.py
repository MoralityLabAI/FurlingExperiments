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
