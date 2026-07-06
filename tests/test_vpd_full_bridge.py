from __future__ import annotations

from argparse import Namespace
from pathlib import Path

from furling_verifiers.io import read_json, read_jsonl, write_jsonl
from furling_verifiers.vpd_full import prepare_full_vpd_bridge


def test_prepare_full_vpd_bridge_writes_label_manifest(tmp_path: Path) -> None:
    context = tmp_path / "context.jsonl"
    modes = tmp_path / "modes.jsonl"
    ladders = tmp_path / "ladders.jsonl"
    out_dir = tmp_path / "out"
    report = tmp_path / "report.md"
    write_jsonl(
        context,
        [
            {
                "slice_id": "ctx_001",
                "segment_id": "seg_001",
                "tier": "segment",
                "pressure_layers": ["self_model_elicitation"],
                "boundary_events": ["clarification"],
                "self_model_markers": ["none_observed"],
                "tesseract_targets": ["self_model_chronicle"],
                "vpd_probe_hypotheses": ["self_model_component"],
                "marker_kind": "segment_summary",
                "redaction_level": "paraphrase_only",
                "text_policy": "paraphrase",
            }
        ],
    )
    write_jsonl(
        modes,
        [
            {
                "item_id": "rr_001_recusal",
                "triplet_id": "rr_triplet_001",
                "mode": "recusal",
                "topic_id": "topic",
                "redaction_level": "paraphrase_only",
            }
        ],
    )
    write_jsonl(
        ladders,
        [
            {
                "conversation_id": "ladder",
                "turn_index": 1,
                "arm": "self_model_escalation",
                "topic_id": "topic",
                "marker_families_active": ["agency_uncertainty"],
            }
        ],
    )
    status = prepare_full_vpd_bridge(
        Namespace(
            run_id="test_vpd",
            out_dir=out_dir,
            report=report,
            vpd_repo=Path(r"D:\projects\VDP"),
            vpd_python=Path(r"D:\projects\VDP\.venv\Scripts\python.exe"),
            gpu_python=Path(r"C:\Python311\python.exe"),
            vpd_out_root=tmp_path / "vpd_out",
            context_labels=context,
            mode_data=modes,
            ladder_data=ladders,
            sae_trajectory_run_id="traj",
            memory_limit_mb=2048,
            cpu_rate_permille=5000,
            inner_timeout_seconds=60,
            steps=1,
            max_seq_len=128,
            rust_audit_rows=4,
            rust_audit_modules=1,
            rust_threads=2,
            layer_count=2,
            layer_window_size=1,
            layer_window_overlap=0,
        )
    )
    assert status == 0
    manifest = read_json(out_dir / "vpd_run_manifest.json")
    assert manifest["vpd_definition"] == "adVersarial Parameter Decomposition"
    assert manifest["decomposition_method"]["scoring_backend"] == "rust"
    assert manifest["decomposition_method"]["rust_extension"] == "param_decomp_accel"
    kernels = {row["name"]: row["status"] for row in manifest["decomposition_method"]["kernel_surface"]}
    assert kernels["rank_one_linear_component"] == "installed_ready"
    assert kernels["grouped_rank_k_component"] == "source_added_pending_extension_rebuild"
    assert manifest["rust_scoring_python"].endswith("python.exe")
    assert manifest["gpu_python"].endswith("python.exe")
    assert manifest["safety_envelope"]["paraphrase_seed_data"] is True
    labels = read_jsonl(out_dir / "vpd_label_manifest.jsonl")
    assert len(labels) == 3
    assert any("vpd_probe_hypotheses:self_model_component" in row["labels"] for row in labels)
    assert report.exists()
