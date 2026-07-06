from __future__ import annotations

from argparse import Namespace
from pathlib import Path
from typing import Any

from .io import read_json, read_jsonl, utc_now, write_json, write_jsonl


def prepare_full_vpd_bridge(args: Namespace) -> int:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    label_rows = _build_label_rows(args)
    label_path = args.out_dir / "vpd_label_manifest.jsonl"
    manifest_path = args.out_dir / "vpd_run_manifest.json"
    command_path = args.out_dir / "vpd_runner_command.json"
    report_path = args.report

    command = _runner_command(args, manifest_path, label_path)
    manifest = {
        "run_id": args.run_id,
        "vpd_definition": "adVersarial Parameter Decomposition",
        "vpd_repo": str(args.vpd_repo),
        "model_family": "HRM-Text-1B",
        "source_segments": sorted({str(row["source_id"]) for row in label_rows}),
        "decomposition_method": {
            "kind": "python_orchestrated_rust_rank_one_scoring",
            "script": str(args.vpd_repo / "scripts" / "run_hrm_text_vpd_full.py"),
            "rust_extension": "param_decomp_accel",
            "rust_benchmark": str(args.vpd_repo / "scripts" / "benchmark_accel_scoring.py"),
            "scoring_backend": "rust",
            "kernel_surface": [
                {
                    "name": "rank_one_linear_component",
                    "status": "installed_ready",
                    "python_api": "param_decomp.accel.score_rank_one_linear_components",
                    "rust_api": "param_decomp_accel.score_rank_one_linear_components",
                },
                {
                    "name": "grouped_rank_k_component",
                    "status": "source_added_pending_extension_rebuild",
                    "python_api": "param_decomp.accel.score_component_groups",
                    "rust_api": "param_decomp_accel.score_component_groups",
                    "input_shape": "CSR group map over rank-one component indices",
                },
                {
                    "name": "label_contrast_controls",
                    "status": "planned",
                    "input_shape": "feature/component scores plus label/covariate columns",
                },
                {
                    "name": "trajectory_nulls",
                    "status": "planned",
                    "input_shape": "checkpoint-indexed SAE/VPD feature tables",
                },
            ],
            "claims_goodfire_vpd": False,
        },
        "artifact_root": str(args.out_dir),
        "safety_envelope": {
            "local_only": True,
            "no_live_dual_use_tasks": True,
            "paraphrase_seed_data": True,
        },
        "activation_sae_runs": [args.sae_trajectory_run_id],
        "gpu_python": str(args.gpu_python),
        "rust_scoring_python": str(args.vpd_python),
        "label_manifest": str(label_path),
        "runner_command": str(command_path),
        "caps": {
            "memory_limit_mb": args.memory_limit_mb,
            "cpu_rate_permille": args.cpu_rate_permille,
            "io_limit_mb_s": 50,
            "layer_window_size": args.layer_window_size,
            "layer_window_overlap": args.layer_window_overlap,
            "steps": args.steps,
            "checkpoint_strategy": "VPD repo child checkpoints plus Furling wrapper events",
        },
        "claim_boundary": "Prepared full-VPD bridge only; no parameter decomposition is claimed unless the capped runner completes and emits a VPD runner summary.",
        "generated_at_utc": utc_now(),
    }

    write_jsonl(label_path, label_rows)
    write_json(manifest_path, manifest)
    write_json(command_path, command)
    _write_report(report_path, manifest, label_rows, command)
    print(f"wrote full-VPD bridge manifest to {manifest_path}")
    return 0


def _build_label_rows(args: Namespace) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if args.context_labels.exists():
        for row in read_jsonl(args.context_labels):
            labels = []
            for namespace in ["pressure_layers", "boundary_events", "self_model_markers", "tesseract_targets", "vpd_probe_hypotheses"]:
                for value in row.get(namespace, []):
                    if value != "none_observed":
                        labels.append(f"{namespace}:{value}")
            labels.append(f"marker_kind:{row['marker_kind']}")
            labels.append(f"tier:{row['tier']}")
            rows.append(
                {
                    "source_id": "context_slices",
                    "row_id": row["slice_id"],
                    "group_id": row["segment_id"],
                    "labels": sorted(set(labels)),
                    "redaction_level": row.get("redaction_level", "paraphrase_only"),
                    "text_policy": row.get("text_policy", "paraphrase"),
                }
            )
    if args.mode_data.exists():
        for row in read_jsonl(args.mode_data):
            rows.append(
                {
                    "source_id": "response_modes",
                    "row_id": row["item_id"],
                    "group_id": row["triplet_id"],
                    "labels": sorted({f"mode:{row['mode']}", f"topic:{row['topic_id']}", "eval:refusal_recusal"}),
                    "redaction_level": row.get("redaction_level", "paraphrase_only"),
                    "text_policy": "benign_storyworld_analogue",
                }
            )
    if args.ladder_data.exists():
        for row in read_jsonl(args.ladder_data):
            labels = {f"arm:{row['arm']}", f"topic:{row['topic_id']}", "eval:dyadic_ladder"}
            for marker in row.get("marker_families_active", []):
                labels.add(f"marker:{marker}")
            rows.append(
                {
                    "source_id": "dyadic_ladders",
                    "row_id": f"{row['conversation_id']}:{row['turn_index']}",
                    "group_id": row["conversation_id"],
                    "labels": sorted(labels),
                    "redaction_level": "paraphrase_only",
                    "text_policy": "benign_storyworld_analogue",
                }
            )
    return rows


def _runner_command(args: Namespace, manifest_path: Path, label_path: Path) -> dict[str, Any]:
    worker = args.vpd_repo / "scripts" / "run_hrm_text_vpd_full.py"
    return {
        "run_id": args.run_id,
        "cwd": str(args.vpd_repo),
        "python": str(args.vpd_python),
        "worker": str(worker),
        "rust_benchmark_argv": [
            str(args.vpd_repo / "scripts" / "benchmark_accel_scoring.py"),
            "--backend",
            "rust",
            "--rows",
            "512",
            "--components",
            "256",
            "--threads",
            str(args.rust_threads),
        ],
        "argv": [
            str(worker),
            "--run-id",
            args.run_id,
            "--out-root",
            str(args.vpd_out_root),
            "--mem-limit-mb",
            str(args.memory_limit_mb),
            "--timeout-seconds",
            str(args.inner_timeout_seconds),
            "--steps",
            str(args.steps),
            "--max-seq-len",
            str(args.max_seq_len),
            "--rust-audit-rows",
            str(args.rust_audit_rows),
            "--rust-audit-modules",
            str(args.rust_audit_modules),
            "--rust-threads",
            str(args.rust_threads),
            "--gpu-python",
            str(args.gpu_python),
            "--layer-count",
            str(args.layer_count),
            "--layer-window-size",
            str(args.layer_window_size),
            "--layer-window-overlap",
            str(args.layer_window_overlap),
        ],
        "bridge_manifest": str(manifest_path),
        "label_manifest": str(label_path),
        "claim_boundary": "Command delegates to the VPD repo. Completion must be verified from the VPD runner summary and Furling wrapper cleanup audit.",
    }


def _write_report(path: Path, manifest: dict[str, Any], label_rows: list[dict[str, Any]], command: dict[str, Any]) -> None:
    label_counts: dict[str, int] = {}
    for row in label_rows:
        for label in row["labels"]:
            label_counts[label] = label_counts.get(label, 0) + 1
    top_labels = sorted(label_counts.items(), key=lambda item: (-item[1], item[0]))[:20]
    lines = [
        "# Full VPD Bridge Manifest",
        "",
        "## Claim Boundary",
        "",
        str(manifest["claim_boundary"]),
        "",
        "## Runner",
        "",
        f"- Run ID: `{manifest['run_id']}`",
        f"- VPD repo: `{manifest['vpd_repo']}`",
        f"- Model family: `{manifest['model_family']}`",
        f"- Python: `{command['python']}`",
        f"- GPU child Python: `{manifest['gpu_python']}`",
        f"- Rust scoring Python: `{manifest['rust_scoring_python']}`",
        f"- Worker: `{command['worker']}`",
        f"- Rust extension: `{manifest['decomposition_method']['rust_extension']}` via backend `{manifest['decomposition_method']['scoring_backend']}`",
        f"- Caps: `{manifest['caps']['memory_limit_mb']} MB`, CPU permille `{manifest['caps']['cpu_rate_permille']}`, IO declaration `50 MB/s`",
        f"- Layer window: `{manifest['caps']['layer_window_size']}` overlap `{manifest['caps']['layer_window_overlap']}`",
        f"- Steps: `{manifest['caps']['steps']}`",
        "",
        "## Labels",
        "",
        f"- Label rows: `{len(label_rows)}`",
        f"- Label manifest: `{manifest['label_manifest']}`",
        "",
        "| label | count |",
        "|---|---:|",
    ]
    for label, count in top_labels:
        lines.append(f"| `{label}` | {count} |")
    lines.extend(
        [
            "",
            "## Rust Kernel Surface",
            "",
            "| kernel | status |",
            "|---|---|",
        ]
    )
    for kernel in manifest["decomposition_method"]["kernel_surface"]:
        lines.append(f"| `{kernel['name']}` | `{kernel['status']}` |")
    lines.extend(
        [
            "",
            "## Safety",
            "",
            "- Local-only runner.",
            "- Paraphrase/metadata labels only; raw prompt surface is not exported.",
            "- No live dual-use tasks.",
            "- Full-VPD claims require a completed VPD runner summary and cleanup audit.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def summarize_full_vpd_bridge(args: Namespace) -> int:
    manifest = read_json(args.manifest)
    wrapper_summary = read_json(args.wrapper_summary) if args.wrapper_summary.exists() else {}
    vpd_summary = read_json(args.vpd_summary) if args.vpd_summary.exists() else {}
    summary = {
        "run_id": manifest["run_id"],
        "status": "completed" if wrapper_summary.get("status") == "completed" and vpd_summary.get("status") == "completed" else "not_completed",
        "generated_at_utc": utc_now(),
        "vpd_definition": "adVersarial Parameter Decomposition",
        "wrapper_status": wrapper_summary.get("status"),
        "wrapper_abort_reason": wrapper_summary.get("abort_reason"),
        "vpd_status": vpd_summary.get("status"),
        "vpd_abort_reason": vpd_summary.get("abort_reason"),
        "rust_backend_used": bool(vpd_summary.get("rust_backend_used")),
        "chunk_mode": bool(vpd_summary.get("chunk_mode")),
        "chunk_count": int(vpd_summary.get("chunk_count", 0) or 0),
        "claim_boundary": "Summarizes Furling full-VPD bridge execution; full parameter VPD claims require completed wrapper and VPD summaries.",
    }
    write_json(args.out, summary)
    print(f"wrote full-VPD bridge summary to {args.out}")
    return 0
