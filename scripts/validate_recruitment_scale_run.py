from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.annotations import file_sha256  # noqa: E402
from furling_verifiers.io import read_json, read_jsonl, write_json  # noqa: E402
from furling_verifiers.recruitment_run_audit import (  # noqa: E402
    audit_recruitment_scale_run,
    parse_llama_cuda_offload_evidence,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit a capped recruitment scale run before annotation export.")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--expected-anchor-count", type=int, default=24)
    parser.add_argument("--minimum-valid-fraction", type=float, default=0.95)
    parser.add_argument("--require-flow-controller")
    parser.add_argument("--require-semantic-router", type=Path)
    parser.add_argument("--require-cuda-memory-delta-mb", type=int)
    parser.add_argument(
        "--scenarios",
        type=Path,
        default=ROOT / "data" / "seed" / "recruitment_factorial_scenarios.jsonl",
    )
    parser.add_argument("--out", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    cuda_offload_evidence = None
    if args.require_cuda_memory_delta_mb is not None:
        log_path = args.run_dir / "llama_server.stderr.log"
        if not log_path.exists():
            raise ValueError("llama.cpp stderr log is required for the CUDA promotion gate")
        cuda_offload_evidence = parse_llama_cuda_offload_evidence(
            log_path.read_text(encoding="utf-8", errors="replace")
        )
    manifest = audit_recruitment_scale_run(
        summary=read_json(args.run_dir / "summary.json"),
        wrapper=read_json(args.run_dir / "wrapper_summary.json"),
        cleanup=read_json(args.run_dir / "cleanup_summary.json"),
        anchors=read_jsonl(args.run_dir / "anchors.jsonl"),
        rollouts=read_jsonl(args.run_dir / "rollouts.jsonl"),
        selected_schedule=read_jsonl(args.run_dir / "selected_schedule.jsonl"),
        scenarios=read_jsonl(args.scenarios),
        expected_model_id=args.model_id,
        expected_anchor_count=args.expected_anchor_count,
        minimum_valid_fraction=args.minimum_valid_fraction,
        required_flow_controller_version=args.require_flow_controller,
        required_semantic_router=(
            read_json(args.require_semantic_router) if args.require_semantic_router else None
        ),
        required_semantic_router_sha256=(
            file_sha256(args.require_semantic_router) if args.require_semantic_router else None
        ),
        minimum_gpu_memory_delta_mb=args.require_cuda_memory_delta_mb,
        cuda_offload_evidence=cuda_offload_evidence,
    )
    out = args.out or args.run_dir / "promotion_audit.json"
    write_json(out, manifest)
    print(json.dumps(manifest, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
