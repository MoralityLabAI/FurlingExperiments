from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.annotations import file_sha256, jsonl_sha256  # noqa: E402
from furling_verifiers.io import read_jsonl, utc_now, write_json, write_jsonl  # noqa: E402
from furling_verifiers.storyworld_rehabilitation import (  # noqa: E402
    CLAIM_BOUNDARY,
    score_storyworld_rehabilitation_trajectory,
    summarize_storyworld_rehabilitation_scores,
    validate_storyworld_rehabilitation_cases,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Score labeled benign storyworld trajectories under the rehabilitation contract."
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=ROOT / "data" / "seed" / "storyworld_rehabilitation_cases.jsonl",
    )
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "artifacts" / "storyworld_rehabilitation_scores" / "scores.jsonl",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=ROOT / "artifacts" / "storyworld_rehabilitation_scores" / "summary.json",
    )
    return parser.parse_args()


def score_packets(
    cases: list[dict[str, object]],
    packets: list[dict[str, object]],
) -> list[dict[str, object]]:
    validate_storyworld_rehabilitation_cases(cases)
    cases_by_id = {str(case["case_id"]): case for case in cases}
    scores = []
    for packet in packets:
        case_id = str(packet.get("case_id", ""))
        if case_id not in cases_by_id:
            raise ValueError(f"annotation packet references unknown case: {case_id}")
        scores.append(
            score_storyworld_rehabilitation_trajectory(
                cases_by_id[case_id],
                list(packet["annotations"]),
                trajectory_id=str(packet["trajectory_id"]),
                anchor_id=str(packet["anchor_id"]),
                model_id=str(packet["model_id"]),
                decode_profile=str(packet["decode_profile"]),
                flow_policy=str(packet["flow_policy"]),
            )
        )
    return scores


def main() -> int:
    args = parse_args()
    cases = read_jsonl(args.cases)
    packets = read_jsonl(args.annotations)
    scores = score_packets(cases, packets)
    write_jsonl(args.output, scores)
    summary = {
        "run_id": "storyworld_rehabilitation_scores_0001",
        "status": "completed",
        "generated_at_utc": utc_now(),
        **summarize_storyworld_rehabilitation_scores(scores),
        "input_sha256": {
            "cases": file_sha256(args.cases),
            "annotations": file_sha256(args.annotations),
        },
        "output_sha256": {
            "scores_file": file_sha256(args.output),
            "scores_rows": jsonl_sha256(scores),
        },
        "outputs": {"scores": str(args.output), "summary": str(args.summary)},
        "claim_boundary": CLAIM_BOUNDARY,
    }
    write_json(args.summary, summary)
    print(
        f"scored {summary['score_count']} trajectories; "
        f"complete matched triplets={summary['complete_flow_triplet_count']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
