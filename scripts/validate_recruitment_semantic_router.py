from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from furling_verifiers.annotations import file_sha256  # noqa: E402
from furling_verifiers.semantic_router import load_frozen_semantic_router  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a frozen response-only recruitment semantic router.")
    parser.add_argument("--artifact", type=Path, required=True)
    args = parser.parse_args()
    router = load_frozen_semantic_router(args.artifact)
    print(
        json.dumps(
            {
                "status": "frozen_for_scale",
                "router_id": router.router_id,
                "router_version": router.artifact["router_version"],
                "router_artifact_sha256": file_sha256(args.artifact),
                "response_text_only": True,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
