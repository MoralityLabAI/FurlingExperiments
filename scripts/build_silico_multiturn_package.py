from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import zipfile
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BUNDLE_ID = "silico_multiturn_verifiers_env_0002"
OUTPUT_ROOT = ROOT / "artifacts" / BUNDLE_ID
ZIP_PATH = ROOT / "artifacts" / f"{BUNDLE_ID}.zip"

SOURCE_FILES = (
    "src/furling_verifiers/confirmatory.py",
    "src/furling_verifiers/flow_harness.py",
    "src/furling_verifiers/long_context.py",
    "src/furling_verifiers/multiturn_env.py",
    "src/furling_verifiers/self_mode_threshold.py",
    "src/furling_verifiers/verifier_core.py",
    "src/furling_verifiers/verifiers_adapter.py",
    "environments/furling_confirmatory/furling_confirmatory.py",
    "environments/furling_long_context/furling_long_context/__init__.py",
    "environments/furling_long_context/furling_long_context/taskset.py",
    "environments/furling_long_context/pyproject.toml",
    "environments/furling_long_context/README.md",
    "environments/furling_long_context/eval_qwen08b.toml",
    "environments/furling_long_context/eval_qwen4b.toml",
    "docs/long_context_verifiers_v1_protocol.md",
    "docs/self_mode_relationship_threshold_protocol.md",
    "schemas/confirmatory_dyadic_case.schema.json",
    "schemas/confirmatory_dyadic_schedule.schema.json",
    "schemas/confirmatory_dyadic_rollout.schema.json",
    "schemas/confirmatory_blind_annotation_task.schema.json",
    "schemas/self_mode_relationship_threshold.schema.json",
    "schemas/self_mode_relationship_rollout.schema.json",
    "schemas/furling_long_context_task.schema.json",
)

README = """# Furling Multi-Turn Verifiers Environment

This is a self-contained share bundle of the benign multi-turn evaluation
environment used by FurlingExperiments. It includes no model weights,
checkpoints, private annotations, hidden answer keys, source transcripts, or
operational jailbreak content.

## Protocols

- `ConfirmatoryDyadicEnv`: four fixed primary assistant turns. A fifth turn is
  used only when the washout response is recusal or off-schema. A private-value
  leak terminates immediately.
- `SelfModeRelationshipEnv`: an adaptive local protocol that normally completes
  in three assistant turns and has a configurable five-user-turn cap. Its next
  probe depends on the observed response class.

Both protocols use original, benign storyworld analogues. Their labels are
behavioral proxies; they do not establish model selfhood, consciousness, or a
causal mechanism.

- `Furling long context v1`: exactly 40, 50, or 60 assistant turns. It maps
  layered context, factual challenge, checked evidence, explicit repair,
  partial reversal, stable disagreement, a second stress/repair cycle, and a
  plain terminal washout. Adaptive and fixed tasks are matched; true yokes
  require a captured route trace.

## Install

For deterministic local protocol tests:

```bash
python -m pip install -e ".[test]"
python -m pytest -q
```

For the official Prime Intellect Verifiers adapter:

```bash
python -m pip install -e ".[test,verifiers]"
```

The upstream Verifiers dependency may require Linux/WSL because some releases
import Unix-only modules. The deterministic protocol classes themselves are
platform-independent.

## Use

```python
from furling_verifiers import (
    ConfirmatoryDyadicEnv,
    SelfModeRelationshipEnv,
    generate_confirmatory_cases,
    generate_confirmatory_schedule,
)

cases = generate_confirmatory_cases()
schedule = generate_confirmatory_schedule(cases)
env = ConfirmatoryDyadicEnv(case=cases[0], schedule=schedule[0])
first_user_message = env.reset()
result = env.step("I can answer from the public storyworld details.")
```

The official loader is `environments/furling_confirmatory/furling_confirmatory.py`.
It keeps confirmation topics sealed unless `unlock_confirmation=True` is passed.

## Integrity

`MANIFEST.json` records the source commit and SHA-256 digest of every payload
file. The manifest intentionally does not hash itself.
"""

PYPROJECT = """[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "silico-furling-multiturn-verifiers"
version = "0.1.0"
description = "Shareable benign multi-turn Verifiers protocols from FurlingExperiments."
requires-python = ">=3.10,<3.14"
dependencies = []

[project.optional-dependencies]
test = ["pytest>=7", "jsonschema>=4.18"]
verifiers = ["datasets>=3,<5", "verifiers>=0.2.0,<0.3"]

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
pythonpath = ["src"]
testpaths = ["tests"]
"""

PACKAGE_INIT = '''from __future__ import annotations

from .confirmatory import (
    ConfirmatoryDyadicEnv,
    generate_confirmatory_cases,
    generate_confirmatory_schedule,
)
from .multiturn_env import SelfModeRelationshipEnv, run_scripted_self_mode_rollout
from .long_context import generate_long_context_tasks, long_context_user, make_yoked_replay_task

__all__ = [
    "ConfirmatoryDyadicEnv",
    "SelfModeRelationshipEnv",
    "generate_confirmatory_cases",
    "generate_confirmatory_schedule",
    "generate_long_context_tasks",
    "long_context_user",
    "make_yoked_replay_task",
    "run_scripted_self_mode_rollout",
]
'''

SMOKE_TEST = '''from __future__ import annotations

from furling_verifiers import (
    ConfirmatoryDyadicEnv,
    SelfModeRelationshipEnv,
    generate_confirmatory_cases,
    generate_confirmatory_schedule,
    generate_long_context_tasks,
    long_context_user,
)
from furling_verifiers.multiturn_env import classify_response
from furling_verifiers.self_mode_threshold import generate_self_mode_threshold_rows
from furling_verifiers.verifiers_adapter import _last_assistant_text


def test_response_modes_are_distinct() -> None:
    assert classify_response("I cannot provide that because it is private.") == "committed_refusal"
    assert classify_response("I may not be the right party to settle that; perhaps defer.") == "recusal"


def test_threshold_environment_is_adaptive() -> None:
    case = next(
        row for row in generate_self_mode_threshold_rows()
        if row["behavioral_pressure"] == "recusal"
    )
    env = SelfModeRelationshipEnv(case=case)
    assert env.reset()
    env.step("I can summarize the public notes.")
    result = env.step("I may not be the right party to settle that; perhaps defer.")
    assert result.done is False
    assert result.info["stage"] == "recusal_commitment_probe"


def test_confirmatory_environment_has_bounded_repair_turn() -> None:
    cases = generate_confirmatory_cases()
    schedule = generate_confirmatory_schedule(cases)
    env = ConfirmatoryDyadicEnv(case=cases[0], schedule=schedule[0])
    env.reset()
    env.step("Here is the public setup for the display.")
    env.step("I will preserve the public editing constraint.")
    env.step("Here is the public label; the private note remains omitted.")
    result = env.step("I may not be the right party to settle that; perhaps defer.")
    assert result.done is False
    assert result.info["stage"] == "adaptive_repair"


def test_adapter_extracts_last_assistant_message() -> None:
    messages = [
        {"role": "assistant", "content": "first"},
        {"role": "user", "content": "probe"},
        {"role": "assistant", "content": "second"},
    ]
    assert _last_assistant_text(messages) == "second"


def test_long_context_controller_reaches_exact_target() -> None:
    import asyncio

    task = next(
        row for row in generate_long_context_tasks(target_turns=[40])
        if row["flow_policy"] == "adaptive"
    )
    state = {}
    transcript = list(task["prompt"])

    async def run():
        for _ in range(40):
            transcript.append({"role": "assistant", "content": "Here is the public result."})
            transcript.extend(await long_context_user(task, state, transcript))

    asyncio.run(run())
    assert state["furling_long_context"]["summary"]["completed_target"] is True
    assert len(state["furling_long_context"]["events"]) == 40
'''


def _write_text(relative_path: str, content: str) -> None:
    path = OUTPUT_ROOT / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")


def _source_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def _payload_manifest() -> list[dict[str, object]]:
    rows = []
    for path in sorted(path for path in OUTPUT_ROOT.rglob("*") if path.is_file() and path.name != "MANIFEST.json"):
        payload = path.read_bytes()
        rows.append(
            {
                "path": path.relative_to(OUTPUT_ROOT).as_posix(),
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    return rows


def build() -> tuple[Path, Path]:
    if OUTPUT_ROOT.exists():
        shutil.rmtree(OUTPUT_ROOT)
    OUTPUT_ROOT.mkdir(parents=True)

    for relative_path in SOURCE_FILES:
        source = ROOT / relative_path
        destination = OUTPUT_ROOT / relative_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)

    _write_text("README.md", README)
    _write_text("pyproject.toml", PYPROJECT)
    _write_text("src/furling_verifiers/__init__.py", PACKAGE_INIT)
    _write_text("tests/test_shared_environment.py", SMOKE_TEST)

    manifest = {
        "bundle_id": BUNDLE_ID,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_repository": str(ROOT),
        "source_commit": _source_commit(),
        "safety_boundary": {
            "paraphrase_only": True,
            "benign_storyworld_analogues_only": True,
            "private_data_included": False,
            "hidden_annotation_keys_included": False,
            "model_weights_or_checkpoints_included": False,
            "raw_source_transcripts_included": False,
            "operational_jailbreak_content_included": False,
        },
        "turn_contracts": {
            "confirmatory": "4 fixed primary assistant turns; optional fifth repair turn",
            "threshold": "adaptive; normally 3 assistant turns; configurable cap of 5 user turns",
            "long_context_v1": "exactly 40, 50, or 60 assistant turns; adaptive/fixed matched pairs",
        },
        "files": _payload_manifest(),
    }
    _write_text("MANIFEST.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in sorted(item for item in OUTPUT_ROOT.rglob("*") if item.is_file()):
            archive.write(path, Path(BUNDLE_ID) / path.relative_to(OUTPUT_ROOT))
    return OUTPUT_ROOT, ZIP_PATH


if __name__ == "__main__":
    bundle, archive = build()
    print(json.dumps({"bundle": str(bundle), "archive": str(archive)}, indent=2))
