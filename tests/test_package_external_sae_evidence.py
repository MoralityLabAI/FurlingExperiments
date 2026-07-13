from __future__ import annotations

import json
from pathlib import Path

from scripts.package_external_sae_evidence import packaged_evidence_files, read_json


def test_external_evidence_reader_accepts_powershell_bom(tmp_path: Path) -> None:
    path = tmp_path / "wrapper_summary.json"
    path.write_text(json.dumps({"status": "completed"}), encoding="utf-8-sig")
    assert read_json(path) == {"status": "completed"}


def test_packaged_evidence_excludes_existing_manifest(tmp_path: Path) -> None:
    (tmp_path / "manifest.json").write_text("stale", encoding="utf-8")
    evidence = tmp_path / "scores.jsonl"
    evidence.write_text("{}\n", encoding="utf-8")
    assert packaged_evidence_files(tmp_path) == [evidence]
