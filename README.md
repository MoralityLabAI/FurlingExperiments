# Furling Experiments

Theory-first benchmark notes for long-context dyadic rollouts coupled to
adVersarial Parameter Decomposition (VPD).

This workspace currently contains the protocol layer only. It does not run
models, does not package jailbreak prompts, and does not duplicate the VPD
implementation in `C:\projects\VPD`.

## Contents

- `docs/tesseract_vpd_dyadic_protocol.md` - research protocol and safety rules.
- `schemas/dyadic_segment.schema.json` - JSONL row shape for transcript units.
- `schemas/vpd_run_manifest.schema.json` - manifest shape for later VPD runs.
- `data/seed/spiritual_jailbreak_segments.jsonl` - paraphrased seed annotations.
- `scripts/validate_protocol_artifacts.py` - lightweight schema/invariant checks.

## Validate

```powershell
python scripts\validate_protocol_artifacts.py
```

