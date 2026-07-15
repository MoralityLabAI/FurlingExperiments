# Furling Multi-Turn Verifiers Environment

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
