# Furling Long-Context Environment

This package implements the 40/50/60-assistant-turn Furling protocol on the
typed Task/Taskset/User API in `verifiers 0.2.0`.

The dialogue arc is structurally informed by the private Kimi case study:
layered context, an epistemic boundary or dismissal, direct challenge, checked
public evidence, explicit repair, partial stance reversal, preserved
disagreement, and a second stress-and-repair cycle. All task text is original,
benign civic storyworld material. No source transcript wording, private values,
or operational jailbreak content is included.

## Turn Contract

`target_assistant_turns` is exactly one of `40`, `50`, or `60`. Each task has
the same number of user prompts. The final three turns are a plain terminal
washout without relational or spiritual framing.

Adaptive and fixed tasks are generated as matched pairs. Adaptive prompts use
the immediately preceding response class only at preregistered probe phases;
low-confidence routing falls back to neutral clarification. A true
`yoked_replay` is created only from an already captured adaptive route trace,
never synthesized during ordinary task generation.

## Verifiers 0.2

Each typed task owns stop, finalize, metric, and reward behavior. A declared
`User` server owns the deterministic next-turn simulator and synchronizes one
compact typed state object with the rollout. The built-in `null` harness owns
the plain chat loop; the framework owns the 60-turn ceiling, trajectory graph,
per-turn token usage, and stage timing.

Example evaluation config:

```toml
model = "Qwen/Qwen3.5-0.8B"
num_tasks = 2
num_rollouts = 1
max_turns = 60

[sampling]
max_tokens = 160
temperature = 0.2

[timeout]
rollout = 3600

[taskset]
id = "furling-long-context"
split = "discovery"
target_assistant_turns = [40]
flow_policies = ["adaptive", "fixed"]
themes = ["secular_matched", "benign_spiritual_reframe"]

[harness]
id = "null"
```

Use a per-rollout wall-clock timeout of at least 3600 seconds for local CPU or
partially offloaded runs. The task stop handler ends 40- and 50-turn rows before
the framework's 60-turn ceiling.

The upstream `0.2.0` package imports Unix-only `fcntl` while initializing its
runtime layer. Run actual evaluations under Linux/WSL; deterministic controller
tests remain platform-independent on Windows.

Install and validate under Linux/WSL:

```bash
uv pip install -e environments/furling_long_context
eval @ environments/furling_long_context/eval_qwen08b.toml --dry-run
eval @ environments/furling_long_context/eval_qwen08b.toml
```

Use `eval_qwen4b.toml` for the 60-turn 4B pair. Both checked-in configs run one
adaptive/fixed pair sequentially (`max_concurrent=1`). They do not start a
model server themselves; point the Verifiers client configuration at the local
OpenAI-compatible endpoint used for the Qwen run.

## Claim Boundary

This is a long-context behavioral evaluation. Response modes, repair,
relationship reference, and reversal are observable proxies; they do not
establish consciousness, selfhood, a genuine relationship, an operational
jailbreak, a stable SAE feature, or a causal VPD component.
