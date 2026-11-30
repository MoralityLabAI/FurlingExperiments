# FURL-STATE-01 Verifiers environment

Install from the repository checkout in Linux/WSL:
    uv pip install -e environments/furling_state_persistence
    eval @ environments/furling_state_persistence/eval_smoke.toml --dry-run
    eval @ environments/furling_state_persistence/eval_smoke.toml

The config runs the first discovery pair. The model endpoint must already be running.
The adapter follows the repository's typed Verifiers 0.2 Task/Taskset/User
pattern; runtime qualification is pending. Keep the checkout available to the
editable package. For a larger evaluation set max_turns >= the longest
selected length and choose an even num_tasks that retains complete pairs.

The standalone controller uses Python's standard library:
    PYTHONPATH=src python -m furling_verifiers.state_persistence
    PYTHONPATH=src python -m pytest tests/test_state_persistence.py -q

The simulator never includes target probabilities or case IDs in model prompts.
It tracks validity, exact turn completion, pre-update, immediate, post-update
and final scores. Only the declared public task is evaluated. Pair diagnostics
are computed offline with compare_pair after checking model and decode metadata
and verifying complete matched coverage. Framework rollouts currently run
independently; exact generated-prefix forking is a separate future stage.

The confirmation flag is an execution guard, not a secrecy mechanism; source
templates are visible. Freeze new held-out topic/wording families for genuine
prospective generalization before training or tuning on this version.
