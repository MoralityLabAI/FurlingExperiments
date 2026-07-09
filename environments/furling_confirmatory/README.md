# Furling Confirmatory Environment

This Verifiers environment implements the benign, mode-neutral confirmatory
dyadic protocol. It exposes `load_environment(...)`, uses four fixed primary
assistant turns, and reserves an optional fifth turn for recusal or off-schema
repair.

The native Windows `verifiers 0.1.11.dev1` installation currently fails while
importing the Unix-only `fcntl` dependency through `prime_tunnel`. Install and
run this environment in the pinned WSL lane; do not patch the global Windows
site-packages tree.

Confirmation topics require `unlock_confirmation=True` and remain sealed until
the rollout, annotation, scoring, and intervention pipeline is frozen.
