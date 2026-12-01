# FURL-STATE-02–08 extensions

Run from this directory with Python 3.10+.

    python state_extensions.py
    python replay_env.py selftest
    python replay_env.py export --split discovery > discovery.jsonl
    python replay_env.py score --split discovery --responses responses.jsonl

The external runner should send only each packet's prompt to the selected
model, keep the packet ID and SHA-256, and emit one JSONL object per reply
with exactly id, prompt_sha256, model, decode_id, response. Response is a
string containing the model's JSON answer. A run should use an independently
recorded immutable checkpoint and canonical decode configuration identifier.
The export and score commands do not invoke any inference endpoint.

CPU toy experiments additionally require PyTorch:

    python toy_mechanistic.py > toy_receipt.json
    python gated_control.py > gate_receipt.json

Both scripts use one Torch thread and fixed seeds. The results in
reports/furl_state_02_08_cpu.md are local synthetic receipts, with no
live Qwen or actual BPD/VPD claim. No original v1 files are modified.
