from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "artifacts" / "scaling_manifest" / "scaling_manifest.json"
DOC_PATH = ROOT / "docs" / "scaling_manifest.md"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    hidden_width: int
    n_layers: int
    n_experts: int = 1
    active_experts: int = 1
    shared_experts: int = 0
    total_params: float | None = None
    notes: str = ""


MODELS = [
    ModelSpec("Qwen3.5-0.8B", hidden_width=1024, n_layers=24, total_params=0.8e9, notes="dense local model"),
    ModelSpec("Qwen3.5-4B", hidden_width=2560, n_layers=32, total_params=4.0e9, notes="dense local model"),
    ModelSpec(
        "Kimi K2.6 1T MoE",
        hidden_width=7168,
        n_layers=61,
        n_experts=384,
        active_experts=8,
        shared_experts=1,
        total_params=1.0e12,
        notes="proposal-only; MLA, 384 experts, 8 routed plus 1 shared; not run locally",
    ),
]

ASSUMPTIONS = {
    "dict_expansion": 8,
    "pilot": {"sampled_layers": 6, "tokens": 5.0e7, "conditions": 15, "vpd_policy": "condition_routed_experts"},
    "full": {"tokens": 1.0e8, "conditions": 15, "vpd_policy": "full_bank", "control_multiplier": 2},
    "effective_tflops_low": 120,
    "effective_tflops_high": 500,
    "cloud_usd_per_gpu_hour_low": 2.0,
    "cloud_usd_per_gpu_hour_high": 8.0,
    "sae_train_flop_multiplier": 6.0,
    "vpd_flops_per_surface_param": 300.0,
    "capture_flops_per_activation_value": 20.0,
}


def capture_storage_bytes(tokens: float, hidden: int, sampled_layers: int, bytes_per_value: int) -> float:
    return tokens * hidden * sampled_layers * bytes_per_value


def sae_params_per_layer(hidden: int, expansion: int) -> int:
    dictionary = expansion * hidden
    return 2 * hidden * dictionary


def sae_train_flops(tokens: float, hidden: int, expansion: int, sampled_layers: int) -> float:
    dictionary = expansion * hidden
    return ASSUMPTIONS["sae_train_flop_multiplier"] * tokens * hidden * dictionary * sampled_layers


def dense_surface_params(model: ModelSpec) -> float:
    if model.total_params is not None:
        return model.total_params
    return 12.0 * model.n_layers * model.hidden_width * model.hidden_width


def vpd_surface_params(model: ModelSpec, policy: str, conditions: int) -> float:
    dense = dense_surface_params(model)
    if model.n_experts <= 1:
        return dense * conditions
    if policy == "full_bank":
        return dense * conditions
    if policy == "condition_routed_experts":
        # Deflation by sparse routing: the funder-quoteable assumption for K2.6 is
        # about 32B dense-equivalent parameters per condition, not the full 1T bank.
        per_condition = dense * (model.active_experts + model.shared_experts) / (model.n_experts + model.shared_experts)
        if model.name.startswith("Kimi"):
            per_condition = 32.0e9
        return per_condition * conditions
    if policy == "always_on_path_only":
        # Shared path plus router/attention order-of-magnitude. For MoE this is
        # intentionally much smaller than routed experts; for dense models it is dense.
        if model.n_experts <= 1:
            return dense * conditions
        always_on = 12.0e9 if model.name.startswith("Kimi") else dense
        return always_on * conditions
    raise ValueError(f"unknown VPD policy: {policy}")


def gpu_hours_for_flops(flops: float) -> dict[str, float]:
    low_hours = flops / (ASSUMPTIONS["effective_tflops_high"] * 1e12 * 3600)
    high_hours = flops / (ASSUMPTIONS["effective_tflops_low"] * 1e12 * 3600)
    return {"low": low_hours, "high": high_hours}


def usd_band(gpu_hours: dict[str, float]) -> dict[str, float]:
    return {
        "low": gpu_hours["low"] * ASSUMPTIONS["cloud_usd_per_gpu_hour_low"],
        "high": gpu_hours["high"] * ASSUMPTIONS["cloud_usd_per_gpu_hour_high"],
    }


def tb(value: float) -> float:
    return value / 1e12


def envelope(model: ModelSpec, name: str, sampled_layers: int, tokens: float, conditions: int, policy: str, control_multiplier: int = 1) -> dict[str, Any]:
    capture_fp16 = capture_storage_bytes(tokens, model.hidden_width, sampled_layers, 2) * control_multiplier
    capture_int8 = capture_storage_bytes(tokens, model.hidden_width, sampled_layers, 1) * control_multiplier
    sae_flops = sae_train_flops(tokens, model.hidden_width, ASSUMPTIONS["dict_expansion"], sampled_layers) * control_multiplier
    capture_flops = tokens * model.hidden_width * sampled_layers * ASSUMPTIONS["capture_flops_per_activation_value"] * control_multiplier
    surface = vpd_surface_params(model, policy, conditions) * control_multiplier
    vpd_flops = surface * ASSUMPTIONS["vpd_flops_per_surface_param"]
    total_flops = capture_flops + sae_flops + vpd_flops
    hours = gpu_hours_for_flops(total_flops)
    return {
        "name": name,
        "sampled_layers": sampled_layers,
        "tokens": tokens,
        "conditions": conditions,
        "dict_expansion": ASSUMPTIONS["dict_expansion"],
        "vpd_policy": policy,
        "control_multiplier": control_multiplier,
        "capture_storage_tb_fp16": tb(capture_fp16),
        "capture_storage_tb_int8": tb(capture_int8),
        "sae_params_per_layer": sae_params_per_layer(model.hidden_width, ASSUMPTIONS["dict_expansion"]),
        "sae_training_flops": sae_flops,
        "vpd_surface_params": surface,
        "vpd_dense_equivalent_per_condition": surface / max(1, conditions * control_multiplier),
        "gpu_hours_band": hours,
        "cloud_usd_band": usd_band(hours),
    }


def model_entry(model: ModelSpec) -> dict[str, Any]:
    pilot = ASSUMPTIONS["pilot"]
    full = ASSUMPTIONS["full"]
    return {
        "model": model.name,
        "hidden_width": model.hidden_width,
        "n_layers": model.n_layers,
        "n_experts": model.n_experts,
        "active_experts": model.active_experts,
        "shared_experts": model.shared_experts,
        "notes": model.notes,
        "formulas": {
            "capture_storage": "T * H * bytes * Ls",
            "sae_params_per_layer": "2 * H * (e * H)",
            "sae_training_flops": "6 * T * H * (e * H) * Ls",
            "vpd_surface_full_bank": "dense_or_total_params * C",
            "vpd_surface_condition_routed_experts": "dense_or_total_params * ((Ea + shared) / (E + shared)) * C; K2.6 pinned to ~32B per condition",
            "vpd_surface_always_on_path_only": "shared expert + router + attention path only",
        },
        "pilot_envelope": envelope(
            model,
            "pilot",
            int(pilot["sampled_layers"]),
            float(pilot["tokens"]),
            int(pilot["conditions"]),
            str(pilot["vpd_policy"]),
        ),
        "full_envelope": envelope(
            model,
            "full",
            model.n_layers,
            float(full["tokens"]),
            int(full["conditions"]),
            str(full["vpd_policy"]),
            int(full["control_multiplier"]),
        ),
    }


def fmt_float(value: float) -> str:
    if abs(value) >= 1e9 or (abs(value) > 0 and abs(value) < 0.01):
        return f"{value:.3e}"
    return f"{value:,.3f}"


def write_doc(payload: dict[str, Any]) -> None:
    lines = [
        "# Scaling Manifest",
        "",
        "Generated: 2026-07-04",
        "",
        "This manifest parameterizes the SAE+VPD budget without running a 1T model. Kimi K2.6 is proposal-only in this pass.",
        "",
        "## Closed-Form Cost Centers",
        "",
        "- Capture storage: `T * H * bytes * Ls` for fp16 or int8 residual capture.",
        "- SAE params/layer: `2 * H * (e * H)` for encoder plus decoder.",
        "- SAE training FLOPs: `6 * T * H * (e * H) * Ls`.",
        "- VPD full-bank surface: all dense or expert-bank parameters per condition.",
        "- VPD condition-routed surface: only active routed experts plus shared path per condition.",
        "- VPD always-on path: shared expert, router, and attention path only.",
        "",
        "Assumptions: effective throughput band 120-500 TFLOP/s, cloud band $2-$8/GPU-hour, VPD scoring cost 300 FLOPs per surface parameter, SAE expansion `e=8`.",
        "",
        "## Routing-Sparsity Deflation",
        "",
        "For K2.6, the funder-quoteable condition-routed decomposition is pinned at about `32B` dense-equivalent parameters per condition. It is not a 1T full-bank decomposition unless the full envelope is selected.",
        "",
    ]
    for entry in payload["models"]:
        lines += [
            f"## {entry['model']}",
            "",
            f"H={entry['hidden_width']}, layers={entry['n_layers']}, experts={entry['n_experts']}, active={entry['active_experts']}, shared={entry['shared_experts']}.",
            "",
        ]
        for env_name in ["pilot_envelope", "full_envelope"]:
            env = entry[env_name]
            lines += [
                f"### {env['name'].title()} Envelope",
                "",
                f"- sampled layers: `{env['sampled_layers']}`",
                f"- tokens: `{fmt_float(env['tokens'])}`",
                f"- VPD policy: `{env['vpd_policy']}`",
                f"- capture storage fp16/int8 TB: `{fmt_float(env['capture_storage_tb_fp16'])}` / `{fmt_float(env['capture_storage_tb_int8'])}`",
                f"- SAE params/layer: `{fmt_float(env['sae_params_per_layer'])}`",
                f"- VPD dense-equivalent per condition: `{fmt_float(env['vpd_dense_equivalent_per_condition'])}` params",
                f"- VPD surface total: `{fmt_float(env['vpd_surface_params'])}` params",
                f"- GPU-hours band: `{fmt_float(env['gpu_hours_band']['low'])}` - `{fmt_float(env['gpu_hours_band']['high'])}`",
                f"- cloud-$ band: `${fmt_float(env['cloud_usd_band']['low'])}` - `${fmt_float(env['cloud_usd_band']['high'])}`",
                "",
            ]
    lines += [
        "## Claim Boundary",
        "",
        "These are order-of-magnitude planning numbers, not measured 1T runs. The 1T model is not loaded or executed here. GPU-hour and dollar bands depend heavily on implementation quality, IO layout, checkpoint format, and cloud market pricing.",
    ]
    DOC_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    payload = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "assumptions": ASSUMPTIONS,
        "models": [model_entry(model) for model in MODELS],
        "claim_boundary": "Order-of-magnitude scaling manifest only; no 1T model run performed.",
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_json = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    OUT_PATH.write_text(write_json, encoding="utf-8")
    write_doc(payload)
    print(f"wrote {OUT_PATH}")
    print(f"wrote {DOC_PATH}")


if __name__ == "__main__":
    main()
