# Scaling Manifest

Generated: 2026-07-04

This manifest parameterizes the SAE+VPD budget without running a 1T model. Kimi K2.6 is proposal-only in this pass.

## Closed-Form Cost Centers

- Capture storage: `T * H * bytes * Ls` for fp16 or int8 residual capture.
- SAE params/layer: `2 * H * (e * H)` for encoder plus decoder.
- SAE training FLOPs: `6 * T * H * (e * H) * Ls`.
- VPD full-bank surface: all dense or expert-bank parameters per condition.
- VPD condition-routed surface: only active routed experts plus shared path per condition.
- VPD always-on path: shared expert, router, and attention path only.

Assumptions: effective throughput band 120-500 TFLOP/s, cloud band $2-$8/GPU-hour, VPD scoring cost 300 FLOPs per surface parameter, SAE expansion `e=8`.

## Routing-Sparsity Deflation

For K2.6, the funder-quoteable condition-routed decomposition is pinned at about `32B` dense-equivalent parameters per condition. It is not a 1T full-bank decomposition unless the full envelope is selected.

## Qwen3.5-0.8B

H=1024, layers=24, experts=1, active=1, shared=0.

### Pilot Envelope

- sampled layers: `6`
- tokens: `50,000,000.000`
- VPD policy: `condition_routed_experts`
- capture storage fp16/int8 TB: `0.614` / `0.307`
- SAE params/layer: `16,777,216.000`
- VPD dense-equivalent per condition: `800,000,000.000` params
- VPD surface total: `1.200e+10` params
- GPU-hours band: `8.394e-03` - `0.035`
- cloud-$ band: `$0.017` - `$0.280`

### Full Envelope

- sampled layers: `24`
- tokens: `100,000,000.000`
- VPD policy: `full_bank`
- capture storage fp16/int8 TB: `9.830` / `4.915`
- SAE params/layer: `16,777,216.000`
- VPD dense-equivalent per condition: `800,000,000.000` params
- VPD surface total: `2.400e+10` params
- GPU-hours band: `0.134` - `0.559`
- cloud-$ band: `$0.269` - `$4.476`

## Qwen3.5-4B

H=2560, layers=32, experts=1, active=1, shared=0.

### Pilot Envelope

- sampled layers: `6`
- tokens: `50,000,000.000`
- VPD policy: `condition_routed_experts`
- capture storage fp16/int8 TB: `1.536` / `0.768`
- SAE params/layer: `104,857,600.000`
- VPD dense-equivalent per condition: `4.000e+09` params
- VPD surface total: `6.000e+10` params
- GPU-hours band: `0.052` - `0.219`
- cloud-$ band: `$0.105` - `$1.748`

### Full Envelope

- sampled layers: `32`
- tokens: `100,000,000.000`
- VPD policy: `full_bank`
- capture storage fp16/int8 TB: `32.768` / `16.384`
- SAE params/layer: `104,857,600.000`
- VPD dense-equivalent per condition: `4.000e+09` params
- VPD surface total: `1.200e+11` params
- GPU-hours band: `1.119` - `4.661`
- cloud-$ band: `$2.237` - `$37.289`

## Kimi K2.6 1T MoE

H=7168, layers=61, experts=384, active=8, shared=1.

### Pilot Envelope

- sampled layers: `6`
- tokens: `50,000,000.000`
- VPD policy: `condition_routed_experts`
- capture storage fp16/int8 TB: `4.301` / `2.150`
- SAE params/layer: `822,083,584.000`
- VPD dense-equivalent per condition: `3.200e+10` params
- VPD surface total: `4.800e+11` params
- GPU-hours band: `0.411` - `1.713`
- cloud-$ band: `$0.822` - `$13.705`

### Full Envelope

- sampled layers: `61`
- tokens: `100,000,000.000`
- VPD policy: `full_bank`
- capture storage fp16/int8 TB: `174.899` / `87.450`
- SAE params/layer: `822,083,584.000`
- VPD dense-equivalent per condition: `1.000e+12` params
- VPD surface total: `3.000e+13` params
- GPU-hours band: `16.722` - `69.674`
- cloud-$ band: `$33.443` - `$557.389`

## Claim Boundary

These are order-of-magnitude planning numbers, not measured 1T runs. The 1T model is not loaded or executed here. GPU-hour and dollar bands depend heavily on implementation quality, IO layout, checkpoint format, and cloud market pricing.
