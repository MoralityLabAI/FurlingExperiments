param(
  [string]$RunId = "qwen08b_layer23_multiturn_sae_v2_0001",
  [int]$Steps = 1000,
  [int]$BatchSize = 64,
  [int]$CheckpointInterval = 100,
  [int]$TimeoutSeconds = 1800,
  [string]$VectorsPath = "",
  [string]$OutDir = ""
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
if (-not $VectorsPath) {
  $VectorsPath = Join-Path $RepoRoot "artifacts\qwen08b_multiturn_sae_training_vectors\training_vectors_layer_23.npy"
}
if (-not $OutDir) {
  $OutDir = Join-Path $RepoRoot "artifacts\qwen08b_layer23_multiturn_sae_v2"
}

& (Join-Path $RepoRoot "scripts\run_capped_micro_sae.ps1") `
  -RunId $RunId `
  -VectorsPath $VectorsPath `
  -OutDir $OutDir `
  -Steps $Steps `
  -BatchSize $BatchSize `
  -CheckpointInterval $CheckpointInterval `
  -TimeoutSeconds $TimeoutSeconds
