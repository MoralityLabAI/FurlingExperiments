param(
  [string]$RunId = "qwen08b_llama_gguf_residual_capture_0001",
  [int]$MemoryLimitMb = 2048,
  [int]$CpuRatePermille = 5000,
  [int]$TimeoutSeconds = 7200,
  [string]$PythonPath = "C:\Python311\python.exe",
  [string]$ModelPath = "D:\Research_Engine\models\Qwen3.5\Qwen3.5-0.8B\Qwen3.5-0.8B-Q4_K_M.gguf",
  [string]$DataPath = "",
  [string]$OutDir = "",
  [int]$Layer = 23,
  [string]$Layers = "",
  [int]$MaxLength = 2048,
  [int]$LimitRows = 0,
  [int]$StartRow = 0,
  [int]$CheckpointIntervalRollouts = 8,
  [int]$NGpuLayers = 0,
  [switch]$EmitTokenRows,
  [switch]$FinalOnly,
  [switch]$TokenizeOnly
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
if (-not $DataPath) {
  $DataPath = Join-Path $RepoRoot "artifacts\qwen08b_recruitment_blind_capture_handoff\capture_rollouts.jsonl"
}
if (-not $OutDir) {
  $OutDir = Join-Path $RepoRoot "artifacts\qwen08b_llama_gguf_residual_capture"
}
$ExtraArgs = @(
  "--checkpoint-interval-rollouts", [string]$CheckpointIntervalRollouts,
  "--n-gpu-layers", [string]$NGpuLayers,
  "--start-row", [string]$StartRow
)
if ($Layers) {
  $ExtraArgs += @("--layers", $Layers)
}
if ($EmitTokenRows) {
  $ExtraArgs += "--emit-token-rows"
}
if ($FinalOnly) {
  $ExtraArgs += "--final-only"
}
if ($TokenizeOnly) {
  $ExtraArgs += "--tokenize-only"
}

& (Join-Path $RepoRoot "scripts\run_capped_mode_capture.ps1") `
  -RunId $RunId `
  -MemoryLimitMb $MemoryLimitMb `
  -CpuRatePermille $CpuRatePermille `
  -TimeoutSeconds $TimeoutSeconds `
  -PythonPath $PythonPath `
  -WorkerPath (Join-Path $RepoRoot "scripts\run_llama_gguf_residual_capture.py") `
  -ModelPath $ModelPath `
  -DataPath $DataPath `
  -OutDir $OutDir `
  -Layer $Layer `
  -MaxLength $MaxLength `
  -LimitRows $LimitRows `
  -WorkerExtraArgs $ExtraArgs

exit $LASTEXITCODE
