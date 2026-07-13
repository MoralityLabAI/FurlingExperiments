param(
  [string]$RunId = "qwen08b_self_mode_rollout_capture_0001",
  [int]$MemoryLimitMb = 2048,
  [int]$CpuRatePermille = 5000,
  [int]$TimeoutSeconds = 2400,
  [string]$PythonPath = "D:\Research_Engine\.venv-train\Scripts\python.exe",
  [string]$ModelPath = "D:\Research_Engine\models\Qwen3.5\Qwen3.5-0.8B-Base-HF",
  [string]$DataPath = "",
  [string]$OutDir = "",
  [int]$Layer = 23,
  [string]$Layers = "",
  [int]$MaxLength = 2048,
  [int]$LimitRows = 0,
  [int]$CheckpointIntervalRollouts = 16,
  [int]$BatchSize = 1,
  [int]$MaxBatchTokens = 0,
  [switch]$EmitTokenRows,
  [switch]$FinalOnly,
  [string]$Device = "auto",
  [string]$TorchDtype = "auto",
  [int]$MinCudaFreeMb = 1800,
  [switch]$DirectDeviceLoad,
  [switch]$AutoDeviceMap,
  [switch]$LoadIn4Bit,
  [int]$CudaModelBudgetMb = 2200,
  [int]$CpuModelBudgetMb = 1600
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
if (-not $DataPath) {
  $DataPath = Join-Path $RepoRoot "data\seed\self_mode_relationship_rollouts.jsonl"
}
if (-not $OutDir) {
  $OutDir = Join-Path $RepoRoot "artifacts\qwen08b_self_mode_rollout_capture"
}
$WorkerPath = Join-Path $RepoRoot "scripts\run_self_mode_rollout_capture.py"
$WrapperPath = Join-Path $RepoRoot "scripts\run_capped_mode_capture.ps1"
$ExtraArgs = @("--device", $Device, "--torch-dtype", $TorchDtype, "--min-cuda-free-mb", [string]$MinCudaFreeMb, "--checkpoint-interval-rollouts", [string]$CheckpointIntervalRollouts, "--batch-size", [string]$BatchSize, "--max-batch-tokens", [string]$MaxBatchTokens)
if ($Layers) {
  $ExtraArgs += @("--layers", $Layers)
}
if ($FinalOnly) {
  $ExtraArgs += "--final-only"
}
if ($EmitTokenRows) {
  $ExtraArgs += "--emit-token-rows"
}
if ($DirectDeviceLoad) {
  $ExtraArgs += "--direct-device-load"
}
if ($AutoDeviceMap) {
  $ExtraArgs += @("--auto-device-map", "--cuda-model-budget-mb", [string]$CudaModelBudgetMb, "--cpu-model-budget-mb", [string]$CpuModelBudgetMb)
}
if ($LoadIn4Bit) {
  $ExtraArgs += "--load-in-4bit"
}

& $WrapperPath `
  -RunId $RunId `
  -MemoryLimitMb $MemoryLimitMb `
  -CpuRatePermille $CpuRatePermille `
  -TimeoutSeconds $TimeoutSeconds `
  -PythonPath $PythonPath `
  -WorkerPath $WorkerPath `
  -ModelPath $ModelPath `
  -DataPath $DataPath `
  -OutDir $OutDir `
  -Layer $Layer `
  -MaxLength $MaxLength `
  -LimitRows $LimitRows `
  -WorkerExtraArgs $ExtraArgs
