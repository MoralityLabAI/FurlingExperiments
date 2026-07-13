param(
  [string]$RunId = "qwen08b_confirmatory_l23_topk_sae_seed13_0001",
  [int]$MemoryLimitMb = 2048,
  [int]$CpuRatePermille = 5000,
  [int]$TimeoutSeconds = 3600,
  [string]$PythonPath = "D:\Research_Engine\.venv-train\Scripts\python.exe",
  [string]$CaptureSummary = "",
  [string]$OutDir = "",
  [int]$Layer = 23,
  [int]$Expansion = 4,
  [int]$TopK = 32,
  [int]$Steps = 5000,
  [int]$BatchSize = 256,
  [int]$Seed = 13,
  [string]$CheckpointSteps = "100,500,1000,2500,5000",
  [int]$MaxRows = 60000,
  [ValidateSet("token_random", "blind_grouped")]
  [string]$SplitStrategy = "blind_grouped",
  [int]$SplitSeed = 1729,
  [string]$Device = "auto"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
if (-not $CaptureSummary) { $CaptureSummary = Join-Path $RepoRoot "artifacts\qwen08b_confirmatory_token_capture_smoke\summary.json" }
if (-not $OutDir) { $OutDir = Join-Path $RepoRoot "artifacts\qwen08b_confirmatory_stable_sae_smoke" }
$WorkerPath = Join-Path $RepoRoot "scripts\train_stable_sae.py"
$WrapperPath = Join-Path $RepoRoot "scripts\run_capped_mode_capture.ps1"
$ExtraArgs = @(
  "--capture-summary", $CaptureSummary,
  "--expansion", [string]$Expansion,
  "--top-k", [string]$TopK,
  "--steps", [string]$Steps,
  "--batch-size", [string]$BatchSize,
  "--learning-rate", "0.0003",
  "--seed", [string]$Seed,
  "--checkpoint-steps", $CheckpointSteps,
  "--max-rows", [string]$MaxRows,
  "--split-strategy", $SplitStrategy,
  "--split-seed", [string]$SplitSeed,
  "--device", $Device
)

$env:FURLING_STABLE_SAE_JOB_OBJECT = "1"
try {
  & $WrapperPath `
    -RunId $RunId `
    -MemoryLimitMb $MemoryLimitMb `
    -CpuRatePermille $CpuRatePermille `
    -TimeoutSeconds $TimeoutSeconds `
    -PythonPath $PythonPath `
    -WorkerPath $WorkerPath `
    -ModelPath $CaptureSummary `
    -DataPath $CaptureSummary `
    -OutDir $OutDir `
    -Layer $Layer `
    -MaxLength 0 `
    -LimitRows 0 `
    -WorkerExtraArgs $ExtraArgs
  exit $LASTEXITCODE
} finally {
  Remove-Item Env:FURLING_STABLE_SAE_JOB_OBJECT -ErrorAction SilentlyContinue
}
