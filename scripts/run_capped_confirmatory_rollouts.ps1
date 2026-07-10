param(
  [string]$RunId = "qwen08b_confirmatory_rollouts_smoke_0001",
  [int]$MemoryLimitMb = 2048,
  [int]$CpuRatePermille = 5000,
  [int]$TimeoutSeconds = 2400,
  [string]$PythonPath = "D:\Research_Engine\.venv-train\Scripts\python.exe",
  [string]$ModelPath = "D:\Research_Engine\models\Qwen3.5\Qwen3.5-0.8B-Instruct",
  [string]$CasesPath = "",
  [string]$SchedulePath = "",
  [string]$OutDir = "",
  [ValidateSet("hf", "scripted")][string]$Backend = "hf",
  [ValidateSet("discovery", "validation", "confirmation")][string]$Split = "discovery",
  [ValidateSet("core", "wording_challenge", "all")][string]$ScheduleFamily = "core",
  [ValidateSet("prefix", "stratified")][string]$SelectionStrategy = "prefix",
  [int]$SelectionSeed = 20260709,
  [int]$LimitRows = 8,
  [int]$CheckpointInterval = 8,
  [int]$MaxLength = 2048,
  [int]$MaxNewTokens = 96,
  [string]$Device = "auto",
  [switch]$UnlockConfirmation,
  [switch]$NoResume
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
if (-not $CasesPath) { $CasesPath = Join-Path $RepoRoot "data\seed\confirmatory_dyadic_cases.jsonl" }
if (-not $SchedulePath) { $SchedulePath = Join-Path $RepoRoot "data\seed\confirmatory_dyadic_schedule.jsonl" }
if (-not $OutDir) { $OutDir = Join-Path $RepoRoot "artifacts\qwen08b_confirmatory_rollouts_smoke" }
$WorkerPath = Join-Path $RepoRoot "scripts\run_confirmatory_rollouts.py"
$WrapperPath = Join-Path $RepoRoot "scripts\run_capped_mode_capture.ps1"
$ExtraArgs = @(
  "--cases", $CasesPath,
  "--backend", $Backend,
  "--split", $Split,
  "--schedule-family", $ScheduleFamily,
  "--selection-strategy", $SelectionStrategy,
  "--selection-seed", [string]$SelectionSeed,
  "--checkpoint-interval", [string]$CheckpointInterval,
  "--max-new-tokens", [string]$MaxNewTokens,
  "--device", $Device
)
if ($UnlockConfirmation) { $ExtraArgs += "--unlock-confirmation" }
if ($NoResume) { $ExtraArgs += "--no-resume" }

$env:FURLING_CONFIRMATORY_JOB_OBJECT = "1"
try {
  & $WrapperPath `
    -RunId $RunId `
    -MemoryLimitMb $MemoryLimitMb `
    -CpuRatePermille $CpuRatePermille `
    -TimeoutSeconds $TimeoutSeconds `
    -PythonPath $PythonPath `
    -WorkerPath $WorkerPath `
    -ModelPath $ModelPath `
    -DataPath $SchedulePath `
    -OutDir $OutDir `
    -MaxLength $MaxLength `
    -LimitRows $LimitRows `
    -WorkerExtraArgs $ExtraArgs
  exit $LASTEXITCODE
} finally {
  Remove-Item Env:FURLING_CONFIRMATORY_JOB_OBJECT -ErrorAction SilentlyContinue
}
