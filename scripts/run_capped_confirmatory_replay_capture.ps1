param(
  [string]$RunId = "qwen08b_confirmatory_replay_capture_smoke_0001",
  [int]$MemoryLimitMb = 2048,
  [int]$CpuRatePermille = 5000,
  [int]$TimeoutSeconds = 1200,
  [string]$PythonPath = "D:\Research_Engine\.venv-train\Scripts\python.exe",
  [string]$ModelPath = "D:\Research_Engine\models\Qwen3.5\Qwen3.5-0.8B-Instruct",
  [string]$RolloutsPath = "",
  [string]$OutDir = "",
  [string]$Layers = "0,8,16,23",
  [int]$LimitRows = 0,
  [int]$CheckpointIntervalRollouts = 8,
  [int]$BatchSize = 1,
  [int]$MaxBatchTokens = 0,
  [switch]$EmitTokenRows,
  [string]$Device = "auto"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
if (-not $RolloutsPath) { $RolloutsPath = Join-Path $RepoRoot "artifacts\qwen08b_confirmatory_live_smoke1\rollouts.jsonl" }
if (-not $OutDir) { $OutDir = Join-Path $RepoRoot "artifacts\qwen08b_confirmatory_replay_capture_smoke" }
$CaptureWrapper = Join-Path $RepoRoot "scripts\run_capped_self_mode_rollout_capture.ps1"

& $CaptureWrapper `
  -RunId $RunId `
  -MemoryLimitMb $MemoryLimitMb `
  -CpuRatePermille $CpuRatePermille `
  -TimeoutSeconds $TimeoutSeconds `
  -PythonPath $PythonPath `
  -ModelPath $ModelPath `
  -DataPath $RolloutsPath `
  -OutDir $OutDir `
  -Layers $Layers `
  -LimitRows $LimitRows `
  -CheckpointIntervalRollouts $CheckpointIntervalRollouts `
  -BatchSize $BatchSize `
  -MaxBatchTokens $MaxBatchTokens `
  -Device $Device `
  -EmitTokenRows:$EmitTokenRows

exit $LASTEXITCODE
