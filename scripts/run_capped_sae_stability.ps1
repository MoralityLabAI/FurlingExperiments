param(
  [string]$RunId = "qwen08b_confirmatory_l23_sae_stability_smoke_0001",
  [int]$MemoryLimitMb = 2048,
  [int]$CpuRatePermille = 5000,
  [int]$TimeoutSeconds = 1200,
  [string]$PythonPath = "D:\Research_Engine\.venv-train\Scripts\python.exe",
  [string[]]$Checkpoint = @(),
  [string]$CaptureSummary = "",
  [string]$OutDir = "",
  [int]$Layer = 23,
  [double]$CosineThreshold = 0.80,
  [double]$CorrelationThreshold = 0.70,
  [int]$ChunkSize = 256
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
if (-not $CaptureSummary) { $CaptureSummary = Join-Path $RepoRoot "artifacts\qwen08b_confirmatory_token_capture_smoke\summary.json" }
if (-not $OutDir) { $OutDir = Join-Path $RepoRoot "artifacts\qwen08b_confirmatory_sae_stability_smoke" }
if ($Checkpoint.Count -lt 2) { throw "At least two -Checkpoint values are required." }
$WorkerPath = Join-Path $RepoRoot "scripts\match_sae_feature_families.py"
$WrapperPath = Join-Path $RepoRoot "scripts\run_capped_mode_capture.ps1"
$ExtraArgs = @(
  "--capture-summary", $CaptureSummary,
  "--cosine-threshold", [string]$CosineThreshold,
  "--correlation-threshold", [string]$CorrelationThreshold,
  "--chunk-size", [string]$ChunkSize
)
foreach ($Path in $Checkpoint) { $ExtraArgs += @("--checkpoint", $Path) }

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
