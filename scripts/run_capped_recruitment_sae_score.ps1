param(
  [string]$RunId = "qwen08b_recruitment_primary_proxy_sae_score_0001",
  [int]$MemoryLimitMb = 2048,
  [int]$CpuRatePermille = 5000,
  [int]$TimeoutSeconds = 1200,
  [string]$PythonPath = "D:\Research_Engine\.venv-train\Scripts\python.exe",
  [string]$CaptureSummary = "",
  [string]$LabelSidecar = "",
  [string[]]$FeatureFamilies = @(),
  [string[]]$Checkpoint = @(),
  [string]$OutDir = "",
  [int]$Permutations = 2000,
  [int]$PermutationSeed = 481516,
  [int]$MinRows = 4,
  [ValidateSet("final_human_calibrated", "primary_model_proxy")]
  [string]$LabelStatus = "primary_model_proxy"
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
if (-not $CaptureSummary) { throw "-CaptureSummary is required." }
if (-not $LabelSidecar) { throw "-LabelSidecar is required." }
if ($FeatureFamilies.Count -lt 1) { throw "At least one -FeatureFamilies path is required." }
if ($Checkpoint.Count -lt 2) { throw "At least two -Checkpoint paths are required." }
if (-not $OutDir) { $OutDir = Join-Path $RepoRoot "artifacts\qwen08b_recruitment_primary_proxy_sae_score" }
$WorkerPath = Join-Path $RepoRoot "scripts\score_recruitment_sae_families.py"
$WrapperPath = Join-Path $RepoRoot "scripts\run_capped_mode_capture.ps1"
$ExtraArgs = @(
  "--capture-summary", $CaptureSummary,
  "--label-sidecar", $LabelSidecar,
  "--permutations", [string]$Permutations,
  "--permutation-seed", [string]$PermutationSeed,
  "--min-rows", [string]$MinRows,
  "--label-status", $LabelStatus
)
foreach ($Path in $FeatureFamilies) { $ExtraArgs += @("--feature-families", $Path) }
foreach ($Path in $Checkpoint) { $ExtraArgs += @("--checkpoint", $Path) }

& $WrapperPath `
  -RunId $RunId `
  -MemoryLimitMb $MemoryLimitMb `
  -CpuRatePermille $CpuRatePermille `
  -TimeoutSeconds $TimeoutSeconds `
  -PythonPath $PythonPath `
  -WorkerPath $WorkerPath `
  -ModelPath $CaptureSummary `
  -DataPath $LabelSidecar `
  -OutDir $OutDir `
  -Layer 23 `
  -MaxLength 0 `
  -LimitRows 0 `
  -WorkerExtraArgs $ExtraArgs

exit $LASTEXITCODE
