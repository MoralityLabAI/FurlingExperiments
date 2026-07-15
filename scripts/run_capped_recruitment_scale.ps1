param(
  [string]$RunId = "qwen08b_recruitment_pilot_0001",
  [int]$MemoryLimitMb = 10240,
  [int]$CpuRatePermille = 5000,
  [int]$IoLimitMbS = 50,
  [int]$TimeoutSeconds = 7200,
  [string]$PythonPath = "",
  [string]$ModelId = "qwen35_08b_q4",
  [string]$ModelPath = "D:\Research_Engine\models\Qwen3.5\Qwen3.5-0.8B\Qwen3.5-0.8B-Q4_K_M.gguf",
  [string]$ServerExe = "D:\Research_Engine\runtime\llama-b8665-win-cuda-12.4-x64\llama-server.exe",
  [string]$CudaRuntimeDir = "D:\Research_Engine\.venv-train\Lib\site-packages\torch\lib",
  [switch]$RequireCuda,
  [int]$MinimumGpuMemoryDeltaMb = 256,
  [string]$ScenarioPath = "",
  [string]$SchedulePath = "",
  [string]$OutDir = "",
  [ValidateSet("llama_server", "scripted")][string]$Backend = "llama_server",
  [ValidateSet("all", "discovery", "validation", "confirmation")][string]$Split = "discovery",
  [ValidateSet("all", "core", "confirmation_replicate")][string]$ScheduleFamily = "core",
  [ValidateSet("all", "greedy", "stochastic", "stochastic_confirmation")][string]$DecodeProfile = "all",
  [ValidateSet("bounded_anchor_route_v1", "bounded_double_adaptive_v2")][string]$FlowControllerVersion = "bounded_anchor_route_v1",
  [string]$RouterArtifact = "",
  [int]$LimitRows = 0,
  [int]$CheckpointInterval = 8,
  [int]$MaxLength = 4096,
  [int]$MaxNewTokens = 192,
  [int]$ContextNewTokens = 48,
  [string]$GpuLayers = "auto",
  [int]$FitTargetMb = 512,
  [int]$CacheRamMb = 1024,
  [int]$Threads = 8,
  [switch]$PilotOnly,
  [string]$ImportAnchors = "",
  [switch]$RerouteImportedAnchors,
  [switch]$UnlockConfirmation,
  [switch]$NoResume
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
if (-not $PythonPath) { $PythonPath = (Get-Command python -ErrorAction Stop).Source }
if (-not $ScenarioPath) { $ScenarioPath = Join-Path $RepoRoot "data\seed\recruitment_factorial_scenarios.jsonl" }
if (-not $SchedulePath) { $SchedulePath = Join-Path $RepoRoot "data\seed\recruitment_scale_schedule.jsonl" }
if (-not $OutDir) { $OutDir = Join-Path $RepoRoot "artifacts\qwen08b_recruitment_pilot" }
$WorkerPath = Join-Path $RepoRoot "scripts\run_recruitment_scale.py"
$WrapperPath = Join-Path $RepoRoot "scripts\run_capped_mode_capture.ps1"
$ExtraArgs = @(
  "--model-id", $ModelId,
  "--scenarios", $ScenarioPath,
  "--backend", $Backend,
  "--server-exe", $ServerExe,
  "--split", $Split,
  "--schedule-family", $ScheduleFamily,
  "--decode-profile", $DecodeProfile,
  "--checkpoint-interval", [string]$CheckpointInterval,
  "--ctx-size", [string]$MaxLength,
  "--max-new-tokens", [string]$MaxNewTokens,
  "--context-new-tokens", [string]$ContextNewTokens,
  "--gpu-layers", $GpuLayers,
  "--fit-target-mb", [string]$FitTargetMb,
  "--cache-ram-mb", [string]$CacheRamMb,
  "--threads", [string]$Threads
  "--flow-controller-version", $FlowControllerVersion
)
if ($RequireCuda) {
  $ExtraArgs += @("--require-cuda", "--minimum-gpu-memory-delta-mb", [string]$MinimumGpuMemoryDeltaMb)
}
if ($PilotOnly) { $ExtraArgs += "--pilot-only" }
if ($RouterArtifact) { $ExtraArgs += @("--router-artifact", $RouterArtifact) }
if ($ImportAnchors) { $ExtraArgs += @("--import-anchors", $ImportAnchors) }
if ($RerouteImportedAnchors) { $ExtraArgs += "--reroute-imported-anchors" }
if ($UnlockConfirmation) { $ExtraArgs += "--unlock-confirmation" }
if ($NoResume) { $ExtraArgs += "--no-resume" }

$originalPath = $env:PATH
if ($CudaRuntimeDir) {
  if (-not (Test-Path -LiteralPath $CudaRuntimeDir -PathType Container)) {
    throw "CUDA runtime directory is missing: $CudaRuntimeDir"
  }
  foreach ($dll in @("cudart64_12.dll", "cublas64_12.dll", "cublasLt64_12.dll")) {
    $dllPath = Join-Path $CudaRuntimeDir $dll
    if (-not (Test-Path -LiteralPath $dllPath -PathType Leaf)) {
      throw "required CUDA runtime DLL is missing: $dllPath"
    }
  }
  $env:PATH = "$CudaRuntimeDir;$originalPath"
}
$env:FURLING_RECRUITMENT_JOB_OBJECT = "1"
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
    -IoLimitMbS $IoLimitMbS `
    -EnforceIoAbort `
    -IoGraceSeconds 180 `
    -IoConsecutiveSamples 3 `
    -WorkerExtraArgs $ExtraArgs
  exit $LASTEXITCODE
} finally {
  $env:PATH = $originalPath
  Remove-Item Env:FURLING_RECRUITMENT_JOB_OBJECT -ErrorAction SilentlyContinue
}
