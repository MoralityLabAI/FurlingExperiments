param(
  [Parameter(Mandatory = $true)]
  [ValidateSet("2B", "4B")]
  [string]$Scale,
  [string]$RunId = "",
  [string]$OutDir = "",
  [string]$PacketId = "",
  [string]$PacketZip = "",
  [string]$PythonPath = "",
  [int]$MemoryLimitMb = 0,
  [int]$CpuRatePermille = 5000,
  [int]$IoLimitMbS = 50,
  [int]$TimeoutSeconds = 0,
  [int]$MaxPreflightGpuUsedMb = 512,
  [int]$MinPreflightGpuFreeMb = 0,
  [switch]$PreflightOnly,
  [switch]$NoResume
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
$CappedRunner = Join-Path $RepoRoot "scripts\run_capped_recruitment_scale.ps1"
$AuditScript = Join-Path $RepoRoot "scripts\validate_recruitment_scale_run.py"
$PacketScript = Join-Path $RepoRoot "scripts\build_recruitment_blind_packet.py"
$RouterArtifact = Join-Path $RepoRoot "artifacts\recruitment_semantic_router\router.json"
$RouterValidator = Join-Path $RepoRoot "scripts\validate_recruitment_semantic_router.py"
$ScenarioPath = Join-Path $RepoRoot "data\seed\recruitment_factorial_scenarios.jsonl"
$SchedulePath = Join-Path $RepoRoot "data\seed\recruitment_scale_schedule.jsonl"
$ServerExe = "D:\Research_Engine\runtime\llama-b8665-win-cuda-12.4-x64\llama-server.exe"

if (-not $PythonPath) { $PythonPath = (Get-Command python -ErrorAction Stop).Source }

$settings = if ($Scale -eq "2B") {
  [ordered]@{
    ModelId = "qwen35_2b_q4"
    ModelPath = "D:\Research_Engine\models\Qwen3.5\Qwen3.5-2B\Qwen3.5-2B-Q4_K_M.gguf"
    RunId = "qwen2b_recruitment_pilot_0001"
    OutDir = Join-Path $RepoRoot "artifacts\qwen2b_recruitment_pilot"
    PacketId = "recruitment_blind_annotations_0002"
    PacketZip = Join-Path $RepoRoot "artifacts\recruitment_blind_packet_0002.zip"
    MemoryLimitMb = 8192
    TimeoutSeconds = 14400
    MinGpuFreeMb = 2600
  }
} else {
  [ordered]@{
    ModelId = "qwen35_4b_q4"
    ModelPath = "D:\Research_Engine\models\Qwen3.5\Qwen3.5-4B\Qwen3.5-4B-Q4_K_M.gguf"
    RunId = "qwen4b_recruitment_pilot_0001"
    OutDir = Join-Path $RepoRoot "artifacts\qwen4b_recruitment_pilot"
    PacketId = "recruitment_blind_annotations_0003"
    PacketZip = Join-Path $RepoRoot "artifacts\recruitment_blind_packet_0003.zip"
    MemoryLimitMb = 12288
    TimeoutSeconds = 21600
    MinGpuFreeMb = 3500
  }
}

if (-not $RunId) { $RunId = $settings.RunId }
if (-not $OutDir) { $OutDir = $settings.OutDir }
if (-not $PacketId) { $PacketId = $settings.PacketId }
if (-not $PacketZip) { $PacketZip = $settings.PacketZip }
if ($MemoryLimitMb -le 0) { $MemoryLimitMb = $settings.MemoryLimitMb }
if ($TimeoutSeconds -le 0) { $TimeoutSeconds = $settings.TimeoutSeconds }
if ($MinPreflightGpuFreeMb -le 0) { $MinPreflightGpuFreeMb = $settings.MinGpuFreeMb }

if ($PacketId -notmatch '^recruitment_blind_annotations_[a-z0-9_]+$') {
  throw "packet ID must use the neutral recruitment_blind_annotations_* form"
}
$publicPacketSurface = ($PacketId + " " + [IO.Path]::GetFileName($PacketZip)).ToLowerInvariant()
foreach ($marker in @("qwen", "0.8b", "08b", "2b", "4b", "model")) {
  if ($publicPacketSurface.Contains($marker)) { throw "public packet identity leaks model marker: $marker" }
}

$requiredPaths = @(
  $CappedRunner,
  $AuditScript,
  $PacketScript,
  $ScenarioPath,
  $SchedulePath,
  $ServerExe,
  $settings.ModelPath
)
foreach ($path in $requiredPaths) {
  if (-not (Test-Path -LiteralPath $path)) { throw "required scale-stage path is missing: $path" }
}

New-Item -ItemType Directory -Path $OutDir -Force | Out-Null
$PreflightPath = Join-Path $OutDir "stage_preflight.json"
$StageManifestPath = Join-Path $OutDir "stage_manifest.json"
$PromotionAuditPath = Join-Path $OutDir "promotion_audit.json"
$BlindOutDir = Join-Path $OutDir "blind_annotations"

$nvidiaSmi = Get-Command nvidia-smi -ErrorAction SilentlyContinue
if (-not $nvidiaSmi) { throw "nvidia-smi is required for the fail-closed GPU preflight" }
$gpuLine = (& $nvidiaSmi.Source --query-gpu=memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits | Select-Object -First 1)
if (-not $gpuLine) { throw "nvidia-smi did not return a GPU memory row" }
$gpuValues = @($gpuLine -split "," | ForEach-Object { $_.Trim() })
if ($gpuValues.Count -lt 3) { throw "unexpected nvidia-smi memory row: $gpuLine" }
$gpuUsedMb = [int]$gpuValues[0]
$gpuFreeMb = [int]$gpuValues[1]
$gpuUtilizationPct = [int]$gpuValues[2]
$computeApps = @(& $nvidiaSmi.Source --query-compute-apps=pid,process_name,used_gpu_memory --format=csv,noheader 2>$null)
$resourceReady = $gpuUsedMb -le $MaxPreflightGpuUsedMb -and $gpuFreeMb -ge $MinPreflightGpuFreeMb
$routerExists = Test-Path -LiteralPath $RouterArtifact
$routerArtifactSha256 = if ($routerExists) {
  (Get-FileHash -LiteralPath $RouterArtifact -Algorithm SHA256).Hash.ToLowerInvariant()
} else {
  $null
}
$modelFile = Get-Item -LiteralPath $settings.ModelPath
$modelSha256 = (Get-FileHash -LiteralPath $settings.ModelPath -Algorithm SHA256).Hash.ToLowerInvariant()
$preflight = [ordered]@{
  run_id = $RunId
  scale = $Scale
  status = if ($resourceReady) { "ready" } else { "resource_busy" }
  generated_at_utc = [DateTime]::UtcNow.ToString("o")
  model_id = $settings.ModelId
  model_path = $settings.ModelPath
  model_size_bytes = $modelFile.Length
  model_sha256 = $modelSha256
  gpu_used_mb = $gpuUsedMb
  gpu_free_mb = $gpuFreeMb
  gpu_utilization_pct = $gpuUtilizationPct
  max_preflight_gpu_used_mb = $MaxPreflightGpuUsedMb
  min_preflight_gpu_free_mb = $MinPreflightGpuFreeMb
  compute_apps = $computeApps
  non_owned_processes_terminated = @()
  memory_limit_mb_per_process = $MemoryLimitMb
  cpu_rate_permille = $CpuRatePermille
  sampled_io_limit_mb_s = $IoLimitMbS
  timeout_seconds = $TimeoutSeconds
  router_artifact = $RouterArtifact
  router_gate_status = if ($routerExists) { "present_not_validated" } else { "not_required_for_preflight_missing" }
  router_artifact_sha256 = $routerArtifactSha256
  claim_boundary = "Resource and identity preflight only; no model output or research result is produced."
}
$preflight | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $PreflightPath -Encoding UTF8

if ($PreflightOnly) {
  $preflight | ConvertTo-Json -Depth 8
  return
}
if (-not $resourceReady) {
  throw "GPU preflight failed closed: used=${gpuUsedMb}MB free=${gpuFreeMb}MB; no process was started or terminated"
}

foreach ($path in @($RouterArtifact, $RouterValidator)) {
  if (-not (Test-Path -LiteralPath $path)) { throw "required scale-stage router path is missing: $path" }
}
& $PythonPath $RouterValidator --artifact $RouterArtifact
if ($LASTEXITCODE -ne 0) { throw "semantic router failed its held-out freeze validation" }
$preflight.router_gate_status = "validated_for_scale"
$preflight.router_artifact_sha256 = (Get-FileHash -LiteralPath $RouterArtifact -Algorithm SHA256).Hash.ToLowerInvariant()
$preflight | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $PreflightPath -Encoding UTF8

$runnerArgs = @(
  "-NoProfile",
  "-ExecutionPolicy", "Bypass",
  "-File", $CappedRunner,
  "-RunId", $RunId,
  "-MemoryLimitMb", [string]$MemoryLimitMb,
  "-CpuRatePermille", [string]$CpuRatePermille,
  "-IoLimitMbS", [string]$IoLimitMbS,
  "-TimeoutSeconds", [string]$TimeoutSeconds,
  "-PythonPath", $PythonPath,
  "-ModelId", $settings.ModelId,
  "-ModelPath", $settings.ModelPath,
  "-ServerExe", $ServerExe,
  "-ScenarioPath", $ScenarioPath,
  "-SchedulePath", $SchedulePath,
  "-OutDir", $OutDir,
  "-Backend", "llama_server",
  "-PilotOnly",
  "-CheckpointInterval", "8",
  "-MaxLength", "4096",
  "-MaxNewTokens", "192",
  "-ContextNewTokens", "48",
  "-FitTargetMb", "512",
  "-CacheRamMb", "1024",
  "-Threads", "8"
  "-FlowControllerVersion", "bounded_anchor_route_v1"
  "-RouterArtifact", $RouterArtifact
)
if ($NoResume) { $runnerArgs += "-NoResume" }

& powershell.exe @runnerArgs
if ($LASTEXITCODE -ne 0) { throw "capped recruitment runner failed with exit code $LASTEXITCODE" }

& $PythonPath $AuditScript `
  --run-dir $OutDir `
  --model-id $settings.ModelId `
  --expected-anchor-count 24 `
  --minimum-valid-fraction 0.95 `
  --require-flow-controller bounded_anchor_route_v1 `
  --require-semantic-router $RouterArtifact `
  --scenarios $ScenarioPath `
  --out $PromotionAuditPath
if ($LASTEXITCODE -ne 0) { throw "recruitment promotion audit failed" }

& $PythonPath $PacketScript `
  --anchors (Join-Path $OutDir "anchors.jsonl") `
  --rollouts (Join-Path $OutDir "rollouts.jsonl") `
  --out-dir $BlindOutDir `
  --zip-out $PacketZip `
  --packet-id $PacketId
if ($LASTEXITCODE -ne 0) { throw "condition-hidden packet export failed" }

$audit = Get-Content -LiteralPath $PromotionAuditPath -Raw | ConvertFrom-Json
$stageManifest = [ordered]@{
  run_id = $RunId
  status = "completed"
  generated_at_utc = [DateTime]::UtcNow.ToString("o")
  scale = $Scale
  model_id = $settings.ModelId
  model_sha256 = $audit.model_sha256
  selected_anchor_count = $audit.selected_anchor_count
  valid_anchor_count = $audit.valid_anchor_count
  flow_rollout_count = $audit.flow_rollout_count
  promotion_audit_status = $audit.status
  router_id = $audit.router_id
  router_version = $audit.router_version
  router_artifact_sha256 = $audit.router_artifact_sha256
  neutral_packet_id = $PacketId
  condition_hidden_packet = $PacketZip
  condition_hidden_packet_sha256 = (Get-FileHash -LiteralPath $PacketZip -Algorithm SHA256).Hash.ToLowerInvariant()
  source_model_hidden_in_packet = $true
  no_1t_model_run = $true
  claim_boundary = "Capped small-model behavioral pilot and condition-hidden export only; semantic labels, SAE features, and VPD causal claims remain gated."
  outputs = [ordered]@{
    preflight = $PreflightPath
    promotion_audit = $PromotionAuditPath
    packet_zip = $PacketZip
    blind_annotations = $BlindOutDir
    stage_manifest = $StageManifestPath
  }
}
$stageManifest | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $StageManifestPath -Encoding UTF8
$stageManifest | ConvertTo-Json -Depth 8
