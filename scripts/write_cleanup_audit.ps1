param(
  [Parameter(Mandatory = $true)][string]$RunId,
  [Parameter(Mandatory = $true)][string]$OutDir,
  [Parameter(Mandatory = $true)][string]$PidFile
)

$ErrorActionPreference = "Stop"
$CleanupSummary = Join-Path $OutDir "cleanup_summary.json"

function Get-MemorySnapshot {
  $os = Get-CimInstance Win32_OperatingSystem
  $totalGb = [math]::Round($os.TotalVisibleMemorySize / 1MB, 3)
  $freeGb = [math]::Round($os.FreePhysicalMemory / 1MB, 3)
  return @{
    total_gb = $totalGb
    free_gb = $freeGb
    used_gb = [math]::Round($totalGb - $freeGb, 3)
    pct_used = [math]::Round((($totalGb - $freeGb) / $totalGb) * 100, 1)
  }
}

function Get-GpuSnapshot {
  try {
    $gpu = & nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader 2>$null
    $apps = & nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>$null
    return @{ available = $true; gpu = @($gpu); compute_apps = @($apps) }
  } catch {
    return @{ available = $false; gpu = @(); compute_apps = @() }
  }
}

$ownedPids = @()
if (Test-Path $PidFile) {
  $pidPayload = Get-Content -LiteralPath $PidFile -Raw | ConvertFrom-Json
  $ownedPids = @($pidPayload.owned_pids)
}

$lingering = @()
foreach ($ownedPid in $ownedPids) {
  $p = Get-Process -Id $ownedPid -ErrorAction SilentlyContinue
  if ($p) { $lingering += $ownedPid }
}

$suspect = @(Get-CimInstance Win32_Process |
  Where-Object { $_.Name -match 'python|llama' -and ($ownedPids -notcontains $_.ProcessId) } |
  Select-Object ProcessId, ParentProcessId, Name, CommandLine)

$summary = @{
  run_id = $RunId
  ts_utc = (Get-Date).ToUniversalTime().ToString("o")
  owned_pids = $ownedPids
  lingering_owned_pids = $lingering
  memory = Get-MemorySnapshot
  gpu = Get-GpuSnapshot
  suspect_training_processes = $suspect
  suspect_policy = "unrelated background jobs are recorded and left alone"
  cleanup_passed = ($lingering.Count -eq 0)
}
($summary | ConvertTo-Json -Depth 8) | Set-Content -LiteralPath $CleanupSummary -Encoding UTF8
Write-Output "cleanup audit written: $CleanupSummary (passed=$($summary.cleanup_passed))"
