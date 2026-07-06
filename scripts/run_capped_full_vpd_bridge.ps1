param(
  [string]$RunId = "furling_hrm_text_full_vpd_0001",
  [int]$MemoryLimitMb = 2048,
  [int]$CpuRatePermille = 5000,
  [int]$TimeoutSeconds = 7200,
  [string]$PythonPath = "D:\projects\VDP\.venv\Scripts\python.exe",
  [string]$GpuPythonPath = "C:\Python311\python.exe",
  [string]$VpdRepo = "D:\projects\VDP",
  [string]$WorkerPath = "",
  [string]$VpdOutRoot = "D:\Research_Engine\runs\furling_full_vpd",
  [string]$OutDir = "",
  [int]$Steps = 1000,
  [int]$MaxSeqLen = 512,
  [int]$RustAuditRows = 32,
  [int]$RustAuditModules = 4,
  [int]$RustThreads = 8,
  [int]$LayerCount = 16,
  [int]$LayerWindowSize = 1,
  [int]$LayerWindowOverlap = 0
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
if (-not $WorkerPath) {
  $WorkerPath = Join-Path $VpdRepo "scripts\run_hrm_text_vpd_full.py"
}
if (-not $OutDir) {
  $OutDir = Join-Path $RepoRoot "artifacts\furling_full_vpd_bridge_run"
}
$EventLog = Join-Path $OutDir "wrapper_events.jsonl"
$WrapperSummary = Join-Path $OutDir "wrapper_summary.json"
$PidFile = Join-Path $OutDir "owned_pids.json"
$Stdout = Join-Path $OutDir "worker.stdout.log"
$Stderr = Join-Path $OutDir "worker.stderr.log"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

function Write-Event {
  param([hashtable]$Payload)
  $row = [ordered]@{ ts = (Get-Date).ToUniversalTime().ToString("o") }
  foreach ($key in $Payload.Keys) { $row[$key] = $Payload[$key] }
  ($row | ConvertTo-Json -Compress -Depth 8) | Add-Content -LiteralPath $EventLog -Encoding UTF8
}

function Write-Summary {
  param([hashtable]$Payload)
  ($Payload | ConvertTo-Json -Depth 8) | Set-Content -LiteralPath $WrapperSummary -Encoding UTF8
}

function Get-DescendantProcessIds {
  param([int]$RootPid)
  $seen = @{}
  $queue = New-Object System.Collections.Generic.Queue[int]
  $queue.Enqueue($RootPid)
  while ($queue.Count -gt 0) {
    $current = $queue.Dequeue()
    if ($seen.ContainsKey($current)) { continue }
    $seen[$current] = $true
    Get-CimInstance Win32_Process -Filter "ParentProcessId=$current" -ErrorAction SilentlyContinue | ForEach-Object {
      $childPid = [int]$_.ProcessId
      if (-not $seen.ContainsKey($childPid)) {
        $queue.Enqueue($childPid)
      }
    }
  }
  return @($seen.Keys | Sort-Object)
}

Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;

public static class JobObject {
  [DllImport("kernel32.dll", CharSet = CharSet.Unicode)]
  public static extern IntPtr CreateJobObject(IntPtr lpJobAttributes, string lpName);

  [DllImport("kernel32.dll")]
  public static extern bool AssignProcessToJobObject(IntPtr hJob, IntPtr hProcess);

  [DllImport("kernel32.dll")]
  public static extern bool SetInformationJobObject(IntPtr hJob, int infoType, IntPtr lpJobObjectInfo, uint cbJobObjectInfoLength);

  public const int JobObjectExtendedLimitInformation = 9;
  public const int JobObjectCpuRateControlInformation = 15;
  public const uint JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100;
  public const uint JOB_OBJECT_CPU_RATE_CONTROL_ENABLE = 0x1;
  public const uint JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP = 0x4;

  [StructLayout(LayoutKind.Sequential)]
  public struct IO_COUNTERS { public ulong ReadOperationCount; public ulong WriteOperationCount; public ulong OtherOperationCount; public ulong ReadTransferCount; public ulong WriteTransferCount; public ulong OtherTransferCount; }

  [StructLayout(LayoutKind.Sequential)]
  public struct JOBOBJECT_BASIC_LIMIT_INFORMATION { public long PerProcessUserTimeLimit; public long PerJobUserTimeLimit; public uint LimitFlags; public UIntPtr MinimumWorkingSetSize; public UIntPtr MaximumWorkingSetSize; public uint ActiveProcessLimit; public long Affinity; public uint PriorityClass; public uint SchedulingClass; }

  [StructLayout(LayoutKind.Sequential)]
  public struct JOBOBJECT_EXTENDED_LIMIT_INFORMATION { public JOBOBJECT_BASIC_LIMIT_INFORMATION BasicLimitInformation; public IO_COUNTERS IoInfo; public UIntPtr ProcessMemoryLimit; public UIntPtr JobMemoryLimit; public UIntPtr PeakProcessMemoryUsed; public UIntPtr PeakJobMemoryUsed; }

  [StructLayout(LayoutKind.Sequential)]
  public struct JOBOBJECT_CPU_RATE_CONTROL_INFORMATION { public uint ControlFlags; public uint CpuRate; }
}
'@

$job = [JobObject]::CreateJobObject([IntPtr]::Zero, $RunId)
$MemoryLimitBytes = [UInt64]($MemoryLimitMb * 1MB)

$limit = New-Object JobObject+JOBOBJECT_EXTENDED_LIMIT_INFORMATION
$limit.BasicLimitInformation.LimitFlags = [JobObject]::JOB_OBJECT_LIMIT_PROCESS_MEMORY
$limit.ProcessMemoryLimit = [UIntPtr]$MemoryLimitBytes
$size = [System.Runtime.InteropServices.Marshal]::SizeOf($limit)
$ptr = [System.Runtime.InteropServices.Marshal]::AllocHGlobal($size)
[System.Runtime.InteropServices.Marshal]::StructureToPtr($limit, $ptr, $false)
[JobObject]::SetInformationJobObject($job, [JobObject]::JobObjectExtendedLimitInformation, $ptr, $size) | Out-Null
[System.Runtime.InteropServices.Marshal]::FreeHGlobal($ptr)

$cpu = New-Object JobObject+JOBOBJECT_CPU_RATE_CONTROL_INFORMATION
$cpu.ControlFlags = [JobObject]::JOB_OBJECT_CPU_RATE_CONTROL_ENABLE -bor [JobObject]::JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP
$cpu.CpuRate = [uint32]$CpuRatePermille
$size2 = [System.Runtime.InteropServices.Marshal]::SizeOf($cpu)
$ptr2 = [System.Runtime.InteropServices.Marshal]::AllocHGlobal($size2)
[System.Runtime.InteropServices.Marshal]::StructureToPtr($cpu, $ptr2, $false)
[JobObject]::SetInformationJobObject($job, [JobObject]::JobObjectCpuRateControlInformation, $ptr2, $size2) | Out-Null
[System.Runtime.InteropServices.Marshal]::FreeHGlobal($ptr2)

$args = @(
  $WorkerPath,
  "--run-id", $RunId,
  "--out-root", $VpdOutRoot,
  "--mem-limit-mb", [string]$MemoryLimitMb,
  "--timeout-seconds", [string]$TimeoutSeconds,
  "--steps", [string]$Steps,
  "--max-seq-len", [string]$MaxSeqLen,
  "--rust-audit-rows", [string]$RustAuditRows,
  "--rust-audit-modules", [string]$RustAuditModules,
  "--rust-threads", [string]$RustThreads,
  "--gpu-python", $GpuPythonPath,
  "--layer-count", [string]$LayerCount,
  "--layer-window-size", [string]$LayerWindowSize,
  "--layer-window-overlap", [string]$LayerWindowOverlap
)

Write-Event @{
  event = "start"
  run_id = $RunId
  memory_limit_mb = $MemoryLimitMb
  cpu_rate_permille = $CpuRatePermille
  timeout_seconds = $TimeoutSeconds
  vpd_repo = $VpdRepo
  worker = $WorkerPath
  gpu_python = $GpuPythonPath
  steps = $Steps
  layer_window_size = $LayerWindowSize
  rust_threads = $RustThreads
}
$proc = Start-Process -FilePath $PythonPath -ArgumentList $args -WorkingDirectory $VpdRepo -PassThru -WindowStyle Hidden -RedirectStandardOutput $Stdout -RedirectStandardError $Stderr
(@{ root_pid = $proc.Id; owned_pids = @($proc.Id) } | ConvertTo-Json -Depth 4) | Set-Content -LiteralPath $PidFile -Encoding UTF8
[JobObject]::AssignProcessToJobObject($job, $proc.Handle) | Out-Null
Write-Event @{ event = "process_started"; pid = $proc.Id }

$sw = [System.Diagnostics.Stopwatch]::StartNew()
$peakWorkingSetMb = 0.0
$status = "unknown"
$abortReason = $null
try {
  while (-not $proc.HasExited) {
    Start-Sleep -Seconds 5
    $ownedPids = @(Get-DescendantProcessIds -RootPid $proc.Id)
    (@{ root_pid = $proc.Id; owned_pids = $ownedPids } | ConvertTo-Json -Depth 4) | Set-Content -LiteralPath $PidFile -Encoding UTF8
    $workingSetMb = 0.0
    foreach ($ownedPid in $ownedPids) {
      $p = Get-Process -Id $ownedPid -ErrorAction SilentlyContinue
      if ($p) { $workingSetMb += $p.WorkingSet64 / 1MB }
    }
    if ($workingSetMb -gt 0) {
      $peakWorkingSetMb = [math]::Max($peakWorkingSetMb, [math]::Round($workingSetMb, 3))
    }
    if ($sw.Elapsed.TotalSeconds -gt $TimeoutSeconds) {
      $abortReason = "timeout"
      Write-Event @{ event = "abort"; reason = $abortReason; elapsed_seconds = [math]::Round($sw.Elapsed.TotalSeconds, 3) }
      $ownedPids = @(Get-DescendantProcessIds -RootPid $proc.Id | Sort-Object -Descending)
      foreach ($ownedPid in $ownedPids) {
        Stop-Process -Id $ownedPid -Force -ErrorAction SilentlyContinue
      }
      break
    }
  }
  $proc.Refresh()
  if ($abortReason) {
    $status = "aborted"
  } elseif ($proc.ExitCode -eq 0) {
    $status = "completed"
  } else {
    $status = "aborted"
    $abortReason = "nonzero_exit_or_cap_termination"
  }
} finally {
  $sw.Stop()
}

$summary = @{
  run_id = $RunId
  status = $status
  abort_reason = $abortReason
  memory_limit_mb = $MemoryLimitMb
  cpu_rate_permille = $CpuRatePermille
  io_limit_mb_s = 50
  io_limit_enforced = $false
  io_limit_note = "Windows Job Object wrapper hard-enforces memory and CPU; IO is recorded as a declared cap but not hard-enforced in this v1 wrapper."
  peak_ram_mb = $peakWorkingSetMb
  avg_ram_mb = $null
  peak_io_mb_s = $null
  cpu_pct = $null
  steps_completed = $null
  elapsed_seconds = [math]::Round($sw.Elapsed.TotalSeconds, 3)
  pid_file = $PidFile
  stdout = $Stdout
  stderr = $Stderr
  gpu_python = $GpuPythonPath
  vpd_runner_summary = (Join-Path $VpdOutRoot "decompositions\$RunId\runner_summary.json")
  generated_at_utc = (Get-Date).ToUniversalTime().ToString("o")
}
Write-Summary $summary
Write-Event @{ event = "wrapper_complete"; status = $status; abort_reason = $abortReason; elapsed_seconds = $summary.elapsed_seconds }

& (Join-Path $RepoRoot "scripts\write_cleanup_audit.ps1") -RunId $RunId -OutDir $OutDir -PidFile $PidFile

exit $(if ($status -eq "completed") { 0 } else { 2 })
