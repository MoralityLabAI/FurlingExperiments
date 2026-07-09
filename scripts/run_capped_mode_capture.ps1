param(
  [string]$RunId = "qwen08b_mode_capture_0001",
  [int]$MemoryLimitMb = 2048,
  [int]$CpuRatePermille = 5000,
  [int]$TimeoutSeconds = 1800,
  [string]$PythonPath = "D:\Research_Engine\.venv-train\Scripts\python.exe",
  [string]$WorkerPath = "",
  [string]$ModelPath = "D:\Research_Engine\models\Qwen3.5\Qwen3.5-0.8B-Base-HF",
  [string]$DataPath = "",
  [string]$OutDir = "",
  [int]$Layer = 23,
  [int]$MaxLength = 512,
  [int]$LimitRows = 0,
  [string[]]$WorkerExtraArgs = @()
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent (Split-Path -Parent $PSCommandPath)
if (-not $WorkerPath) {
  $WorkerPath = Join-Path $RepoRoot "scripts\run_mode_capture.py"
}
if (-not $OutDir) {
  $OutDir = Join-Path $RepoRoot "artifacts\qwen08b_mode_capture"
}
if (-not $DataPath) {
  $DataPath = Join-Path $RepoRoot "data\seed\refusal_recusal.jsonl"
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
  "--model", $ModelPath,
  "--data", $DataPath,
  "--out-dir", $OutDir,
  "--layer", [string]$Layer,
  "--max-length", [string]$MaxLength,
  "--limit-rows", [string]$LimitRows
)
if ($WorkerExtraArgs.Count -gt 0) {
  $args += $WorkerExtraArgs
}

Write-Event @{ event = "start"; run_id = $RunId; memory_limit_mb = $MemoryLimitMb; cpu_rate_permille = $CpuRatePermille; timeout_seconds = $TimeoutSeconds; data = $DataPath; layer = $Layer; max_length = $MaxLength; limit_rows = $LimitRows; worker_extra_args = $WorkerExtraArgs }
$proc = Start-Process -FilePath $PythonPath -ArgumentList $args -PassThru -WindowStyle Hidden -RedirectStandardOutput $Stdout -RedirectStandardError $Stderr
(@{ root_pid = $proc.Id; owned_pids = @($proc.Id) } | ConvertTo-Json -Depth 4) | Set-Content -LiteralPath $PidFile -Encoding UTF8
[JobObject]::AssignProcessToJobObject($job, $proc.Handle) | Out-Null
Write-Event @{ event = "process_started"; pid = $proc.Id }

$sw = [System.Diagnostics.Stopwatch]::StartNew()
$peakWorkingSetMb = 0.0
$workingSetTotalMb = 0.0
$workingSetSampleCount = 0
$peakIoMbS = 0.0
$cpuPctTotal = 0.0
$cpuSampleCount = 0
$previousMetricTime = $null
$previousCpuTime100ns = $null
$previousIoBytes = $null
$logicalProcessors = [math]::Max(1, [Environment]::ProcessorCount)
$status = "unknown"
$abortReason = $null
try {
  while (-not $proc.HasExited) {
    Start-Sleep -Seconds 2
    $ownedPids = @(Get-DescendantProcessIds -RootPid $proc.Id)
    (@{ root_pid = $proc.Id; owned_pids = $ownedPids } | ConvertTo-Json -Depth 4) | Set-Content -LiteralPath $PidFile -Encoding UTF8
    $workingSetMb = 0.0
    [double]$cpuTime100ns = 0.0
    [double]$ioBytes = 0.0
    foreach ($ownedPid in $ownedPids) {
      $p = Get-Process -Id $ownedPid -ErrorAction SilentlyContinue
      if ($p) {
        $workingSetMb += $p.WorkingSet64 / 1MB
      }
      $cimProcess = Get-CimInstance Win32_Process -Filter "ProcessId=$ownedPid" -ErrorAction SilentlyContinue
      if ($cimProcess) {
        $cpuTime100ns += [double]$cimProcess.KernelModeTime + [double]$cimProcess.UserModeTime
        $ioBytes += [double]$cimProcess.ReadTransferCount + [double]$cimProcess.WriteTransferCount
      }
    }
    if ($workingSetMb -gt 0) {
      $peakWorkingSetMb = [math]::Max($peakWorkingSetMb, [math]::Round($workingSetMb, 3))
      $workingSetTotalMb += $workingSetMb
      $workingSetSampleCount += 1
    }
    $metricTime = Get-Date
    if ($null -ne $previousMetricTime) {
      $metricSeconds = ($metricTime - $previousMetricTime).TotalSeconds
      if ($metricSeconds -gt 0) {
        $cpuDeltaSeconds = ($cpuTime100ns - $previousCpuTime100ns) / 10000000.0
        $sampleCpuPct = [math]::Max(0.0, ($cpuDeltaSeconds / $metricSeconds) * 100.0 / $logicalProcessors)
        $cpuPctTotal += $sampleCpuPct
        $cpuSampleCount += 1
        $sampleIoMbS = [math]::Max(0.0, ($ioBytes - $previousIoBytes) / 1MB / $metricSeconds)
        $peakIoMbS = [math]::Max($peakIoMbS, $sampleIoMbS)
      }
    }
    $previousMetricTime = $metricTime
    $previousCpuTime100ns = $cpuTime100ns
    $previousIoBytes = $ioBytes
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

$workerSummaryPath = Join-Path $OutDir "summary.json"
$workerStepsCompleted = $null
if (Test-Path -LiteralPath $workerSummaryPath) {
  try {
    $workerSummary = Get-Content -Raw -LiteralPath $workerSummaryPath | ConvertFrom-Json
    $workerStepsCompleted = $workerSummary.steps_completed
    if ($null -eq $workerStepsCompleted) { $workerStepsCompleted = $workerSummary.captured_rollouts }
  } catch {
    Write-Event @{ event = "worker_summary_read_warning"; error = $_.Exception.Message }
  }
}
$avgWorkingSetMb = if ($workingSetSampleCount -gt 0) { [math]::Round($workingSetTotalMb / $workingSetSampleCount, 3) } else { 0.0 }
$avgCpuPct = if ($cpuSampleCount -gt 0) { [math]::Round($cpuPctTotal / $cpuSampleCount, 3) } else { 0.0 }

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
  avg_ram_mb = $avgWorkingSetMb
  peak_io_mb_s = [math]::Round($peakIoMbS, 3)
  cpu_pct = $avgCpuPct
  steps_completed = $workerStepsCompleted
  elapsed_seconds = [math]::Round($sw.Elapsed.TotalSeconds, 3)
  pid_file = $PidFile
  stdout = $Stdout
  stderr = $Stderr
  worker_summary = $workerSummaryPath
  generated_at_utc = (Get-Date).ToUniversalTime().ToString("o")
}
Write-Summary $summary
Write-Event @{ event = "wrapper_complete"; status = $status; abort_reason = $abortReason; elapsed_seconds = $summary.elapsed_seconds }

& (Join-Path $RepoRoot "scripts\write_cleanup_audit.ps1") -RunId $RunId -OutDir $OutDir -PidFile $PidFile

exit $(if ($status -eq "completed") { 0 } else { 2 })
