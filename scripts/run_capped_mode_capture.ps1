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
  [int]$IoLimitMbS = 50,
  [switch]$EnforceIoAbort,
  [int]$IoGraceSeconds = 120,
  [int]$IoConsecutiveSamples = 3,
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
$BootstrapConfig = Join-Path $OutDir "job_bootstrap.json"
$BootstrapGate = Join-Path $OutDir "job_assigned.gate"
$BootstrapPath = Join-Path $RepoRoot "scripts\invoke_job_object_worker.ps1"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null
$RunLockPath = Join-Path $OutDir ".run.lock"
$RunLock = $null
try {
  $RunLock = [System.IO.File]::Open(
    $RunLockPath,
    [System.IO.FileMode]::OpenOrCreate,
    [System.IO.FileAccess]::ReadWrite,
    [System.IO.FileShare]::None
  )
} catch {
  [Console]::Error.WriteLine("run output directory is already locked: $OutDir")
  exit 3
}
$ExistingWorkerSummaryPath = Join-Path $OutDir "summary.json"
if (Test-Path -LiteralPath $ExistingWorkerSummaryPath) {
  try {
    $ExistingWorkerSummary = Get-Content -Raw -LiteralPath $ExistingWorkerSummaryPath | ConvertFrom-Json
    if ($ExistingWorkerSummary.status -eq "completed") {
      $RunLock.Dispose()
      if ($ExistingWorkerSummary.run_id -eq $RunId) {
        [Console]::Out.WriteLine("run already completed: $RunId")
        exit 0
      }
      [Console]::Error.WriteLine("output directory contains completed run $($ExistingWorkerSummary.run_id): $OutDir")
      exit 4
    }
  } catch {
    [Console]::Error.WriteLine("could not inspect existing run summary: $($_.Exception.Message)")
    $RunLock.Dispose()
    exit 4
  }
}
Remove-Item -LiteralPath $BootstrapGate -Force -ErrorAction SilentlyContinue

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

  [DllImport("kernel32.dll", SetLastError = true)]
  public static extern bool AssignProcessToJobObject(IntPtr hJob, IntPtr hProcess);

  [DllImport("kernel32.dll", SetLastError = true)]
  public static extern bool SetInformationJobObject(IntPtr hJob, int infoType, IntPtr lpJobObjectInfo, uint cbJobObjectInfoLength);

  [DllImport("kernel32.dll", SetLastError = true)]
  public static extern bool QueryInformationJobObject(IntPtr hJob, int infoType, IntPtr lpJobObjectInfo, uint cbJobObjectInfoLength, out uint lpReturnLength);

  [DllImport("kernel32.dll", SetLastError = true)]
  public static extern bool IsProcessInJob(IntPtr processHandle, IntPtr jobHandle, out bool result);

  public const int JobObjectExtendedLimitInformation = 9;
  public const int JobObjectCpuRateControlInformation = 15;
  public const uint JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100;
  public const uint JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000;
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
$basicLimit = New-Object JobObject+JOBOBJECT_BASIC_LIMIT_INFORMATION
$basicLimit.LimitFlags = [JobObject]::JOB_OBJECT_LIMIT_PROCESS_MEMORY -bor [JobObject]::JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
$limit.BasicLimitInformation = $basicLimit
$limit.ProcessMemoryLimit = [UIntPtr]$MemoryLimitBytes
$size = [System.Runtime.InteropServices.Marshal]::SizeOf($limit)
$ptr = [System.Runtime.InteropServices.Marshal]::AllocHGlobal($size)
[System.Runtime.InteropServices.Marshal]::StructureToPtr($limit, $ptr, $false)
$jobMemoryLimitSet = [JobObject]::SetInformationJobObject($job, [JobObject]::JobObjectExtendedLimitInformation, $ptr, $size)
$jobMemoryLimitError = if ($jobMemoryLimitSet) { 0 } else { [System.Runtime.InteropServices.Marshal]::GetLastWin32Error() }
[System.Runtime.InteropServices.Marshal]::FreeHGlobal($ptr)

$cpu = New-Object JobObject+JOBOBJECT_CPU_RATE_CONTROL_INFORMATION
$cpu.ControlFlags = [JobObject]::JOB_OBJECT_CPU_RATE_CONTROL_ENABLE -bor [JobObject]::JOB_OBJECT_CPU_RATE_CONTROL_HARD_CAP
$cpu.CpuRate = [uint32]$CpuRatePermille
$size2 = [System.Runtime.InteropServices.Marshal]::SizeOf($cpu)
$ptr2 = [System.Runtime.InteropServices.Marshal]::AllocHGlobal($size2)
[System.Runtime.InteropServices.Marshal]::StructureToPtr($cpu, $ptr2, $false)
$jobCpuLimitSet = [JobObject]::SetInformationJobObject($job, [JobObject]::JobObjectCpuRateControlInformation, $ptr2, $size2)
$jobCpuLimitError = if ($jobCpuLimitSet) { 0 } else { [System.Runtime.InteropServices.Marshal]::GetLastWin32Error() }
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

Write-Event @{
  event = "start"
  run_id = $RunId
  memory_limit_mb = $MemoryLimitMb
  memory_limit_quantity = "maximum committed memory per assigned process"
  memory_limit_scope = "each process in the Windows Job Object"
  sampler_quantity = "sum of WorkingSet64 across the owned process tree"
  cpu_rate_permille = $CpuRatePermille
  timeout_seconds = $TimeoutSeconds
  data = $DataPath
  layer = $Layer
  max_length = $MaxLength
  limit_rows = $LimitRows
  io_limit_mb_s = $IoLimitMbS
  io_abort_enforced = [bool]$EnforceIoAbort
  io_grace_seconds = $IoGraceSeconds
  io_consecutive_samples = $IoConsecutiveSamples
  worker_extra_args = $WorkerExtraArgs
}
@{
  gate_path = $BootstrapGate
  executable = $PythonPath
  arguments = $args
} | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $BootstrapConfig -Encoding UTF8
$bootstrapArgs = @(
  "-NoProfile",
  "-ExecutionPolicy", "Bypass",
  "-File", ('"{0}"' -f $BootstrapPath),
  "-ConfigPath", ('"{0}"' -f $BootstrapConfig)
)
$proc = Start-Process -FilePath (Join-Path $PSHOME "powershell.exe") -ArgumentList $bootstrapArgs -PassThru -WindowStyle Hidden -RedirectStandardOutput $Stdout -RedirectStandardError $Stderr
(@{ root_pid = $proc.Id; owned_pids = @($proc.Id) } | ConvertTo-Json -Depth 4) | Set-Content -LiteralPath $PidFile -Encoding UTF8
$jobAssignmentSucceeded = [JobObject]::AssignProcessToJobObject($job, $proc.Handle)
$jobAssignmentError = if ($jobAssignmentSucceeded) { 0 } else { [System.Runtime.InteropServices.Marshal]::GetLastWin32Error() }
if (-not ($jobMemoryLimitSet -and $jobCpuLimitSet -and $jobAssignmentSucceeded)) {
  Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
  throw "Job Object setup failed: memory=$jobMemoryLimitSet/$jobMemoryLimitError cpu=$jobCpuLimitSet/$jobCpuLimitError assignment=$jobAssignmentSucceeded/$jobAssignmentError"
}
New-Item -ItemType File -Force -Path $BootstrapGate | Out-Null
Write-Event @{ event = "process_started"; pid = $proc.Id }

$sw = [System.Diagnostics.Stopwatch]::StartNew()
$peakWorkingSetMb = 0.0
$workingSetTotalMb = 0.0
$workingSetSampleCount = 0
$peakSingleProcessPrivateMb = 0.0
$peakTreePrivateMb = 0.0
$allWorkerProcessesInJob = $true
$workerMembershipSampleCount = 0
$sampledProcessesOutsideJob = @{}
$sampledExemptProcessesOutsideJob = @{}
$peakIoMbS = 0.0
$ioOverLimitStreak = 0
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
    $treePrivateMb = 0.0
    [double]$cpuTime100ns = 0.0
    [double]$ioBytes = 0.0
    foreach ($ownedPid in $ownedPids) {
      $p = Get-Process -Id $ownedPid -ErrorAction SilentlyContinue
      if ($p) {
        try {
          $p.Refresh()
          $workingSetMb += $p.WorkingSet64 / 1MB
          $privateMb = $p.PrivateMemorySize64 / 1MB
          $treePrivateMb += $privateMb
          $peakSingleProcessPrivateMb = [math]::Max($peakSingleProcessPrivateMb, $privateMb)
          $isInJob = $false
          $membershipQuerySucceeded = [JobObject]::IsProcessInJob($p.Handle, $job, [ref]$isInJob)
          if (-not $membershipQuerySucceeded -or -not $isInJob) {
            if ($p.ProcessName -eq "conhost") {
              $sampledExemptProcessesOutsideJob[[string]$ownedPid] = $p.ProcessName
            } else {
              $allWorkerProcessesInJob = $false
              $sampledProcessesOutsideJob[[string]$ownedPid] = $p.ProcessName
            }
          } elseif ($p.ProcessName -ne "conhost") {
            $workerMembershipSampleCount += 1
          }
        } catch {
          Write-Event @{ event = "process_sample_race"; pid = $ownedPid; error = $_.Exception.Message }
        }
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
    $peakTreePrivateMb = [math]::Max($peakTreePrivateMb, $treePrivateMb)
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
        if ($EnforceIoAbort -and $sw.Elapsed.TotalSeconds -ge $IoGraceSeconds -and $sampleIoMbS -gt $IoLimitMbS) {
          $ioOverLimitStreak += 1
        } else {
          $ioOverLimitStreak = 0
        }
        if ($EnforceIoAbort -and $ioOverLimitStreak -ge $IoConsecutiveSamples) {
          $abortReason = "sustained_io_limit"
          Write-Event @{
            event = "abort"
            reason = $abortReason
            sampled_io_mb_s = [math]::Round($sampleIoMbS, 3)
            io_limit_mb_s = $IoLimitMbS
            consecutive_samples = $ioOverLimitStreak
          }
        }
      }
    }
    $previousMetricTime = $metricTime
    $previousCpuTime100ns = $cpuTime100ns
    $previousIoBytes = $ioBytes
    if ($abortReason -eq "sustained_io_limit") {
      $ownedPids = @(Get-DescendantProcessIds -RootPid $proc.Id | Sort-Object -Descending)
      foreach ($ownedPid in $ownedPids) {
        Stop-Process -Id $ownedPid -Force -ErrorAction SilentlyContinue
      }
      break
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
    $abortReason = "worker_nonzero_exit"
  }
} catch {
  $status = "aborted"
  $abortReason = "wrapper_monitor_error"
  Write-Event @{ event = "abort"; reason = $abortReason; error = $_.Exception.Message }
  if (-not $proc.HasExited) {
    $ownedPids = @(Get-DescendantProcessIds -RootPid $proc.Id | Sort-Object -Descending)
    foreach ($ownedPid in $ownedPids) {
      Stop-Process -Id $ownedPid -Force -ErrorAction SilentlyContinue
    }
  }
} finally {
  $sw.Stop()
}

$workerSummaryPath = Join-Path $OutDir "summary.json"
$workerStepsCompleted = $null
$workerSummaryStatus = $null
$workerErrorType = $null
$workerError = $null
if (Test-Path -LiteralPath $workerSummaryPath) {
  try {
    $workerSummary = Get-Content -Raw -LiteralPath $workerSummaryPath | ConvertFrom-Json
    $workerSummaryStatus = $workerSummary.status
    $workerErrorType = $workerSummary.error_type
    $workerError = $workerSummary.error
    $workerStepsCompleted = $workerSummary.steps_completed
    if ($null -eq $workerStepsCompleted) { $workerStepsCompleted = $workerSummary.captured_rollouts }
  } catch {
    Write-Event @{ event = "worker_summary_read_warning"; error = $_.Exception.Message }
  }
}
if ($status -eq "aborted" -and $abortReason -eq "worker_nonzero_exit" -and $workerSummaryStatus -eq "failed") {
  $abortReason = "worker_error"
}
$avgWorkingSetMb = if ($workingSetSampleCount -gt 0) { [math]::Round($workingSetTotalMb / $workingSetSampleCount, 3) } else { 0.0 }
$avgCpuPct = if ($cpuSampleCount -gt 0) { [math]::Round($cpuPctTotal / $cpuSampleCount, 3) } else { 0.0 }

$querySize = [System.Runtime.InteropServices.Marshal]::SizeOf([type][JobObject+JOBOBJECT_EXTENDED_LIMIT_INFORMATION])
$queryPtr = [System.Runtime.InteropServices.Marshal]::AllocHGlobal($querySize)
$queryReturnLength = [uint32]0
$jobUsageQuerySucceeded = [JobObject]::QueryInformationJobObject(
  $job,
  [JobObject]::JobObjectExtendedLimitInformation,
  $queryPtr,
  $querySize,
  [ref]$queryReturnLength
)
$jobUsageQueryError = if ($jobUsageQuerySucceeded) { 0 } else { [System.Runtime.InteropServices.Marshal]::GetLastWin32Error() }
$jobPeakProcessMemoryMb = $null
$jobPeakJobMemoryMb = $null
$jobEffectiveLimitFlags = $null
$jobEffectiveProcessMemoryLimitMb = $null
if ($jobUsageQuerySucceeded) {
  $jobUsage = [System.Runtime.InteropServices.Marshal]::PtrToStructure(
    $queryPtr,
    [type][JobObject+JOBOBJECT_EXTENDED_LIMIT_INFORMATION]
  )
  $jobPeakProcessMemoryMb = [math]::Round($jobUsage.PeakProcessMemoryUsed.ToUInt64() / 1MB, 3)
  $jobPeakJobMemoryMb = [math]::Round($jobUsage.PeakJobMemoryUsed.ToUInt64() / 1MB, 3)
  $jobEffectiveLimitFlags = [uint32]$jobUsage.BasicLimitInformation.LimitFlags
  $jobEffectiveProcessMemoryLimitMb = [math]::Round($jobUsage.ProcessMemoryLimit.ToUInt64() / 1MB, 3)
}
[System.Runtime.InteropServices.Marshal]::FreeHGlobal($queryPtr)
$memoryLimitEffective = [bool](
  $jobMemoryLimitSet -and
  $jobAssignmentSucceeded -and
  $jobUsageQuerySucceeded -and
  (($jobEffectiveLimitFlags -band [JobObject]::JOB_OBJECT_LIMIT_PROCESS_MEMORY) -ne 0) -and
  ([math]::Abs($jobEffectiveProcessMemoryLimitMb - $MemoryLimitMb) -lt 0.001)
)

$summary = @{
  run_id = $RunId
  status = $status
  abort_reason = $abortReason
  abort_reason_code = $abortReason
  worker_exit_code = $proc.ExitCode
  worker_summary_status = $workerSummaryStatus
  worker_error_type = $workerErrorType
  worker_error = $workerError
  memory_limit_mb = $MemoryLimitMb
  memory_limit_quantity = "maximum committed memory per assigned process"
  memory_limit_scope = "each process in the Windows Job Object; not an aggregate tree working-set cap"
  memory_limit_flag = "JOB_OBJECT_LIMIT_PROCESS_MEMORY|JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE"
  memory_limit_enforced = $memoryLimitEffective
  all_worker_processes_in_job = [bool]($allWorkerProcessesInJob -and $workerMembershipSampleCount -gt 0)
  worker_membership_sample_count = $workerMembershipSampleCount
  sampled_processes_outside_job = @($sampledProcessesOutsideJob.GetEnumerator() | Sort-Object Name | ForEach-Object { @{ pid = [int]$_.Name; process_name = $_.Value } })
  sampled_nonworker_exempt_processes_outside_job = @($sampledExemptProcessesOutsideJob.GetEnumerator() | Sort-Object Name | ForEach-Object { @{ pid = [int]$_.Name; process_name = $_.Value } })
  job_memory_limit_set_succeeded = [bool]$jobMemoryLimitSet
  job_cpu_limit_set_succeeded = [bool]$jobCpuLimitSet
  job_assignment_succeeded = [bool]$jobAssignmentSucceeded
  cpu_rate_permille = $CpuRatePermille
  io_limit_mb_s = $IoLimitMbS
  io_limit_enforced = [bool]$EnforceIoAbort
  io_limit_enforcement = $(if ($EnforceIoAbort) { "tree IO samples above the threshold for the configured consecutive-sample window abort the owned process tree after the startup grace period" } else { "sampled_only" })
  io_grace_seconds = $IoGraceSeconds
  io_consecutive_samples = $IoConsecutiveSamples
  io_limit_note = "Windows Job Objects do not provide this IO-throughput cap; enforcement is wrapper-level sampled abort over the owned process tree."
  peak_ram_mb = $null
  avg_ram_mb = $null
  legacy_ram_fields_deprecated = $true
  peak_single_process_private_mb = [math]::Round($peakSingleProcessPrivateMb, 3)
  peak_tree_private_mb = [math]::Round($peakTreePrivateMb, 3)
  private_sampler_quantity = "Process.PrivateMemorySize64 diagnostic samples; not the authoritative Job Object accounting counter"
  peak_tree_working_set_mb = $peakWorkingSetMb
  avg_tree_working_set_mb = $avgWorkingSetMb
  working_set_sampler_quantity = "sum of WorkingSet64 across owned processes"
  working_set_sampler_scope = "owned process tree; shared/file-backed pages may be counted once per process"
  working_set_not_comparable_to_limit = $true
  job_usage_query_succeeded = [bool]$jobUsageQuerySucceeded
  job_usage_query_error = $jobUsageQueryError
  job_effective_limit_flags = $jobEffectiveLimitFlags
  job_effective_process_memory_limit_mb = $jobEffectiveProcessMemoryLimitMb
  job_peak_process_memory_mb = $jobPeakProcessMemoryMb
  job_peak_job_memory_mb = $jobPeakJobMemoryMb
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

$recordedOwnedPids = @()
if (Test-Path -LiteralPath $PidFile) {
  try {
    $recordedOwnedPids = @((Get-Content -Raw -LiteralPath $PidFile | ConvertFrom-Json).owned_pids)
  } catch {
    Write-Event @{ event = "owned_process_cleanup_warning"; error = $_.Exception.Message }
  }
}
$stoppedOwnedPids = @()
foreach ($ownedPid in @($recordedOwnedPids | Sort-Object -Descending)) {
  if (Get-Process -Id $ownedPid -ErrorAction SilentlyContinue) {
    Stop-Process -Id $ownedPid -Force -ErrorAction SilentlyContinue
    $stoppedOwnedPids += [int]$ownedPid
  }
}
if ($stoppedOwnedPids.Count -gt 0) {
  Start-Sleep -Seconds 2
}
Write-Event @{ event = "owned_process_cleanup"; stopped_pids = $stoppedOwnedPids }

& (Join-Path $RepoRoot "scripts\write_cleanup_audit.ps1") -RunId $RunId -OutDir $OutDir -PidFile $PidFile
Remove-Item -LiteralPath $BootstrapGate, $BootstrapConfig -Force -ErrorAction SilentlyContinue
$RunLock.Dispose()

exit $(if ($status -eq "completed") { 0 } else { 2 })
