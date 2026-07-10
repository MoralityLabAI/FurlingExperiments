# Windows Job Object Memory Semantics

## Claim Boundary

This note corrects resource-accounting terminology in local capture artifacts.
It does not change any behavioral, SAE, or VPD result.

## Limit Versus Sampler

The capture wrapper configures `JOB_OBJECT_LIMIT_PROCESS_MEMORY` with
`ProcessMemoryLimit`. The configured `memory_limit_mb` is therefore the maximum
committed memory for each process assigned to the Job Object. It is not an
aggregate process-tree working-set limit.

The wrapper sampler separately sums `WorkingSet64` over the owned process tree.
That quantity includes resident shared and file-backed pages and can count a
shared page once per process. A tree-wide working-set sample can therefore be
well above the per-process committed-memory limit without showing that the Job
Object limit failed.

New wrapper summaries distinguish:

- `peak_single_process_private_mb`: largest sampled private allocation for one process.
- `peak_tree_private_mb`: sampled sum of private allocations across owned processes.
- `peak_tree_working_set_mb`: sampled sum of resident working sets across owned processes.
- `memory_limit_quantity` and `memory_limit_scope`: the enforced Job Object quantity.
- `job_peak_process_memory_mb` and `job_peak_job_memory_mb`: authoritative
  counters returned by `QueryInformationJobObject`.
- `all_worker_processes_in_job`: a runtime membership check for every sampled
  worker process in the owned tree. Windows `conhost` processes are recorded
  separately as non-worker exemptions.
- `worker_membership_sample_count`: the number of positive worker membership
  observations; an empty sample window is not reported as successful membership.

Historical `peak_ram_mb` and `avg_ram_mb` fields were ambiguous. New summaries
set them to null and mark them deprecated.

The wrapper launches a bootstrap process that waits on a gate. It assigns that
bootstrap to the Job Object before opening the gate and spawning the real
worker. This prevents a venv launcher shim from creating an unassigned child
before Job assignment. Any run lacking both positive membership checks and an
authoritative Job-usage query is instrumentation-invalid for cap claims.
The `memory_limit_enforced` field is true only when the queried effective limit
flags contain `JOB_OBJECT_LIMIT_PROCESS_MEMORY` and the queried byte limit
matches the requested value; successful API calls alone are insufficient.

The wrapper also sets `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`. If the wrapper
monitor exits unexpectedly, Windows terminates the assigned worker tree instead
of leaving an uncapped model server behind. New runs therefore report both the
process-memory and kill-on-close bits in `job_effective_limit_flags`.

For local model runs, optional I/O enforcement is a wrapper-level sampled abort,
not a Job Object throughput limit. After a declared model-load grace period,
the wrapper stops only the owned process tree when sampled I/O exceeds the
declared threshold for the configured number of consecutive samples.

## Abort Codes

- `timeout`: the wrapper stopped the owned process tree after its deadline.
- `worker_error`: the worker wrote a structured failed summary and exited nonzero.
- `worker_nonzero_exit`: a nonzero worker exit without a readable structured failure.
- `wrapper_monitor_error`: the resource monitor itself failed; the run is not
  eligible for resource-control claims even if worker outputs exist.
- `sustained_io_limit`: sampled owned-tree I/O exceeded the configured threshold
  for the declared consecutive-sample window after startup grace.

A structured CUDA out-of-memory exception is `worker_error`, not a Job Object
cap termination. Old `nonzero_exit_or_cap_termination` records must be read as
ambiguous historical telemetry, not evidence that the memory cap fired.
