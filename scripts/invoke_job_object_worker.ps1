param([Parameter(Mandatory = $true)][string]$ConfigPath)

$ErrorActionPreference = "Stop"
$config = Get-Content -Raw -LiteralPath $ConfigPath | ConvertFrom-Json
$deadline = (Get-Date).AddSeconds(30)
while (-not (Test-Path -LiteralPath $config.gate_path)) {
  if ((Get-Date) -gt $deadline) {
    throw "Timed out waiting for Job Object assignment gate: $($config.gate_path)"
  }
  Start-Sleep -Milliseconds 50
}

$workerArgs = @($config.arguments | ForEach-Object { [string]$_ })
& ([string]$config.executable) @workerArgs
exit $LASTEXITCODE
