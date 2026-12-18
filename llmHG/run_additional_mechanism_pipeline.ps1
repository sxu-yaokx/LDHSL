param([string]$Python = 'D:\anaconda3\python.exe', [switch]$FinalizeOnly)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$outputRoot = Join-Path $projectRoot 'outputs\additional_mechanism_ablation_20261016'
$runner = Join-Path $PSScriptRoot 'run_additional_mechanism_ablation.py'
$report = Join-Path $projectRoot 'paper\build_additional_mechanism_ablation.py'
$statePath = Join-Path $outputRoot 'pipeline_state.json'
$lockPath = Join-Path $outputRoot 'pipeline.lock'
$logsRoot = Join-Path $outputRoot 'logs'

if (-not (Test-Path -LiteralPath $Python)) { throw 'Python executable is missing.' }
if (-not (Test-Path -LiteralPath (Join-Path $outputRoot 'frozen_protocol.json'))) {
    throw 'Run prepare and verify the frozen protocol before launching workers.'
}
[IO.Directory]::CreateDirectory($logsRoot) | Out-Null

function Write-PipelineState([hashtable]$State) {
    $State['coordinator_pid'] = $PID
    $State['updated_at'] = [DateTimeOffset]::Now.ToString('o')
    $temporaryPath = $statePath + '.tmp'
    [IO.File]::WriteAllText($temporaryPath, ($State | ConvertTo-Json -Depth 10), [Text.UTF8Encoding]::new($false))
    Move-Item -LiteralPath $temporaryPath -Destination $statePath -Force
}

$lockStream = [IO.File]::Open($lockPath, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::Read)
$workerProcesses = @()
$exitStatuses = @()
try {
    $lockBytes = [Text.Encoding]::UTF8.GetBytes("coordinator_pid=$PID")
    $lockStream.Write($lockBytes, 0, $lockBytes.Length)
    $lockStream.Flush()
    for ($shard = 0; $shard -lt 4; $shard++) {
        $workerLockPath = Join-Path $outputRoot "workers\shard_$shard.lock"
        if (Test-Path -LiteralPath $workerLockPath) {
            throw "Existing worker lock requires process inspection before resume: $workerLockPath"
        }
    }
    if (-not $FinalizeOnly) {
        $stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
        for ($shard = 0; $shard -lt 4; $shard++) {
            $stdoutPath = Join-Path $logsRoot "worker_${shard}_${stamp}_stdout.log"
            $stderrPath = Join-Path $logsRoot "worker_${shard}_${stamp}_stderr.log"
            $process = Start-Process -FilePath $Python -ArgumentList @('-B', $runner, 'worker', '--shard', "$shard", '--device', "cuda:$shard") -WorkingDirectory $projectRoot -WindowStyle Hidden -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath -PassThru
            $nativeHandle = $process.Handle
            $workerProcesses += [pscustomobject]@{ shard = $shard; process = $process; stdout = $stdoutPath; stderr = $stderrPath }
        }
        $workerRecords = @($workerProcesses | ForEach-Object { @{ shard = $_.shard; pid = $_.process.Id; stdout = $_.stdout; stderr = $_.stderr } })
        Write-PipelineState @{ stage = 'running'; workers = $workerRecords; api_calls = 0 }
        Write-Output "Started four hidden workers: $outputRoot"
        while ($true) {
            $allExited = $true
            foreach ($entry in $workerProcesses) {
                $entry.process.Refresh()
                if (-not $entry.process.HasExited) { $allExited = $false }
            }
            if ($allExited) { break }
            Start-Sleep -Seconds 10
        }
        foreach ($entry in $workerProcesses) {
            $entry.process.WaitForExit()
            $exitStatuses += @{ shard = $entry.shard; code = $entry.process.ExitCode; stdout = $entry.stdout; stderr = $entry.stderr }
        }
        Write-PipelineState @{ stage = 'workers_exited'; workers = $workerRecords; exit_statuses = $exitStatuses }
        if (@($exitStatuses | Where-Object { $null -eq $_.code -or $_.code -ne 0 }).Count -gt 0) {
            throw 'Worker exit status failed or is unavailable. Inspect saved states before recovery; do not automatically rerun.'
        }
    }
    Write-PipelineState @{ stage = 'finalizing'; exit_statuses = $exitStatuses; finalize_only = [bool]$FinalizeOnly }
    & $Python -B $runner finalize
    if ($LASTEXITCODE -ne 0) { throw 'Finalization failed; original data and saved run files are preserved.' }
    if (-not (Test-Path -LiteralPath $report)) { throw 'Training completed, but the report builder is missing.' }
    Write-PipelineState @{ stage = 'reporting'; exit_statuses = $exitStatuses }
    & $Python -B $report
    if ($LASTEXITCODE -ne 0) { throw 'Training completed, but independent report validation failed.' }
    Write-PipelineState @{ stage = 'complete'; exit_statuses = $exitStatuses; api_calls = 0; original_test_used = $false }
    Write-Output 'COMPLETE: cross-dataset mechanism ablations and independently checked report.'
} catch {
    Write-PipelineState @{ stage = 'failed'; error = $_.Exception.Message; exit_statuses = $exitStatuses; workers = @($workerProcesses | ForEach-Object { @{ shard = $_.shard; pid = $_.process.Id } }) }
    throw
} finally {
    $lockStream.Dispose()
    if (Test-Path -LiteralPath $lockPath) { Remove-Item -LiteralPath $lockPath }
}
