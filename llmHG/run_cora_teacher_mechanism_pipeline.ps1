param([string]$Python = 'D:\anaconda3\python.exe', [switch]$FinalizeOnly)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$outputRoot = Join-Path $projectRoot 'outputs\cora_teacher_mechanism_ablation_20261016'
$runner = Join-Path $PSScriptRoot 'run_cora_teacher_mechanism_ablation.py'
$auditor = Join-Path $PSScriptRoot 'audit_cora_teacher_mechanism_ablation.py'
$report = Join-Path $projectRoot 'paper\build_cora_teacher_mechanism_ablation.py'
$coordinatorLock = Join-Path $outputRoot 'pipeline.lock'
$coordinatorState = Join-Path $outputRoot 'pipeline_state.json'

if (-not (Test-Path -LiteralPath $Python)) { throw "Python not found: $Python" }
if (-not (Test-Path -LiteralPath (Join-Path $outputRoot 'frozen_protocol.json'))) {
    throw 'Prepare and freeze all structures before starting workers.'
}
if (-not (Test-Path -LiteralPath $auditor)) { throw 'The independent preflight auditor is required.' }

function Write-PipelineState([hashtable]$State) {
    $State['updated_at'] = [DateTimeOffset]::Now.ToString('o')
    $State['coordinator_pid'] = $PID
    $temporaryPath = $coordinatorState + '.tmp'
    [IO.File]::WriteAllText($temporaryPath, ($State | ConvertTo-Json -Depth 8), [Text.UTF8Encoding]::new($false))
    Move-Item -LiteralPath $temporaryPath -Destination $coordinatorState -Force
}

$lockStream = [IO.File]::Open($coordinatorLock, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write, [IO.FileShare]::Read)
$workerProcesses = @()
try {
    $pidBytes = [Text.Encoding]::UTF8.GetBytes("coordinator_pid=$PID")
    $lockStream.Write($pidBytes, 0, $pidBytes.Length)
    $lockStream.Flush()
    Write-PipelineState @{ stage = 'preflight' }
    & $Python -B $auditor preflight
    if ($LASTEXITCODE -ne 0) { throw 'Independent preflight audit failed; no worker launched.' }
    if ($FinalizeOnly) {
        $frozenJobs = Get-Content -LiteralPath (Join-Path $outputRoot 'jobs.json') -Raw | ConvertFrom-Json
        for ($shard = 0; $shard -lt 4; $shard++) {
            $statePath = Join-Path $outputRoot "workers\shard_$shard.json"
            $state = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
            $expected = @($frozenJobs | Where-Object { $_.job_id % 4 -eq $shard }).Count
            if ($state.stage -ne 'complete' -or $state.completed -ne $expected -or -not $state.protected_sources_unchanged) {
                throw "Shard $shard is not independently ready for finalize-only."
            }
            if (Get-Process -Id $state.pid -ErrorAction SilentlyContinue) {
                throw "PID $($state.pid) is still active; inspect processes before finalize-only."
            }
            if (Test-Path -LiteralPath (Join-Path $outputRoot "workers\shard_$shard.lock")) {
                throw "Shard $shard still has a lock; inspect before finalize-only."
            }
        }
        Write-PipelineState @{ stage = 'finalize_only_verified'; no_training_repeated = $true }
        $pids = @()
    } else {
    $stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
    $logsRoot = Join-Path $outputRoot 'logs'
    [IO.Directory]::CreateDirectory($logsRoot) | Out-Null
    for ($shard = 0; $shard -lt 4; $shard++) {
        $workerLock = Join-Path $outputRoot "workers\shard_$shard.lock"
        if (Test-Path -LiteralPath $workerLock) {
            throw "Existing shard lock requires process inspection before resume: $workerLock"
        }
    }
    for ($shard = 0; $shard -lt 4; $shard++) {
        $stdoutPath = Join-Path $logsRoot "worker_${shard}_${stamp}_stdout.log"
        $stderrPath = Join-Path $logsRoot "worker_${shard}_${stamp}_stderr.log"
        $process = Start-Process -FilePath $Python -ArgumentList @('-B', $runner, 'worker', '--shard', "$shard", '--shards', '4', '--device', "cuda:$shard") -WorkingDirectory $projectRoot -WindowStyle Hidden -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath -PassThru
        # Retain the native handle so exit-code observation remains available.
        $nativeHandle = $process.Handle
        $workerProcesses += [pscustomobject]@{ shard = $shard; process = $process; stdout = $stdoutPath; stderr = $stderrPath }
    }
    $pids = @($workerProcesses | ForEach-Object { @{ shard = $_.shard; pid = $_.process.Id; stdout = $_.stdout; stderr = $_.stderr } })
    Write-PipelineState @{ stage = 'running'; workers = $pids }
    Write-Output "Started four hidden GPU workers. Outputs: $outputRoot"
    while ($true) {
        $allExited = $true
        foreach ($entry in $workerProcesses) {
            $entry.process.Refresh()
            if (-not $entry.process.HasExited) { $allExited = $false }
        }
        if ($allExited) { break }
        Start-Sleep -Seconds 10
    }
    $failures = @()
    foreach ($entry in $workerProcesses) {
        $entry.process.WaitForExit()
        if ($entry.process.ExitCode -ne 0) {
            $failures += @{ shard = $entry.shard; code = $entry.process.ExitCode; stderr = $entry.stderr }
        }
    }
    if ($failures.Count -gt 0) {
        [IO.File]::WriteAllText((Join-Path $outputRoot "exit_failures_${stamp}.json"), ($failures | ConvertTo-Json -Depth 5), [Text.UTF8Encoding]::new($false))
        Write-PipelineState @{ stage = 'worker_failed'; failures = $failures; workers = $pids }
        throw 'At least one worker exit status was nonzero or unavailable; inspect the preserved exit-failure record and saved runs.'
    }
    }
    Write-PipelineState @{ stage = 'finalizing'; workers = $pids }
    & $Python -B $runner finalize
    if ($LASTEXITCODE -ne 0) { throw 'Finalization failed.' }
    & $Python -B $auditor final
    if ($LASTEXITCODE -ne 0) { throw 'Independent final audit failed.' }
    if (-not (Test-Path -LiteralPath $report)) { throw 'Experiments complete; report script is missing.' }
    Write-PipelineState @{ stage = 'reporting'; workers = $pids }
    & $Python -B $report
    if ($LASTEXITCODE -ne 0) { throw 'Experiments and audit complete; report generation failed.' }
    Write-PipelineState @{ stage = 'complete'; workers = $pids; api_calls = 0 }
    Write-Output 'COMPLETE: experiments, independent audit, and report.'
} catch {
    Write-PipelineState @{ stage = 'failed'; error = $_.Exception.Message; workers = @($workerProcesses | ForEach-Object { @{ shard = $_.shard; pid = $_.process.Id } }) }
    throw
} finally {
    $lockStream.Dispose()
    if (Test-Path -LiteralPath $coordinatorLock) { Remove-Item -LiteralPath $coordinatorLock }
}
