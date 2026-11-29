$ErrorActionPreference = 'Stop'
. (Join-Path $PSScriptRoot 'env.ps1')
Set-Location $evalProjectRoot
$taskBasePython = 'D:/anaconda3/envs/nodagent/python.exe'
$taskScoringPython = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'

# Wait only for an actually running corpus preparation process, never for a stale file marker.
$taskDownloads = @(Get-CimInstance Win32_Process -Filter "Name = 'python.exe'" |
    Where-Object { $_.CommandLine -like '*evals/corpus_fallback.py*' })
foreach ($taskDownload in $taskDownloads) {
    while ($true) {
        $taskLive = Get-CimInstance Win32_Process -Filter "ProcessId = $($taskDownload.ProcessId)"
        if (-not $taskLive -or $taskLive.CreationDate -ne $taskDownload.CreationDate) { break }
        Start-Sleep -Seconds 2
    }
}
if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'data/miracl_subset.json'))) {
    throw 'MIRACL preparation did not produce a fixed subset. Inspect corpus-fallback-final.log.'
}

& $taskBasePython -B evals/ingest.py miracl *> evals/results/miracl-ingest.log
if ($LASTEXITCODE -ne 0) { throw 'MIRACL import failed; inspect miracl-ingest.log.' }
& $taskBasePython -B evals/run.py miracl --workers 1 *> evals/results/miracl-run.log
if ($LASTEXITCODE -ne 0) { throw 'MIRACL requests failed; inspect miracl-run.log.' }
& $taskScoringPython -B evals/score.py *> evals/results/score-run.log
if ($LASTEXITCODE -ne 0) { throw 'Score/report generation failed; inspect score-run.log.' }
& $taskBasePython -B evals/publish.py *> evals/results/langsmith-publish-all.log
if ($LASTEXITCODE -ne 0) { throw 'LangSmith import/readback failed; inspect langsmith-publish-all.log.' }
& $taskScoringPython -B evals/score.py *> evals/results/score-run.log
if ($LASTEXITCODE -ne 0) { throw 'Final report refresh failed; inspect score-run.log.' }
& $taskBasePython -B evals/verify.py *> evals/results/completion-audit.log
if ($LASTEXITCODE -ne 0) { throw 'Completion audit failed; inspect completion-audit.log.' }
Write-Output 'Evaluation and completion audit finished. Report: evals/results/report.html'
