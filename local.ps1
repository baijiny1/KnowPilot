param(
    [ValidateSet('start', 'stop', 'status')]
    [string]$Action = 'start',
    [string]$EnvironmentPath = 'D:\anaconda3\envs\nodagent'
)

$ErrorActionPreference = 'Stop'
$projectDir = $PSScriptRoot
$runtimeDir = Join-Path $projectDir '.venv'
$logDir = Join-Path $projectDir 'logs'
$stateFile = Join-Path $runtimeDir 'local-processes.json'
$pgBin = Join-Path $EnvironmentPath 'Library\bin'
$pgData = Join-Path $runtimeDir 'postgres-data'
$pythonExe = Join-Path $EnvironmentPath 'python.exe'
$env:PATH = "$EnvironmentPath;$pgBin;$(Join-Path $EnvironmentPath 'Scripts');$env:PATH"
$env:OLLAMA_MODELS = Join-Path $runtimeDir 'ollama-models'
$env:OLLAMA_HOST = '127.0.0.1:11434'
$env:PYTHONUTF8 = '1'
$env:NODE_OPTIONS = '--dns-result-order=ipv4first'

foreach ($line in Get-Content (Join-Path $projectDir '.env')) {
    if ($line -match '^([A-Za-z_][A-Za-z_0-9]*)=(.*)$') {
        [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2].Trim(), 'Process')
    }
}
$env:NO_PROXY = (@($env:NO_PROXY, '127.0.0.1', 'localhost', '::1') | Where-Object { $_ }) -join ','

$processes = @{}
if (Test-Path -LiteralPath $stateFile) {
    $saved = Get-Content -LiteralPath $stateFile -Raw | ConvertFrom-Json
    foreach ($entry in $saved.PSObject.Properties) { $processes[$entry.Name] = $entry.Value }
}

function Save-Processes {
    $processes | ConvertTo-Json -Depth 4 | Set-Content -LiteralPath $stateFile -Encoding UTF8
}

function Find-OwnedProcess($name, $exe, $port) {
    if ($port) {
        $listener = Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($listener) {
            $running = Get-CimInstance Win32_Process -Filter "ProcessId = $($listener.OwningProcess)"
            if ($running.ExecutablePath -ne $exe) { throw "Port $port is in use by another application." }
            return $running
        }
    }
    if ($processes.ContainsKey($name)) {
        $record = $processes[$name]
        $running = Get-CimInstance Win32_Process -Filter "ProcessId = $($record.pid)"
        if ($running -and $running.ExecutablePath -eq $exe -and $running.CreationDate.ToUniversalTime().Ticks -eq ([datetime]$record.created).ToUniversalTime().Ticks) {
            return $running
        }
    }
    return $null
}

function Start-LocalProcess($name, $exe, $arguments, $directory, $port = 0) {
    $running = Find-OwnedProcess $name $exe $port
    if (-not $running) {
        $started = Start-Process -FilePath $exe -ArgumentList $arguments -WorkingDirectory $directory -WindowStyle Hidden -RedirectStandardOutput (Join-Path $logDir "$name.out.log") -RedirectStandardError (Join-Path $logDir "$name.err.log") -PassThru
        $running = Get-CimInstance Win32_Process -Filter "ProcessId = $($started.Id)"
        if (-not $running) { throw "$name exited during startup. Check logs/." }
    }
    $processes[$name] = @{ pid = $running.ProcessId; exe = $exe; created = $running.CreationDate.ToUniversalTime().ToString('o') }
    Save-Processes
    Write-Host "$name running (PID $($running.ProcessId))"
}

if ($Action -eq 'stop') {
    foreach ($name in @('frontend', 'backend', 'worker', 'ollama', 'redis')) {
        if (-not $processes.ContainsKey($name)) { continue }
        $record = $processes[$name]
        $running = Find-OwnedProcess $name $record.exe 0
        if ($running) {
            if ($name -eq 'redis') {
                & (Join-Path (Split-Path $record.exe) 'redis-cli.exe') -h 127.0.0.1 -p 16379 shutdown save
            } else {
                Stop-Process -Id $running.ProcessId
            }
            Write-Host "$name stopped"
        }
        $processes.Remove($name)
    }
    & (Join-Path $pgBin 'pg_ctl.exe') -D $pgData status *> $null
    if ($LASTEXITCODE -eq 0) { & (Join-Path $pgBin 'pg_ctl.exe') -D $pgData -m fast -w stop }
    Save-Processes
    exit
}

if ($Action -eq 'status') {
    foreach ($port in @(5173, 8000, 15432, 16379, 11434)) {
        $listener = Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue | Select-Object -First 1
        Write-Host ("Port {0}: {1}" -f $port, $(if ($listener) { "running (PID $($listener.OwningProcess))" } else { 'stopped' }))
    }
    if ($processes.ContainsKey('worker')) {
        Write-Host ('Worker: ' + [bool](Find-OwnedProcess 'worker' $pythonExe 0))
    }
    exit
}

New-Item -ItemType Directory -Path $logDir, $env:OLLAMA_MODELS -Force | Out-Null
& (Join-Path $pgBin 'pg_ctl.exe') -D $pgData status *> $null
if ($LASTEXITCODE -ne 0) {
    & (Join-Path $pgBin 'pg_ctl.exe') -D $pgData -l (Join-Path $logDir 'postgres.log') -o '-h 127.0.0.1 -p 15432' -w start
    if ($LASTEXITCODE -ne 0) { throw 'PostgreSQL failed to start.' }
}
$redisDir = (Get-ChildItem (Join-Path $runtimeDir 'redis') -Directory | Select-Object -First 1).FullName
Start-LocalProcess 'redis' (Join-Path $redisDir 'redis-server.exe') @('--bind', '127.0.0.1', '--port', '16379', '--dir', (Join-Path $runtimeDir 'redis-data').Replace('\', '/'), '--appendonly', 'yes') $redisDir 16379
Start-LocalProcess 'ollama' (Join-Path $runtimeDir 'ollama\ollama.exe') @('serve') $projectDir 11434
Start-LocalProcess 'backend' $pythonExe @('-m', 'scripts.run_windows') $projectDir 8000
Start-LocalProcess 'worker' $pythonExe @('-m', 'celery', '-A', 'backend.app.celery_app.celery_app', 'worker', '--loglevel=info', '-Q', 'documents', '--pool=solo', '--concurrency=1') $projectDir
Start-LocalProcess 'frontend' (Join-Path $EnvironmentPath 'node.exe') @('node_modules/vite/bin/vite.js', '--host', '127.0.0.1', '--port', '5173', '--strictPort') (Join-Path $projectDir 'frontend') 5173
$ready = $false
for ($attempt = 0; $attempt -lt 60; $attempt++) {
    try {
        $health = Invoke-RestMethod 'http://127.0.0.1:5173/api/health' -TimeoutSec 2
        if ($health.status -eq 'ok') { $ready = $true; break }
    } catch { Start-Sleep -Milliseconds 500 }
}
if (-not $ready) { throw 'Backend did not become ready. Check logs/backend.err.log.' }
Write-Host 'KnowPilot ready: http://127.0.0.1:5173'
Write-Host 'API docs: http://127.0.0.1:8000/docs'
