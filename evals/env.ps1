$evalProjectRoot = Split-Path $PSScriptRoot -Parent
$env:TEMP = Join-Path $PSScriptRoot 'tmp'
$env:TMP = $env:TEMP
$env:HF_HOME = Join-Path $PSScriptRoot 'cache/huggingface'
$env:XDG_CACHE_HOME = Join-Path $PSScriptRoot 'cache'
$env:PIP_CACHE_DIR = Join-Path $PSScriptRoot 'cache/pip'
$env:PYTHONPYCACHEPREFIX = Join-Path $PSScriptRoot 'cache/pycache'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:PYTHONUTF8 = '1'
$env:RAGAS_DO_NOT_TRACK = 'true'
$env:HF_HUB_DISABLE_TELEMETRY = '1'
$env:NO_PROXY = (@($env:NO_PROXY, '127.0.0.1', 'localhost', '::1') | Where-Object { $_ }) -join ','
New-Item -ItemType Directory -Force -Path $env:TEMP, $env:HF_HOME, $env:XDG_CACHE_HOME | Out-Null
