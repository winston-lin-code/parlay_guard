#Requires -Version 5.1
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$python = Join-Path $root '.venv_server\Scripts\python.exe'
$logs = Join-Path $root 'data\server_logs'
New-Item -Path $logs -ItemType Directory -Force | Out-Null
Set-Location $root
$env:PYTHONUNBUFFERED = '1'
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
$process = Start-Process -FilePath $python -ArgumentList '-m', 'src.tennis_paper' -WorkingDirectory $root `
    -WindowStyle Hidden -RedirectStandardOutput (Join-Path $logs "tennis-paper-$stamp.log") `
    -RedirectStandardError (Join-Path $logs "tennis-paper-$stamp-errors.log") -PassThru -Wait
exit $process.ExitCode
