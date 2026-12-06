#Requires -Version 5.1
<#
  Resilient single-worker Parlay Guard server launcher for Windows Task Scheduler.
  Runs only on 127.0.0.1; Tailscale Serve provides private remote HTTPS access.
  Real-money orders require the explicit -LiveHalftime switch.
#>
param([switch]$LiveHalftime)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$python = Join-Path $root '.venv_server\Scripts\python.exe'
if (-not (Test-Path $python)) {
    throw 'No server virtualenv. Run scripts\windows\setup_server.ps1 first.'
}
# This service binds only to 127.0.0.1 and is reached remotely via private Tailscale Serve.
# Do NOT use Funnel, port forwarding, or an Internet-exposed bind in no-key mode.
$env:PG_PAPER_EV_NO_AUTH = '1'
$env:PG_PAPER_EV_TOKEN = ''
$env:PG_PAPER_EV_DB = Join-Path $root 'data\paper_trades\all_sports_ev.sqlite3'
$env:PYTHONUNBUFFERED = '1'
$env:PG_DISABLE_AUTO_REFRESH = '0'
$env:PARLAY_GUARD_US_ORDERS = '0'
$env:PG_ENABLE_PAPER_AUTO = '0'
$env:PG_AUTO_PAPER_STRATEGIES = '1' # only simulated independent strategy orders
$env:PG_PAPER_AUTO_SETTLE = '1' # ESPN final-score based, paper-only results; no exchange orders
$env:PG_PAPER_EV_ALLOW_LOCAL = '0'
if (-not $env:PG_MAX_GAMES) { $env:PG_MAX_GAMES = '6' }

$logDir = Join-Path $root 'data\server_logs'
New-Item -Path $logDir -ItemType Directory -Force | Out-Null
Set-Location $root

Write-Host 'Parlay Guard private server: http://127.0.0.1:8000/paper-ev'
if ($LiveHalftime) {
    $arguments = @('-m', 'src.run_research', '--host', '127.0.0.1', '--port', '8000', '--live-halftime')
    Write-Host 'Polymarket US real-money halftime orders enabled.'
} else {
    $arguments = @('-m', 'uvicorn', 'src.api:app', '--host', '127.0.0.1',
                   '--port', '8000', '--workers', '1', '--no-access-log')
    Write-Host 'Paper only.'
}
Write-Host "Logs: $logDir"
while ($true) {
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
    $out = Join-Path $logDir "server-$stamp-out.log"
    $err = Join-Path $logDir "server-$stamp-err.log"
    $message = '[{0}] Starting uvicorn on 127.0.0.1:8000' -f (Get-Date -Format 'o')
    Add-Content -LiteralPath (Join-Path $logDir 'watchdog.log') -Value $message
    # -Wait exits when the uvicorn child exits; the loop then restarts it.
    try {
        $process = Start-Process -FilePath $python -ArgumentList $arguments -WorkingDirectory $root -RedirectStandardOutput $out -RedirectStandardError $err -PassThru -Wait -WindowStyle Hidden
        $code = $process.ExitCode
    } catch {
        $code = 'launcher-error'
        Add-Content -LiteralPath $err -Value $_.Exception.Message
    }
    $message = '[{0}] Server exited ({1}); retrying in 15 seconds' -f (Get-Date -Format 'o'), $code
    Add-Content -LiteralPath (Join-Path $logDir 'watchdog.log') -Value $message
    Write-Warning $message
    Start-Sleep -Seconds 15
}
