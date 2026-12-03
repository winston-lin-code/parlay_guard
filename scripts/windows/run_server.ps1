#Requires -Version 5.1
<#
  Resilient single-worker Parlay Guard server launcher for Windows Task Scheduler.
  Runs only on 127.0.0.1; Tailscale Serve provides private remote HTTPS access.
  It never enables real-money orders.
#>
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$python = Join-Path $root '.venv_server\Scripts\python.exe'
if (-not (Test-Path $python)) {
    throw 'No server virtualenv. Run scripts\windows\setup_server.ps1 first.'
}
$tokenFile = Join-Path $root 'data\paper_trades\paper_ev_token.dpapi'
if (-not (Test-Path $tokenFile)) {
    throw 'Missing private paper token. Run setup_server.ps1 as this Windows user.'
}
# Windows DPAPI encryption is scoped to the SAME user account and laptop.
$protected = (Get-Content -LiteralPath $tokenFile -Raw).Trim() | ConvertTo-SecureString
$ptr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($protected)
try {
    $env:PG_PAPER_EV_TOKEN = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($ptr)
} finally {
    [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($ptr)
}
$env:PG_PAPER_EV_DB = Join-Path $root 'data\paper_trades\all_sports_ev.sqlite3'
$env:PYTHONUNBUFFERED = '1'
$env:PG_DISABLE_AUTO_REFRESH = '0'
$env:PARLAY_GUARD_US_ORDERS = '0'
$env:PG_ENABLE_PAPER_AUTO = '0'
$env:PG_AUTO_PAPER_STRATEGIES = '1' # only simulated independent strategy orders
$env:PG_PAPER_EV_ALLOW_LOCAL = '0'
if (-not $env:PG_MAX_GAMES) { $env:PG_MAX_GAMES = '6' }

$logDir = Join-Path $root 'data\server_logs'
New-Item -Path $logDir -ItemType Directory -Force | Out-Null
Set-Location $root

Write-Host 'Parlay Guard private server: http://127.0.0.1:8000/paper-ev'
Write-Host 'Single worker; no reload; real-money orders disabled; auto-paper strategy lab enabled.'
Write-Host "Logs: $logDir"
while ($true) {
    $stamp = Get-Date -Format 'yyyyMMdd-HHmmss-fff'
    $out = Join-Path $logDir "server-$stamp-out.log"
    $err = Join-Path $logDir "server-$stamp-err.log"
    $message = '[{0}] Starting uvicorn on 127.0.0.1:8000' -f (Get-Date -Format 'o')
    Add-Content -LiteralPath (Join-Path $logDir 'watchdog.log') -Value $message
    # -Wait exits when the uvicorn child exits; the loop then restarts it.
    try {
        $arguments = @('-m', 'uvicorn', 'src.api:app', '--host', '127.0.0.1',
                       '--port', '8000', '--workers', '1', '--no-access-log')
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
