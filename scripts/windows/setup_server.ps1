#Requires -Version 5.1
<#
  Initial Windows setup for the Parlay Guard private home server.
  Run from the repository directory:
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\setup_server.ps1
  Requires a local Python 3.12 installation and internet access for pip.
  No real-money trading is configured.
#>
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
Set-Location $root

$venv = Join-Path $root '.venv_server'
$python = Join-Path $venv 'Scripts\python.exe'
if (-not (Test-Path $python)) {
    if (Get-Command py -ErrorAction SilentlyContinue) {
        & py -3.12 -m venv $venv
    } elseif (Get-Command python -ErrorAction SilentlyContinue) {
        & python -m venv $venv
    } else {
        throw 'Python not found. Install 64-bit Python 3.12, then run setup again.'
    }
    if ($LASTEXITCODE -ne 0) { throw 'Unable to create the .venv_server environment.' }
}
Write-Host 'Installing server dependencies...'
& $python -m pip install -r (Join-Path $root 'requirements.txt')
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed. Check pip output.' }

$privateDir = Join-Path $root 'data\paper_trades'
New-Item -Path $privateDir -ItemType Directory -Force | Out-Null
$tokenFile = Join-Path $privateDir 'paper_ev_token.dpapi'
if (-not (Test-Path $tokenFile)) {
    $bytes = New-Object byte[] 32
    $generator = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    try { $generator.GetBytes($bytes) } finally { $generator.Dispose() }
    $secret = [Convert]::ToBase64String($bytes).TrimEnd('=').Replace('+', '-').Replace('/', '_')
    $secure = ConvertTo-SecureString -String $secret -AsPlainText -Force
    $protected = ConvertFrom-SecureString -SecureString $secure
    Set-Content -LiteralPath $tokenFile -Value $protected -Encoding UTF8
    Write-Host 'Created a Windows-user encrypted paper access token.'
} else {
    Write-Host 'Existing encrypted paper access token preserved.'
}

Write-Host ''
Write-Host 'Setup complete. Next:'
Write-Host '1. Test: powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\scripts\windows\run_server.ps1'
Write-Host '2. Open http://127.0.0.1:8000/paper-ev'
Write-Host '3. Register the startup task using scripts\windows\register_autostart.ps1 (admin PowerShell).'
Write-Host '4. Install Tailscale and configure Tailscale Serve for private phone access.'
Write-Host 'To reveal your paper token locally: .\scripts\windows\show_paper_token.ps1'
