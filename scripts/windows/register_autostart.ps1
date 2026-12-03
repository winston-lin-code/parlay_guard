#Requires -Version 5.1
<#
  Password-free Parlay Guard startup task, using the currently signed-in
  Windows account. Runs after sign-in and keeps working while Windows is locked.
  No account password or paper trading token is requested.
  Run from a PowerShell window under the Windows user who will host the server.
#>
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$launch = Join-Path $PSScriptRoot 'run_server.ps1'
if (-not (Test-Path -LiteralPath $launch)) {
    throw 'Missing run_server.ps1. Update the Parlay Guard repository first.'
}
if (-not (Test-Path -LiteralPath (Join-Path $root '.venv_server\Scripts\python.exe'))) {
    throw 'Server virtualenv missing. Run setup_server.ps1 first.'
}
# Use the account which is currently running PowerShell (not another credential).
$user = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
$taskName = 'ParlayGuard24x7'
$action = New-ScheduledTaskAction -Execute "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe" -Argument ('-NoProfile -NonInteractive -ExecutionPolicy Bypass -File "' + $launch + '"') -WorkingDirectory $root
$trigger = New-ScheduledTaskTrigger -AtLogOn -User $user
$principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1) -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero)

Write-Host "Registering password-free Parlay Guard task for $user."
$existing = Get-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
if ($existing) {
    Write-Host 'Replacing old startup task (no paper data files will be changed).'
    Stop-ScheduledTask -TaskName $taskName -ErrorAction SilentlyContinue
    Unregister-ScheduledTask -TaskName $taskName -Confirm:$false
}
Register-ScheduledTask -TaskName $taskName -Action $action -Trigger $trigger -Principal $principal -Settings $settings -Description 'Private Parlay Guard paper-only server; starts automatically at Windows sign-in' | Out-Null
Start-ScheduledTask -TaskName $taskName
Start-Sleep -Seconds 3
Get-ScheduledTask -TaskName $taskName | Select-Object TaskName, State
Write-Host 'Your paper server starts on Windows sign-in and continues when the screen is locked.'
Write-Host 'No Windows account password or paper key required.'
Write-Host 'Open http://127.0.0.1:8000/paper-ev or your private Tailscale Serve URL.'
Write-Host 'After reboot you must sign in once before the server becomes available.'
Write-Host 'If it does not start, check data\server_logs\watchdog.log and server-*-err.log.'
