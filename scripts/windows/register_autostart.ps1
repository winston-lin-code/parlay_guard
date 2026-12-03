#Requires -Version 5.1
#Requires -RunAsAdministrator
<#
  Register the watchdog at system boot, including before Windows sign-in.
  Run from an elevated PowerShell window as the SAME account used for setup.
  Your WINDOWS ACCOUNT PASSWORD is requested locally by Windows Credential UI.
  A Windows Hello PIN is not the account password.
#>
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$launch = Join-Path $PSScriptRoot 'run_server.ps1'
$token = Join-Path $root 'data\paper_trades\paper_ev_token.dpapi'
if (-not (Test-Path $token)) {
    throw 'Run setup_server.ps1 as the intended task account before registering the task.'
}
$principalName = "$env:USERDOMAIN\$env:USERNAME"
Write-Host "Registering the service for $principalName."
Write-Host 'Enter the Windows account password in the system dialog (NOT your PIN).'
$credential = Get-Credential -UserName $principalName -Message 'Parlay Guard 24/7 Task Scheduler credentials'
if ($null -eq $credential) { throw 'Task registration canceled.' }
$unsecured = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($credential.Password)
try {
    $password = [Runtime.InteropServices.Marshal]::PtrToStringBSTR($unsecured)
} finally {
    [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($unsecured)
}
$action = New-ScheduledTaskAction -Execute "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe" -Argument ('-NoProfile -NonInteractive -ExecutionPolicy Bypass -File "' + $launch + '"') -WorkingDirectory $root
$trigger = New-ScheduledTaskTrigger -AtStartup
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1) -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero)
try {
    if (Get-ScheduledTask -TaskName 'ParlayGuard24x7' -ErrorAction SilentlyContinue) {
        throw 'ParlayGuard24x7 already exists. Check it in Task Scheduler before replacing it.'
    }
    Register-ScheduledTask -TaskName 'ParlayGuard24x7' -Action $action -Trigger $trigger -Settings $settings -User $credential.UserName -Password $password -Description 'Private Parlay Guard paper EV server on localhost (Tailscale Serve access only)' | Out-Null
} finally {
    $password = $null
}
Start-ScheduledTask -TaskName 'ParlayGuard24x7'
Start-Sleep -Seconds 4
Get-ScheduledTask -TaskName 'ParlayGuard24x7' | Select-Object TaskName, State
Write-Host 'Registered. To verify the local dashboard: http://127.0.0.1:8000/paper-ev'
Write-Host 'If it is not ready, inspect data\server_logs\watchdog.log and recent server-*-err.log.'
