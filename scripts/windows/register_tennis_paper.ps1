#Requires -Version 5.1
param([switch]$AtStartup, [switch]$ApiTennisBreak, [switch]$PolicyA, [switch]$PolicyAReplay, [switch]$MarketReplay)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$python = Join-Path $root '.venv_server\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    throw 'Missing server virtual environment. Run setup_server.ps1 first.'
}
$user = [Security.Principal.WindowsIdentity]::GetCurrent().Name
$arguments = '-m src.tennis_paper'
if ($ApiTennisBreak) { $arguments += ' --api-tennis-break' }
if ($PolicyA) { $arguments += ' --policy-a' }
if ($PolicyAReplay) { $arguments += ' --policy-a-replay' }
if ($MarketReplay) { $arguments += ' --market-replay' }
$action = New-ScheduledTaskAction -Execute $python -Argument $arguments -WorkingDirectory $root
if ($AtStartup) {
    $trigger = New-ScheduledTaskTrigger -AtStartup
    $principal = New-ScheduledTaskPrincipal -UserId $user -LogonType S4U -RunLevel Limited
} else {
    $trigger = New-ScheduledTaskTrigger -AtLogOn -User $user
    $principal = New-ScheduledTaskPrincipal -UserId $user -LogonType Interactive -RunLevel Limited
}
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries -RestartCount 10 -RestartInterval (New-TimeSpan -Minutes 1) `
    -MultipleInstances IgnoreNew -ExecutionTimeLimit ([TimeSpan]::Zero)
Register-ScheduledTask -TaskName ParlayGuardTennisPaper -Action $action -Trigger $trigger `
    -Principal $principal -Settings $settings -Force | Out-Null
Start-ScheduledTask -TaskName ParlayGuardTennisPaper
