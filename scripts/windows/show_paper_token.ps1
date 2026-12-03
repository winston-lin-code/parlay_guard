#Requires -Version 5.1
# Shows only on the laptop's own terminal; do not paste your token in a chat.
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$file = Join-Path $root 'data\paper_trades\paper_ev_token.dpapi'
if (-not (Test-Path $file)) { throw 'Encrypted token not found. Run setup_server.ps1 first.' }
$secure = (Get-Content -LiteralPath $file -Raw).Trim() | ConvertTo-SecureString
$pointer = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
try {
    Write-Host 'Paste this only into the Paper EV dashboard private access key field:'
    Write-Host ([Runtime.InteropServices.Marshal]::PtrToStringBSTR($pointer))
} finally {
    [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($pointer)
}
