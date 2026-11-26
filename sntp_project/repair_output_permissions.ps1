$ErrorActionPreference = 'Stop'

$identity = [Security.Principal.WindowsIdentity]::GetCurrent()
$principal = New-Object Security.Principal.WindowsPrincipal($identity)
if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    throw 'Run this script from PowerShell opened as Administrator.'
}

$target = Join-Path $PSScriptRoot 'outputs'
if (-not (Test-Path -LiteralPath $target -PathType Container)) {
    throw "Output directory is missing: $target"
}
$resolved = (Resolve-Path -LiteralPath $target).Path
if ($resolved -ne $target) {
    throw 'Unexpected output directory target.'
}

& takeown.exe /F $resolved /R /D Y
if ($LASTEXITCODE -ne 0) { throw 'Taking ownership of generated outputs failed.' }
& icacls.exe $resolved /inheritance:e /grant 'ZAIN\zain:M' /T /C
if ($LASTEXITCODE -ne 0) { throw 'Granting output access failed.' }
Write-Output 'Generated output permissions repaired. Retry git add . in your regular terminal.'
