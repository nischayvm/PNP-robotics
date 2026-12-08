$ErrorActionPreference = 'Stop'
$python = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    throw 'Create the .venv environment using WORKSTATION.md first.'
}
Push-Location -LiteralPath $PSScriptRoot
try {
    & $python -m pump_pose @args
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
