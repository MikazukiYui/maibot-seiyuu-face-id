param([string]$Python = 'python')
$ErrorActionPreference = 'Stop'
& $Python -B -X utf8 (Join-Path $PSScriptRoot 'run_tests.py')
exit $LASTEXITCODE
