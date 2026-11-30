param([ValidateSet('auto','cpu','directml','cuda')][string]$Provider='auto', [string]$Python='python', [switch]$DownloadModels)
$ErrorActionPreference='Stop'
$arguments=@((Join-Path $PSScriptRoot 'setup_runtime.py'),'--provider',$Provider)
if ($DownloadModels) { $arguments += '--download-models' }
& $Python @arguments
if ($LASTEXITCODE -ne 0) { throw 'Isolated runtime setup failed.' }
