param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('on', 'off', 'rollback')]
    [string]$Action
)
$ErrorActionPreference = 'Stop'
$config = Join-Path $PSScriptRoot 'config.toml'
$backup = "$config.bak"
$previous = [System.IO.File]::ReadAllText($config)
$pattern = '(?m)(^\[plugin\]\r?\n(?:(?!\[)[^\r\n]*\r?\n)*?^enabled[ \t]*=[ \t]*)(true|false)(?=[ \t]*(?:#.*)?\r?$)'
if ($Action -eq 'rollback') {
    if (-not (Test-Path -LiteralPath $backup -PathType Leaf)) {
        throw 'There is no config.toml.bak to restore.'
    }
    $updated = [System.IO.File]::ReadAllText($backup)
    Copy-Item -LiteralPath $config -Destination "$config.before-rollback.bak" -Force
} else {
    if ([regex]::Matches($previous, $pattern).Count -ne 1) {
        throw 'Expected one [plugin].enabled setting in config.toml.'
    }
    $value = if ($Action -eq 'on') { 'true' } else { 'false' }
    $updated = [regex]::Replace($previous, $pattern, ('$1' + $value))
    if ($updated -ne $previous) {
        Copy-Item -LiteralPath $config -Destination $backup -Force
    }
}
if ($updated -ne $previous) {
    $temp = Join-Path $PSScriptRoot ("config-" + [Guid]::NewGuid() + ".tmp")
    try {
        [System.IO.File]::WriteAllText($temp, $updated, [System.Text.UTF8Encoding]::new($false))
        [System.IO.File]::Replace($temp, $config, "$temp.bak")
        Remove-Item -LiteralPath "$temp.bak"
    } finally {
        if (Test-Path -LiteralPath $temp) { Remove-Item -LiteralPath $temp }
    }
}
Write-Output ("plugin.enabled = " + [regex]::Match($updated, $pattern).Groups[2].Value)
