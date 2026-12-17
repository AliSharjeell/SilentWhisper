param([Parameter(Mandatory)][string]$App)
$ErrorActionPreference = 'Stop'
$root = Split-Path $PSScriptRoot
$appFile = Get-Item -LiteralPath $App
$version = $appFile.VersionInfo.FileVersion
if ($version -notmatch '^\d+\.\d+\.\d+$') { throw 'Expected a versioned Silent Whisper executable.' }
$nsis = Join-Path $env:LOCALAPPDATA 'tauri\NSIS'
$plugins = Join-Path $nsis 'Plugins\x86-unicode\additional'
$out = Join-Path $root ('.local\upgrade-test-' + [guid]::NewGuid().ToString('N'))
$install = Join-Path $out 'Custom Folder'
$null = New-Item -ItemType Directory -Path $install -Force
$exe = Join-Path $install 'sw-fixture.exe'
$success = Join-Path $install 'success'
$sentinel = Join-Path $install 'user-settings.txt'
Set-Content -LiteralPath $sentinel -Value 'keep'
& "$nsis\makensis.exe" /V2 "/DAPP=$($appFile.FullName)" "/DVERSION=$version" "/DOUT=$out" "/DPLUGIN_DIR=$plugins" "$root\tests\upgrade-smoke.nsi"
if ($LASTEXITCODE -ne 0) { throw 'Hook compilation failed.' }

function Invoke-UpgradeFixture([string[]]$Options, [bool]$Expected) {
    # Seed a different PE version. It is never executed.
    Copy-Item -LiteralPath "$env:SystemRoot\System32\where.exe" -Destination $exe -Force
    $process = Start-Process -FilePath "$out\fixture-setup.exe" -ArgumentList $Options -WindowStyle Hidden -Wait -PassThru
    if (($process.ExitCode -eq 0) -ne $Expected -or (Test-Path -LiteralPath $success) -ne $Expected) {
        throw "Unexpected installation outcome for $Options (exit $($process.ExitCode))."
    }
    if ((Get-Content -LiteralPath $sentinel) -ne 'keep') { throw 'User file was changed.' }
    if ($Expected) {
        if ((Get-FileHash -LiteralPath $exe).Hash -ne (Get-FileHash -LiteralPath $appFile.FullName).Hash) {
            throw 'Executable was not replaced.'
        }
        Remove-Item -LiteralPath $success
    }
    Write-Output "Passed $Options"
}
Invoke-UpgradeFixture @('/S') $true
Invoke-UpgradeFixture @('/P','/UPDATE','/R') $true
Invoke-UpgradeFixture @('/P','/UPDATE','/R','/SKIPCOPY') $false
