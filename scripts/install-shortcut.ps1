# Register this checkout's local build in the current user's Windows Start menu.
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$executable = Join-Path $projectRoot 'src-tauri\target\release\webcam-to-text.exe'
if (-not (Test-Path -LiteralPath $executable -PathType Leaf)) {
    throw 'Build the app with npm run release first.'
}
$programs = [Environment]::GetFolderPath([Environment+SpecialFolder]::Programs)
$shortcutPath = Join-Path $programs 'Webcam to Text.lnk'
$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut($shortcutPath)
if ((Test-Path -LiteralPath $shortcutPath) -and $shortcut.TargetPath -ne $executable) {
    throw 'A different app already owns the Webcam to Text shortcut.'
}
$shortcut.TargetPath = $executable
$shortcut.WorkingDirectory = $projectRoot
$shortcut.Description = 'Local English webcam dictation'
$shortcut.IconLocation = "$executable,0"
$shortcut.Save()
Write-Output $shortcutPath
