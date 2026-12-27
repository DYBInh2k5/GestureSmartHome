$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root ".venv\Scripts\python.exe"

if (-not (Test-Path $Python)) {
    throw "Virtual environment not found at $Python. Run uv venv and uv pip install first."
}

& $Python -m pip install --upgrade pyinstaller
& $Python -m PyInstaller `
    --noconfirm `
    --onefile `
    --name "GestureSmartHome" `
    --paths (Join-Path $Root "src") `
    --collect-data mediapipe `
    (Join-Path $Root "main.py")

Write-Host "Build complete: $(Join-Path $Root 'dist\GestureSmartHome.exe')"
