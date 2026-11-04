# Build the TechBridge installer:  powershell -File techbridge\packaging\build.ps1 [-Jobs 2]
#   1. engine.exe   PyInstaller one-folder build of techbridge.engine.server -> packaging\dist\engine
#   2. installer    Tauri release build + NSIS, shipping the engine folder as a resource
# Output: techbridge\app\src-tauri\target\release\bundle\nsis\TechBridge_<version>_x64-setup.exe
param([int]$Jobs = 0)
$ErrorActionPreference = "Stop"
$repo = Resolve-Path "$PSScriptRoot\..\.."
$py = Join-Path $repo ".venv\Scripts\python.exe"

if (-not (Test-Path "$repo\techbridge\data\cards.jsonl")) { throw "techbridge\data\cards.jsonl is missing (run techbridge.data.draft_cards)" }

Write-Host "== engine.exe"
& $py -m PyInstaller --noconfirm --clean --distpath "$PSScriptRoot\dist" --workpath "$PSScriptRoot\build" "$PSScriptRoot\engine.spec"
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed" }
Copy-Item "$repo\techbridge\CLI.md" "$PSScriptRoot\dist\engine\CLI.md"   # next to engine.exe, for AI agents

Write-Host "== installer"
Push-Location "$repo\techbridge\app"
try {
  if ($Jobs -gt 0) { $env:CARGO_BUILD_JOBS = "$Jobs" }
  npm install --no-fund --no-audit
  npx tauri build --config src-tauri/tauri.bundle.json
  if ($LASTEXITCODE -ne 0) { throw "tauri build failed" }
} finally { Pop-Location }
Get-ChildItem "$repo\techbridge\app\src-tauri\target\release\bundle\nsis\*.exe" | ForEach-Object { Write-Host "built $($_.FullName)" }
