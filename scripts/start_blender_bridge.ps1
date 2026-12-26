param(
    [string]$BlenderExe = "",
    [string]$BindHost = "",
    [int]$Port = 9876,
    [switch]$Background
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $RepoRoot

$BridgeScript = Join-Path $RepoRoot "blender\communication\bridge_server.py"
if (-not (Test-Path $BridgeScript)) {
    Write-Error "Bridge script not found at $BridgeScript"
    exit 1
}

if (-not $BlenderExe -and $env:BLENDER_EXECUTABLE) {
    $BlenderExe = $env:BLENDER_EXECUTABLE
}

# Use RED AI's own BlenderController detector (checks PATH, Program Files, Registry, Steam)
if (-not $BlenderExe) {
    $PythonExe = @(
        (Join-Path $RepoRoot ".venv\Scripts\python.exe"),
        (Join-Path (Split-Path $RepoRoot -Parent) ".red_ai_venv\Scripts\python.exe")
    ) | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $PythonExe) {
        $cmd = Get-Command python -ErrorAction SilentlyContinue
        if ($cmd) { $PythonExe = $cmd.Source }
    }
    if ($PythonExe) {
        $env:PYTHONPATH = $RepoRoot
        $detected = & $PythonExe -c "from blender.controller.manager import BlenderController; print(BlenderController.detect_blender() or '')" 2>$null
        if ($LASTEXITCODE -eq 0 -and $detected) {
            $BlenderExe = ($detected | Select-Object -First 1).Trim()
        }
    }
}

# Pure PowerShell fallback probe if Python wasn't available yet
if (-not $BlenderExe) {
    $Candidates = @(
        "C:\Program Files\Blender Foundation\Blender 5.1\blender.exe",
        "C:\Program Files\Blender Foundation\Blender 5.0\blender.exe",
        "C:\Program Files\Blender Foundation\Blender 4.4\blender.exe",
        "C:\Program Files\Blender Foundation\Blender 4.3\blender.exe",
        "C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe",
        "D:\SteamLibrary\steamapps\common\Blender\blender.exe"
    )
    $BlenderExe = $Candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
}

if (-not $BlenderExe -or -not (Test-Path $BlenderExe)) {
    Write-Host "Blender 5.1+ executable was not auto-detected on this Windows PC." -ForegroundColor Red
    Write-Host "Pass -BlenderExe explicitly or set BLENDER_EXECUTABLE, for example:" -ForegroundColor Yellow
    Write-Host '  .\scripts\start_blender_bridge.ps1 -BlenderExe "C:\Program Files\Blender Foundation\Blender 5.1\blender.exe"' -ForegroundColor Cyan
    exit 1
}

if (-not $BindHost) {
    $BindHost = Get-NetIPAddress -AddressFamily IPv4 | Where-Object {
        $parts = $_.IPAddress.Split('.')
        $parts.Length -eq 4 -and $parts[0] -eq '100' -and ([int]$parts[1] -ge 64) -and ([int]$parts[1] -le 127)
    } | Select-Object -First 1 -ExpandProperty IPAddress
}
if (-not $BindHost) {
    throw "No Tailscale IPv4 address found. Install and sign in to Tailscale, or provide a private VPN bind address."
}

# A remote bridge must always authenticate. Generate a fresh high-entropy token.
$TokenBytes = New-Object byte[] 32
$rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
$rng.GetBytes($TokenBytes)
$rng.Dispose()
$Token = [Convert]::ToBase64String($TokenBytes).TrimEnd('=').Replace('+','-').Replace('/','_')
$TokenFile = Join-Path $RepoRoot ".redai-blender-token"
[System.IO.File]::WriteAllText($TokenFile, $Token, [System.Text.Encoding]::ASCII)

$env:RED_AI_BLENDER_HOST = $BindHost
$env:RED_AI_BLENDER_PORT = "$Port"
$env:RED_AI_BLENDER_TOKEN = $Token

$BlenderArgs = @()
if ($Background) {
    $BlenderArgs += "--background"
}
$BlenderArgs += @("--python", $BridgeScript)

Write-Host "Starting RED AI Blender Bridge..." -ForegroundColor Cyan
Write-Host "Blender : $BlenderExe" -ForegroundColor DarkGray
Write-Host "Listen  : $($BindHost):$Port (private VPN interface only)" -ForegroundColor Green
Write-Host "Kaggle connection settings (keep token private):" -ForegroundColor Yellow
Write-Host "  RED_AI_BLENDER_HOST=$BindHost"
Write-Host "  RED_AI_BLENDER_PORT=$Port"
Write-Host "  RED_AI_BLENDER_TOKEN=$Token"
Write-Host "Token saved locally to .redai-blender-token; do not commit it."
Write-Host "Script  : $BridgeScript" -ForegroundColor DarkGray
Write-Host ""

& $BlenderExe @BlenderArgs
exit $LASTEXITCODE
