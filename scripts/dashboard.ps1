# Start the VR4 dashboard and open it in the browser.
#   scripts\dashboard.ps1              live station + Claude brain
#   scripts\dashboard.ps1 -DryRun      rehearsal: no robot, no API
#   scripts\dashboard.ps1 -FakeBrain   live station, no Claude calls
param([switch]$DryRun, [switch]$FakeBrain, [int]$Port = 8770, [switch]$NoBrowser)

$ErrorActionPreference = "Stop"
if ($DryRun -and $FakeBrain) { throw "Choose either -DryRun or -FakeBrain." }
if ($Port -lt 1 -or $Port -gt 65535) { throw "Port must be between 1 and 65535." }
$root = Split-Path -Parent $PSScriptRoot
$py = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $py)) {
    throw "Project Python environment missing: $py. Follow the setup steps in README.md."
}
$revision = & $py -c "import sys; sys.path.insert(0, sys.argv[1]); from orchestrator.dashboard.server import SOURCE_REVISION; print(SOURCE_REVISION)" $root
if ($LASTEXITCODE -ne 0) { throw "Could not load the dashboard. Check the Python error above." }
$mode = "live"
if ($DryRun) { $mode = "dry-run" }
elseif ($FakeBrain) { $mode = "fake-brain" }

# Reuse only this dashboard's current source and requested mode. Old console servers
# also expose /api/state, so that endpoint alone cannot identify a healthy dashboard.
$requestedPort = $Port
$foundPort = $false
for ($candidate = $requestedPort; $candidate -le [Math]::Min(65535, $requestedPort + 20); $candidate++) {
    $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, $candidate)
    try {
        $listener.Start()
        $Port = $candidate
        $foundPort = $true
    } catch {
        try {
            $health = Invoke-RestMethod "http://127.0.0.1:$candidate/api/health" -TimeoutSec 1
            if ($health.service -eq "vr4-dashboard" -and $health.revision -eq $revision -and $health.mode -eq $mode) {
                Write-Host "Dashboard already running: http://127.0.0.1:$candidate"
                if (-not $NoBrowser) { Start-Process "http://127.0.0.1:$candidate" }
                exit 0
            }
        } catch { }
        Write-Host "Port $candidate is occupied by another or older server; checking the next port."
    } finally { $listener.Stop() }
    if ($foundPort) { break }
}
if (-not $foundPort) { throw "No free dashboard port found starting at $requestedPort." }

$pyArgs = @("-m", "orchestrator.dashboard", "--port", $Port)
if ($DryRun) { $pyArgs += "--dry-run" }
if ($FakeBrain) { $pyArgs += "--fake-brain" }

$browserJob = $null
if (-not $NoBrowser) { $browserJob = Start-Job -ScriptBlock {
    param($p, $expectedRevision, $expectedMode)
    for ($attempt = 0; $attempt -lt 60; $attempt++) {
        try {
            $health = Invoke-RestMethod "http://127.0.0.1:$p/api/health" -TimeoutSec 1
            if ($health.service -eq "vr4-dashboard" -and $health.revision -eq $expectedRevision -and $health.mode -eq $expectedMode) {
                Start-Process "http://127.0.0.1:$p"
                return
            }
        } catch { }
        Start-Sleep -Milliseconds 500
    }
} -ArgumentList $Port, $revision, $mode }
Write-Host "Dashboard: http://127.0.0.1:$Port"
if ($DryRun) { Write-Host "Rehearsal mode: no robot." }
else { Write-Host "Connecting to the robot configured in .env. Wait for station online, enter a task and press Run." }
Push-Location $root
try {
    & $py @pyArgs
    $dashboardExit = $LASTEXITCODE
} finally {
    if ($browserJob) {
        Stop-Job -Job $browserJob -ErrorAction SilentlyContinue
        Remove-Job -Job $browserJob -Force -ErrorAction SilentlyContinue
    }
    Pop-Location
}
exit $dashboardExit
