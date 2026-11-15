# Start the local FastAPI backend and the React frontend in one session.
[CmdletBinding()]
param()

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$python = @(
    (Join-Path $root ".venv\Scripts\python.exe")
    (Join-Path $root "ai-engine\.venv\Scripts\python.exe")
) | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf } | Select-Object -First 1
if (-not $python) {
    throw "BioTrace needs a .venv with the AI engine dependencies. See the Windows setup in README.md."
}

$npm = Get-Command npm.cmd -CommandType Application -ErrorAction SilentlyContinue
if (-not $npm) {
    throw "BioTrace needs Node.js and npm on PATH to run the React frontend."
}

# Use a separate loopback port so an existing backend can stay running.
$listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 0)
try {
    $listener.Start()
    $port = $listener.LocalEndpoint.Port
} finally {
    $listener.Stop()
}

$apiUrl = "http://127.0.0.1:$port"
$clientExitCode = 0
$previousWorkerThreads = $env:BIOTRACE_WORKER_THREADS
try {
    if (-not $previousWorkerThreads) {
        $env:BIOTRACE_WORKER_THREADS = "1"
    }
    $backend = Start-Process -FilePath $python -WorkingDirectory $root -NoNewWindow -PassThru -ArgumentList @(
        "-m", "uvicorn", "biotrace.main:create_app", "--factory", "--app-dir", "ai-engine/src",
        "--host", "127.0.0.1", "--port", "$port"
    )
} finally {
    $env:BIOTRACE_WORKER_THREADS = $previousWorkerThreads
}

$previousApiTarget = $env:VITE_API_TARGET
try {
    Write-Host "Waiting for BioTrace backend at $apiUrl"
    $deadline = [System.Diagnostics.Stopwatch]::StartNew()
    $ready = $false
    while ($deadline.Elapsed.TotalSeconds -lt 90) {
        if ($backend.HasExited) {
            throw "BioTrace backend exited before it became ready (exit code $($backend.ExitCode))."
        }
        try {
            $health = Invoke-RestMethod -Uri "$apiUrl/api/v1/health" -TimeoutSec 2
            $ready = $health.status -eq "healthy"
        } catch {
            # Uvicorn may still be importing the application.
        }
        if ($ready) { break }
        Start-Sleep -Milliseconds 500
    }
    if (-not $ready) {
        throw "Timed out waiting for the BioTrace backend."
    }

    $env:VITE_API_TARGET = $apiUrl
    Push-Location (Join-Path $root "frontend")
    try {
        if (-not (Test-Path -LiteralPath "node_modules" -PathType Container)) {
            Write-Host "Installing frontend dependencies..."
            & $npm.Source install --include=dev
        }
        & $npm.Source run dev -- --open
        $clientExitCode = $LASTEXITCODE
    } finally {
        Pop-Location
    }
} finally {
    $env:VITE_API_TARGET = $previousApiTarget
    if ($null -ne $backend -and -not $backend.HasExited) {
        # The Windows virtual environment executable can spawn a child Python process.
        & taskkill.exe /PID $backend.Id /T /F | Out-Null
    }
    if ($null -ne $backend) {
        $backend.Dispose()
    }
}
exit $clientExitCode
