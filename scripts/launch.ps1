param([switch]$CheckOnly, [switch]$FunctionsOnly)

# Starts the ScanBIM point cloud lab (Studio, port 8766) and the Evaluation Monitor (port 8770).
# The agent itself is OpenAI Codex, connected through the ScanBIM MCP server (scanbim/mcp_server.py);
# Codex is started separately (see README, section "Codex").

$ErrorActionPreference = 'Stop'
$OutputEncoding = [Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = $OutputEncoding
$projectRoot = Split-Path -Parent $PSScriptRoot
$runtimeRoot = Join-Path $projectRoot 'data\runtime'
$logRoot = Join-Path $projectRoot 'data\logs'
$studioUrl = 'http://127.0.0.1:8766'
$studioArgs = '-m uvicorn scanbim.app:app --host 127.0.0.1 --port 8766 --timeout-graceful-shutdown 3'

function Get-Sha256([string]$File) {
    $algorithm = [Security.Cryptography.SHA256]::Create()
    $stream = [IO.File]::OpenRead($File)
    try { return ([BitConverter]::ToString($algorithm.ComputeHash($stream))).Replace('-', '') }
    finally { $stream.Dispose(); $algorithm.Dispose() }
}

function Protect-LogText([string]$Text) {
    return [regex]::Replace($Text, 'sk-[A-Za-z0-9_-]{12,}', '[removed]')
}

function Write-Status([string]$Message) {
    $line = ('[{0:HH:mm:ss}] {1}' -f (Get-Date), (Protect-LogText $Message))
    Write-Host $line
    if ($script:bootLog) { Add-Content -LiteralPath $script:bootLog -Value $line -Encoding UTF8 }
}

function Invoke-Logged([string]$File, [string[]]$Arguments, [string]$Label) {
    Write-Status $Label
    $savedPreference = $ErrorActionPreference
    try {
        # Windows PowerShell represents native stderr as ErrorRecord, including pip warnings.
        $ErrorActionPreference = 'Continue'
        & $File @Arguments 2>&1 | ForEach-Object {
            $raw = if ($_ -is [Management.Automation.ErrorRecord]) { $_.Exception.Message } else { $_.ToString() }
            if (-not [string]::IsNullOrWhiteSpace($raw)) {
                $line = Protect-LogText $raw
                Write-Host $line
                Add-Content -LiteralPath $script:bootLog -Value $line -Encoding UTF8
            }
        }
        $exitCode = $LASTEXITCODE
    } finally { $ErrorActionPreference = $savedPreference }
    if ($exitCode -ne 0) { throw "$Label failed (exit code $exitCode). Details: $script:bootLog" }
}

function Test-Http([string]$Url, [int[]]$AcceptedStatus = @(200)) {
    try {
        $response = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 2
        return $AcceptedStatus -contains [int]$response.StatusCode
    } catch {
        # Windows PowerShell throws on non-2xx answers; they are still HTTP responses.
        if ($null -ne $_.Exception.Response) {
            return $AcceptedStatus -contains [int]$_.Exception.Response.StatusCode
        }
        return $false
    }
}

function Wait-Service([string]$Url, $Process, [int]$Seconds) {
    $timer = [Diagnostics.Stopwatch]::StartNew()
    while ($timer.Elapsed.TotalSeconds -lt $Seconds) {
        if ($Process.HasExited) { return $false }
        if (Test-Http $Url) { return $true }
        Start-Sleep -Milliseconds 500
    }
    return $false
}

function Test-QuietCommand([string]$File, [string[]]$Arguments) {
    $savedPreference = $ErrorActionPreference
    try {
        $ErrorActionPreference = 'Continue'
        & $File @Arguments 2>$null | Out-Null
        return $LASTEXITCODE -eq 0
    } finally { $ErrorActionPreference = $savedPreference }
}

function Ensure-Docker {
    $docker = Get-Command docker.exe -ErrorAction SilentlyContinue
    if (-not $docker) { throw 'Install Docker Desktop with Linux containers, then run the same Start.bat again.' }
    $desktop = Join-Path $env:ProgramFiles 'Docker\Docker\Docker Desktop.exe'
    if (-not (Get-Process -Name 'Docker Desktop' -ErrorAction SilentlyContinue) -and (Test-Path -LiteralPath $desktop)) {
        Write-Status 'Starting Docker Desktop ...'
        Start-Process -FilePath $desktop -WindowStyle Hidden
    }
    $timer = [Diagnostics.Stopwatch]::StartNew()
    do {
        if (Test-QuietCommand $docker.Source @('info','--format','{{.ServerVersion}}')) { break }
        if ($timer.Elapsed.TotalSeconds -gt 90) { throw 'Docker is not ready. Start Docker Desktop with Linux containers and run Start.bat again.' }
        Start-Sleep -Seconds 2
    } while ($true)
    if (-not (Test-QuietCommand $docker.Source @('image','inspect','scanbim-experiment:pi-v3'))) {
        Invoke-Logged $docker.Source @('build','--tag','scanbim-experiment:pi-v3',(Join-Path $projectRoot 'sandbox')) 'Setting up Docker analysis environment'
    }
}

if ($FunctionsOnly) { return }
Set-Location -LiteralPath $projectRoot
New-Item -ItemType Directory -Path (Join-Path $logRoot 'studio') -Force | Out-Null
New-Item -ItemType Directory -Path $runtimeRoot -Force | Out-Null
$script:bootLog = Join-Path (Join-Path $logRoot 'studio') ('start-' + (Get-Date -Format 'yyyyMMdd-HHmmss') + '.log')
$lock = $null
$studio = $null
$monitor = $null
$python = Join-Path $projectRoot '.venv\Scripts\python.exe'
try {
    try {
        $lock = [IO.File]::Open((Join-Path $runtimeRoot 'start.lock'), [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None)
    } catch [IO.IOException] {
        Write-Status 'ScanBIM start is already running. No second installation or session will be started.'
        if (-not $CheckOnly) { Start-Process $studioUrl }
        exit 0
    }
    Write-Status 'ScanBIM Studio: point cloud lab for the Codex agent (MCP).'
    if ($CheckOnly) {
        Write-Status "Python environment present: $(Test-Path -LiteralPath $python)"
        Write-Status "Codex CLI on PATH: $([bool](Get-Command codex -ErrorAction SilentlyContinue))"
        Write-Status "Docker CLI present: $([bool](Get-Command docker.exe -ErrorAction SilentlyContinue))"
        Write-Status "Log folder: $logRoot"
        exit 0
    }
    if (Test-Http ($studioUrl + '/api/config')) {
        throw 'Port 8766 is already in use. Close old ScanBIM windows first, then use only this Start.bat.'
    }
    if (-not (Test-Path -LiteralPath $python)) {
        if (-not (Get-Command py.exe -ErrorAction SilentlyContinue)) { throw 'Install Python 3.12 with the Python Launcher.' }
        Invoke-Logged 'py.exe' @('-3.12','-m','venv',(Join-Path $projectRoot '.venv')) 'Setting up Python environment'
    }
    $requirements = Join-Path $projectRoot 'requirements.txt'
    $requirementsHash = Get-Sha256 $requirements
    $pythonMarker = Join-Path $projectRoot '.venv\.requirements.sha256'
    if (-not (Test-Path -LiteralPath $pythonMarker) -or (Get-Content -LiteralPath $pythonMarker -Raw).Trim() -ne $requirementsHash) {
        Invoke-Logged $python @('-m','pip','install','-r',$requirements) 'Installing Python dependencies'
        Set-Content -LiteralPath $pythonMarker -Value $requirementsHash -Encoding ASCII
    }
    Ensure-Docker
    $studioOut = Join-Path $logRoot 'studio.out.log'
    $studioErr = Join-Path $logRoot 'studio.err.log'
    Write-Status 'Starting point cloud lab ...'
    $studio = Start-Process -FilePath $python -ArgumentList $studioArgs -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput $studioOut -RedirectStandardError $studioErr
    if (-not (Wait-Service ($studioUrl + '/api/config') $studio 90)) { throw "Lab start failed. Details: $studioErr" }
    # Independent evaluation monitor: separate low-priority process, read-only; a failure never stops the lab.
    $monitorOut = Join-Path $logRoot 'monitor.out.log'
    $monitorErr = Join-Path $logRoot 'monitor.err.log'
    try {
        if (Get-NetTCPConnection -State Listen -LocalPort 8770 -ErrorAction SilentlyContinue) {
            throw 'port 8770 is already in use (an Evaluation Monitor from an earlier start is still running; close it or reuse it)'
        }
        $monitor = Start-Process -FilePath $python -ArgumentList '-m scanbim.monitor --no-browser --port 8770' -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput $monitorOut -RedirectStandardError $monitorErr
        Write-Status 'Evaluation Monitor: http://127.0.0.1:8770 (separate process)'
    } catch { Write-Status ('Evaluation Monitor not started: ' + $_.Exception.Message) }
    Write-Status "Ready. Lab: $studioUrl | Logs: $logRoot"
    Write-Status "Agent: start Codex with the ScanBIM MCP server (README, section Codex) and paste the task from 'Start investigation'."
    Write-Status 'Keep this window open. Ctrl+C stops the lab.'
    Start-Process $studioUrl
    $studioRestarts = 0
    while ($true) {
        Start-Sleep -Seconds 1
        if ($studio.HasExited) {
            # An unexpected exit (e.g. a native crash in a geometry library) must not end a running batch: restart the
            # lab; scenes are restored from disk and Batch.bat reconnects and resumes its runs on its own.
            $studioRestarts += 1
            if ($studioRestarts -gt 20) { throw "Point cloud lab exited 20 times. Details: $studioErr" }
            $stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
            Write-Status ("Point cloud lab exited (code {0}); restart {1}/20. Previous log kept as studio.err.{2}.log" -f $studio.ExitCode, $studioRestarts, $stamp)
            if (Test-Path -LiteralPath $studioErr) { Copy-Item -LiteralPath $studioErr -Destination (Join-Path $logRoot "studio.err.$stamp.log") -ErrorAction SilentlyContinue }
            $studio = Start-Process -FilePath $python -ArgumentList $studioArgs -WorkingDirectory $projectRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput $studioOut -RedirectStandardError $studioErr
            if (-not (Wait-Service ($studioUrl + '/api/config') $studio 90)) { throw "Lab restart failed. Details: $studioErr" }
            Write-Status 'Point cloud lab is running again.'
        }
    }
} catch {
    Write-Status ('ERROR: ' + $_.Exception.Message)
    Write-Status 'After fixing the problem, run the same Start.bat again. Do not open other starters in parallel.'
    exit 1
} finally {
    foreach ($process in @($studio,$monitor)) {
        if ($process -and -not $process.HasExited) { Stop-Process -InputObject $process -ErrorAction SilentlyContinue }
    }
    if ($lock) { $lock.Dispose() }
}
