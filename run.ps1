# One script for everyday work. Run it from the project folder:
#   .\run.ps1 setup          install, create data, train all models (first time)
#   .\run.ps1 start          open the API, dashboard and live data in new windows
#   .\run.ps1 test           run all checks
#   .\run.ps1 llm            connect a local LLM (needs Ollama), then test it
#   .\run.ps1 docker         run the app in Docker (add -Monitoring for Grafana)
#   .\run.ps1 docker-stop    stop it again, the data is kept
#   .\run.ps1 new-password   replace the database password with a new random one
param(
    [ValidateSet("setup", "start", "test", "llm", "docker", "docker-stop", "new-password")][string]$Task = "start",
    [string]$Model = "qwen3:4b-instruct",
    [switch]$Monitoring
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$Python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
$EnvFile = Join-Path $PSScriptRoot ".env"

function Run([string]$Program, [string[]]$Arguments) {
    & $Program @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Failed: $Program $Arguments" }
}

function New-Secret {
    $bytes = New-Object byte[] 24
    $generator = [Security.Cryptography.RandomNumberGenerator]::Create()
    $generator.GetBytes($bytes)
    -join ($bytes | ForEach-Object { $_.ToString("x2") })
}

function Get-Setting([string]$Name) {
    $line = Get-Content $EnvFile | Where-Object { $_ -match "^$Name=" } | Select-Object -Last 1
    if ($line) { return $line.Substring($Name.Length + 1).Trim() }
    return ""
}

function Set-Setting([string]$Name, [string]$Value) {
    $lines = @(Get-Content $EnvFile | Where-Object { $_ -notmatch "^$Name=" }) + "$Name=$Value"
    # Written without a byte order mark, so that Docker and Python can both read it.
    [IO.File]::WriteAllLines($EnvFile, [string[]]$lines)
}

function Start-Database {
    Run "docker" @("compose", "up", "-d", "--wait", "db")
}

function Update-EnvFile {
    if (-not (Test-Path $EnvFile)) { Copy-Item ".env.example" $EnvFile }
    foreach ($name in "DB_PASSWORD", "API_KEY", "GRAFANA_PASSWORD") {
        if ((Get-Setting $name) -in "", "change_me") { Set-Setting $name (New-Secret) }
    }
}

switch ($Task) {
    "setup" {
        Update-EnvFile
        if (-not (Test-Path $Python)) { Run "py" @("-3.13", "-m", "venv", ".venv") }
        Run $Python @("-m", "pip", "install", "-r", "requirements-dev.txt")
        Start-Database
        Run $Python @("-m", "src.simulator.generate")
        Run $Python @("-m", "src.db.load_data")
        Run $Python @("-m", "src.pipeline.train_all")
        Run $Python @("-m", "src.assistant.search")
        Write-Host "`nReady. Next: .\run.ps1 start" -ForegroundColor Green
    }
    "start" {
        Start-Database
        $commands = @(
            "-m uvicorn src.api.main:app --port 8000",
            "-m streamlit run src/dashboard/app.py",
            "-m src.pipeline.stream --interval 3"
        )
        foreach ($command in $commands) {
            Start-Process powershell -WorkingDirectory $PSScriptRoot `
                -ArgumentList "-NoExit", "-Command", "& '$Python' $command"
        }
        Write-Host "Dashboard: http://localhost:8501   API: http://127.0.0.1:8000/docs"
        Write-Host "Close the three new windows to stop."
    }
    "test" {
        Start-Database
        Run $Python @("-m", "ruff", "check", ".")
        Run $Python @("-m", "pytest", "-q")
    }
    "llm" {
        if (-not (Get-Command ollama -ErrorAction SilentlyContinue)) {
            throw "Ollama was not found. Install it from https://ollama.com and open a new terminal."
        }
        Run "ollama" @("pull", $Model)
        # A copy with a longer memory, so the rules are not cut off by long tool results.
        $file = Join-Path $env:TEMP "noc-modelfile"
        [IO.File]::WriteAllLines($file, [string[]]@("FROM $Model", "PARAMETER num_ctx 8192"))
        Run "ollama" @("create", "noc-llm", "-f", $file)
        Set-Setting "LLM_BASE_URL" "http://127.0.0.1:11434/v1"
        Set-Setting "LLM_MODEL" "noc-llm"
        Start-Database
        Run $Python @("-m", "src.assistant.evaluate")
        Write-Host "`nClose the old project windows, then run .\run.ps1 start" -ForegroundColor Green
    }
    "docker" {
        Update-EnvFile
        $busy = Get-NetTCPConnection -State Listen -LocalPort 8000, 8501 -ErrorAction SilentlyContinue |
            Where-Object { (Get-Process -Id $_.OwningProcess).ProcessName -like "python*" }
        if ($busy) { throw "Close the three project windows first. They use the same ports." }
        if (-not (Test-Path "models/noc_models.joblib")) { throw "Run .\run.ps1 setup first." }
        # Build before starting anything, so that both do not need memory at the same time.
        Run "docker" @("compose", "--profile", "app", "build", "api")
        Start-Database
        $profiles = @("--profile", "app")
        if ($Monitoring) { $profiles += @("--profile", "monitoring") }
        Run "docker" (@("compose") + $profiles + @("up", "-d"))
        Write-Host "`nDashboard:  http://localhost:8501"
        Write-Host "3D map:     http://127.0.0.1:8000/map/"
        if ($Monitoring) {
            Write-Host "Grafana:    http://localhost:3000  (user admin, GRAFANA_PASSWORD from .env)"
            Write-Host "Prometheus: http://localhost:9090"
        }
        Write-Host "Memory use: docker stats --no-stream"
    }
    "docker-stop" {
        Run "docker" @("compose", "--profile", "app", "--profile", "monitoring", "stop")
    }
    "new-password" {
        Start-Database
        $user = Get-Setting "DB_USER"
        $database = Get-Setting "DB_NAME"
        $new = New-Secret
        Run "docker" @("exec", "noc-db", "psql", "-q", "-U", $user, "-d", $database,
                       "-c", "ALTER USER $user PASSWORD '$new'")
        Set-Setting "DB_PASSWORD" $new
        Write-Host "The database has a new random password, saved in .env." -ForegroundColor Green
    }
}
