# LocalCoach Setup Script for Windows 11
# Run: powershell -ExecutionPolicy Bypass -File setup.ps1

$ErrorActionPreference = "Stop"

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  LocalCoach Setup" -ForegroundColor Cyan
Write-Host "  Local Interview Practice Assistant" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Check Python version
Write-Host "[1/7] Checking Python..." -ForegroundColor Yellow
try {
    $pythonVersion = python --version 2>&1
    if ($pythonVersion -match "Python 3\.(1[2-9]|[2-9]\d)") {
        Write-Host "  OK: $pythonVersion" -ForegroundColor Green
    } else {
        Write-Host "  WARNING: $pythonVersion found. Python 3.12+ recommended." -ForegroundColor DarkYellow
        Write-Host "  Download from: https://www.python.org/downloads/" -ForegroundColor DarkYellow
    }
} catch {
    Write-Host "  ERROR: Python not found!" -ForegroundColor Red
    Write-Host "  Install Python 3.12+ from: https://www.python.org/downloads/" -ForegroundColor Red
    Write-Host "  Make sure to check 'Add Python to PATH' during install." -ForegroundColor Red
    exit 1
}

# Check NVIDIA driver
Write-Host ""
Write-Host "[2/7] Checking NVIDIA GPU..." -ForegroundColor Yellow
try {
    $nvidiaSmi = nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>&1
    if ($LASTEXITCODE -eq 0) {
        Write-Host "  OK: $nvidiaSmi" -ForegroundColor Green
    } else {
        throw "nvidia-smi failed"
    }
} catch {
    Write-Host "  WARNING: nvidia-smi not found or failed." -ForegroundColor DarkYellow
    Write-Host "  GPU acceleration won't be available." -ForegroundColor DarkYellow
    Write-Host "  Install NVIDIA drivers from: https://www.nvidia.com/drivers" -ForegroundColor DarkYellow
}

# Check/Install Ollama
Write-Host ""
Write-Host "[3/7] Checking Ollama..." -ForegroundColor Yellow
try {
    $ollamaVersion = ollama --version 2>&1
    Write-Host "  OK: $ollamaVersion" -ForegroundColor Green
} catch {
    Write-Host "  Ollama not found. Attempting to install..." -ForegroundColor DarkYellow
    try {
        Write-Host "  Downloading Ollama installer..." -ForegroundColor Yellow
        $ollamaUrl = "https://ollama.com/download/OllamaSetup.exe"
        $ollamaInstaller = "$env:TEMP\OllamaSetup.exe"
        Invoke-WebRequest -Uri $ollamaUrl -OutFile $ollamaInstaller -UseBasicParsing
        Write-Host "  Running installer (follow the prompts)..." -ForegroundColor Yellow
        Start-Process -FilePath $ollamaInstaller -Wait
        # Refresh PATH
        $env:PATH = [System.Environment]::GetEnvironmentVariable("PATH", "Machine") + ";" + [System.Environment]::GetEnvironmentVariable("PATH", "User")
        Write-Host "  Ollama installed. You may need to restart your terminal." -ForegroundColor Green
    } catch {
        Write-Host "  ERROR: Could not auto-install Ollama." -ForegroundColor Red
        Write-Host "  Please install manually from: https://ollama.com/download" -ForegroundColor Red
    }
}

# Install Python dependencies
Write-Host ""
Write-Host "[4/7] Installing Python dependencies..." -ForegroundColor Yellow
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) {
    Write-Host "  ERROR: Failed to install dependencies." -ForegroundColor Red
    exit 1
}
Write-Host "  OK: Dependencies installed." -ForegroundColor Green

# Pull Ollama models
Write-Host ""
Write-Host "[5/7] Pulling Ollama models (this may take a while)..." -ForegroundColor Yellow

$models = @("qwen3.5:4b", "gemma3:4b", "nomic-embed-text")
foreach ($model in $models) {
    Write-Host "  Pulling $model..." -ForegroundColor Yellow
    ollama pull $model
    if ($LASTEXITCODE -eq 0) {
        Write-Host "  OK: $model pulled." -ForegroundColor Green
    } else {
        Write-Host "  WARNING: Failed to pull $model. You can pull it later with: ollama pull $model" -ForegroundColor DarkYellow
    }
}

# Download Silero VAD model
Write-Host ""
Write-Host "[6/7] Downloading Silero VAD model..." -ForegroundColor Yellow
$vadDir = "$env:APPDATA\LocalCoach\models"
$vadPath = "$vadDir\silero_vad.onnx"
if (Test-Path $vadPath) {
    Write-Host "  OK: Silero VAD model already downloaded." -ForegroundColor Green
} else {
    New-Item -ItemType Directory -Path $vadDir -Force | Out-Null
    try {
        $vadUrl = "https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"
        Invoke-WebRequest -Uri $vadUrl -OutFile $vadPath -UseBasicParsing
        Write-Host "  OK: Silero VAD model downloaded." -ForegroundColor Green
    } catch {
        Write-Host "  WARNING: Could not download Silero VAD model." -ForegroundColor DarkYellow
        Write-Host "  It will be downloaded on first run." -ForegroundColor DarkYellow
    }
}

# Run doctor
Write-Host ""
Write-Host "[7/7] Running diagnostics..." -ForegroundColor Yellow
python -m localcoach doctor

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  Setup Complete!" -ForegroundColor Green
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "To start LocalCoach:" -ForegroundColor White
Write-Host "  python -m localcoach" -ForegroundColor Yellow
Write-Host ""
Write-Host "Other commands:" -ForegroundColor White
Write-Host "  python -m localcoach doctor     - Run diagnostics" -ForegroundColor Yellow
Write-Host "  python -m localcoach benchmark  - Benchmark STT backends" -ForegroundColor Yellow
Write-Host "  python -m localcoach latency    - Measure answer latency" -ForegroundColor Yellow
Write-Host ""
