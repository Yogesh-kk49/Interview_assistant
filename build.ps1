# LocalCoach PyInstaller Build Script for Windows
# Run: powershell -ExecutionPolicy Bypass -File build.ps1

$ErrorActionPreference = "Stop"

Write-Host "========================================" -ForegroundColor Cyan
Write-Host "  LocalCoach PyInstaller Build" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

# Check PyInstaller
try {
    python -m PyInstaller --version
} catch {
    Write-Host "Installing PyInstaller..." -ForegroundColor Yellow
    python -m pip install pyinstaller
}

# Build
Write-Host "Building LocalCoach..." -ForegroundColor Yellow

python -m PyInstaller `
    --name "LocalCoach" `
    --noconfirm `
    --clean `
    --windowed `
    --add-data "localcoach;localcoach" `
    --hidden-import "PySide6.QtWidgets" `
    --hidden-import "PySide6.QtCore" `
    --hidden-import "PySide6.QtGui" `
    --hidden-import "faster_whisper" `
    --hidden-import "onnxruntime" `
    --hidden-import "httpx" `
    --hidden-import "dotenv" `
    --hidden-import "pymupdf" `
    --hidden-import "docx" `
    --hidden-import "yaml" `
    --hidden-import "scipy.signal" `
    --hidden-import "numpy" `
    --collect-all "PySide6" `
    --collect-all "faster_whisper" `
    --collect-all "onnxruntime" `
    localcoach/__main__.py

if ($LASTEXITCODE -eq 0) {
    Write-Host ""
    Write-Host "========================================" -ForegroundColor Green
    Write-Host "  Build Successful!" -ForegroundColor Green
    Write-Host "========================================" -ForegroundColor Green
    Write-Host ""
    Write-Host "Output: dist\LocalCoach\" -ForegroundColor Yellow
    Write-Host "Run:    dist\LocalCoach\LocalCoach.exe" -ForegroundColor Yellow
} else {
    Write-Host ""
    Write-Host "Build failed!" -ForegroundColor Red
    exit 1
}
