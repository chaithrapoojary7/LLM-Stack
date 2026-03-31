@echo off
echo ============================================
echo   LLM Multi-Doc Assistant — Startup
echo ============================================

REM Check Docker is running
docker info >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Docker is not running. Please start Docker Desktop first.
    exit /b 1
)

REM Copy .env if not exists
if not exist .env (
    echo [INFO] Creating .env from .env.example
    copy .env.example .env
)

echo [1/3] Building and starting containers...
docker-compose up -d --build

echo [2/3] Waiting for Ollama to be ready...
:wait_ollama
docker exec ollama curl -sf http://localhost:11434/api/tags >nul 2>&1
if errorlevel 1 (
    timeout /t 3 /nobreak >nul
    goto wait_ollama
)

echo [3/3] Pulling Mistral model (first time only, ~4GB)...
docker exec ollama ollama pull mistral

echo.
echo ============================================
echo   App is ready!
echo   Frontend : http://localhost:3000
echo   Backend  : http://localhost:8000
echo   API Docs : http://localhost:8000/docs
echo   Health   : http://localhost:8000/health
echo ============================================
