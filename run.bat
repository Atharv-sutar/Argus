@echo off
REM ============================================================
REM Argus Surveillance Operations Center - Self-Healing Launcher
REM ============================================================

setlocal enabledelayedexpansion
cd /d "%~dp0"

REM Unblock extracted ZIP scripts and offer to enable PowerShell scripts if restricted
where powershell >nul 2>&1
if !ERRORLEVEL! EQU 0 (
    powershell -NoProfile -Command "Get-ChildItem -Path '%~dp0' -Filter '*.ps1' -ErrorAction SilentlyContinue | Unblock-File -ErrorAction SilentlyContinue" >nul 2>&1
    for /f "usebackq delims=" %%P in (`powershell -NoProfile -Command "try { Get-ExecutionPolicy -Scope CurrentUser } catch { 'Unknown' }" 2^>nul`) do set "PS_USER_POLICY=%%P"
    for /f "usebackq delims=" %%M in (`powershell -NoProfile -Command "try { Get-ExecutionPolicy } catch { 'Unknown' }" 2^>nul`) do set "PS_EFF_POLICY=%%M"
    if /I "!PS_EFF_POLICY!"=="Restricted" (
        if not defined ARGUS_NO_PAUSE if not defined ARGUS_NON_INTERACTIVE (
            echo [ARGUS] PowerShell scripts are currently Restricted on this PC ^(CurrentUser=!PS_USER_POLICY!^).
            choice /C YN /M "[ARGUS] Enable RemoteSigned for your user so .\run.ps1 and .venv activation also work directly"
            if !ERRORLEVEL! EQU 1 (
                powershell -NoProfile -Command "Set-ExecutionPolicy RemoteSigned -Scope CurrentUser -Force" >nul 2>&1
            )
        )
    )
)

REM 1. Locate a working Python 3.10+ interpreter (.venv first, then py/PATH/standard dirs)
set "PYTHON_CMD="
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import sys, venv; raise SystemExit(0 if sys.version_info >= (3, 10) else 2)" >nul 2>&1
    if !ERRORLEVEL! EQU 0 set "PYTHON_CMD=.venv\Scripts\python.exe"
)

if not defined PYTHON_CMD (
    where py >nul 2>&1
    if !ERRORLEVEL! EQU 0 (
        for %%V in (-3.12 -3.11 -3.10 -3) do (
            if not defined PYTHON_CMD (
                for /f "usebackq delims=" %%E in (`py %%V -c "import sys, venv; print(sys.executable) if sys.version_info >= (3, 10) else sys.exit(2)" 2^>nul`) do (
                    if exist "%%E" set "PYTHON_CMD=%%E"
                )
            )
        )
    )
)

if not defined PYTHON_CMD (
    for %%P in (
        "%LocalAppData%\Programs\Python\Python312\python.exe"
        "%LocalAppData%\Programs\Python\Python311\python.exe"
        "%LocalAppData%\Programs\Python\Python310\python.exe"
        "%ProgramFiles%\Python312\python.exe"
        "%ProgramFiles%\Python311\python.exe"
        "python"
    ) do (
        if not defined PYTHON_CMD (
            %%~P -c "import sys, venv, os; raise SystemExit(0 if (sys.version_info >= (3, 10) and 'WindowsApps' not in sys.executable) else 2)" >nul 2>&1
            if !ERRORLEVEL! EQU 0 set "PYTHON_CMD=%%~P"
        )
    )
)

REM 2. If Python is missing, attempt automatic installation via winget
if not defined PYTHON_CMD (
    echo [ARGUS] Python 3.10+ was not found on this device.
    where winget >nul 2>&1
    if !ERRORLEVEL! NEQ 0 (
        echo [CRITICAL] Python 3.10+ and winget were not found.
        echo Please install Python 3.11 or 3.12 from https://www.python.org/downloads/
        if not defined ARGUS_NO_PAUSE pause
        exit /b 1
    )
    echo [ARGUS] Installing Python 3.12 via Windows Package Manager ^(winget^)...
    winget install Python.Python.3.12 --silent --accept-package-agreements --accept-source-agreements
    if !ERRORLEVEL! NEQ 0 (
        echo [CRITICAL] Automatic Python installation failed.
        echo Please manually install Python 3.11 or 3.12 from https://www.python.org/downloads/
        if not defined ARGUS_NO_PAUSE pause
        exit /b 1
    )
    if exist "%LocalAppData%\Programs\Python\Python312\python.exe" (
        set "PYTHON_CMD=%LocalAppData%\Programs\Python\Python312\python.exe"
    ) else (
        set "PYTHON_CMD=python"
    )
)

REM 3. Ensure .venv exists cleanly before running bootstrapper
if not exist ".venv\Scripts\python.exe" (
    echo [ARGUS] Creating virtual environment ^(.venv^)...
    "%PYTHON_CMD%" -m venv ".venv"
    if exist ".venv\Scripts\python.exe" set "PYTHON_CMD=.venv\Scripts\python.exe"
)

REM 4. Execute self-healing bootstrapper (verifies packages, installs CUDA/CPU builds, launches Argus)
"%PYTHON_CMD%" scripts\bootstrap.py %*
set "EXIT_CODE=%ERRORLEVEL%"

if !EXIT_CODE! NEQ 0 (
    echo.
    echo [ARGUS] Process exited with code !EXIT_CODE!.
    if not defined ARGUS_NO_PAUSE pause
)
exit /b !EXIT_CODE!
