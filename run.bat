@echo off
REM ============================================================
REM Argus Surveillance Operations Center - Self-Healing Launcher
REM ============================================================

setlocal
set "ARGUS_ROOT=%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
cd /d "%ARGUS_ROOT%"
setlocal enabledelayedexpansion

REM Unblock extracted ZIP scripts (via env var so paths with apostrophes/spaces work)
REM and offer to enable PowerShell scripts if restricted.
where powershell >nul 2>&1
if !ERRORLEVEL! EQU 0 (
    powershell -NoProfile -Command "Get-ChildItem -LiteralPath $env:ARGUS_ROOT -Filter '*.ps1' -ErrorAction SilentlyContinue | Unblock-File -ErrorAction SilentlyContinue; $sd = Join-Path $env:ARGUS_ROOT 'scripts'; if (Test-Path -LiteralPath $sd) { Get-ChildItem -LiteralPath $sd -Filter '*.ps1' -ErrorAction SilentlyContinue | Unblock-File -ErrorAction SilentlyContinue }" >nul 2>&1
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

REM 1. Locate a working Python 3.10-3.12 interpreter (.venv first, then py/standard dirs/PATH).
REM    3.10-3.12 is preferred for reliable CUDA PyTorch, onnxruntime-gpu, and faiss-cpu binary wheels.
set "PYTHON_CMD="
set "FALLBACK_PYTHON="
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -c "import sys, venv, ensurepip; raise SystemExit(0 if ((3, 10) <= sys.version_info < (3, 13) and 'WindowsApps' not in sys.executable) else 2)" >nul 2>&1
    if !ERRORLEVEL! EQU 0 set "PYTHON_CMD=.venv\Scripts\python.exe"
)

if not defined PYTHON_CMD (
    where py >nul 2>&1
    if !ERRORLEVEL! EQU 0 (
        for %%V in (-3.12 -3.11 -3.10) do (
            if not defined PYTHON_CMD (
                for /f "usebackq delims=" %%E in (`py %%V -c "import sys, venv, ensurepip; print(sys.executable) if ((3, 10) <= sys.version_info < (3, 13) and 'WindowsApps' not in sys.executable) else sys.exit(2)" 2^>nul`) do (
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
        "%ProgramFiles%\Python310\python.exe"
        "C:\Python312\python.exe"
        "C:\Python311\python.exe"
        "C:\Python310\python.exe"
        "python"
    ) do (
        if not defined PYTHON_CMD (
            if exist "%%~P" (
                "%%~P" -c "import sys, venv, ensurepip; raise SystemExit(0 if ((3, 10) <= sys.version_info < (3, 13) and 'WindowsApps' not in sys.executable) else 2)" >nul 2>&1
                if !ERRORLEVEL! EQU 0 set "PYTHON_CMD=%%~P"
            ) else if /I "%%~P"=="python" (
                python -c "import sys, venv, ensurepip; raise SystemExit(0 if ((3, 10) <= sys.version_info < (3, 13) and 'WindowsApps' not in sys.executable) else 2)" >nul 2>&1
                if !ERRORLEVEL! EQU 0 set "PYTHON_CMD=python"
                if not defined PYTHON_CMD (
                    python -c "import sys, venv, ensurepip; raise SystemExit(0 if (sys.version_info >= (3, 10) and 'WindowsApps' not in sys.executable) else 2)" >nul 2>&1
                    if !ERRORLEVEL! EQU 0 set "FALLBACK_PYTHON=python"
                )
            )
        )
    )
)

REM Capture any newer Python 3.13+ via py launcher as a last-resort fallback if winget fails.
if not defined PYTHON_CMD if not defined FALLBACK_PYTHON (
    where py >nul 2>&1
    if !ERRORLEVEL! EQU 0 (
        for /f "usebackq delims=" %%E in (`py -3 -c "import sys, venv, ensurepip; print(sys.executable) if (sys.version_info >= (3, 10) and 'WindowsApps' not in sys.executable) else sys.exit(2)" 2^>nul`) do (
            if exist "%%E" set "FALLBACK_PYTHON=%%E"
        )
    )
)

REM 2. If Python 3.10-3.12 is missing, attempt automatic Python 3.12 install via winget
if not defined PYTHON_CMD (
    where winget >nul 2>&1
    if !ERRORLEVEL! EQU 0 (
        echo [ARGUS] Installing Python 3.12 ^(recommended for ML/CUDA wheels^) via winget...
        winget install --id Python.Python.3.12 -e --silent --accept-package-agreements --accept-source-agreements
        if !ERRORLEVEL! EQU 0 (
            for %%P in (
                "%LocalAppData%\Programs\Python\Python312\python.exe"
                "%ProgramFiles%\Python312\python.exe"
                "C:\Python312\python.exe"
            ) do (
                if not defined PYTHON_CMD if exist "%%~P" set "PYTHON_CMD=%%~P"
            )
            if not defined PYTHON_CMD (
                where py >nul 2>&1
                if !ERRORLEVEL! EQU 0 (
                    for /f "usebackq delims=" %%E in (`py -3.12 -c "import sys; print(sys.executable)" 2^>nul`) do (
                        if exist "%%E" set "PYTHON_CMD=%%E"
                    )
                )
            )
        ) else (
            echo [WARNING] Automatic Python 3.12 installation via winget did not succeed.
        )
    )
)

if not defined PYTHON_CMD if defined FALLBACK_PYTHON (
    echo [WARNING] Using fallback Python 3.13+ ^(!FALLBACK_PYTHON!^). Some CUDA/ML wheels may require Python 3.10-3.12.
    set "PYTHON_CMD=!FALLBACK_PYTHON!"
)

if not defined PYTHON_CMD (
    echo [CRITICAL] Python 3.10-3.12 could not be found or installed automatically.
    echo Please install Python 3.12 from https://www.python.org/downloads/ ^(check 'Add python.exe to PATH'^).
    if not defined ARGUS_NO_PAUSE pause
    exit /b 1
)

REM 3. Ensure .venv exists cleanly before running bootstrapper
if not exist ".venv\Scripts\python.exe" (
    echo [ARGUS] Creating virtual environment ^(.venv^)...
    "!PYTHON_CMD!" -m venv ".venv"
    if !ERRORLEVEL! EQU 0 if exist ".venv\Scripts\python.exe" (
        set "PYTHON_CMD=.venv\Scripts\python.exe"
    ) else (
        echo [WARNING] Could not create .venv cleanly; bootstrapper will retry.
    )
)

REM 4. Execute self-healing bootstrapper (verifies packages, installs CUDA/CPU builds, caches models, launches Argus)
"!PYTHON_CMD!" scripts\bootstrap.py %*
set "EXIT_CODE=!ERRORLEVEL!"

if !EXIT_CODE! NEQ 0 (
    echo.
    echo [ARGUS] Process exited with code !EXIT_CODE!.
    if not defined ARGUS_NO_PAUSE pause
)
exit /b !EXIT_CODE!
