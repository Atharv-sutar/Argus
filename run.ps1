# ============================================================
# Argus Surveillance Operations Center - Fail-Proof PS Launcher
# ============================================================
# NOTE FOR FRESH WINDOWS MACHINES:
# If Windows blocks running this file before it starts (ExecutionPolicy = Restricted),
# run either:
#   .\run.bat
# or once in PowerShell:
#   powershell -ExecutionPolicy Bypass -File .\run.ps1
# ============================================================

$ErrorActionPreference = "Continue"
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

function Wait-IfInteractiveOnError {
    param([int]$ExitCode = 1)
    if ($ExitCode -ne 0 -and -not $env:ARGUS_NO_PAUSE -and -not [Console]::IsInputRedirected) {
        try {
            Write-Host ""
            Read-Host "Press Enter to exit" | Out-Null
        } catch {}
    }
}

function Unblock-RepoScripts {
    param([string]$RootDir)
    try {
        Get-ChildItem -LiteralPath $RootDir -Filter "*.ps1" -ErrorAction SilentlyContinue | Unblock-File -ErrorAction SilentlyContinue
        $scriptsDir = Join-Path $RootDir "scripts"
        if (Test-Path -LiteralPath $scriptsDir) {
            Get-ChildItem -LiteralPath $scriptsDir -Filter "*.ps1" -ErrorAction SilentlyContinue | Unblock-File -ErrorAction SilentlyContinue
        }
        $venvScripts = Join-Path $RootDir ".venv\Scripts"
        if (Test-Path -LiteralPath $venvScripts) {
            Get-ChildItem -LiteralPath $venvScripts -Filter "*.ps1" -ErrorAction SilentlyContinue | Unblock-File -ErrorAction SilentlyContinue
        }
    } catch {}
}

function Ensure-PowerShellScriptPolicy {
    try {
        $userPolicy = Get-ExecutionPolicy -Scope CurrentUser -ErrorAction SilentlyContinue
        $machinePolicy = Get-ExecutionPolicy -Scope LocalMachine -ErrorAction SilentlyContinue
        $effectivePolicy = Get-ExecutionPolicy -ErrorAction SilentlyContinue

        $persistentBlocked = ($userPolicy -in @("Restricted", "AllSigned")) -or (
            $userPolicy -eq "Undefined" -and $machinePolicy -in @("Restricted", "AllSigned", "Undefined")
        )

        if ($persistentBlocked -and -not [Console]::IsInputRedirected -and -not $env:ARGUS_NON_INTERACTIVE) {
            Write-Host "[ARGUS] PowerShell script execution appears restricted on this user/device" -ForegroundColor Yellow
            Write-Host "        (Effective=$effectivePolicy, CurrentUser=$userPolicy, LocalMachine=$machinePolicy)." -ForegroundColor DarkYellow
            $answer = Read-Host "[ARGUS] Turn on 'RemoteSigned' for CurrentUser so run.ps1 and .venv activation work directly? [Y/n]"
            if ([string]::IsNullOrWhiteSpace($answer) -or $answer.Trim().ToLower().StartsWith("y")) {
                try {
                    Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser -Force -ErrorAction Stop
                    Write-Host "[ARGUS] PowerShell script execution enabled (CurrentUser = RemoteSigned)." -ForegroundColor Green
                } catch {
                    Write-Host "[WARNING] Could not update CurrentUser ExecutionPolicy ($($_.Exception.Message))." -ForegroundColor Yellow
                    Write-Host "          Using process-level bypass for this launch instead." -ForegroundColor Yellow
                }
            } else {
                Write-Host "[ARGUS] Skipping permanent policy change; using process-level bypass for this session." -ForegroundColor Cyan
            }
        }

        # Ensure current process can always dot-source .venv\Scripts\Activate.ps1
        Set-ExecutionPolicy -ExecutionPolicy Bypass -Scope Process -Force -ErrorAction SilentlyContinue
    } catch {}
}

function Test-WorkingPython {
    param(
        [string]$ExePath,
        [switch]$AllowNewer
    )
    if (-not $ExePath) { return $false }
    if (-not (Test-Path -LiteralPath $ExePath -PathType Leaf)) { return $false }
    if ($ExePath -match '[\\/]Microsoft[\\/]WindowsApps[\\/]') { return $false }
    $verCheck = if ($AllowNewer) { "sys.version_info >= (3, 10)" } else { "(3, 10) <= sys.version_info < (3, 13)" }
    try {
        & $ExePath -c "import sys, venv, ensurepip; raise SystemExit(0 if $verCheck else 2)" 2>$null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    }
}

function Test-HealthyVenv {
    param([string]$VenvDir)
    $venvPy = Join-Path $VenvDir "Scripts\python.exe"
    if (-not (Test-Path -LiteralPath $venvPy -PathType Leaf)) { return $false }
    $cfgPath = Join-Path $VenvDir "pyvenv.cfg"
    if (Test-Path -LiteralPath $cfgPath -PathType Leaf) {
        try {
            $homeLine = Get-Content -LiteralPath $cfgPath -ErrorAction Stop | Where-Object { $_ -match '^\s*home\s*=' } | Select-Object -First 1
            if ($homeLine) {
                $homeDir = ($homeLine -split '=', 2)[1].Trim()
                if ($homeDir -and -not (Test-Path -LiteralPath $homeDir)) {
                    Write-Host "[ARGUS] Existing .venv points to missing Python home '$homeDir'; rebuilding cleanly..." -ForegroundColor Yellow
                    return $false
                }
            }
        } catch {
            return $false
        }
    }
    return (Test-WorkingPython $venvPy -AllowNewer)
}

function Find-HostPython {
    param([switch]$AllowNewer)
    $candidates = New-Object System.Collections.Generic.List[string]

    # 1. Windows 'py' launcher (prefer Python 3.12 / 3.11 / 3.10 for cleanest binary ML/CUDA wheels)
    $pyLauncher = Get-Command "py" -ErrorAction SilentlyContinue
    if ($pyLauncher) {
        $vers = if ($AllowNewer) { @("-3.12", "-3.11", "-3.10", "-3") } else { @("-3.12", "-3.11", "-3.10") }
        foreach ($ver in $vers) {
            try {
                $exe = & $pyLauncher.Source $ver -c "import sys; print(sys.executable)" 2>$null
                if ($LASTEXITCODE -eq 0 -and $exe) {
                    $candidates.Add($exe.Trim())
                }
            } catch {}
        }
    }

    # 2. Standard per-user and system-wide Python install locations
    $roots = @($env:LocalAppData, $env:ProgramFiles, ${env:ProgramFiles(x86)}, "C:\")
    foreach ($root in $roots) {
        if (-not $root) { continue }
        foreach ($sub in @(
            "Programs\Python\Python312\python.exe",
            "Programs\Python\Python311\python.exe",
            "Programs\Python\Python310\python.exe",
            "Python\Python312\python.exe",
            "Python\Python311\python.exe",
            "Python\Python310\python.exe",
            "Python312\python.exe",
            "Python311\python.exe",
            "Python310\python.exe"
        )) {
            $p = Join-Path $root $sub
            if (Test-Path -LiteralPath $p -PathType Leaf) {
                $candidates.Add($p)
            }
        }
    }

    # 3. Any python / python3 executables on PATH
    foreach ($name in @("python", "python3")) {
        $cmds = Get-Command $name -All -ErrorAction SilentlyContinue
        foreach ($c in $cmds) {
            if ($c.Source) { $candidates.Add($c.Source) }
        }
    }

    foreach ($cand in ($candidates | Select-Object -Unique)) {
        if (Test-WorkingPython $cand -AllowNewer:$AllowNewer) {
            return $cand
        }
    }
    return $null
}

$finalCode = 1
try {
    $repoDir = if ($PSScriptRoot) { $PSScriptRoot } else { (Get-Location).Path }
    Set-Location -LiteralPath $repoDir

    Unblock-RepoScripts -RootDir $repoDir
    Ensure-PowerShellScriptPolicy

    $venvDir = Join-Path $repoDir ".venv"
    $venvPython = Join-Path $venvDir "Scripts\python.exe"
    $venvActivate = Join-Path $venvDir "Scripts\Activate.ps1"
    $activePython = $null

    if (Test-HealthyVenv $venvDir) {
        $activePython = $venvPython
    } else {
        $hostPython = Find-HostPython

        if (-not $hostPython) {
            $wingetCmd = Get-Command "winget" -ErrorAction SilentlyContinue
            if ($wingetCmd) {
                Write-Host "[ARGUS] Python 3.10-3.12 (recommended for ML/CUDA wheels) was not found." -ForegroundColor Yellow
                $doInstall = $true
                if (-not [Console]::IsInputRedirected -and -not $env:ARGUS_NON_INTERACTIVE) {
                    $ans = Read-Host "[ARGUS] Install Python 3.12 automatically via winget? [Y/n]"
                    $doInstall = ([string]::IsNullOrWhiteSpace($ans) -or $ans.Trim().ToLower().StartsWith("y"))
                }
                if ($doInstall) {
                    Write-Host "[ARGUS] Installing Python 3.12 via Windows Package Manager (winget)..." -ForegroundColor Cyan
                    & $wingetCmd.Source install --id Python.Python.3.12 -e --silent --accept-package-agreements --accept-source-agreements
                    # Reload Machine + User PATH so newly installed Python is visible in this shell
                    $machinePath = [System.Environment]::GetEnvironmentVariable("Path", "Machine")
                    $userPath = [System.Environment]::GetEnvironmentVariable("Path", "User")
                    $env:Path = "$machinePath;$userPath"
                    $hostPython = Find-HostPython
                }
            }
        }

        if (-not $hostPython) {
            $fallbackPython = Find-HostPython -AllowNewer
            if ($fallbackPython) {
                Write-Host "[WARNING] Using Python 3.13+ fallback ($fallbackPython). Some CUDA/ML wheels may require Python 3.10-3.12." -ForegroundColor Yellow
                $hostPython = $fallbackPython
            }
        }

        if (-not $hostPython) {
            Write-Host "[CRITICAL] Could not find or install Python 3.10-3.12." -ForegroundColor Red
            Write-Host "           Please install Python 3.12 from https://www.python.org/downloads/ (check 'Add python.exe to PATH'), then re-run." -ForegroundColor Yellow
            Wait-IfInteractiveOnError -ExitCode 1
            exit 1
        }

        Write-Host "[ARGUS] Using host Python: $hostPython" -ForegroundColor Cyan
        if (Test-Path -LiteralPath $venvDir) {
            Write-Host "[ARGUS] Removing stale or incomplete .venv before rebuilding..." -ForegroundColor Yellow
            Remove-Item -LiteralPath $venvDir -Recurse -Force -ErrorAction Stop
        }

        Write-Host "[ARGUS] Creating project virtual environment at '$venvDir'..." -ForegroundColor Cyan
        & $hostPython -m venv $venvDir
        if ($LASTEXITCODE -ne 0 -or -not (Test-WorkingPython $venvPython -AllowNewer)) {
            throw "Failed to create virtual environment (.venv) using '$hostPython' (exit=$LASTEXITCODE)."
        }
        $activePython = $venvPython
    }

    # Activate .venv in this PowerShell session if not already active
    $needActivate = $true
    if ($env:VIRTUAL_ENV) {
        try {
            if ((Resolve-Path -LiteralPath $env:VIRTUAL_ENV).Path -eq (Resolve-Path -LiteralPath $venvDir).Path) {
                $needActivate = $false
            }
        } catch {}
    }

    if ($needActivate -and (Test-Path -LiteralPath $venvActivate -PathType Leaf)) {
        try {
            Unblock-File -LiteralPath $venvActivate -ErrorAction SilentlyContinue
            . $venvActivate
            Write-Host "[ARGUS] Activated virtual environment (.venv)." -ForegroundColor Green
        } catch {
            Write-Host "[WARNING] Could not activate .venv in PowerShell ($($_.Exception.Message)); continuing directly via '$activePython'." -ForegroundColor Yellow
        }
    }

    $bootstrapScript = Join-Path $repoDir "scripts\bootstrap.py"
    if (-not (Test-Path -LiteralPath $bootstrapScript -PathType Leaf)) {
        throw "Bootstrapper not found at '$bootstrapScript'. Re-extract the repository completely."
    }

    & $activePython $bootstrapScript @args
    $finalCode = if ($null -ne $LASTEXITCODE) { [int]$LASTEXITCODE } else { 0 }
} catch {
    Write-Host ""
    Write-Host "[CRITICAL] Argus launcher encountered an unexpected error:" -ForegroundColor Red
    Write-Host "           $($_.Exception.Message)" -ForegroundColor Red
    $finalCode = 1
}

if ($finalCode -ne 0) {
    Wait-IfInteractiveOnError -ExitCode $finalCode
}
exit $finalCode
