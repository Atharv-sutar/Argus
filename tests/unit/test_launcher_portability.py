"""Unit tests verifying GitHub ZIP portability and launcher self-healing logic."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import types
from pathlib import Path

from src.core.multi_camera_types import SourceType
from src.multi_camera.camera_graph import CameraGraph


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_run_ps1_powershell_syntax_valid():
    """Ensure run.ps1 parses cleanly in Windows PowerShell with zero syntax errors."""
    ps_bin = shutil.which("powershell") or shutil.which("pwsh")
    if not ps_bin:
        return

    script_path = str(REPO_ROOT / "run.ps1")
    cmd = [
        ps_bin,
        "-NoProfile",
        "-NonInteractive",
        "-Command",
        (
            "$errors = $null; "
            f"[void][System.Management.Automation.Language.Parser]::ParseFile('{script_path}', [ref]$null, [ref]$errors); "
            "if ($errors -and $errors.Count -gt 0) { $errors | ForEach-Object { Write-Error $_.ToString() }; exit 1 }"
        ),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    assert res.returncode == 0, f"PowerShell syntax error in run.ps1:\n{res.stderr}\n{res.stdout}"


def test_default_camera_graph_is_portable():
    """Tracked configs/camera_graph.json must contain no machine-specific paths or hardcoded owner devices."""
    graph_file = REPO_ROOT / "configs" / "camera_graph.json"
    raw_text = graph_file.read_text(encoding="utf-8")

    assert not re.search(r"[A-Za-z]:[/\\]", raw_text), "camera_graph.json must not embed local drive paths"
    assert "ACER" not in raw_text and "EOS Webcam" not in raw_text
    assert "MAJOR_PROJECT" not in raw_text

    graph = CameraGraph.load(graph_file)
    assert graph.node_count() >= 1
    assert graph.validate() == []

    # Must include a portable source (webcam index or synthetic simulator)
    sources = [graph.get_node(cid).source_type for cid in graph.all_camera_ids()]
    assert any(st in (SourceType.WEBCAM, SourceType.SYNTHETIC) for st in sources)


def test_src_and_configs_have_no_hardcoded_local_paths():
    """Ensure runtime code and configs contain zero hardcoded local repository drive paths."""
    for folder in ("src", "configs"):
        for file_path in (REPO_ROOT / folder).rglob("*"):
            if not file_path.is_file() or "__pycache__" in file_path.parts:
                continue
            if file_path.suffix.lower() not in (".py", ".yaml", ".yml", ".json"):
                continue
            text = file_path.read_text(encoding="utf-8", errors="ignore")
            assert "MAJOR_PROJECT" not in text, f"Hardcoded local workspace path found in {file_path}"
            if folder == "configs":
                assert not re.search(r"[A-Za-z]:[/\\]", text), f"Drive path found in config {file_path}"


def test_bootstrap_venv_health_and_cuda_detection(tmp_path, monkeypatch):
    """Validate bootstrap.py detects stale copied .venv and CPU-torch mismatches on NVIDIA hosts."""
    import scripts.bootstrap as boot

    # 1. Stale pyvenv.cfg pointing to another user's Python directory must be marked unhealthy
    fake_venv = tmp_path / ".venv"
    scripts_dir = fake_venv / ("Scripts" if sys.platform == "win32" else "bin")
    scripts_dir.mkdir(parents=True)
    fake_py = scripts_dir / ("python.exe" if sys.platform == "win32" else "python")
    fake_py.write_text("", encoding="utf-8")
    (fake_venv / "pyvenv.cfg").write_text("home = C:\\Users\\SomeOtherLaptop\\Python312\n", encoding="utf-8")
    assert boot._is_venv_healthy(fake_venv, fake_py) is False

    # 2. CPU-only torch on NVIDIA GPU triggers CUDA torch upgrade
    fake_cpu_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
    monkeypatch.setitem(sys.modules, "torch", fake_cpu_torch)
    monkeypatch.setitem(sys.modules, "torchvision", types.SimpleNamespace())
    need_install, want_cuda = boot._torch_needs_cuda_install("NVIDIA GeForce RTX 4070", cpu_forced=False)
    assert (need_install, want_cuda) == (True, True)

    # 3. Respect explicit --device cpu override
    monkeypatch.setattr(sys, "argv", ["bootstrap.py", "--device", "cpu"])
    assert boot._cpu_forced_in_args() is True
    need_install_cpu, want_cuda_cpu = boot._torch_needs_cuda_install("NVIDIA GeForce RTX 4070", cpu_forced=True)
    assert (need_install_cpu, want_cuda_cpu) == (False, False)
