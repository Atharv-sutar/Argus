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


def test_windows_launchers_crlf_and_edge_cases():
    """Verify run.bat and run.ps1 enforce CRLF and avoid Windows path/quoting traps."""
    bat_bytes = (REPO_ROOT / "run.bat").read_bytes()
    ps1_bytes = (REPO_ROOT / "run.ps1").read_bytes()

    assert b"\r\n" in bat_bytes and b"\n" not in bat_bytes.replace(b"\r\n", b""), "run.bat must use CRLF"
    assert b"\r\n" in ps1_bytes and b"\n" not in ps1_bytes.replace(b"\r\n", b""), "run.ps1 must use CRLF"

    bat_text = bat_bytes.decode("utf-8")
    ps1_text = ps1_bytes.decode("utf-8")

    # run.bat must not interpolate %~dp0 inside PowerShell single quotes (breaks on apostrophes)
    assert "'%~dp0'" not in bat_text
    assert "ARGUS_ROOT" in bat_text
    assert "ensurepip" in bat_text
    assert "(3, 10) <= sys.version_info < (3, 13)" in bat_text

    # run.ps1 must use drive root "C:\" rather than drive-relative "C:" and prefer 3.10-3.12
    assert '"C:\\"' in ps1_text
    assert '"C:"' not in ps1_text
    assert "(3, 10) <= sys.version_info < (3, 13)" in ps1_text


def test_bootstrap_cuda_arch_selection_and_verified_download(tmp_path):
    """Verify Blackwell CUDA wheel routing and atomic verified model download."""
    import hashlib
    import http.server
    import threading
    import scripts.bootstrap as boot

    assert boot._parse_compute_cap("7.5") == (7, 5)
    assert boot._parse_compute_cap("12.0") == (12, 0)
    assert boot._parse_compute_cap("") is None
    assert "cu128" in boot._cuda_wheel_indexes((12, 0))[0]
    assert "cu126" in boot._cuda_wheel_indexes((8, 9))[0]

    payload = b"argus-test-model-bytes" * 16
    good_sha = hashlib.sha256(payload).hexdigest()

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format, *args):
            return

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{port}/model.onnx"
        dest_ok = tmp_path / "ok.onnx"
        assert boot._download_file_verified((url,), dest_ok, min_bytes=len(payload), expected_sha256=good_sha) is True
        assert dest_ok.read_bytes() == payload
        assert not dest_ok.with_suffix(".onnx.part").exists()

        dest_bad = tmp_path / "bad.onnx"
        assert boot._download_file_verified((url,), dest_bad, min_bytes=len(payload), expected_sha256="0" * 64) is False
        assert not dest_bad.exists()
        assert not dest_bad.with_suffix(".onnx.part").exists()
    finally:
        server.shutdown()
        server.server_close()


def test_model_resolution_independent_of_cwd(tmp_path, monkeypatch):
    """Bundled repo models must still resolve when launched from an arbitrary working directory."""
    from src.inference.device import _pick_default_reid_model, build_hardware_profile_from_specs, resolve_detector_model_for_profile
    from src.reid.extractor import _resolve_model_artifact

    monkeypatch.chdir(tmp_path)

    youtu_file = REPO_ROOT / "src" / "reid" / "backbones" / "person_reid_youtu_2021nov.onnx"
    if youtu_file.is_file():
        assert _pick_default_reid_model(4.0, "cuda") == "person_reid_youtu"
        resolved = _resolve_model_artifact("src/reid/backbones/person_reid_youtu_2021nov.onnx")
        assert resolved is not None and resolved.resolve() == youtu_file.resolve()

    yolo_file = REPO_ROOT / "yolo11n.pt"
    if yolo_file.is_file():
        profile = build_hardware_profile_from_specs(device_str="cpu", device_name="Test CPU")
        det_path = resolve_detector_model_for_profile("auto", profile)
        assert Path(det_path).is_file()
