"""Argus AI Self-Healing System Launcher and Dependency Manager.

Pre-flight runner that automatically:
1. Verifies/creates a healthy project virtual environment (.venv).
2. Detects NVIDIA CUDA hardware before installing ML packages so RTX/GTX laptops
   automatically receive CUDA-enabled PyTorch and onnxruntime-gpu instead of CPU wheels.
3. Checks and installs missing core libraries cleanly (with offline fallback when cached).
4. Pre-warms recommended YOLO and ReID weights for the detected hardware tier.
5. Launches the main Argus surveillance application with robust exception handling.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import os
import shutil
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Base directory of the repository
REPO_DIR = Path(__file__).resolve().parent.parent

# Common non-torch core dependencies (import_name -> pip package specifier)
CORE_DEPENDENCIES: Dict[str, str] = {
    "numpy": "numpy>=1.24.0",
    "cv2": "opencv-python>=4.8.1.78",
    "scipy": "scipy>=1.11.0",
    "psutil": "psutil>=5.9.0",
    "yaml": "pyyaml>=6.0",
    "faiss": "faiss-cpu>=1.7.4",
    "onnx": "onnx>=1.21.0",
    "ultralytics": "ultralytics>=8.0.0",
}

PYTORCH_CUDA_INDEXES: Tuple[str, ...] = (
    "https://download.pytorch.org/whl/cu124",
    "https://download.pytorch.org/whl/cu121",
)


def print_banner() -> None:
    print("=" * 68)
    print("        ARGUS AI SURVEILLANCE & TARGET-TRACKING SYSTEM        ")
    print("                 SELF-HEALING SYSTEM LAUNCHER                 ")
    print("=" * 68)


def _cpu_forced_in_args() -> bool:
    argv = [str(a).lower() for a in sys.argv[1:]]
    if "--device=cpu" in argv:
        return True
    for i, arg in enumerate(argv):
        if arg == "--device" and i + 1 < len(argv) and argv[i + 1] == "cpu":
            return True
    return False


def detect_nvidia_gpu() -> Optional[str]:
    """Return NVIDIA GPU name if an active NVIDIA driver/GPU is present on host."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        res = subprocess.run(
            [smi, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip().splitlines()[0].strip()
    except Exception:
        pass
    return None


def _is_venv_healthy(venv_dir: Path, venv_python: Path) -> bool:
    if not venv_python.is_file():
        return False
    cfg = venv_dir / "pyvenv.cfg"
    if cfg.is_file():
        try:
            for line in cfg.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.strip().lower().startswith("home"):
                    home_path = line.split("=", 1)[1].strip()
                    if home_path and not Path(home_path).exists():
                        return False
                    break
        except Exception:
            return False
    try:
        res = subprocess.run(
            [str(venv_python), "-c", "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 2)"],
            capture_output=True,
            timeout=10,
        )
        return res.returncode == 0
    except Exception:
        return False


def check_and_switch_venv() -> None:
    """Ensures we are running within the project's virtual environment (.venv)."""
    venv_dir = REPO_DIR / ".venv"
    venv_python = venv_dir / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")

    try:
        in_target_venv = (
            os.path.normcase(str(Path(sys.executable).resolve()))
            == os.path.normcase(str(venv_python.resolve()))
        )
    except Exception:
        in_target_venv = False

    if in_target_venv:
        return

    if os.environ.get("ARGUS_VENV_RESPAWNED") == "1":
        # Prevent infinite respawn loops if symlinked interpreters resolve differently.
        return

    if not _is_venv_healthy(venv_dir, venv_python):
        if venv_dir.exists():
            print(f"[ARGUS] Removing stale virtual environment at '{venv_dir}'...")
            shutil.rmtree(venv_dir, ignore_errors=True)
        print(f"[ARGUS] Creating virtual environment (.venv) with {sys.executable}...")
        try:
            subprocess.check_call([sys.executable, "-m", "venv", str(venv_dir)])
            print("[ARGUS] Virtual environment created successfully.")
        except Exception as e:
            print(f"[WARNING] Could not create virtual environment ({e}). Continuing with {sys.executable}")
            return

    if venv_python.is_file():
        print(f"[ARGUS] Switching to project virtual environment: {venv_python}")
        env = dict(os.environ)
        env["ARGUS_VENV_RESPAWNED"] = "1"
        env["VIRTUAL_ENV"] = str(venv_dir)
        cmd = [str(venv_python), str(__file__)] + sys.argv[1:]
        proc = subprocess.Popen(cmd, env=env)
        try:
            sys.exit(proc.wait())
        except KeyboardInterrupt:
            try:
                proc.terminate()
                proc.wait(timeout=2)
            except Exception:
                proc.kill()
            sys.exit(0)


def _ensure_pip_available() -> bool:
    """Verify pip works inside current Python interpreter, bootstrapping ensurepip if absent."""
    try:
        res = subprocess.run([sys.executable, "-m", "pip", "--version"], capture_output=True, timeout=10)
        if res.returncode == 0:
            return True
    except Exception:
        pass
    try:
        print("[ARGUS] Bootstrapping pip via ensurepip...")
        subprocess.check_call([sys.executable, "-m", "ensurepip", "--upgrade"])
        return True
    except Exception as e:
        print(f"[WARNING] pip is unavailable ({e}).")
        return False


def _run_pip(args: List[str], quiet: bool = False) -> bool:
    cmd = [sys.executable, "-m", "pip"] + args
    try:
        if quiet:
            ret = subprocess.call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            ret = subprocess.call(cmd)
        return ret == 0
    except Exception as e:
        print(f"[ERROR] Failed to execute pip command ({' '.join(args)}): {e}")
        return False


def _package_version(dist_name: str) -> Optional[str]:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None
    except Exception:
        return None


def _can_import(module_name: str) -> bool:
    if module_name in sys.modules:
        return sys.modules[module_name] is not None
    try:
        return importlib.util.find_spec(module_name) is not None
    except Exception:
        return False


def _torch_needs_cuda_install(gpu_name: Optional[str], cpu_forced: bool) -> Tuple[bool, bool]:
    """Return (need_install, want_cuda)."""
    want_cuda = bool(gpu_name and not cpu_forced)
    has_torch = _can_import("torch") and _can_import("torchvision")
    if not has_torch:
        return True, want_cuda
    if want_cuda:
        try:
            import torch
            if not torch.cuda.is_available():
                print(
                    f"[ARGUS SELF-HEALING] NVIDIA GPU '{gpu_name}' detected, but current PyTorch "
                    "lacks CUDA support. Upgrading to CUDA-accelerated PyTorch..."
                )
                return True, True
        except Exception:
            return True, True
    return False, want_cuda


def ensure_dependencies() -> bool:
    """Install/upgrade dependencies in GPU-safe order (CUDA torch before ultralytics)."""
    gpu_name = detect_nvidia_gpu()
    cpu_forced = _cpu_forced_in_args()
    want_cuda = bool(gpu_name and not cpu_forced)

    need_torch, torch_cuda = _torch_needs_cuda_install(gpu_name, cpu_forced)
    missing_core: List[str] = [
        pkg for mod_name, pkg in CORE_DEPENDENCIES.items() if not _can_import(mod_name)
    ]

    need_ort_gpu = want_cuda and _package_version("onnxruntime-gpu") is None
    need_ort_cpu = (not want_cuda) and (not _can_import("onnxruntime"))
    need_nvml = want_cuda and _package_version("nvidia-ml-py") is None

    if not (need_torch or missing_core or need_ort_gpu or need_ort_cpu):
        if need_nvml:
            _run_pip(["install", "-q", "nvidia-ml-py"], quiet=True)
        return True

    if not _ensure_pip_available():
        return _can_import("cv2") and _can_import("torch") and _can_import("ultralytics")

    _run_pip(["install", "--upgrade", "pip"], quiet=True)

    if need_torch:
        print("\n" + "-" * 68)
        mode_str = f"CUDA GPU ({gpu_name})" if torch_cuda else "CPU"
        print(f"[ARGUS SELF-HEALING] Installing PyTorch & TorchVision for {mode_str}...")
        print("-" * 68)
        installed_torch = False
        if torch_cuda:
            for idx_url in PYTORCH_CUDA_INDEXES:
                print(f"  -> Trying PyTorch CUDA wheel index: {idx_url}")
                if _run_pip(
                    ["install", "--upgrade", "torch>=2.0.0", "torchvision>=0.15.0", "--index-url", idx_url]
                ):
                    installed_torch = True
                    break
        if not installed_torch:
            installed_torch = _run_pip(["install", "torch>=2.0.0", "torchvision>=0.15.0"])
        if not installed_torch and not (_can_import("torch") and _can_import("torchvision")):
            print("[ERROR] Failed to install PyTorch/TorchVision.")
            return False

    if missing_core:
        print("\n" + "-" * 68)
        print(f"[ARGUS SELF-HEALING] Installing {len(missing_core)} missing packages:")
        for pkg in missing_core:
            print(f"  -> {pkg}")
        print("-" * 68)
        if not _run_pip(["install"] + missing_core):
            still_missing = [m for m in CORE_DEPENDENCIES if not _can_import(m)]
            if still_missing:
                print(f"[ERROR] Failed to install required packages: {still_missing}")
                return False

    if need_ort_gpu:
        print("[ARGUS SELF-HEALING] Configuring onnxruntime-gpu for CUDA/TensorRT inference...")
        # Avoid CPU onnxruntime shadowing CUDA providers on Windows.
        if _package_version("onnxruntime") is not None:
            _run_pip(["uninstall", "-y", "onnxruntime"], quiet=True)
        if not _run_pip(["install", "onnxruntime-gpu>=1.16.0"]):
            if not _can_import("onnxruntime"):
                _run_pip(["install", "onnxruntime>=1.16.0"])
    elif need_ort_cpu:
        _run_pip(["install", "onnxruntime>=1.16.0"])

    if need_nvml:
        _run_pip(["install", "-q", "nvidia-ml-py"], quiet=True)

    return _can_import("cv2") and _can_import("numpy") and _can_import("torch") and _can_import("ultralytics")


def verify_hardware_acceleration() -> Optional[object]:
    """Logs resolved hardware tier and CUDA/CPU compute capabilities."""
    try:
        sys.path.insert(0, str(REPO_DIR))
        from src.inference.device import detect_hardware_profile

        req_dev = "cpu" if _cpu_forced_in_args() else "auto"
        profile = detect_hardware_profile(requested_device=req_dev)
        print(
            f"[HARDWARE] {profile.device_name} | Tier={profile.tier_label} | "
            f"FP16={profile.use_fp16} | Detector={profile.recommended_detector} | ReID={profile.recommended_reid_model}"
        )
        return profile
    except Exception:
        try:
            import torch
            if torch.cuda.is_available():
                dev_name = torch.cuda.get_device_name(0)
                vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                print(f"[HARDWARE] GPU Detected: {dev_name} ({vram_gb:.1f} GB VRAM) | CUDA Active")
            else:
                print("[HARDWARE] GPU Not Detected. Running on CPU with accelerated vectorization.")
        except Exception:
            pass
    return None


def ensure_models_cached(hardware_profile: Optional[object] = None) -> None:
    """Pre-warm recommended detector/ReID model weights once so first UI startup is fast."""
    if os.environ.get("ARGUS_SKIP_MODEL_PREWARM") == "1" or "--map-ui" in sys.argv[1:]:
        return
    try:
        sys.path.insert(0, str(REPO_DIR))
        os.chdir(str(REPO_DIR))
        os.environ.setdefault("YOLO_AUTOINSTALL", "false")
        from src.inference.device import detect_hardware_profile

        req_dev = "cpu" if _cpu_forced_in_args() else "auto"
        profile = hardware_profile if hardware_profile is not None else detect_hardware_profile(requested_device=req_dev)

        # 1. Pre-cache recommended YOLO weights if not already present locally
        rec_det = profile.recommended_detector
        det_exists = Path(rec_det).is_file() or (REPO_DIR / "models" / Path(rec_det).name).is_file()
        if not det_exists:
            try:
                from ultralytics.utils import SETTINGS
                wdir = Path(SETTINGS.get("weights_dir", ""))
                if (wdir / Path(rec_det).name).is_file():
                    det_exists = True
            except Exception:
                pass
        if not det_exists:
            print(f"[ARGUS MODELS] Preparing detection weights '{rec_det}' (first run download if online)...")
            try:
                from ultralytics import YOLO
                YOLO(rec_det, task="detect")
            except Exception as e:
                print(f"[WARNING] Could not pre-cache '{rec_det}' ({e}). Will use local/offline fallback.")

        # 2. Pre-cache OSNet pretrained weights when bundled Youtu ONNX is absent (e.g. fresh GitHub ZIP)
        youtu_paths = (
            REPO_DIR / "src" / "reid" / "backbones" / "person_reid_youtu_2021nov.onnx",
            REPO_DIR / "models" / "person_reid_youtu_2021nov.onnx",
        )
        if not any(p.is_file() for p in youtu_paths):
            rec_reid = profile.recommended_reid_model
            if "osnet" in rec_reid:
                try:
                    from src.reid.backbones.osnet import build_osnet
                    print(f"[ARGUS MODELS] Verifying ReID weights cache for '{rec_reid}'...")
                    build_osnet(rec_reid, pretrained=True, require_pretrained=False)
                except Exception as e:
                    print(f"[WARNING] Could not pre-cache '{rec_reid}' ({e}).")
    except Exception as e:
        print(f"[WARNING] Model pre-warm skipped: {e}")


def launch_application() -> None:
    """Launches the Argus main surveillance application with all passed arguments."""
    print("=" * 68)
    print(">>> LAUNCHING ARGUS SURVEILLANCE OPERATIONS CENTER <<<")
    print("=" * 68 + "\n")

    os.chdir(str(REPO_DIR))
    if str(REPO_DIR) not in sys.path:
        sys.path.insert(0, str(REPO_DIR))

    # Avoid duplicating dependency metadata scans inside src.app.main after bootstrap verified them.
    os.environ["ARGUS_BOOTSTRAPPED"] = "1"
    from src.app.main import main
    main()


def _extract_ui_port_from_args() -> Optional[int]:
    argv = sys.argv[1:]
    for i, arg in enumerate(argv):
        if arg.startswith("--ui-port="):
            try:
                return int(arg.split("=", 1)[1])
            except ValueError:
                return None
        if arg == "--ui-port" and i + 1 < len(argv):
            try:
                return int(argv[i + 1])
            except ValueError:
                return None
    return 8765


def main_bootstrap() -> None:
    try:
        print_banner()
        check_and_switch_venv()

        if str(REPO_DIR) not in sys.path:
            sys.path.insert(0, str(REPO_DIR))
        os.chdir(str(REPO_DIR))
        try:
            from src.app.cleanup import cleanup_before_execution

            cleanup_before_execution(port=_extract_ui_port_from_args())
        except Exception as cleanup_exc:
            print(f"[WARNING] Pre-execution cleanup skipped: {cleanup_exc}")

        if not ensure_dependencies():
            print("[CRITICAL] Required Python dependencies could not be satisfied.")
            print("           Check internet connectivity for initial setup and re-run run.ps1 / run.bat.")
            sys.exit(1)

        hp_profile = verify_hardware_acceleration()
        ensure_models_cached(hardware_profile=hp_profile)
        launch_application()
    except KeyboardInterrupt:
        print("\n[ARGUS] Interrupted by user. Exiting cleanly.")
        sys.exit(0)
    except SystemExit:
        raise
    except Exception as exc:
        print(f"\n[CRITICAL] Argus startup failed: {exc}", file=sys.stderr)
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main_bootstrap()
