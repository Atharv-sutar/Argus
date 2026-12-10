"""Pre-execution cleanup for stale Argus processes, occupied ports, and transient temp artifacts."""

from __future__ import annotations

import gc
import logging
import os
import shutil
import socket
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

logger = logging.getLogger(__name__)


def _get_ancestor_pids() -> Set[int]:
    """Return PIDs for the current process and its direct ancestors so launchers are never terminated."""
    ancestors: Set[int] = {os.getpid()}
    ppid = os.getppid()
    if ppid > 0:
        ancestors.add(ppid)

    try:
        import psutil

        proc = psutil.Process(os.getpid())
        for parent in proc.parents():
            ancestors.add(parent.pid)
    except Exception:
        pass
    return ancestors


def _is_argus_runtime_cmdline(cmdline: Optional[List[str]]) -> bool:
    """Return True if command line belongs to a live Argus app/bootstrap process (excluding tests)."""
    if not cmdline:
        return False
    joined = " ".join(str(part) for part in cmdline).lower().replace("\\", "/")
    if any(skip in joined for skip in ("pytest", "unittest", "evaluate_reid", "benchmark_")):
        return False
    return ("src.app.main" in joined) or ("src/app/main.py" in joined) or ("scripts/bootstrap.py" in joined)


def is_port_available(host: str = "127.0.0.1", port: int = 8765) -> bool:
    """Return True if TCP (host, port) can be bound without conflict."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


def find_stale_argus_processes(port: Optional[int] = None) -> List[Any]:
    """Locate lingering Argus runtime processes excluding the current process, ancestors, and tests."""
    try:
        import psutil
    except ImportError:
        return []

    excluded_pids = _get_ancestor_pids()
    matched: Dict[int, Any] = {}

    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            pid = proc.info.get("pid")
            if pid is None or pid in excluded_pids:
                continue
            cmdline = proc.info.get("cmdline")
            if _is_argus_runtime_cmdline(cmdline):
                matched[pid] = proc
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
        except Exception:
            continue

    if port is not None:
        try:
            for conn in psutil.net_connections(kind="inet"):
                if (
                    conn.status == psutil.CONN_LISTEN
                    and conn.laddr
                    and conn.laddr.port == int(port)
                    and conn.pid
                    and conn.pid not in excluded_pids
                    and conn.pid not in matched
                ):
                    try:
                        proc = psutil.Process(conn.pid)
                        if _is_argus_runtime_cmdline(proc.cmdline()):
                            matched[conn.pid] = proc
                    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                        continue
        except Exception:
            pass

    return list(matched.values())


def terminate_stale_argus_processes(port: Optional[int] = None, timeout_s: float = 2.0) -> List[int]:
    """Gracefully terminate lingering Argus instances, force-killing only if they ignore SIGTERM."""
    stale = find_stale_argus_processes(port=port)
    if not stale:
        return []

    import psutil

    terminated_pids: List[int] = []
    for proc in stale:
        try:
            logger.warning(f"[CLEANUP] Terminating stale background Argus process PID={proc.pid}...")
            proc.terminate()
            terminated_pids.append(proc.pid)
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    gone, alive = psutil.wait_procs(stale, timeout=timeout_s)
    for proc in alive:
        try:
            logger.warning(f"[CLEANUP] Force-killing unresponsive Argus process PID={proc.pid}...")
            proc.kill()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    if alive:
        psutil.wait_procs(alive, timeout=1.0)

    return terminated_pids


def cleanup_stale_temp_artifacts(
    exports_dir: str = "exports",
    temp_dir: Optional[str] = None,
) -> Dict[str, int]:
    """Remove orphaned forensic spill files and abandoned export staging directories from prior crashes."""
    removed_spill_files = 0
    removed_stage_dirs = 0

    tmp_root = Path(temp_dir) if temp_dir else Path(tempfile.gettempdir())
    if tmp_root.is_dir():
        for entry in tmp_root.glob("argus_forensic_spill_*.avi"):
            if entry.is_file() and not entry.is_symlink():
                try:
                    entry.unlink()
                    removed_spill_files += 1
                except OSError:
                    pass

        seek_cache_dir = tmp_root / "argus_seek_cache"
        if seek_cache_dir.is_dir() and not seek_cache_dir.is_symlink():
            import time
            stale_cutoff = time.time() - (7 * 24 * 3600)
            for entry in seek_cache_dir.iterdir():
                if entry.is_file() and not entry.is_symlink():
                    try:
                        # Always delete interrupted temp files; prune cached proxies > 7 days old
                        if entry.name.startswith(".tmp_") or entry.stat().st_mtime < stale_cutoff:
                            entry.unlink()
                    except OSError:
                        pass

    exp_root = Path(exports_dir)
    if exp_root.is_dir():
        resolved_root = exp_root.resolve()
        for entry in exp_root.iterdir():
            if entry.is_dir() and not entry.is_symlink() and entry.name.startswith("stage_"):
                try:
                    resolved_entry = entry.resolve()
                    if resolved_entry.parent == resolved_root and resolved_entry.is_relative_to(resolved_root):
                        shutil.rmtree(resolved_entry, ignore_errors=True)
                        removed_stage_dirs += 1
                except OSError:
                    pass

    if removed_spill_files or removed_stage_dirs:
        logger.info(
            f"[CLEANUP] Purged {removed_spill_files} stale forensic spill file(s) "
            f"and {removed_stage_dirs} abandoned export staging dir(s)."
        )

    return {
        "removed_spill_files": removed_spill_files,
        "removed_stage_dirs": removed_stage_dirs,
    }


def cleanup_before_execution(
    port: Optional[int] = None,
    exports_dir: str = "exports",
    temp_dir: Optional[str] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """
    Perform pre-flight cleanup before starting Argus:
    1. Terminate any duplicate/orphaned Argus processes holding cameras, GPU VRAM, or the UI port.
    2. Purge orphaned transient spill/staging files left behind by interrupted runs.
    3. Trigger Python GC to start with a clean heap.
    """
    if not force and "PYTEST_CURRENT_TEST" in os.environ:
        return {"skipped": True, "terminated_pids": [], "removed_spill_files": 0, "removed_stage_dirs": 0}

    terminated = terminate_stale_argus_processes(port=port)
    artifacts = cleanup_stale_temp_artifacts(exports_dir=exports_dir, temp_dir=temp_dir)
    gc.collect()

    return {
        "skipped": False,
        "terminated_pids": terminated,
        **artifacts,
    }
