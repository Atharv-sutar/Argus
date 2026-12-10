"""Unit tests for pre-execution cleanup and performance/memory optimizations."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.app import cleanup as app_cleanup
from src.forensic.clip_recorder import ForensicClipRecorder
from src.inference.device import get_gpu_memory_info
from src.pipeline.multi_camera_pipeline import MultiCameraPipeline
from src.recording.manager import ContinuousRecordingManager
from src.reid.extractor import PyTorchReIDExtractor


def test_cleanup_stale_temp_artifacts_preserves_exports(tmp_path: Path) -> None:
    """Cleanup should purge orphaned spill files & stage dirs while keeping valid exports."""
    tmp_dir = tmp_path / "tmp"
    tmp_dir.mkdir()
    spill_file = tmp_dir / "argus_forensic_spill_deadbeef.avi"
    spill_file.write_bytes(b"spill")
    unrelated_avi = tmp_dir / "other_video.avi"
    unrelated_avi.write_bytes(b"keep")

    exports_dir = tmp_path / "exports"
    exports_dir.mkdir()
    stage_dir = exports_dir / "stage_1234"
    stage_dir.mkdir()
    (stage_dir / "partial.mp4").write_bytes(b"partial")
    valid_zip = exports_dir / "case_001.zip"
    valid_zip.write_bytes(b"zip")
    valid_mp4 = exports_dir / "forensic_clip.mp4"
    valid_mp4.write_bytes(b"mp4")

    res = app_cleanup.cleanup_stale_temp_artifacts(
        exports_dir=str(exports_dir),
        temp_dir=str(tmp_dir),
    )

    assert res["removed_spill_files"] == 1
    assert res["removed_stage_dirs"] == 1
    assert not spill_file.exists()
    assert unrelated_avi.exists()
    assert not stage_dir.exists()
    assert valid_zip.exists()
    assert valid_mp4.exists()


def test_is_argus_runtime_cmdline_filters_tests_and_eval_scripts() -> None:
    """Argus process matcher must target app/bootstrap only, never pytest or eval scripts."""
    assert app_cleanup._is_argus_runtime_cmdline(["python", "-m", "src.app.main", "--headless"])
    assert app_cleanup._is_argus_runtime_cmdline(["python.exe", "E:\\repo\\scripts\\bootstrap.py"])
    assert app_cleanup._is_argus_runtime_cmdline(["python", "src/app/main.py"])

    assert not app_cleanup._is_argus_runtime_cmdline([])
    assert not app_cleanup._is_argus_runtime_cmdline(["python", "-m", "pytest", "tests/unit"])
    assert not app_cleanup._is_argus_runtime_cmdline(["python", "scripts/evaluate_reid.py"])
    assert not app_cleanup._is_argus_runtime_cmdline(["python", "scripts/benchmark_fps.py"])


def test_terminate_stale_argus_processes_respects_ancestors_and_forces_stuck(monkeypatch: pytest.MonkeyPatch) -> None:
    """Only stale non-ancestor Argus processes should receive terminate/kill."""
    import psutil

    cur_pid = os.getpid()
    ppid = os.getppid()

    class FakeProc:
        def __init__(self, pid: int, cmdline: list[str], ignore_term: bool = False) -> None:
            self.pid = pid
            self.info = {"pid": pid, "name": "python.exe", "cmdline": cmdline}
            self._cmdline = cmdline
            self.terminated = False
            self.killed = False
            self._ignore_term = ignore_term

        def cmdline(self) -> list[str]:
            return self._cmdline

        def terminate(self) -> None:
            self.terminated = True

        def kill(self) -> None:
            self.killed = True

    self_proc = FakeProc(cur_pid, ["python", "-m", "src.app.main"])
    parent_proc = FakeProc(ppid if ppid > 0 else 999999, ["python", "scripts/bootstrap.py"])
    pytest_proc = FakeProc(30001, ["python", "-m", "pytest", "src.app.main"])
    stale_ok = FakeProc(30002, ["python", "-m", "src.app.main", "--multi-camera"], ignore_term=False)
    stale_stuck = FakeProc(30003, ["python", "scripts/bootstrap.py"], ignore_term=True)

    monkeypatch.setattr(psutil, "process_iter", lambda attrs=None: [self_proc, parent_proc, pytest_proc, stale_ok, stale_stuck])
    monkeypatch.setattr(psutil, "net_connections", lambda kind="inet": [])

    def fake_wait_procs(procs, timeout=2.0):
        alive = [p for p in procs if getattr(p, "_ignore_term", False) and not getattr(p, "killed", False)]
        gone = [p for p in procs if p not in alive]
        return gone, alive

    monkeypatch.setattr(psutil, "wait_procs", fake_wait_procs)

    terminated = app_cleanup.terminate_stale_argus_processes(port=8765, timeout_s=0.1)

    assert sorted(terminated) == [30002, 30003]
    assert not self_proc.terminated
    assert not parent_proc.terminated
    assert not pytest_proc.terminated
    assert stale_ok.terminated and not stale_ok.killed
    assert stale_stuck.terminated and stale_stuck.killed


def test_cleanup_before_execution_skips_pytest_unless_forced(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Inside pytest, cleanup skips by default unless force=True."""
    spill = tmp_path / "argus_forensic_spill_999.avi"
    spill.write_bytes(b"spill")

    skipped = app_cleanup.cleanup_before_execution(
        exports_dir=str(tmp_path / "exports"),
        temp_dir=str(tmp_path),
    )
    assert skipped["skipped"] is True
    assert spill.exists()

    monkeypatch.setattr(app_cleanup, "terminate_stale_argus_processes", lambda port=None: [])
    forced = app_cleanup.cleanup_before_execution(
        exports_dir=str(tmp_path / "exports"),
        temp_dir=str(tmp_path),
        force=True,
    )
    assert forced["skipped"] is False
    assert forced["removed_spill_files"] == 1
    assert not spill.exists()


def test_forensic_clip_recorder_memory_cap_and_state_cards() -> None:
    """ForensicClipRecorder caps high-res RAM buffer, avoids redundant card copies, and resets cleanly."""
    hd_recorder = ForensicClipRecorder(
        target_fps=15.0,
        resolution=(1920, 1080),
        max_memory_frames=9000,
    )
    # 1920x1080x3 = ~6.22 MB/frame -> 256 MB cap gives ~43 frames << 9000
    assert hd_recorder._effective_max_frames < 100
    assert hd_recorder._effective_max_frames >= 30

    small_recorder = ForensicClipRecorder(
        target_fps=10.0,
        resolution=(64, 64),
        max_memory_frames=200,
    )
    small_recorder.start_recording(target_track_id=7, camera_id="cam_1")
    cards = small_recorder._render_state_card("TARGET LOST", "cam_1", duration_frames=5)
    assert len(cards) == 5
    # All entries share the same rendered card array instead of N deep copies
    assert all(c is cards[0] for c in cards)

    small_recorder.discard()
    assert not small_recorder.is_recording
    assert small_recorder._target_track_id is None
    assert small_recorder._current_camera_id == ""


def test_continuous_recording_manager_lazy_db_when_disabled(tmp_path: Path) -> None:
    """When continuous recording is disabled, segments.db should not be created at init."""
    rec_dir = tmp_path / "recordings"
    mgr = ContinuousRecordingManager(enabled=False, output_dir=str(rec_dir))
    assert not mgr.enabled
    assert not (rec_dir / "segments.db").exists()


def test_reid_preprocess_writes_into_preallocated_buffer() -> None:
    """PyTorchReIDExtractor._preprocess(out=...) should match newly allocated preprocessing."""
    extractor = object.__new__(PyTorchReIDExtractor)
    extractor.input_size = (256, 128)

    crop = np.random.randint(0, 255, size=(180, 90, 3), dtype=np.uint8)
    expected = extractor._preprocess(crop)
    assert expected is not None
    assert expected.shape == (3, 256, 128)
    assert expected.dtype == np.float32

    prealloc = np.empty((3, 256, 128), dtype=np.float32)
    returned = extractor._preprocess(crop, out=prealloc)
    assert returned is prealloc
    np.testing.assert_allclose(prealloc, expected, rtol=1e-6, atol=1e-6)


def test_get_gpu_memory_info_returns_valid_tuple() -> None:
    """get_gpu_memory_info returns consistent non-negative (used, total, free) floats."""
    used1, total1, free1 = get_gpu_memory_info(0)
    used2, total2, free2 = get_gpu_memory_info(0)

    for used, total, free in ((used1, total1, free1), (used2, total2, free2)):
        assert isinstance(used, float)
        assert isinstance(total, float)
        assert isinstance(free, float)
        assert used >= 0.0 and total >= 0.0 and free >= 0.0
        assert free <= total + 1.0


def test_pipeline_stream_viewer_registration_and_lazy_jpeg() -> None:
    """Pipeline ref-counts stream viewers and encodes JPEG frames lazily on demand."""
    pipeline = object.__new__(MultiCameraPipeline)
    pipeline._stream_viewers = {}
    pipeline._latest_jpegs = {}
    pipeline._workers = {}
    frame = np.zeros((64, 96, 3), dtype=np.uint8)
    pipeline._nodes = {"cam_0": SimpleNamespace(last_frame=frame)}

    assert pipeline.get_camera_frame_jpeg("cam_0", quality=60) is not None
    assert "cam_0" in pipeline._latest_jpegs

    pipeline.register_stream_viewer("cam_0")
    pipeline.register_stream_viewer("cam_0")
    assert pipeline._stream_viewers["cam_0"] == 2

    pipeline.unregister_stream_viewer("cam_0")
    assert pipeline._stream_viewers["cam_0"] == 1
    pipeline.unregister_stream_viewer("cam_0")
    assert "cam_0" not in pipeline._stream_viewers
