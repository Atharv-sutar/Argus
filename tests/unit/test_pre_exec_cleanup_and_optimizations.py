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


def test_video_file_camera_single_pass_seek_vfr_clamp_and_prefetch(monkeypatch: pytest.MonkeyPatch) -> None:
    """VideoFileCamera should use single-pass POS_FRAMES seek, clamp VFR EOFs, and stage preview frames."""
    import cv2
    from src.camera.video_file import VideoFileCamera

    set_calls = []
    fake_frame = np.full((64, 64, 3), 77, dtype=np.uint8)

    class FakeCap:
        def __init__(self) -> None:
            self.pos_frame = 0

        def isOpened(self) -> bool:
            return True

        def get(self, prop: int) -> float:
            if prop == cv2.CAP_PROP_FPS:
                return 25.0
            if prop == cv2.CAP_PROP_FRAME_COUNT:
                return 2000.0  # reported longer than actual VFR frames (1720)
            if prop == cv2.CAP_PROP_FOURCC:
                return float(cv2.VideoWriter_fourcc(*"IV50"))
            if prop == cv2.CAP_PROP_POS_MSEC:
                return float(self.pos_frame) * 40.0
            return 0.0

        def set(self, prop: int, val: float) -> bool:
            set_calls.append((prop, val))
            if prop == cv2.CAP_PROP_POS_FRAMES:
                self.pos_frame = int(val)
            return True

        def read(self):
            if self.pos_frame >= 1720:
                return False, None
            return True, fake_frame

        def grab(self) -> bool:
            self.pos_frame += 1
            return self.pos_frame < 1720

        def release(self) -> None:
            pass

    fake_cap = FakeCap()
    monkeypatch.setattr("src.camera.video_file._open_cv_video_capture", lambda p: fake_cap)

    cam = VideoFileCamera("dummy_epfl.avi")
    # Seek to 95% (76000ms -> frame 1900 >= 1720): must clamp instead of returning False,
    # and must never emit CAP_PROP_POS_MSEC set() calls.
    ok = cam.seek(76000.0)
    assert ok is True
    assert all(prop == cv2.CAP_PROP_POS_FRAMES for prop, _ in set_calls)
    assert cam.peek_prefetched_frame() is fake_frame

    # Next read() serves staged seek frame immediately without double decode
    read_ok, frame, ts_ms = cam.read()
    assert read_ok is True
    assert frame is fake_frame
    assert ts_ms > 0.0


def test_playback_controller_parallel_seek_and_speed_sync() -> None:
    """PlaybackController seeks cameras concurrently and propagates playback speed multiplier."""
    import threading
    import time
    from src.playback.controller import PlaybackController

    seek_threads = set()
    lock = threading.Lock()

    class MockVideoCam:
        duration_ms = 20000.0
        speed_multiplier = 1.0

        def seek(self, ms: float) -> bool:
            with lock:
                seek_threads.add(threading.get_ident())
            time.sleep(0.02)
            return True

        def release(self) -> None:
            pass

    pc = PlaybackController()
    cams = [MockVideoCam(), MockVideoCam(), MockVideoCam()]
    for i, c in enumerate(cams):
        pc.add_camera(f"cam_{i}", c)  # type: ignore[arg-type]

    pc.set_speed(2.0)
    assert all(c.speed_multiplier == 2.0 for c in cams)

    pc.seek(12000.0)
    assert pc.current_time_ms == 12000.0
    assert len(seek_threads) >= 2


def test_pipeline_seek_playback_and_fast_video_restart() -> None:
    """seek_playback pushes preview frames while paused; restart_cameras fast-rewinds video nodes."""
    from src.camera.capture import SyntheticCamera
    from src.core.config import AppConfig
    from src.core.multi_camera_types import CameraNodeConfig, SourceType
    from src.multi_camera.camera_graph import CameraGraph
    from src.playback.controller import PlaybackController

    class SeekableSynthetic(SyntheticCamera):
        duration_ms = 10000.0
        speed_multiplier = 1.0

        def __init__(self) -> None:
            super().__init__(width=96, height=64, fps=10)
            self._staged = None

        def seek(self, ms: float) -> bool:
            self._frame_count = int((ms / 1000.0) * self.fps)
            _, frame, _ = self.read()
            self._staged = frame
            return True

        def peek_prefetched_frame(self):
            return self._staged

        def prefetch_first_frame(self):
            if self._staged is None:
                _, frame, _ = self.read()
                self._staged = frame
            return self._staged

    pc = PlaybackController()
    cams = {}

    def cam_factory(cfg):
        c = SeekableSynthetic()
        cams[cfg.camera_id] = c
        pc.add_camera(cfg.camera_id, c)  # type: ignore[arg-type]
        return c

    graph = CameraGraph()
    graph.add_node(CameraNodeConfig(camera_id="vid_0", name="Vid 0", source="v0.avi", source_type=SourceType.VIDEO_FILE))
    graph.add_node(CameraNodeConfig(camera_id="vid_1", name="Vid 1", source="v1.avi", source_type=SourceType.VIDEO_FILE))

    cfg = AppConfig()
    cfg.recording.enabled = False
    pipe = MultiCameraPipeline(
        graph=graph,
        config=cfg,
        camera_factory=cam_factory,
        playback_controller=pc,
    )
    try:
        # Wait briefly for async init workers
        pipe._init_workers_parallel(["vid_0", "vid_1"])
        pc.pause()

        landed_ms = pipe.seek_playback(5000.0)
        assert landed_ms == 5000.0
        assert pipe._nodes["vid_0"].last_frame is not None
        assert pipe._nodes["vid_1"].last_frame is not None

        orig_release = pipe.release_all_cameras
        rel_calls = []
        pipe.release_all_cameras = lambda: rel_calls.append(True)  # type: ignore[method-assign]
        pipe.restart_cameras()
        pipe.release_all_cameras = orig_release  # type: ignore[method-assign]
        assert rel_calls == []
        assert pc.current_time_ms == 0.0
        assert pc.is_playing is True
    finally:
        pipe.stop()


def test_ui_server_restart_avoids_duplicate_teardown_and_seek_uses_seek_playback(tmp_path: Path) -> None:
    """POST /api/cameras/restart avoids redundant update_graph teardown; /api/playback/seek invokes seek_playback."""
    import json
    from io import BytesIO
    from src.core.multi_camera_types import CameraNodeConfig, SourceType
    from src.multi_camera.camera_graph import CameraGraph
    from src.multi_camera.ui_server import MappingAPIHandler

    graph = CameraGraph()
    graph.add_node(CameraNodeConfig(camera_id="cam_0", name="Cam 0", source="synthetic", source_type=SourceType.SYNTHETIC))
    graph_file = tmp_path / "camera_graph.json"
    graph.save(str(graph_file))

    calls = {"update": 0, "restart": 0, "seek_playback": []}

    class DummyPlayback:
        current_time_ms = 0.0
        max_duration_ms = 10000.0

        def seek(self, ms: float) -> None:
            self.current_time_ms = ms

    class DummyPipeline:
        active_camera_id = "cam_0"
        _workers = {"cam_0": object()}
        playback_controller = DummyPlayback()

        def __init__(self) -> None:
            self.graph = graph

        def update_graph(self, g) -> None:
            calls["update"] += 1

        def restart_cameras(self) -> None:
            calls["restart"] += 1

        def get_all_camera_cards(self):
            return []

        def seek_playback(self, ms: float) -> float:
            calls["seek_playback"].append(ms)
            self.playback_controller.current_time_ms = ms
            return ms

    class MockSocket:
        def __init__(self, data: bytes) -> None:
            self.data = data
            self.output = BytesIO()

        def makefile(self, mode: str, bufsize: int = -1):
            return BytesIO(self.data) if "r" in mode else self.output

        def sendall(self, data: bytes) -> None:
            self.output.write(data)

        def send(self, data: bytes) -> int:
            self.output.write(data)
            return len(data)

    saved_auth = (MappingAPIHandler.auth_required, MappingAPIHandler.access_token)
    MappingAPIHandler.graph_file = graph_file
    MappingAPIHandler.runtime_pipeline = DummyPipeline()
    MappingAPIHandler.auth_required = True
    MappingAPIHandler.access_token = "pre-exec-test-token"
    try:
        req_restart = (
            b"POST /api/cameras/restart HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Authorization: Bearer pre-exec-test-token\r\n"
            b"Content-Type: application/json\r\n"
            b"Content-Length: 2\r\n\r\n{}"
        )
        sock1 = MockSocket(req_restart)
        MappingAPIHandler(sock1, ("127.0.0.1", 12345), None)
        assert b"200 OK" in sock1.output.getvalue()
        assert calls["update"] == 0
        assert calls["restart"] == 1

        seek_payload = json.dumps({"ratio": 0.5}).encode("utf-8")
        req_seek = (
            b"POST /api/playback/seek HTTP/1.1\r\n"
            b"Host: 127.0.0.1\r\n"
            b"Authorization: Bearer pre-exec-test-token\r\n"
            b"Content-Type: application/json\r\n"
            b"Content-Length: " + str(len(seek_payload)).encode("ascii") + b"\r\n\r\n" + seek_payload
        )
        sock2 = MockSocket(req_seek)
        MappingAPIHandler(sock2, ("127.0.0.1", 12346), None)
        assert b"200 OK" in sock2.output.getvalue()
        assert calls["seek_playback"] == [5000.0]
    finally:
        MappingAPIHandler.runtime_pipeline = None
        MappingAPIHandler.auth_required, MappingAPIHandler.access_token = saved_auth

