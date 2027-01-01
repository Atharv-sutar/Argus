"""Regression tests for clearing targets on recorded video, avoiding unwanted auto-selection, and smooth live feed switching."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from src.camera.capture import OpenCVCamera, SyntheticCamera
from src.core.config import AppConfig
from src.core.multi_camera_types import CameraNodeConfig, SourceType
from src.core.types import BoundingBox, DetectionResult, TargetState, Track, TrackResult, TrackState
from src.multi_camera.camera_graph import CameraGraph
from src.multi_camera.ui_server import _SHUTDOWN_EVENT, run_ui_server
from src.pipeline.multi_camera_pipeline import MultiCameraPipeline
from tests.unit.pipeline._lock_harness import build as build_harness, eval_frame, seed_and_lock


class _EmptyDetector:
    """Minimal detector returning zero detections for deterministic click-tolerance tests."""

    def detect(self, frame, frame_id: int = 0, timestamp_ms: float = 0.0) -> DetectionResult:
        return DetectionResult(detections=[], frame_id=frame_id, timestamp_ms=timestamp_ms)

    def detect_batch(self, frames, frame_ids=None, timestamps_ms=None):
        return [self.detect(f) for f in frames]


class _FakePlaybackController:
    """Minimal PlaybackController stand-in tracking EOF / play() / seek() transitions."""

    def __init__(self, current_time_ms: float, max_duration_ms: float, is_playing: bool = False):
        self.current_time_ms = current_time_ms
        self.max_duration_ms = max_duration_ms
        self.is_playing = is_playing
        self.cameras = {"cam_0": type("CamStub", (), {"duration_ms": max_duration_ms})()}
        self.play_calls = 0
        self.seek_calls = []

    def play(self) -> None:
        self.play_calls += 1
        self.is_playing = True

    def pause(self) -> None:
        self.is_playing = False

    def seek(self, time_ms: float) -> None:
        self.seek_calls.append(time_ms)
        self.current_time_ms = time_ms

    def step(self) -> None:
        pass

    def release_all(self) -> None:
        self.cameras.clear()


def test_clear_target_at_eof_refreshes_stale_frame_and_wakes_stream_waiter():
    """Clearing a target while recorded video is paused at EOF must wipe stale target boxes and notify UI waiters."""
    graph = CameraGraph()
    graph.add_node(
        CameraNodeConfig(camera_id="cam_0", name="Recorded 0", source="synthetic", source_type=SourceType.SYNTHETIC)
    )
    playback = _FakePlaybackController(current_time_ms=0.0, max_duration_ms=10000.0, is_playing=True)
    pipe = MultiCameraPipeline(
        graph=graph,
        config=AppConfig(),
        camera_factory=lambda cfg: SyntheticCamera(width=320, height=240, fps=30),
        playback_controller=playback,
    )
    try:
        # Step until async worker initializes and produces the first encoded frame sequence
        prev_seq = None
        deadline = time.time() + 3.0
        while time.time() < deadline:
            pipe.step()
            prev_seq = pipe.get_camera_frame_seq("cam_0")
            if prev_seq is not None and prev_seq >= 1:
                break
            time.sleep(0.02)
        assert prev_seq is not None and prev_seq >= 1

        # Reach EOF + pause, leaving a stale annotated frame in node.last_frame
        playback.current_time_ms = 10000.0
        playback.is_playing = False
        dirty_stale_frame = np.zeros((240, 320, 3), dtype=np.uint8)
        clean_raw_frame = np.full((240, 320, 3), 180, dtype=np.uint8)
        pipe._nodes["cam_0"].last_frame = dirty_stale_frame
        pipe._workers["cam_0"]._last_frame = clean_raw_frame
        pipe._workers["cam_0"]._last_track_result = TrackResult(tracks=[], frame_id=1, timestamp_ms=10000.0)
        pipe.target_manager.target.state = TargetState.LOCKED
        pipe._pending_handoff_cam = "cam_1"

        waiter_result = {}

        def _waiter():
            waiter_result["seq"] = pipe.wait_for_camera_frame("cam_0", prev_seq, timeout=2.0)

        t = threading.Thread(target=_waiter, daemon=True)
        t.start()
        time.sleep(0.05)

        pipe.clear_target()
        t.join(timeout=1.5)

        assert not t.is_alive()
        assert waiter_result.get("seq") is not None and waiter_result["seq"] > prev_seq
        assert playback.is_playing is False, "At EOF, clear_target must not spin playback back into is_playing=True"
        assert pipe.target_manager.target.state == TargetState.UNSELECTED
        assert pipe._pending_handoff_cam is None
        assert not np.array_equal(pipe._nodes["cam_0"].last_frame, dirty_stale_frame)
        assert pipe.get_camera_frame_jpeg("cam_0") is not None
    finally:
        pipe.stop()


def test_lost_permanently_does_not_auto_reacquire():
    """After search timeout marks LOST_PERMANENTLY, pipeline must not auto-reacquire any person."""
    p, im, tm = build_harness()
    seed_and_lock(tm, locked_id=1, state=TargetState.LOCKED)
    tm.target.state = TargetState.LOST_PERMANENTLY

    tid, state = eval_frame(p, frame_count=10, sims={1: 0.96, 2: 0.92})
    assert state == TargetState.LOST_PERMANENTLY
    assert tid == 1


def test_select_target_ignores_distant_clicks_on_small_frames():
    """Point selection must scale tolerance to frame width (~11px on 360px frames, not 70px)."""
    graph = CameraGraph()
    graph.add_node(
        CameraNodeConfig(camera_id="cam_0", name="Small Cam", source="synthetic", source_type=SourceType.SYNTHETIC)
    )
    pipe = MultiCameraPipeline(
        graph=graph,
        config=AppConfig(),
        camera_factory=lambda cfg: SyntheticCamera(width=360, height=288, fps=30),
        shared_detector=_EmptyDetector(),
    )
    try:
        pipe.step()
        worker = pipe._workers["cam_0"]
        worker._last_frame = np.zeros((288, 360, 3), dtype=np.uint8)
        worker._last_track_result = TrackResult(
            tracks=[
                Track(
                    track_id=5,
                    box=BoundingBox(100.0, 100.0, 140.0, 220.0),
                    state=TrackState.TRACKED,
                    confidence=0.95,
                )
            ],
            frame_id=1,
            timestamp_ms=33.0,
        )

        # Clicking 60px away from box right edge (would wrongly lock under old 70px tolerance) must not select.
        distant = pipe.select_target_on_camera("cam_0", x=200.0, y=150.0)
        assert distant is None
        assert pipe.target_manager.target.state == TargetState.UNSELECTED

        # Clicking cleanly inside the person's box must still lock onto Track #5.
        hit = pipe.select_target_on_camera("cam_0", x=120.0, y=150.0)
        assert hit == 5
        assert pipe.target_manager.target.track_id == 5
    finally:
        pipe.stop()


def test_load_directory_and_switch_source_clear_target_and_stream_exits_on_removed_cam(monkeypatch, tmp_path):
    """Source switches must clear active/lost targets, start directory playback, and close removed MJPEG streams."""
    graph = CameraGraph()
    graph.add_node(CameraNodeConfig(camera_id="old_cam", name="Old Cam", source="synthetic", source_type=SourceType.SYNTHETIC))
    pipe = MultiCameraPipeline(
        graph=graph,
        config=AppConfig(),
        camera_factory=lambda cfg: SyntheticCamera(width=320, height=240, fps=30),
    )
    playback = _FakePlaybackController(current_time_ms=0.0, max_duration_ms=5000.0, is_playing=False)
    pipe.playback_controller = playback

    clear_calls = []
    orig_clear = pipe.clear_target

    def tracked_clear():
        clear_calls.append(time.time())
        orig_clear()

    pipe.clear_target = tracked_clear  # type: ignore[method-assign]

    vid_graph = CameraGraph()
    vid_graph.add_node(
        CameraNodeConfig(
            camera_id="vid_0",
            name="Vid 0",
            source=str(tmp_path / "vid_0.mp4"),
            source_type=SourceType.VIDEO_FILE,
        )
    )
    monkeypatch.setattr("src.multi_camera.ui_server.auto_load_video_directory", lambda d, default_transit_time_s=5.0: vid_graph)
    monkeypatch.setattr(
        "src.multi_camera.ui_server.probe_local_webcams",
        lambda pipeline=None: [{"source": 0, "name": "Live Webcam", "source_type": "webcam"}],
    )

    graph_path = tmp_path / "camera_graph.json"
    graph.save(str(graph_path))

    server = run_ui_server(port=0, graph_file=str(graph_path), pipeline=pipe, block=False)
    port = server.server_address[1]
    auth_hdr = {"Authorization": f"Bearer {server.argus_access_token}"}
    time.sleep(0.1)

    try:
        # 1. Load directory clears prior target and begins playback
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/cameras/load_directory",
            data=json.dumps({"directory": str(tmp_path)}).encode("utf-8"),
            headers={"Content-Type": "application/json", **auth_hdr},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            res_load = json.loads(resp.read().decode("utf-8"))
        assert res_load["success"] is True
        assert len(clear_calls) == 1
        assert playback.play_calls >= 1

        # 2. Removed camera MJPEG stream terminates immediately instead of spinning in STANDBY
        t0 = time.time()
        stream_req = urllib.request.Request(f"http://127.0.0.1:{port}/api/camera/old_cam/stream", headers=auth_hdr)
        with urllib.request.urlopen(stream_req, timeout=2.0) as stream_resp:
            body = stream_resp.read(1024)
        elapsed = time.time() - t0
        assert elapsed < 1.5
        assert body == b""

        # 3. Switching to live source clears prior recorded target before instantiating live webcam graph
        pipe._camera_factory = lambda cfg: SyntheticCamera(width=320, height=240, fps=30)
        req_live = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/system/switch_source",
            data=json.dumps({"mode": "live", "camera_id": "vid_0"}).encode("utf-8"),
            headers={"Content-Type": "application/json", **auth_hdr},
            method="POST",
        )
        with urllib.request.urlopen(req_live, timeout=3.0) as resp:
            res_live = json.loads(resp.read().decode("utf-8"))
        assert res_live["success"] is True
        assert res_live["mode"] == "live"
        assert len(clear_calls) == 2
    finally:
        _SHUTDOWN_EVENT.clear()
        try:
            server.shutdown()
        except Exception:
            pass
        pipe.stop()


def test_capture_configures_mjpg_before_resolution_on_webcam(monkeypatch):
    """USB webcams must configure MJPG FOURCC before resolution/FPS so DirectShow/MSMF unlocks full FPS."""
    set_calls = []

    class _FakeCap:
        def isOpened(self) -> bool:
            return True

        def set(self, prop: int, val: float) -> bool:
            set_calls.append((prop, val))
            return True

        def read(self):
            return True, np.zeros((480, 640, 3), dtype=np.uint8)

        def release(self) -> None:
            pass

    monkeypatch.setattr("src.camera.capture.cv2.VideoCapture", lambda *args, **kwargs: _FakeCap())
    cam = OpenCVCamera(source=0, width=1280, height=720, fps=30.0, use_thread=False)
    try:
        props = [p for p, _ in set_calls]
        assert cv2.CAP_PROP_FOURCC in props
        assert cv2.CAP_PROP_FRAME_WIDTH in props
        assert cv2.CAP_PROP_FRAME_HEIGHT in props
        assert props.index(cv2.CAP_PROP_FOURCC) < props.index(cv2.CAP_PROP_FRAME_WIDTH)
        assert props.index(cv2.CAP_PROP_FOURCC) < props.index(cv2.CAP_PROP_FRAME_HEIGHT)
        mjpg_val = next(v for p, v in set_calls if p == cv2.CAP_PROP_FOURCC)
        assert mjpg_val == cv2.VideoWriter_fourcc(*"MJPG")
    finally:
        cam.release()


def test_frontend_app_js_syntax_and_controls_guards():
    """Validate JS syntax and verify target-clear, stream-cap, standby-click, and GraphCanvas method contracts."""
    js_dir = Path("src/multi_camera/static/js")
    app_js = js_dir / "app.js"
    graph_js = js_dir / "graph.js"
    content = app_js.read_text(encoding="utf-8")
    graph_content = graph_js.read_text(encoding="utf-8")

    node_bin = shutil.which("node")
    if node_bin:
        for js_file in sorted(js_dir.glob("*.js")):
            proc = subprocess.run([node_bin, "--check", str(js_file)], capture_output=True, text=True)
            assert proc.returncode == 0, f"{js_file.name} syntax error:\n{proc.stderr}"

    assert "closeMatrixStreams()" in content
    assert "_selectMjpegCameraIds(maxStreams = 3)" in content
    assert "_isClearingTarget" in content
    assert "isNonTextInput" in content
    assert "if (!isCurrentlyActive && !e.shiftKey)" in content
    assert "graphCanvas.render(" not in content, "clearTargetFn must call graphCanvas.draw(), not nonexistent render()"

    # Verify every method invoked on graphCanvas across UI JS files exists on GraphCanvas
    defined_methods = set(re.findall(r"^\s*(?:async\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*\(", graph_content, re.MULTILINE))
    for js_file in (app_js, js_dir / "camera.js", js_dir / "inspector.js"):
        src_text = js_file.read_text(encoding="utf-8")
        called_methods = set(re.findall(r"graphCanvas\.([A-Za-z_][A-Za-z0-9_]*)\s*\(", src_text))
        missing = called_methods - defined_methods
        assert not missing, f"{js_file.name} invokes missing GraphCanvas methods: {sorted(missing)}"
