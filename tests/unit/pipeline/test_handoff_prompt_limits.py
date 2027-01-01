"""Regression tests for cross-camera auto-handoff, prompt rate limits, and reliable accept/reject handling."""

from __future__ import annotations

import json
import time
import urllib.request

import numpy as np

from src.camera.capture import SyntheticCamera
from src.core.config import AppConfig
from src.core.multi_camera_types import CameraEdgeConfig, CameraNodeConfig, EdgeType, SourceType
from src.core.types import BoundingBox, Detection, DetectionResult, Embedding, TargetState
from src.identity.manager import IdentityManager
from src.multi_camera.camera_graph import CameraGraph
from src.multi_camera.ui_server import _SHUTDOWN_EVENT, run_ui_server
from src.pipeline.multi_camera_pipeline import MultiCameraPipeline
from src.tracking.byte_tracker import ByteTracker


class _ControlledDetector:
    def __init__(self) -> None:
        self._detections = []

    def set_person(self, x1: float, y1: float, x2: float, y2: float) -> None:
        self._detections = [
            Detection(box=BoundingBox(x1, y1, x2, y2), confidence=0.95, class_id=0, class_name="person")
        ]

    def clear(self) -> None:
        self._detections = []

    def detect(self, frame, frame_id: int = 0, timestamp_ms: float = 0.0) -> DetectionResult:
        return DetectionResult(detections=list(self._detections), frame_id=frame_id, timestamp_ms=timestamp_ms)


class _ConfigurableSimReID:
    """Returns unit embeddings whose cosine similarity to anchor [1, 0, 0, 0] is configurable per camera."""

    def __init__(self) -> None:
        self.sim = 1.0

    def extract(self, crop) -> Embedding:
        s = max(-1.0, min(1.0, float(self.sim)))
        orth = float(np.sqrt(max(0.0, 1.0 - s * s)))
        vec = np.array([s, orth, 0.0, 0.0], dtype=np.float32)
        return Embedding(vector=vec, model_name="mock_sim", version="1.0", crop_type="full")

    def extract_decomposed(self, crop):
        e = self.extract(crop)
        return e, e, e, e, e

    def extract_batch(self, crops):
        return [self.extract(c) for c in crops]


def _make_two_cam_pipeline(reid_extractor, match_thresh=0.60, reacq_thresh=0.65, auto_add_thresh=0.74):
    graph = CameraGraph()
    graph.add_node(CameraNodeConfig(camera_id="cam_A", name="Cam A", source="synthetic", source_type=SourceType.SYNTHETIC))
    graph.add_node(CameraNodeConfig(camera_id="cam_B", name="Cam B", source="synthetic", source_type=SourceType.SYNTHETIC))
    graph.add_edge(CameraEdgeConfig(source_camera_id="cam_A", target_camera_id="cam_B", edge_type=EdgeType.ADJACENT))

    cfg = AppConfig()
    cfg.reid.match_threshold = match_thresh
    cfg.reid.reacquisition_threshold = reacq_thresh
    cfg.reid.auto_add_threshold = auto_add_thresh
    cfg.reid.uncertain_band_min = 0.52
    cfg.reid.uncertain_band_max = 0.65
    cfg.multi_camera.search.confirmation_frames = 2
    cfg.multi_camera.search.handoff_prompt_cooldown_s = 20.0
    cfg.multi_camera.search.handoff_reject_cooldown_s = 30.0
    cfg.multi_camera.search.max_handoff_prompts = 1

    id_mgr = IdentityManager(
        reid_extractor=reid_extractor,
        similarity_threshold=match_thresh,
        reacquisition_threshold=reacq_thresh,
        auto_add_threshold=auto_add_thresh,
        min_margin=0.05,
    )
    det_a = _ControlledDetector()
    det_b = _ControlledDetector()

    pipe = MultiCameraPipeline(
        graph=graph,
        config=cfg,
        reid_extractor=reid_extractor,
        identity_manager=id_mgr,
        camera_factory=lambda n: SyntheticCamera(width=320, height=240, fps=30),
        tracker_factory=lambda: ByteTracker(track_thresh=0.4, match_thresh=0.5),
    )
    pa = pipe._get_or_create_pipeline("cam_A")
    pb = pipe._get_or_create_pipeline("cam_B")
    pa.detector = det_a
    pb.detector = det_b
    return pipe, det_a, det_b


def _seed_target_and_lose_on_cam_a(pipe, det_a, det_b, reid):
    det_a.set_person(50.0, 50.0, 150.0, 180.0)
    det_b.clear()
    reid.sim = 1.0
    pipe.step()
    tid = pipe.select_target_on_camera("cam_A", 100.0, 100.0)
    assert tid is not None
    pipe.step()

    # Target leaves Cam A -> enters search on Cam B
    det_a.clear()
    pipe.step()
    assert pipe.search_manager.is_searching


def test_cross_camera_handoff_auto_accepts_above_reacquisition_threshold():
    """Matches >= reacquisition_threshold (even below auto_add_threshold) must hand off automatically with no popup."""
    reid = _ConfigurableSimReID()
    pipe, det_a, det_b = _make_two_cam_pipeline(reid, match_thresh=0.60, reacq_thresh=0.65, auto_add_thresh=0.74)
    try:
        _seed_target_and_lose_on_cam_a(pipe, det_a, det_b, reid)

        # Candidate on Cam B scores 0.69 (above reacq=0.65, below auto_add=0.74)
        det_b.set_person(60.0, 60.0, 160.0, 190.0)
        reid.sim = 0.69
        for _ in range(4):
            pipe.step()

        assert pipe.active_camera_id == "cam_B"
        assert getattr(pipe, "_pending_handoff_cam", None) is None
        assert pipe._handoff_prompts_this_search == 0
    finally:
        pipe.stop()


def test_uncertain_handoff_prompt_preserves_state_and_enforces_reject_cooldown():
    """Pending prompt must survive subsequent steps on old camera, and Reject must block immediate re-prompting."""
    reid = _ConfigurableSimReID()
    pipe, det_a, det_b = _make_two_cam_pipeline(reid, match_thresh=0.60, reacq_thresh=0.70, auto_add_thresh=0.78)
    try:
        _seed_target_and_lose_on_cam_a(pipe, det_a, det_b, reid)

        # Borderline candidate in [0.60, 0.70) triggers UNCERTAIN confirmation prompt once
        det_b.set_person(60.0, 60.0, 160.0, 190.0)
        reid.sim = 0.63
        for _ in range(3):
            pipe.step()

        assert pipe.target_manager.target.state == TargetState.UNCERTAIN
        assert pipe._pending_handoff_cam == "cam_B"
        assert pipe._handoff_prompts_this_search == 1

        # Running more frames on old empty Cam A MUST NOT clobber UNCERTAIN -> SEARCHING
        for _ in range(5):
            pipe.step()
        assert pipe.target_manager.target.state == TargetState.UNCERTAIN
        assert pipe._pending_handoff_cam == "cam_B"

        # Operator clicks Reject -> clears prompt and enforces cooldown so it does NOT pop back up immediately
        assert pipe.reject_handoff() is True
        assert pipe._pending_handoff_cam is None
        assert pipe.target_manager.target.state == TargetState.SEARCHING

        # Next frames seeing the exact same borderline candidate must stay quiet (no spam loop!)
        for _ in range(8):
            pipe.step()
        assert pipe._pending_handoff_cam is None
        assert pipe._handoff_prompts_this_search == 1
    finally:
        pipe.stop()


def test_accept_handoff_via_api_switches_camera_and_blocks_immediate_bounce(tmp_path):
    """Accepting handoff via HTTP must clear pending_handoff in /api/status and prevent immediate ping-pong back."""
    reid = _ConfigurableSimReID()
    pipe, det_a, det_b = _make_two_cam_pipeline(reid, match_thresh=0.60, reacq_thresh=0.70, auto_add_thresh=0.78)
    graph_path = tmp_path / "camera_graph.json"
    pipe.graph.save(str(graph_path))

    server = run_ui_server(port=0, graph_file=str(graph_path), pipeline=pipe, block=False)
    port = server.server_address[1]
    auth_hdr = {"Authorization": f"Bearer {server.argus_access_token}"}
    try:
        _seed_target_and_lose_on_cam_a(pipe, det_a, det_b, reid)

        det_b.set_person(60.0, 60.0, 160.0, 190.0)
        reid.sim = 0.63
        for _ in range(3):
            pipe.step()

        req_before = urllib.request.Request(f"http://127.0.0.1:{port}/api/status", headers=auth_hdr)
        with urllib.request.urlopen(req_before, timeout=3.0) as resp:
            status_before = json.loads(resp.read().decode("utf-8"))
        assert status_before["pending_handoff"] is not None
        assert status_before["pending_handoff"]["camera_id"] == "cam_B"

        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/handoff/confirm",
            data=b"{}",
            headers={"Content-Type": "application/json", **auth_hdr},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            res = json.loads(resp.read().decode("utf-8"))
        assert res["success"] is True
        assert pipe.active_camera_id == "cam_B"
        assert pipe._pending_handoff_cam is None

        req_after = urllib.request.Request(f"http://127.0.0.1:{port}/api/status", headers=auth_hdr)
        with urllib.request.urlopen(req_after, timeout=3.0) as resp:
            status_after = json.loads(resp.read().decode("utf-8"))
        assert status_after["pending_handoff"] is None

        # Even if Cam B temporarily loses track and Cam A has a borderline sighting, ping-pong cooldown suppresses bounce back.
        det_b.clear()
        det_a.set_person(50.0, 50.0, 150.0, 180.0)
        for _ in range(6):
            pipe.step()
        assert pipe.active_camera_id == "cam_B"
        assert pipe._pending_handoff_cam is None
    finally:
        _SHUTDOWN_EVENT.clear()
        try:
            server.shutdown()
        except Exception:
            pass
        pipe.stop()
