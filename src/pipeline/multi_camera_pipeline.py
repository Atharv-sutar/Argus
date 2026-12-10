"""Unified surveillance pipeline coordinator with target-only gallery and graph-aware search."""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Callable, Dict, Generator, List, Optional, Tuple
import cv2
import numpy as np
import concurrent.futures
import functools

from src.camera.capture import OpenCVCamera, SyntheticCamera
from src.core.config import AppConfig
from src.core.interfaces import BaseCamera, BaseDetector, BaseTracker
from src.core.multi_camera_types import (
    CameraNodeConfig,
    CameraStatus,
    SearchProgress,
    SourceType,
    HandoffDecision,
)
from src.core.types import DetectionResult, Embedding, Target, TargetState, Track, TrackState, TrackResult, PipelineTelemetry
from src.detection import create_detector
from src.multi_camera.camera_graph import CameraGraph
from src.multi_camera.camera_node import CameraNode
from src.audit.logger import AuditLogger
from src.multi_camera.search_manager import SearchManager
from src.playback.controller import PlaybackController
from src.playback.route_recorder import RouteRecorder
from src.camera.video_file import VideoFileCamera
from src.pipeline.camera_worker import CameraWorker
from src.identity.manager import IdentityManager
from src.reid import PyTorchReIDExtractor, create_reid_extractor, is_reid_model_supported
from src.target.manager import TargetManager
from src.tracking import ByteTracker, BoTSORTTracker, create_tracker
from src.visualization.annotator import FrameAnnotator
from src.core.undo_stack import UndoStack
from src.forensic.clip_recorder import ForensicClipRecorder
from src.inference.device import (
    HardwareProfile,
    configure_torch_execution,
    detect_hardware_profile,
    get_gpu_memory_info,
    trim_gpu_memory,
)
from src.recording.manager import ContinuousRecordingManager

logger = logging.getLogger(__name__)


def _serialized(fn):
    """fixes.serialize_pipeline_access: run the wrapped method under the pipeline lock so the
    HTTP thread and the processing loop never mutate target / gallery / tracker state at once."""

    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        fixes = getattr(getattr(self, "config", None), "fixes", None)
        lock = getattr(self, "_pipeline_lock", None)
        if lock is not None and getattr(fixes, "serialize_pipeline_access", False):
            with lock:
                return fn(self, *args, **kwargs)
        return fn(self, *args, **kwargs)

    return wrapper


class MultiCameraPipeline:
    """
    Unified multi-camera surveillance pipeline.

    Key Invariants:
    1. Target-Only Multi-Image Gallery: Holds up to N appearance samples for the single
       actively tracked target. Manual entries are protected from eviction.
    2. Exact Vectorized Matching: All candidate matching is computed in-memory via max-similarity
       matrix multiplication against the target gallery.
    3. Active-Set Inference Scaling: Only the active camera (and adjacent neighbors during
       target loss) run detection and ReID. Standby cameras do not consume AI compute.
    4. Single & Multi-Camera Unification: A single-camera system is treated as a 1-node graph (0 edges),
       sharing identical tracking, gallery management, and UI logic.
    """

    def __init__(
        self,
        graph: CameraGraph,
        config: AppConfig,
        target_manager: Optional[TargetManager] = None,
        reid_extractor: Optional[PyTorchReIDExtractor] = None,
        detector_factory: Optional[Callable[[], BaseDetector]] = None,
        tracker_factory: Optional[Callable[[], BaseTracker]] = None,
        camera_factory: Optional[Callable[[CameraNodeConfig], BaseCamera]] = None,
        shared_detector: Optional[BaseDetector] = None,
        identity_manager: Optional[Any] = None,
        playback_controller: Optional[PlaybackController] = None,
        route_recorder: Optional[RouteRecorder] = None,
        audit_logger: Optional[AuditLogger] = None,
    ) -> None:
        self.graph = graph
        self.config = config
        self.search_config = config.multi_camera.search
        self.audit_logger = audit_logger

        # 0. Hardware Capability Profiling & Backend Optimization
        self.hardware_profile: HardwareProfile = detect_hardware_profile(
            requested_device=getattr(config.inference, "device", "auto"),
            engine_type=getattr(config.inference, "engine_type", "auto"),
            precision=getattr(config.inference, "precision", "auto"),
        )
        configure_torch_execution(self.hardware_profile)

        # 1. ReID Extractor
        if reid_extractor is not None:
            self.reid_extractor = reid_extractor
        elif identity_manager is not None and hasattr(identity_manager, "reid_extractor"):
            self.reid_extractor = identity_manager.reid_extractor
        else:
            self.reid_extractor = create_reid_extractor(
                config=config,
                hardware_profile=self.hardware_profile,
            )

        # 2. Identity Manager & Target Manager
        if identity_manager is not None:
            self.identity_manager = identity_manager
        else:
            if getattr(config, "storage", None) and config.storage.enabled:
                from src.identity.sqlite_store import SQLiteVectorStore
                vector_store = SQLiteVectorStore(db_path=config.storage.db_path)
            else:
                vector_store = None
                
            self.identity_manager = IdentityManager(
                reid_extractor=self.reid_extractor,
                vector_store=vector_store,
                similarity_threshold=config.reid.match_threshold,
                reacquisition_threshold=config.reid.reacquisition_threshold if hasattr(config.reid, 'reacquisition_threshold') else max(0.75, config.reid.match_threshold + 0.10),
                min_margin=config.reid.min_margin,
                auto_add_threshold=getattr(config.reid, 'auto_add_threshold', config.reid.match_threshold + 0.05),
                audit_logger=audit_logger,
            )
            
            # Load identities from database on startup
            if vector_store is not None:
                self.identity_manager.load_target_gallery()

        self.undo_stack = UndoStack(max_depth=10)
        self.identity_manager.undo_stack = self.undo_stack
        fixes_cfg = getattr(config, "fixes", None)
        self.identity_manager.reset_state_on_target_change = bool(getattr(fixes_cfg, "reset_state_on_target_change", False))
        self.identity_manager.auto_add_handles_time_reset = bool(getattr(fixes_cfg, "auto_add_handles_time_reset", False))

        if target_manager is not None:
            self.target_manager = target_manager
        else:
            self.target_manager = TargetManager(
                identity_manager=self.identity_manager,
                min_margin=config.reid.min_margin,
                audit_logger=audit_logger,
                undo_stack=self.undo_stack,
            )

        # 3. Factories
        self.playback_controller = playback_controller
        from src.playback.route_recorder import RouteRecorder
        self.route_recorder = route_recorder or RouteRecorder()
        self._shared_detector = shared_detector
        self._detector_factory = detector_factory or self._default_detector_factory
        self._tracker_factory = tracker_factory or self._default_tracker_factory
        self._camera_factory = camera_factory or self._default_camera_factory

        # Pre-initialize single shared detector to prevent duplicate model instances on GPU
        if self._shared_detector is None:
            self._shared_detector = self._detector_factory()

        # 4. Runtime state & Camera Workers
        self._nodes: Dict[str, CameraNode] = {}
        self._workers: Dict[str, CameraWorker] = {}
        self._annotators: Dict[str, FrameAnnotator] = {}

        # 5. Search manager
        self.search_manager = SearchManager(self.graph, self.search_config, audit_logger=self.audit_logger)
        self.search_manager.per_track_confirmation = bool(getattr(fixes_cfg, "per_track_handoff_confirmation", False))

        # 6. Active tracking state
        self._active_camera_id: Optional[str] = None
        self._suppressed_handoff_cam: Optional[str] = None
        self._suppressed_handoff_until: float = 0.0
        self._target_lost_timestamp: float = 0.0
        self._handoff_timestamp: float = 0.0
        self._pending_handoff_timestamp: float = 0.0
        self._last_handoff_prompt_time: float = 0.0
        self._handoff_prompts_this_search: int = 0
        self._rejected_handoff_cams: Dict[str, float] = {}
        self._rejected_handoff_tracks: Dict[Tuple[str, int], float] = {}
        self._handoff_source_cooldowns: Dict[str, float] = {}
        self._is_running: bool = True
        self._is_paused: bool = False
        self._pipeline_lock: threading.RLock = threading.RLock()
        self._worker_lock: threading.Lock = threading.Lock()
        import collections
        self._transit_history: collections.deque = collections.deque(maxlen=500)
        self._frame_count: int = 0
        raw_interval = getattr(config.reid, "extract_interval_frames", 3)
        if raw_interval is None or str(raw_interval).lower().strip() == "auto" or int(raw_interval) <= 0:
            self.reid_interval: int = self.hardware_profile.reid_extract_interval
        else:
            self.reid_interval: int = int(raw_interval)
        self._frame_lock: threading.Lock = threading.Lock()
        self._frame_cond: threading.Condition = threading.Condition(self._frame_lock)
        self._latest_jpegs: Dict[str, bytes] = {}
        self._frame_seqs: Dict[str, int] = {}
        self._stream_viewers: Dict[str, int] = {}
        self._last_candidate_scores: Dict[int, float] = {}
        self._switch_consensus: Dict[int, int] = {}
        self._current_track_misses: int = 0
        self._post_occlusion_reverify_pending: bool = False
        self._locked_track_blurred: bool = False
        self._bystander_history: Dict[Tuple[str, int], float] = {}
        self._initializing_workers: set = set()
        self._failed_worker_times: Dict[str, float] = {}
        self._pipeline_start_time: float = time.time()
        self._last_fps_time: float = time.time()
        self._last_fps_frames: int = 0
        self._current_fps: float = 0.0

        worker_threads = min(12, max(4, self.graph.node_count() * 2))
        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=worker_threads, thread_name_prefix="CamWorker")

        # 7. Reacquisition threshold (strictly higher than match_threshold)
        self._reacquisition_threshold: float = getattr(
            config.reid, 'reacquisition_threshold',
            max(0.75, config.reid.match_threshold + 0.10)
        )

        # 8. EvidenceEngine for temporal evidence accumulation (anti-scoop)
        from src.identity.evidence import EvidenceEngine
        self._evidence_engine = EvidenceEngine(
            window_size=5,
            min_similarity_threshold=config.reid.match_threshold,
            reacquisition_threshold=self._reacquisition_threshold,
            reacquisition_min_frames=3,
            min_margin_threshold=config.reid.min_margin,
            min_consistency_ratio=0.70,
        )

        # 9. Forensic clip recorder
        fcfg = self.config.forensic
        self.forensic_recorder = ForensicClipRecorder(
            target_fps=fcfg.target_fps,
            resolution=fcfg.resolution,
            max_memory_frames=fcfg.max_memory_frames
        )

        # 9.5 Continuous Recording NVR
        rcfg = getattr(self.config, "recording", None)
        if rcfg is not None:
            self.recording_manager = ContinuousRecordingManager(
                enabled=rcfg.enabled,
                output_dir=rcfg.output_dir,
                segment_duration_s=rcfg.segment_duration_s,
                max_storage_gb=rcfg.retention.max_storage_gb,
                max_age_days=rcfg.retention.max_age_days,
                cleanup_interval_s=rcfg.retention.cleanup_interval_s,
            )
        else:
            self.recording_manager = ContinuousRecordingManager(enabled=False)

        # 9.6 Decision Logger (diagnostic logging harness)
        from src.reid.decision_logger import DecisionLogger
        diag_cfg = getattr(self.config, "diagnostics", None)
        self.decision_logger = DecisionLogger(
            log_path=getattr(diag_cfg, "decision_log_path", "logs/decision_log.jsonl") if diag_cfg else "logs/decision_log.jsonl",
            enabled=getattr(diag_cfg, "decision_log", False) if diag_cfg else False,
        )

        storage_str = str(self.identity_manager.vector_store) if self.identity_manager and self.identity_manager.vector_store else 'None'
        
        # 10. Log Hardware Profile & Technology Stack
        tracker_type = getattr(config.tracking, "tracker_type", "botsort").lower()
        tracker_name = "BoT-SORT (GMC + Kalman [xc,yc,w,h] + Hungarian)" if "bot" in tracker_type else "ByteTracker (IoU based)"
        det_backend = config.detection.model_name
        det_batch_actual = getattr(self._shared_detector, "batch_size", self.hardware_profile.detection_batch_size)
        det_fp16 = getattr(self._shared_detector, "_use_fp16", False)
        if getattr(self, '_shared_detector', None) and hasattr(self._shared_detector, 'active_model_path'):
            det_backend = self._shared_detector.active_model_path
        reid_backend = getattr(self.reid_extractor, 'active_backend', 'PyTorch')
        reid_name = getattr(self.reid_extractor, 'model_name', type(self.reid_extractor).__name__) if self.reid_extractor else 'None'
        reid_batch_actual = getattr(self.reid_extractor, 'batch_size', self.hardware_profile.reid_batch_size) if self.reid_extractor else 0
        hp = self.hardware_profile
        logger.info("\n" + "=" * 60)
        logger.info("=== ARGUS HARDWARE-ADAPTIVE AI STACK INITIALIZED ===")
        logger.info(
            f"Hardware: {hp.device_name} | Tier={hp.tier} ({hp.tier_label}) | "
            f"TensorCores={hp.has_tensor_cores} | FP16={hp.use_fp16} | TF32={hp.use_tf32} | TRT={hp.tensorrt_available}"
        )
        logger.info(f"Detector: {config.detection.model_name} -> Active='{det_backend}' (batch={det_batch_actual}, fp16={det_fp16})")
        logger.info(f"Tracker:  {tracker_name}")
        logger.info(f"ReID:     {reid_name} (Backend={reid_backend}, batch={reid_batch_actual}, interval={self.reid_interval})")
        logger.info(f"Storage:  {storage_str}")
        logger.info("=" * 60 + "\n")

        # Sync nodes from graph
        self._sync_nodes_with_graph()

        # Pre-initialize enabled camera workers so live feeds start without delay
        self._initialize_enabled_workers()

    @property
    def is_running(self) -> bool:
        """Returns True if the pipeline is active and not stopped."""
        return self._is_running

    @property
    def _pipelines(self) -> Dict[str, CameraWorker]:
        """Backward-compatible alias for _workers."""
        return self._workers

    @property
    def identity(self) -> Optional[IdentityManager]:
        """The identity manager managing targets."""
        return self.target_manager.identity_manager if self.target_manager else None

    @property
    def gallery(self) -> Optional[IdentityManager]:
        """Backward-compatible alias: returns the IdentityManager which exposes
        size, max_size, manual_count, auto_count, get_thumbnails, remove_entry."""
        return self.target_manager.identity_manager if self.target_manager else None

    @property
    def last_candidate_scores(self) -> Dict[int, float]:
        """Real-time dictionary of track_id -> similarity score against the target gallery."""
        return dict(self._last_candidate_scores)

    @property
    def active_camera_id(self) -> Optional[str]:
        return self._active_camera_id

    @property
    def handoff_timestamp(self) -> float:
        return self._handoff_timestamp

    @property
    def target_state(self) -> str:
        """Current target state across the active camera."""
        if self.target_manager.target:
            return self.target_manager.target.state.value
        return "UNSELECTED"

    @property
    def transit_history(self) -> List[Dict[str, Any]]:
        return list(self._transit_history)

    @property
    def detector(self) -> BaseDetector:
        """The shared detection engine used across the multi-camera network."""
        if self._shared_detector is None:
            self._shared_detector = self._detector_factory()
        return self._shared_detector

    def _effective_detection_confidence(self) -> float:
        """With tracking.fix_association_cost on, YOLO runs below track_thresh so BoT-SORT's
        low-confidence association stage actually receives detections (new tracks are still
        only started from detections >= track_thresh)."""
        if getattr(self.config.tracking, "fix_association_cost", False):
            return float(min(
                self.config.detection.confidence_threshold,
                getattr(self.config.tracking, "low_conf_detection_threshold", 0.2),
            ))
        return float(self.config.detection.confidence_threshold)

    def _default_detector_factory(self) -> BaseDetector:
        if self._shared_detector is None:
            self._shared_detector = create_detector(
                config=self.config,
                hardware_profile=self.hardware_profile,
                confidence_override=self._effective_detection_confidence(),
            )
        return self._shared_detector

    def _default_tracker_factory(self) -> BaseTracker:
        return create_tracker(config=self.config, reid_extractor=self.reid_extractor)

    def _default_camera_factory(self, node_cfg: CameraNodeConfig) -> BaseCamera:
        if node_cfg.source_type == SourceType.SYNTHETIC or str(node_cfg.source).lower() == "synthetic":
            return SyntheticCamera(
                width=self.config.camera.width,
                height=self.config.camera.height,
                fps=self.config.camera.fps,
            )
        if node_cfg.source_type == SourceType.VIDEO_FILE or str(node_cfg.source).lower().endswith(('.mp4', '.avi', '.mkv')):
            with self._worker_lock:
                if self.playback_controller is None:
                    from src.playback.controller import PlaybackController
                    self.playback_controller = PlaybackController()
                    self.playback_controller.set_config(self.config)
            cam = VideoFileCamera(file_path=str(node_cfg.source))
            self.playback_controller.add_camera(node_cfg.camera_id, cam)
            return cam
        return OpenCVCamera(
            source=node_cfg.source,
            width=self.config.camera.width,
            height=self.config.camera.height,
            fps=self.config.camera.fps,
        )

    def _apply_node_config_update(
        self,
        cid: str,
        cfg: CameraNodeConfig,
        nodes: Dict[str, CameraNode],
        workers: Dict[str, CameraWorker],
        annotators: Dict[str, FrameAnnotator],
    ) -> None:
        """Applies updated CameraNodeConfig to an existing or new node and stops stale workers."""
        if cid in nodes:
            node = nodes[cid]
            old_cfg = node.config
            source_changed = (
                str(old_cfg.source) != str(cfg.source)
                or old_cfg.source_type != cfg.source_type
            )
            if source_changed or not cfg.enabled:
                if getattr(self, "recording_manager", None):
                    self.recording_manager.stop_camera_recording(cid)
                if getattr(self, "playback_controller", None):
                    self.playback_controller.cameras.pop(cid, None)
                worker = workers.pop(cid, None)
                if worker is not None:
                    try:
                        worker.stop()
                    except Exception as e:
                        logger.debug(f"Error stopping worker '{cid}': {e}")
                with self._frame_lock:
                    self._latest_jpegs.pop(cid, None)
                with self._worker_lock:
                    self._failed_worker_times.pop(cid, None)
            node.config = cfg
            if not cfg.enabled:
                node.mark_disabled()
            elif node.status == CameraStatus.DISABLED:
                node.mark_offline()
        else:
            node = CameraNode(cfg)
            if not cfg.enabled:
                node.mark_disabled()
            nodes[cid] = node
            annotators[cid] = FrameAnnotator(
                draw_fps=self.config.visualization.draw_fps,
                draw_boxes=self.config.visualization.draw_boxes,
                draw_ids=self.config.visualization.draw_ids,
                box_thickness=self.config.visualization.box_thickness,
                font_scale=self.config.visualization.font_scale,
            )

    def _sync_nodes_with_graph(self) -> None:
        """Instantiate/sync CameraNode and CameraWorker objects for all nodes in the graph."""
        graph_ids = set(self.graph.all_camera_ids())

        # Remove deleted nodes and cleanup caches
        for cid in list(self._nodes.keys()):
            if cid not in graph_ids:
                if getattr(self, "recording_manager", None):
                    self.recording_manager.stop_camera_recording(cid)
                worker = self._workers.pop(cid, None)
                if worker is not None:
                    try:
                        worker.stop()
                    except Exception as e:
                        logger.debug(f"Error stopping worker '{cid}': {e}")
                self._nodes.pop(cid, None)
                self._annotators.pop(cid, None)
                with self._frame_lock:
                    self._latest_jpegs.pop(cid, None)

        # Sync existing and new nodes
        for cid in graph_ids:
            cfg = self.graph.get_node(cid)
            if cfg:
                self._apply_node_config_update(
                    cid, cfg, self._nodes, self._workers, self._annotators
                )

    def _initialize_enabled_workers(self) -> None:
        """Pre-initializes workers for all enabled cameras in parallel background tasks so startup is instantaneous."""
        for cid, node in list(self._nodes.items()):
            if node.config.enabled:
                self._async_init_worker(cid)

    def _async_init_worker(self, camera_id: str) -> None:
        """Schedules camera worker initialization on the thread pool if not already running or recently failed."""
        if not self._is_running:
            return
        with self._worker_lock:
            if camera_id in self._workers or camera_id in self._initializing_workers:
                return
            # Failure cooldown: do not hammer failing hardware (10s backoff)
            last_fail = self._failed_worker_times.get(camera_id, 0.0)
            if time.time() - last_fail < 10.0:
                return
            self._initializing_workers.add(camera_id)

        def _do_init():
            try:
                if self._is_running:
                    self._get_or_create_worker(camera_id)
            finally:
                with self._worker_lock:
                    self._initializing_workers.discard(camera_id)

        try:
            self._executor.submit(_do_init)
        except RuntimeError:
            with self._worker_lock:
                self._initializing_workers.discard(camera_id)

    def _get_or_create_pipeline(self, camera_id: str) -> Optional[CameraWorker]:
        """Backward-compatible alias for _get_or_create_worker."""
        return self._get_or_create_worker(camera_id)

    def _get_or_create_worker(self, camera_id: str) -> Optional[CameraWorker]:
        """Lazy-instantiates CameraWorker for a given camera node without holding lock during I/O."""
        with self._worker_lock:
            if camera_id in self._workers:
                return self._workers[camera_id]

            node = self._nodes.get(camera_id)
            if node is None or not node.config.enabled:
                return None

        # Instantiate camera hardware OUTSIDE the lock so step() and other threads never freeze!
        try:
            camera = self._camera_factory(node.config)
            tracker = self._tracker_factory()
            annotator = self._annotators.get(camera_id) or FrameAnnotator()

            worker = CameraWorker(
                camera=camera,
                tracker=tracker,
                annotator=annotator,
                camera_id=camera_id,
                skip_duplicate_frames=getattr(self.config.tracking, "fix_association_cost", False),
            )
        except Exception as e:
            logger.warning(f"[MULTI-CAM] Failed to initialize worker for camera '{camera_id}': {e}")
            with self._worker_lock:
                self._failed_worker_times[camera_id] = time.time()
            node.mark_offline()
            return None

        with self._worker_lock:
            if camera_id in self._workers:
                try:
                    worker.stop()
                except Exception:
                    pass
                return self._workers[camera_id]

            self._workers[camera_id] = worker
            if camera.is_opened():
                node.mark_online()
                self._failed_worker_times.pop(camera_id, None)
                if getattr(self, "recording_manager", None) and self.recording_manager.enabled:
                    fps = float(getattr(node.config, "fps", None) or getattr(self.config.camera, "fps", 20.0) or 20.0)
                    width = int(getattr(node.config, "width", None) or getattr(self.config.camera, "width", 1280) or 1280)
                    height = int(getattr(node.config, "height", None) or getattr(self.config.camera, "height", 720) or 720)
                    self.recording_manager.start_camera_recording(
                        camera_id=camera_id,
                        source_type=node.config.source_type,
                        resolution=(width, height),
                        fps=fps,
                    )
            else:
                self._failed_worker_times[camera_id] = time.time()
                node.mark_offline()
            logger.info(f"[MULTI-CAM] Initialized camera worker for '{camera_id}' (source={node.config.source}, opened={camera.is_opened()})")
            return worker


    def get_telemetry(self) -> 'PipelineTelemetry':
        from src.core.types import PipelineTelemetry
        import time

        # Compute FPS
        now = time.time()
        elapsed = now - self._last_fps_time
        if elapsed >= 1.0 or (self._current_fps == 0.0 and self._frame_count > 0 and elapsed >= 0.1):
            frames_since = self._frame_count - self._last_fps_frames
            self._current_fps = frames_since / max(elapsed, 1e-4)
            self._last_fps_time = now
            self._last_fps_frames = self._frame_count

        # Measure GPU memory across all GPU runtimes (NVML with PyTorch fallback)
        gpu_mb, _, _ = get_gpu_memory_info()
        hp = getattr(self, "hardware_profile", None)
        det_backend = getattr(self._shared_detector, "active_model_path", "") if getattr(self, "_shared_detector", None) else ""
        reid_model = getattr(self.reid_extractor, "model_name", "") if getattr(self, "reid_extractor", None) else ""
        reid_backend = getattr(self.reid_extractor, "active_backend", "") if getattr(self, "reid_extractor", None) else ""
        hw_info = (
            hp.to_telemetry_dict(
                vram_used_mb=gpu_mb,
                detector_backend=str(det_backend),
                reid_model=str(reid_model),
                reid_backend=str(reid_backend),
            )
            if hp is not None
            else None
        )

        statuses = {
            cid: node.status.value for cid, node in self._nodes.items() if node.status
        }
        
        gallery = self.gallery
        target = self.target_manager.target
        
        return PipelineTelemetry(
            active_camera_id=self.active_camera_id,
            target_state=self.target_state,
            target_track_id=target.track_id if target else None,
            camera_statuses=statuses,
            search_progress=self.get_search_progress().to_dict() if self.get_search_progress() else None,
            gallery_size=gallery.size if gallery else 0,
            gallery_max=gallery.max_size if gallery else 0,
            gallery_manual=gallery.manual_count if gallery else 0,
            gallery_auto=gallery.auto_count if gallery else 0,
            fps=round(self._current_fps, 1),
            gpu_memory_mb=round(gpu_mb, 1),
            candidate_scores={str(k): v for k, v in self.last_candidate_scores.items()},
            transit_history=self.transit_history,
            uptime_s=round(now - self._pipeline_start_time, 1),
            forensic_recording=self.forensic_recorder.is_recording,
            forensic_duration_s=round(self.forensic_recorder.duration_seconds, 1),
            forensic_frames=self.forensic_recorder.frame_count,
            recording_stats=self.recording_manager.get_storage_stats() if getattr(self, "recording_manager", None) else None,
            hardware_info=hw_info,
        )

    def get_camera_status(self, camera_id: str) -> Optional[CameraStatus]:
        node = self._nodes.get(camera_id)
        return node.status if node else None

    def get_search_progress(self) -> SearchProgress:
        return self.search_manager.get_progress()

    @_serialized
    def select_target_on_camera(
        self, camera_id: str, x: float, y: float, norm_x: Optional[float] = None, norm_y: Optional[float] = None
    ) -> Optional[int]:
        """
        Manually select target at pixel or normalized coordinates on the specified camera.
        Resets gallery and seeds it with the newly clicked person crop.
        """
        self._sync_nodes_with_graph()
        self.set_active_camera(camera_id)
        worker = self._get_or_create_worker(camera_id)
        if worker is None:
            logger.warning(f"Cannot select target: camera '{camera_id}' unavailable")
            return None

        # 1. Obtain best frame without advancing a paused video stream
        frame_to_process = worker._last_frame
        if frame_to_process is None and worker.camera.is_opened():
            success, frame, ts_ms = worker.read_frame()
            if success and frame is not None:
                frame_to_process = frame
                worker._last_frame = frame

        if frame_to_process is None:
            return None

        frame_h, frame_w = frame_to_process.shape[:2]
        tol = self._point_tolerance(frame_w)

        # 2. Convert normalized coordinates if provided or if (x, y) in [0.0, 1.0]
        if norm_x is not None and norm_y is not None:
            real_x = float(norm_x * frame_w)
            real_y = float(norm_y * frame_h)
        elif 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and frame_w > 1 and frame_h > 1:
            real_x = float(x * frame_w)
            real_y = float(y * frame_h)
        else:
            real_x = float(x)
            real_y = float(y)

        # 3. First attempt: match against existing active tracks with frame-proportional tolerance
        selected_id = None
        if worker._last_track_result is not None and worker._last_track_result.tracks:
            selected_id = self.target_manager.start_new_investigation_by_point(
                x=real_x,
                y=real_y,
                track_result=worker._last_track_result,
                frame=frame_to_process,
                camera_id=camera_id,
                proximity_tolerance=tol,
            )

        # 4. Fallback: if no active track matches, run detection directly on frame
        if selected_id is None:
            ts_ms = time.time() * 1000.0
            if self.playback_controller:
                ts_ms = self.playback_controller.current_time_ms
            elif worker._last_track_result:
                ts_ms = worker._last_track_result.timestamp_ms

            det_res = None
            try:
                if hasattr(worker, "detector"):
                    det_res = worker.detector.detect(frame_to_process, timestamp_ms=ts_ms)
                elif self._shared_detector is not None:
                    batch_res = self._shared_detector.detect_batch([frame_to_process], frame_ids=[self._frame_count], timestamps_ms=[ts_ms])  # type: ignore
                    det_res = batch_res[0] if batch_res else None
                else:
                    det_res = self._default_detector_factory().detect(frame_to_process, timestamp_ms=ts_ms)
            except Exception as e:
                logger.error(f"[MULTI-CAM] Detection failure: {e}")

            if det_res is not None and det_res.detections:
                best_det = None
                best_dist = float("inf")
                for det in det_res.detections:
                    b = det.box
                    if b.x1 <= real_x <= b.x2 and b.y1 <= real_y <= b.y2:
                        best_det = det
                        best_dist = 0.0
                        break
                    elif (b.x1 - tol) <= real_x <= (b.x2 + tol) and (b.y1 - tol) <= real_y <= (b.y2 + tol):
                        cx = (b.x1 + b.x2) / 2.0
                        cy = (b.y1 + b.y2) / 2.0
                        dist = ((real_x - cx) ** 2 + (real_y - cy) ** 2) ** 0.5
                        if dist < best_dist:
                            best_dist = dist
                            best_det = det

                if best_det is not None:
                    track_res = worker.process_frame(frame_to_process, ts_ms, det_res)
                    selected_id = self.target_manager.start_new_investigation_by_point(
                        x=real_x,
                        y=real_y,
                        track_result=track_res,
                        frame=frame_to_process,
                        camera_id=camera_id,
                        proximity_tolerance=tol,
                    )
                    if selected_id is None:
                        existing_tracks = list(getattr(track_res, "tracks", []) or [])
                        synth_id = max((t.track_id for t in existing_tracks), default=0) + 1
                        synth_track = Track(
                            track_id=synth_id,
                            box=best_det.box,
                            state=TrackState.TRACKED,
                            confidence=best_det.confidence,
                        )
                        synth_res = TrackResult(
                            tracks=existing_tracks + [synth_track],
                            frame_id=getattr(track_res, "frame_id", 1),
                            timestamp_ms=ts_ms,
                        )
                        worker._last_track_result = synth_res
                        self.target_manager.start_new_investigation(
                            track_id=synth_id,
                            track_result=synth_res,
                            frame=frame_to_process,
                            camera_id=camera_id,
                        )
                        selected_id = synth_id

        if selected_id is not None:
            # Forensic trail & transit reset: clear old target's history
            self._transit_history.clear()
            if getattr(self, "_bystander_history", None) is not None:
                self._bystander_history.clear()
            if self.route_recorder:
                self.route_recorder.clear()
            if getattr(self, "forensic_recorder", None) and hasattr(self.forensic_recorder, "discard"):
                self.forensic_recorder.discard()
            if self._reset_state_enabled():
                self._reset_target_runtime_state()
            self._active_camera_id = camera_id
            self._suppressed_handoff_cam = None
            self._suppressed_handoff_until = 0.0
            self.search_manager.reset()
            if camera_id in self._nodes:
                self._nodes[camera_id].mark_active_target()
            self._transit_history.append({
                "camera_id": camera_id,
                "timestamp": time.time(),
                "event": "TARGET_SELECTED",
                "track_id": selected_id,
            })
            self.forensic_recorder.start_recording(selected_id, camera_id)

            if self.route_recorder:
                stream_ts = 0.0
                if self.playback_controller:
                    stream_ts = self.playback_controller.current_time_ms
                elif worker._last_track_result:
                    stream_ts = worker._last_track_result.timestamp_ms
                else:
                    stream_ts = time.time() * 1000.0

                b = (0, 0, 0, 0)
                if worker._last_track_result:
                    for t in worker._last_track_result.tracks:
                        if t.track_id == selected_id:
                            b = (int(t.box.x1), int(t.box.y1), int(t.box.width), int(t.box.height))
                            break
                self.route_recorder.log_event(camera_id, selected_id, stream_ts, "enter", b, 1.0, False)

            logger.info(
                f"[MULTI-CAM] Target selected on camera '{camera_id}' | Tracker={selected_id} | Gallery seeded."
            )
            return selected_id
        return None

    @_serialized
    def correct_target_on_camera(
        self, camera_id: str, x: float, y: float, norm_x: Optional[float] = None, norm_y: Optional[float] = None
    ) -> Optional[int]:
        """
        Corrects target by clicking on coordinates. Preserves existing gallery.
        """
        self._sync_nodes_with_graph()
        worker = self._get_or_create_worker(camera_id)
        if worker is None:
            return None

        frame_to_process = worker._last_frame
        if frame_to_process is None and worker.camera.is_opened():
            success, frame, ts_ms = worker.read_frame()
            if success and frame is not None:
                frame_to_process = frame
                worker._last_frame = frame

        if frame_to_process is None:
            return None

        frame_h, frame_w = frame_to_process.shape[:2]
        tol = self._point_tolerance(frame_w)

        if norm_x is not None and norm_y is not None:
            real_x = float(norm_x * frame_w)
            real_y = float(norm_y * frame_h)
        elif 0.0 <= x <= 1.0 and 0.0 <= y <= 1.0 and frame_w > 1 and frame_h > 1:
            real_x = float(x * frame_w)
            real_y = float(y * frame_h)
        else:
            real_x = float(x)
            real_y = float(y)

        selected_id = None
        if worker._last_track_result is not None and worker._last_track_result.tracks:
            selected_id = self.target_manager.correct_target_by_point(
                x=real_x,
                y=real_y,
                track_result=worker._last_track_result,
                frame=frame_to_process,
                camera_id=camera_id,
                proximity_tolerance=tol,
            )

        if selected_id is None:
            ts_ms = time.time() * 1000.0
            if self.playback_controller:
                ts_ms = self.playback_controller.current_time_ms
            elif worker._last_track_result:
                ts_ms = worker._last_track_result.timestamp_ms

            det_res = None
            try:
                if hasattr(worker, "detector"):
                    det_res = worker.detector.detect(frame_to_process, timestamp_ms=ts_ms)
                elif self._shared_detector is not None:
                    batch_res = self._shared_detector.detect_batch([frame_to_process], frame_ids=[self._frame_count], timestamps_ms=[ts_ms])
                    det_res = batch_res[0] if batch_res else None
                else:
                    det_res = self._default_detector_factory().detect(frame_to_process, timestamp_ms=ts_ms)
            except Exception as e:
                logger.error(f"[MULTI-CAM] Detection failure: {e}")

            if det_res is not None and det_res.detections:
                best_det = None
                best_dist = float("inf")
                for det in det_res.detections:
                    b = det.box
                    if b.x1 <= real_x <= b.x2 and b.y1 <= real_y <= b.y2:
                        best_det = det
                        best_dist = 0.0
                        break
                    elif (b.x1 - tol) <= real_x <= (b.x2 + tol) and (b.y1 - tol) <= real_y <= (b.y2 + tol):
                        cx = (b.x1 + b.x2) / 2.0
                        cy = (b.y1 + b.y2) / 2.0
                        dist = ((real_x - cx) ** 2 + (real_y - cy) ** 2) ** 0.5
                        if dist < best_dist:
                            best_dist = dist
                            best_det = det

                if best_det is not None:
                    track_res = worker.process_frame(frame_to_process, ts_ms, det_res)
                    selected_id = self.target_manager.correct_target_by_point(
                        x=real_x,
                        y=real_y,
                        track_result=track_res,
                        frame=frame_to_process,
                        camera_id=camera_id,
                        proximity_tolerance=tol,
                    )
                    if selected_id is None:
                        existing_tracks = list(getattr(track_res, "tracks", []) or [])
                        synth_id = max((t.track_id for t in existing_tracks), default=0) + 1
                        synth_track = Track(
                            track_id=synth_id,
                            box=best_det.box,
                            state=TrackState.TRACKED,
                            confidence=best_det.confidence,
                        )
                        synth_res = TrackResult(
                            tracks=existing_tracks + [synth_track],
                            frame_id=getattr(track_res, "frame_id", 1),
                            timestamp_ms=ts_ms,
                        )
                        worker._last_track_result = synth_res
                        self.target_manager.correct_target(
                            track_id=synth_id,
                            track_result=synth_res,
                            frame=frame_to_process,
                            camera_id=camera_id,
                        )
                        selected_id = synth_id

        if selected_id is not None:
            self._active_camera_id = camera_id
            self._suppressed_handoff_cam = None
            self._suppressed_handoff_until = 0.0
            self.search_manager.reset()
            if camera_id in self._nodes:
                self._nodes[camera_id].mark_active_target()
            self._transit_history.append({
                "camera_id": camera_id,
                "timestamp": time.time(),
                "event": "TARGET_CORRECTED",
                "track_id": selected_id,
            })
            if self.route_recorder:
                stream_ts = 0.0
                if self.playback_controller:
                    stream_ts = self.playback_controller.current_time_ms
                elif worker._last_track_result:
                    stream_ts = worker._last_track_result.timestamp_ms
                else:
                    stream_ts = time.time() * 1000.0

                b = (0, 0, 0, 0)
                if worker._last_track_result:
                    for t in worker._last_track_result.tracks:
                        if t.track_id == selected_id:
                            b = (int(t.box.x1), int(t.box.y1), int(t.box.width), int(t.box.height))
                            break
                self.route_recorder.log_event(camera_id, selected_id, stream_ts, "correction", b, 1.0, True)

            logger.info(
                f"[MULTI-CAM] Target corrected on camera '{camera_id}' | Tracker={selected_id} | Gallery preserved."
            )
            return selected_id
        return None


    @_serialized
    def select_target_by_id(self, camera_id: str, track_id: int) -> bool:
        """
        Manually select target by track ID on the specified camera.
        Resets gallery and seeds it with the newly chosen person crop.
        """
        self._sync_nodes_with_graph()
        worker = self._get_or_create_worker(camera_id)
        if worker is None:
            return False

        if worker._last_track_result is None and worker.camera.is_opened():
            success, frame, ts_ms = worker.read_frame()
            if success and frame is not None:
                det_res = self._default_detector_factory().detect(frame, timestamp_ms=ts_ms)
                worker.process_frame(frame, ts_ms, det_res)

        if worker._last_track_result is None or worker._last_frame is None:
            return False

        ok = self.target_manager.start_new_investigation(
            track_id=track_id,
            track_result=worker._last_track_result,
            frame=worker._last_frame,
            camera_id=camera_id,
        )
        if ok:
            # Forensic trail & transit reset: clear old target's history
            self._transit_history.clear()
            if getattr(self, "_bystander_history", None) is not None:
                self._bystander_history.clear()
            if self.route_recorder:
                self.route_recorder.clear()
            if getattr(self, "forensic_recorder", None) and hasattr(self.forensic_recorder, "discard"):
                self.forensic_recorder.discard()
            if self._reset_state_enabled():
                self._reset_target_runtime_state()
            self._active_camera_id = camera_id
            self._suppressed_handoff_cam = None
            self._suppressed_handoff_until = 0.0
            self.search_manager.reset()
            if camera_id in self._nodes:
                self._nodes[camera_id].mark_active_target()
            self._transit_history.append({
                "camera_id": camera_id,
                "timestamp": time.time(),
                "event": "TARGET_SELECTED",
                "track_id": track_id,
            })
            self.forensic_recorder.start_recording(track_id, camera_id)
            if self.route_recorder and worker._last_track_result:
                b = (0,0,0,0)
                for tr in worker._last_track_result.tracks:
                    if tr.track_id == track_id:
                        bx = tr.box
                        b = (int(bx.x1), int(bx.y1), int(bx.width), int(bx.height))
                        break
                self.route_recorder.log_event(camera_id, track_id, worker._last_track_result.timestamp_ms, "enter", b, 1.0, False)
            logger.info(
                f"[MULTI-CAM] Target selected by ID on camera '{camera_id}' | Tracker={track_id} | Gallery seeded."
            )
        return ok

    @_serialized
    def correct_target_by_id(self, camera_id: str, track_id: int) -> bool:
        """
        Corrects the target lock to a different track ID on the specified camera.
        Appends to the existing gallery instead of resetting it.
        """
        self._sync_nodes_with_graph()
        worker = self._get_or_create_worker(camera_id)
        if worker is None:
            return False

        if worker._last_track_result is None and worker.camera.is_opened():
            success, frame, ts_ms = worker.read_frame()
            if success and frame is not None:
                det_res = self._default_detector_factory().detect(frame, timestamp_ms=ts_ms)
                worker.process_frame(frame, ts_ms, det_res)

        if worker._last_track_result is None or worker._last_frame is None:
            return False

        ok = self.target_manager.correct_target(
            track_id=track_id,
            track_result=worker._last_track_result,
            frame=worker._last_frame,
            camera_id=camera_id,
        )
        if ok:
            self._active_camera_id = camera_id
            self.search_manager.reset()
            if camera_id in self._nodes:
                self._nodes[camera_id].mark_active_target()
            self._transit_history.append({
                "camera_id": camera_id,
                "timestamp": time.time(),
                "event": "TARGET_CORRECTED",
                "track_id": track_id,
            })
            if self.route_recorder and worker._last_track_result:
                b = (0,0,0,0)
                for tr in worker._last_track_result.tracks:
                    if tr.track_id == track_id:
                        bx = tr.box
                        b = (int(bx.x1), int(bx.y1), int(bx.width), int(bx.height))
                        break
                self.route_recorder.log_event(camera_id, track_id, worker._last_track_result.timestamp_ms, "correction", b, 1.0, True)
            logger.info(
                f"[MULTI-CAM] Target corrected by ID on camera '{camera_id}' | Tracker={track_id} | Gallery preserved."
            )
        return ok

    @_serialized
    def add_manual_target_sample(self, camera_id: Optional[str] = None) -> bool:
        """
        Human-confirmed manual capture: adds the current locked target's appearance crop
        to the target gallery as a protected entry (is_manual=True).
        """
        target = self.target_manager.target
        if not self.target_manager.is_active() or target.track_id is None:
            logger.warning("[MULTI-CAM] Cannot add manual sample: no target currently locked.")
            return False

        cam_id = camera_id or self._active_camera_id
        if not cam_id:
            return False

        worker = self._workers.get(cam_id)
        if worker is None or worker._last_frame is None or worker._last_track_result is None:
            return False

        # Find current target track
        target_track: Optional[Track] = None
        for track in worker._last_track_result.tracks:
            if track.track_id == target.track_id:
                target_track = track
                break

        if target_track is None and target.last_known_box is not None:
            # Fall back to last known box if track dropped for a frame
            box = target.last_known_box
        elif target_track is not None:
            box = target_track.box
        else:
            return False

        crop = worker.extract_crop(worker._last_frame, box)
        if crop is None or crop.size == 0:
            return False

        added = self.target_manager.add_manual_sample(
            crop=crop,
            camera_id=cam_id,
            timestamp_ms=worker._last_track_result.timestamp_ms,
            frame_id=worker._last_track_result.frame_id,
        )
        return added

    @_serialized
    def clear_target(self) -> None:
        """Clear the target and purge its appearance gallery."""
        if self._reset_state_enabled():
            self._reset_target_runtime_state()

        self.target_manager.clear()
        self._evidence_engine.clear()
        for node in self._nodes.values():
            if node.is_online:
                node.mark_online()
        if not self._active_camera_id or self._active_camera_id not in self._nodes:
            enabled_ids = [cid for cid in self.graph.all_camera_ids() if cid in self._nodes and self._nodes[cid].config.enabled]
            self._active_camera_id = enabled_ids[0] if enabled_ids else None
        self._suppressed_handoff_cam = None
        self._suppressed_handoff_until = 0.0
        self._reset_handoff_throttles()
        self.search_manager.reset()
        self._deactivate_search_cameras()
        self._last_candidate_scores.clear()
        with self._worker_lock:
            for worker in self._workers.values():
                worker.current_target = Target(state=TargetState.UNSELECTED)
            worker_items = list(self._workers.items())
        self._transit_history.clear()
        if getattr(self, "_bystander_history", None) is not None:
            self._bystander_history.clear()
        if self.route_recorder:
            self.route_recorder.clear()

        if getattr(self, "playback_controller", None):
            max_dur = getattr(self.playback_controller, "max_duration_ms", 0.0) or 0.0
            cur_ms = getattr(self.playback_controller, "current_time_ms", 0.0) or 0.0
            # At EOF, forcing is_playing=True stalls in PlaybackController.step(); only resume mid-stream.
            if max_dur <= 0.0 or cur_ms < (max_dur - 50.0):
                self.playback_controller.is_playing = True

        # Re-render cached frames without target overlay so paused/EOF UI clears immediately.
        refreshed_frames: Dict[str, Tuple[Optional[np.ndarray], Optional[bytes]]] = {}
        for cid, worker in worker_items:
            raw_frame = getattr(worker, "_last_frame", None)
            if raw_frame is None and getattr(worker, "camera", None) is not None:
                raw_frame = getattr(worker.camera, "_latest_frame", None)
            if raw_frame is None:
                continue
            clean_frame = raw_frame
            if cid == self._active_camera_id and hasattr(worker, "annotate"):
                try:
                    clean_frame = worker.annotate(
                        raw_frame,
                        getattr(worker, "_last_track_result", None) or TrackResult(tracks=[]),
                        None,
                        candidate_similarities={},
                    )
                except Exception:
                    clean_frame = raw_frame
            jpeg_buf = self._encode_stream_jpeg(clean_frame, quality=60)
            refreshed_frames[cid] = (clean_frame, jpeg_buf)

        frame_cond, frame_seqs = self._ensure_frame_sync()
        with frame_cond:
            self._latest_jpegs.clear()
            for cid, node in self._nodes.items():
                clean_frame, jpeg_buf = refreshed_frames.get(cid, (None, None))
                node.last_frame = clean_frame
                if jpeg_buf is not None:
                    self._latest_jpegs[cid] = jpeg_buf
                frame_seqs[cid] = frame_seqs.get(cid, 0) + 1
            frame_cond.notify_all()

        if getattr(self, "forensic_recorder", None) and hasattr(self.forensic_recorder, "discard"):
            self.forensic_recorder.discard()
        trim_gpu_memory()

        logger.info("[MULTI-CAM] Target cleared and gallery purged.")

    @_serialized
    def undo_last_action(self) -> Optional[dict]:
        if not hasattr(self, "undo_stack") or not self.undo_stack:
            return None
        action = self.undo_stack.pop_undo()
        if not action:
            return None
            
        if action.action_type == "target_correction":
            self.target_manager.undo_target_correction(action.reverse_data)
        elif action.action_type == "gallery_remove":
            self.identity_manager.undo_gallery_remove(action.reverse_data)
            
        return {"action_type": action.action_type}

    @_serialized
    def redo_last_action(self) -> Optional[dict]:
        if not hasattr(self, "undo_stack") or not self.undo_stack:
            return None
        action = self.undo_stack.pop_redo()
        if not action:
            return None
            
        if action.action_type == "target_correction":
            self.target_manager.redo_target_correction(action.forward_data)
        elif action.action_type == "gallery_remove":
            self.identity_manager.redo_gallery_remove(action.forward_data)
            
        return {"action_type": action.action_type}

    @_serialized
    def step(self) -> Dict[str, Tuple[Optional[np.ndarray], Optional[TrackResult], Optional[Target]]]:
        """
        Executes a single processing step across the multi-camera network concurrently.
        """
        if not self._is_running or self._is_paused:
            return {}
            
        if getattr(self, "playback_controller", None) and not self.playback_controller.is_playing:
            time.sleep(0.01)  # Throttle to prevent 100% CPU usage while paused
            return {}


        self._frame_count += 1
        now = time.time()
        results: Dict[str, Tuple[Optional[np.ndarray], Optional[TrackResult], Optional[Target]]] = {}

        # 1. Default active camera if none selected or if removed
        if not self._active_camera_id or self._active_camera_id not in self._nodes:
            enabled_ids = [cid for cid in self.graph.all_camera_ids() if cid in self._nodes and self._nodes[cid].config.enabled]
            self._active_camera_id = enabled_ids[0] if enabled_ids else None

        # 2. Gather Phase 1 Tasks: I/O and AI Inference
        tasks = []
        active_cam_id = self._active_camera_id
        active_worker = self._workers.get(active_cam_id) if active_cam_id else None
        if active_worker is None and active_cam_id:
            self._async_init_worker(active_cam_id)

        if active_cam_id and active_worker and active_worker.camera.is_opened():
            tasks.append((active_cam_id, active_worker, "active"))

        target_is_lost = (
            self.target_manager.is_active()
            and self.target_manager.target.state in (
                TargetState.LOST,
                TargetState.UNCERTAIN,
                TargetState.SEARCHING,
                TargetState.REJECTED,
            )
        )
        search_cams_to_process = set()

        if self.search_manager.is_searching:
            search_cams_to_process.update(self.search_manager.get_progress().active_cameras)

        for search_cam_id in search_cams_to_process:
            if search_cam_id == active_cam_id:
                continue
            s_worker = self._workers.get(search_cam_id)
            if s_worker is None:
                self._async_init_worker(search_cam_id)
            elif s_worker.camera.is_opened():
                tasks.append((search_cam_id, s_worker, "search"))

        active_and_search = {t[0] for t in tasks}

        for cid, node in self._nodes.items():
            if cid not in active_and_search and node.config.enabled:
                worker = self._workers.get(cid)
                if worker is None:
                    self._async_init_worker(cid)
                elif worker.camera.is_opened():
                    tasks.append((cid, worker, "standby"))

        def _task_acquire(cid: str, worker: CameraWorker, role: str):
            success, frame, ts_ms = worker.read_frame()
            if not success or frame is None:
                return cid, role, None, ts_ms
            return cid, role, frame, ts_ms

        # Execute Phase 1: Parallel Acquisition
        acquired_results = {}
        if len(tasks) == 1:
            cid, w, role = tasks[0]
            try:
                acquired_results[cid] = _task_acquire(cid, w, role)
            except Exception as e:
                logger.error(f"[MULTI-CAM] Camera worker error on {cid}: {e}")
                acquired_results[cid] = (cid, role, None, 0.0)
        elif tasks:
            acq_futures = {self._executor.submit(_task_acquire, cid, w, role): cid for cid, w, role in tasks}
            for future in concurrent.futures.as_completed(acq_futures):
                cid = acq_futures[future]
                try:
                    acquired_results[cid] = future.result()
                except Exception as e:
                    logger.error(f"[MULTI-CAM] Camera worker error on {cid}: {e}")
                    role = next((r for c, _, r in tasks if c == cid), "error")
                    acquired_results[cid] = (cid, role, None, 0.0)

        # tracking.fix_association_cost: drop cameras whose frame did not change since the
        # last step so the tracker (Kalman predict) never sees the same frame twice.
        duplicate_cams = set()
        if getattr(self.config.tracking, "fix_association_cost", False):
            for cid in list(acquired_results.keys()):
                w = self._workers.get(cid)
                if w is not None and getattr(w, "last_read_duplicate", False):
                    duplicate_cams.add(cid)
                    del acquired_results[cid]
            if duplicate_cams and not acquired_results:
                # Nothing new anywhere: this step did not happen (keeps ReID cadence in camera frames).
                self._frame_count -= 1
                time.sleep(0.002)
                return {}

        # Single-stream continuous recording tap for live surveillance feeds
        if getattr(self, "recording_manager", None) and self.recording_manager.enabled:
            for cid, res in acquired_results.items():
                if len(res) >= 4 and res[2] is not None:
                    self.recording_manager.feed_frame(cid, res[2], res[3])

        # Execute Phase 2: Cross-Camera Batched YOLO Inference
        yolo_frames = []
        yolo_meta = []
        det_map = {}
        
        # Deterministic camera order: active camera first, then search cameras
        ordered_cids = []
        if active_cam_id and active_cam_id in acquired_results:
            ordered_cids.append(active_cam_id)
        for cid in sorted(acquired_results.keys()):
            if cid != active_cam_id and cid not in ordered_cids:
                ordered_cids.append(cid)

        for cid in ordered_cids:
            _, role, frame, ts_ms = acquired_results[cid]
            if frame is not None and role in ("active", "search"):
                worker = self._workers.get(cid)
                if worker and hasattr(worker, "detector"):
                    # Testing backdoor: if a mock detector is attached to the worker, use it directly
                    det_map[cid] = worker.detector.detect(frame, self._frame_count, ts_ms)
                else:
                    yolo_frames.append(frame)
                    yolo_meta.append((cid, ts_ms))
        
        if yolo_frames:
            batch_det_results = self.detector.detect_batch(
                frames=yolo_frames,
                frame_ids=[self._frame_count] * len(yolo_frames),
                timestamps_ms=[ts for _, ts in yolo_meta]
            )
            for meta, det_res in zip(yolo_meta, batch_det_results):
                det_map[meta[0]] = det_res

        # Execute Phase 2.5: Cross-Camera Batched ReID Extraction for Tracking
        cam_det_embeddings: Dict[str, List[Optional[Embedding]]] = {}
        reid_weight = getattr(self.config.tracking, "reid_weight", 0.0)
        event_driven_reid = getattr(self.config.reid, "event_driven_reid", True)
        target = self.target_manager.target
        target_lost_or_uncertain = (target is not None and target.state in (TargetState.LOST, TargetState.UNCERTAIN))

        should_extract_tracking_reid = (
            self.reid_extractor is not None and reid_weight > 0.0 and (
                not event_driven_reid or
                target_lost_or_uncertain or
                self.search_manager.is_searching or
                (self._frame_count % self.reid_interval == 0)
            )
        )

        if should_extract_tracking_reid:
            crops_to_batch: List[np.ndarray] = []
            crop_mapping: List[Tuple[str, int]] = []

            for cid, det_res in det_map.items():
                worker = self._workers.get(cid)
                if worker and getattr(worker.tracker, "reid_extractor", None) is None:
                    continue
                _, _, frame, _ = acquired_results.get(cid, (None, None, None, 0.0))
                if frame is not None and det_res and det_res.detections:
                    valid_dets = [d for d in det_res.detections if d.box.area >= self.config.tracking.min_box_area]
                    high_dets = [d for d in valid_dets if d.confidence >= self.config.tracking.track_thresh]
                    cam_det_embeddings[cid] = [None] * len(high_dets)

                    for idx, d in enumerate(high_dets):
                        x1, y1, x2, y2 = map(int, d.box.as_xyxy())
                        x1, y1 = max(0, x1), max(0, y1)
                        x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
                        crop = frame[y1:y2, x1:x2]
                        if crop.size > 0 and crop.shape[0] >= 16 and crop.shape[1] >= 16:
                            crops_to_batch.append(crop)
                            crop_mapping.append((cid, idx))

            if crops_to_batch:
                try:
                    all_embs = self.reid_extractor.extract_batch(crops_to_batch)
                    for (cid, idx), emb in zip(crop_mapping, all_embs):
                        cam_det_embeddings[cid][idx] = emb
                except Exception as e:
                    logger.debug(f"[MULTI-CAM] Cross-camera ReID tracking batch error: {e}")

        # Execute Phase 3: Parallel Tracking
        def _task_track(
            cid: str,
            worker: CameraWorker,
            frame: np.ndarray,
            ts_ms: float,
            det_res: DetectionResult,
            det_embs: Optional[List[Optional[Embedding]]] = None,
        ):
            track_res = worker.process_frame(frame, ts_ms, det_res, det_embeddings=det_embs)
            return cid, frame, ts_ms, track_res
        
        track_tasks = []
        for cid, (_, role, frame, ts_ms) in acquired_results.items():
            if role in ("active", "search") and frame is not None:
                worker = self._workers.get(cid)
                det_res = det_map.get(cid)
                if worker and det_res:
                    det_embs = cam_det_embeddings.get(cid)
                    track_tasks.append((cid, worker, frame, ts_ms, det_res, det_embs))

        phase1_results = {}
        if len(track_tasks) == 1:
            cid, worker, frame, ts_ms, det_res, det_embs = track_tasks[0]
            try:
                _, frame, ts_ms, track_res = _task_track(cid, worker, frame, ts_ms, det_res, det_embs)
                _, role, _, _ = acquired_results[cid]
                phase1_results[cid] = (cid, role, frame, ts_ms, track_res)
            except Exception as e:
                logger.error(f"[MULTI-CAM] Tracking error on {cid}: {e}")
                _, role, frame, ts_ms = acquired_results[cid]
                phase1_results[cid] = (cid, role, frame, ts_ms, None)
        elif track_tasks:
            track_futures = {
                self._executor.submit(_task_track, cid, worker, frame, ts_ms, det_res, det_embs): cid
                for cid, worker, frame, ts_ms, det_res, det_embs in track_tasks
            }
            for future in concurrent.futures.as_completed(track_futures):
                cid = track_futures[future]
                try:
                    _, frame, ts_ms, track_res = future.result()
                    _, role, _, _ = acquired_results[cid]
                    phase1_results[cid] = (cid, role, frame, ts_ms, track_res)
                except Exception as e:
                    logger.error(f"[MULTI-CAM] Tracking error on {cid}: {e}")
                    _, role, frame, ts_ms = acquired_results[cid]
                    phase1_results[cid] = (cid, role, frame, ts_ms, None)

        # Pass standby and empty-frame cameras directly to Phase 2 without running detection/tracking
        for cid, (_, role, frame, ts_ms) in acquired_results.items():
            if role == "standby" or frame is None:
                phase1_results[cid] = (cid, role, frame, ts_ms, None)

        # Execute Phase 4: Batched ReID Extraction
        target = self.target_manager.target
        target_lost_or_uncertain = (
            target is not None
            and target.state in (TargetState.LOST, TargetState.UNCERTAIN, TargetState.SEARCHING, TargetState.REJECTED)
        )
        should_reid = (self.reid_interval <= 1) or (self._frame_count % self.reid_interval == 0) or target_lost_or_uncertain

        # target.score_all_tracks (Step 4): score every track, consistent blur gate, and embed
        # while OCCLUDED / pending so the first post-occlusion frame can be fully re-verified.
        score_all_tracks = self._score_all_tracks_enabled()
        blur_gate_all = score_all_tracks and self._blur_gate_scope() == "all"
        self._locked_track_blurred = False
        if score_all_tracks and target is not None and (
            target.state == TargetState.OCCLUDED or getattr(self, "_post_occlusion_reverify_pending", False)
        ):
            should_reid = True
        
        precomputed_reid_candidates: Dict[str, List[Tuple[Track, np.ndarray, Embedding]]] = {}
        
        if should_reid and not self.identity.is_empty:
            crops_to_extract = []
            crop_meta = [] # (cid, Track, crop)
            
            for cid, (r_cid, role, frame, ts_ms, track_res) in phase1_results.items():
                if frame is not None and track_res is not None and role in ("active", "search"):
                    worker = self._workers.get(cid)
                    if worker:
                        # Pre-calculate spatial constraints for search cameras
                        is_camera_spatially_valid = True
                        if role == "search" and target.state in (TargetState.LOST, TargetState.UNCERTAIN) and self._active_camera_id:
                            min_trans_s = self.graph.shortest_path_min_time(self._active_camera_id, cid)
                            if min_trans_s > 0.0:
                                elapsed_s = (ts_ms - target.last_seen_timestamp_ms) / 1000.0
                                if elapsed_s < min_trans_s:
                                    is_camera_spatially_valid = False
                                    logger.debug(
                                        f"[SPATIAL REJECT] Camera '{cid}' is spatially impossible. "
                                        f"Elapsed: {elapsed_s:.1f}s < Min Transit: {min_trans_s:.1f}s. Skipping ReID."
                                    )

                        if not is_camera_spatially_valid:
                            # Treat all candidates on this impossible camera as lost
                            self.search_manager.on_candidate_lost(cid)
                            continue

                        # Target-aware crop filtering: on active camera during steady tracking,
                        # skip bystander crops unless target is lost, uncertain, or occluded.
                        is_target_steady = (role == "active" and target is not None and 
                                            target.state in (TargetState.TRACKING, TargetState.LOCKED))
                        target_track_id = getattr(target, 'track_id', -1) if target is not None else -1
                        active_target_occluded = False
                        if is_target_steady and target_track_id >= 0:
                            tgt_tr = next((t for t in track_res.tracks if t.track_id == target_track_id), None)
                            if tgt_tr is not None:
                                active_target_occluded = self._is_occluded(tgt_tr, track_res.tracks, iou_threshold=0.25)

                        for track in track_res.tracks:
                            if event_driven_reid and is_target_steady and not active_target_occluded and not score_all_tracks:
                                # When active target is tracked and not occluded, only evaluate the target track
                                if track.track_id != target_track_id:
                                    continue

                            c_crop = worker.extract_crop(frame, track.box)
                            if score_all_tracks and c_crop is not None and c_crop.size > 0 and c_crop.shape[0] >= 12 and c_crop.shape[1] >= 12:
                                passes_blur = True
                                if blur_gate_all:
                                    try:
                                        gray_crop = cv2.cvtColor(c_crop, cv2.COLOR_BGR2GRAY)
                                        passes_blur = cv2.Laplacian(gray_crop, cv2.CV_64F).var() > self.config.reid.min_sharpness
                                    except Exception as e:
                                        logger.error(f"[TRACKLET REID] Error applying blur filter: {e}")
                                if passes_blur:
                                    crops_to_extract.append(c_crop)
                                    crop_meta.append((cid, track, c_crop))
                                elif role == "active" and track.track_id == target_track_id:
                                    self._locked_track_blurred = True
                                continue
                            if c_crop is not None and c_crop.size > 0 and c_crop.shape[0] >= 12 and c_crop.shape[1] >= 12:
                                blur_score = 100.0
                                try:
                                    # Simple Tracklet Quality Gate (Blur Filter)
                                    gray_crop = cv2.cvtColor(c_crop, cv2.COLOR_BGR2GRAY)
                                    blur_score = cv2.Laplacian(gray_crop, cv2.CV_64F).var()
                                except Exception as e:
                                    logger.error(f"[TRACKLET REID] Error applying blur filter: {e}")
                                
                                # Only extract ReID if crop is reasonably sharp (variance > threshold)
                                # For small crops, 50-100 is a reasonable threshold
                                if blur_score > self.config.reid.min_sharpness or track.track_id == target_track_id:
                                    crops_to_extract.append(c_crop)
                                    crop_meta.append((cid, track, c_crop))
                                else:
                                    logger.debug(f"[TRACKLET REID] Crop for track #{track.track_id} rejected due to blur (score={blur_score:.1f})")
            
            if crops_to_extract:
                try:
                    batch_embs = self.reid_extractor.extract_batch(crops_to_extract)
                    for (cid, track, crop), emb in zip(crop_meta, batch_embs):
                        if cid not in precomputed_reid_candidates:
                            precomputed_reid_candidates[cid] = []
                        precomputed_reid_candidates[cid].append((track, crop, emb))
                except Exception as e:
                    logger.error(f"[MULTI-CAM] Batched ReID extraction error: {e}")

        active_track_res = None

        # 2.5 Check stale pending confirmation prompt timeout (auto-dismiss unanswered prompts)
        target = self.target_manager.target
        if (
            getattr(self, "_pending_handoff_cam", None) is not None
            and target.state == TargetState.UNCERTAIN
            and getattr(self, "_pending_handoff_timestamp", 0.0) > 0.0
            and (now - self._pending_handoff_timestamp) > 12.0
        ):
            expired_cam = self._pending_handoff_cam
            logger.info(f"[MULTI-CAM HANDOFF] Pending handoff confirmation for '{expired_cam}' expired; resuming search.")
            self.target_manager.target.state = TargetState.SEARCHING
            self.search_manager.on_candidate_lost(expired_cam)
            self._clear_pending_handoff()

        # 3. Process Active Camera Main-Thread Logic
        if active_cam_id and active_cam_id in phase1_results:
            _, role, frame, ts_ms, track_res = phase1_results[active_cam_id]
            if frame is not None and role == "active":
                active_track_res = track_res
                active_worker = self._workers.get(active_cam_id)
                if active_worker is not None:
                    if active_cam_id in self._nodes:
                        self._nodes[active_cam_id].fps = active_worker.fps
                    
                    precomp_cands = precomputed_reid_candidates.get(active_cam_id)
                    self._evaluate_active_camera_target(
                        worker=active_worker, 
                        frame=frame, 
                        track_res=active_track_res, 
                        timestamp_ms=ts_ms,
                        precomputed_candidates=precomp_cands
                    )
            elif active_cam_id in self._nodes:
                self._nodes[active_cam_id].mark_offline()
        elif active_cam_id and active_cam_id in self._nodes and active_cam_id not in duplicate_cams:
            self._nodes[active_cam_id].mark_offline()

        # 4. Check Target State
        target = self.target_manager.target
        target_is_active = (self.target_manager.is_active() and target.state in (TargetState.TRACKING, TargetState.OCCLUDED, TargetState.LOCKED, TargetState.CONFIRMED))
        target_is_lost = (self.target_manager.is_active() and target.state in (TargetState.LOST, TargetState.UNCERTAIN, TargetState.SEARCHING, TargetState.REJECTED))

        if target_is_active:
            if self.search_manager.is_searching:
                self.search_manager.reset()
                self._deactivate_search_cameras()
            self._target_lost_timestamp = 0.0
            if self._active_camera_id in self._nodes:
                self._nodes[self._active_camera_id].mark_active_target()
        elif target_is_lost and self._active_camera_id:
            suppressed_until = getattr(self, "_suppressed_handoff_until", 0.0)
            if suppressed_until > now:
                # Operator manually focused on this camera recently; do not trigger automated graph search
                if self.search_manager.is_searching:
                    self.search_manager.reset()
                    self._deactivate_search_cameras()
            else:
                has_adjacent_cams = len(self.graph.get_neighbors(self._active_camera_id, 1)) > 0
                if not has_adjacent_cams:
                    if self.search_manager.is_searching:
                        self.search_manager.reset()
                        self._deactivate_search_cameras()
                elif not self.search_manager.is_searching:
                    self._target_lost_timestamp = now
                    self._handoff_prompts_this_search = 0
                    search_cams = self.search_manager.on_target_lost(self._active_camera_id)
                    if search_cams:
                        logger.info(f"[MULTI-CAM] Target LOST on camera '{self._active_camera_id}'. Initiating graph search on {len(search_cams)} adjacent cameras.")
                        self._activate_search_cameras([cid for cid, _ in search_cams])
                else:
                    elapsed_s = now - self._target_lost_timestamp
                    expansion = self.search_manager.tick(elapsed_s)
                    if expansion is not None and len(expansion) > 0:
                        self._activate_search_cameras([cid for cid, _ in expansion])
                    elif expansion == []:
                        logger.warning("[MULTI-CAM] Multi-camera search timed out without recovery. Target LOST_PERMANENTLY.")
                        self.target_manager.target.state = TargetState.LOST_PERMANENTLY
                        self._clear_pending_handoff()
                        self._deactivate_search_cameras()
                    
        # 5. Process Search Cameras Main-Thread Logic
        candidate_recovered_cam = None
        candidate_recovered_track = None
        candidate_recovered_crop = None
        candidate_recovered_emb = None

        uncertain_min_thresh = max(self.config.reid.uncertain_band_min, self.config.reid.match_threshold)
        auto_accept_thresh = self._reacquisition_threshold
        source_cooldowns = getattr(self, "_handoff_source_cooldowns", {})
        rejected_cams = getattr(self, "_rejected_handoff_cams", {})
        rejected_tracks = getattr(self, "_rejected_handoff_tracks", {})

        for cid, (_, role, frame, ts_ms, track_res) in phase1_results.items():
            if role == "search" and frame is not None and track_res is not None:
                if now < source_cooldowns.get(cid, 0.0):
                    self.search_manager.on_candidate_lost(cid)
                    continue
                s_worker = self._workers.get(cid)
                if not s_worker:
                    continue
                if cid in self._nodes:
                    self._nodes[cid].fps = s_worker.fps
                if self.target_manager.is_active() and target.state != TargetState.LOST_PERMANENTLY and not self.identity.is_empty and track_res.count > 0:
                    is_camera_spatially_valid = True
                    if target.state in (TargetState.LOST, TargetState.UNCERTAIN) and self._active_camera_id:
                        min_trans_s = self.graph.shortest_path_min_time(self._active_camera_id, cid)
                        if min_trans_s > 0.0:
                            elapsed_s = (ts_ms - target.last_seen_timestamp_ms) / 1000.0
                            if elapsed_s < min_trans_s:
                                is_camera_spatially_valid = False

                    if not is_camera_spatially_valid:
                        self.search_manager.on_candidate_lost(cid)
                        continue

                    precomp_cands = precomputed_reid_candidates.get(cid)
                    rec_track, rec_crop, rec_emb, rec_sim = self._match_candidates_against_gallery(
                        worker=s_worker, 
                        frame=frame, 
                        track_res=track_res,
                        precomputed_candidates=precomp_cands
                    )
                    if rec_track is not None and rec_sim >= uncertain_min_thresh:
                        if now < rejected_tracks.get((cid, rec_track.track_id), 0.0) or now < rejected_cams.get(cid, 0.0):
                            self.search_manager.on_candidate_lost(cid)
                            continue
                        decision = self.search_manager.on_candidate_found(
                            cid, 
                            rec_sim, 
                            uncertain_min=uncertain_min_thresh, 
                            auto_accept_min=auto_accept_thresh,
                            track_id=rec_track.track_id,
                        )
                        if getattr(self, "decision_logger", None) and self.decision_logger.enabled:
                            s_reason = "REACQ" if decision == HandoffDecision.CONFIRMED else ("REACQ_PENDING" if decision == HandoffDecision.UNCERTAIN else "REJECT")
                            self.decision_logger.log({
                                "frame_number": self._frame_count,
                                "camera": cid,
                                "timestamp": float(ts_ms),
                                "state_before": target.state.value if hasattr(target.state, "value") else str(target.state),
                                "state_after": target.state.value if hasattr(target.state, "value") else str(target.state),
                                "locked_track_id": target.track_id,
                                "reason": s_reason,
                                "candidates": [{
                                    "track_id": rec_track.track_id,
                                    "box": [round(float(c), 1) for c in rec_track.box.as_xyxy()],
                                    "blur_score": 100.0,
                                    "filtered": False,
                                    "filter_reason": None,
                                    "effective_sim": round(float(rec_sim), 4),
                                    "manual_sim": round(float(rec_sim), 4),
                                    "auto_sim": 0.0,
                                    "top3_gallery_indices": [],
                                }],
                                "auto_adds": [],
                                "rollbacks": [],
                            })
                        if decision == HandoffDecision.CONFIRMED:
                            logger.info(f"[MULTI-CAM RECOVERY] Target CONFIRMED on '{cid}' (Track={rec_track.track_id}, sim={rec_sim:.3f})")
                            candidate_recovered_cam = cid
                            candidate_recovered_track = rec_track
                            candidate_recovered_crop = rec_crop
                            candidate_recovered_emb = rec_emb
                            break
                        elif decision == HandoffDecision.UNCERTAIN:
                            max_prompts = int(getattr(self.search_config, "max_handoff_prompts", 1))
                            prompt_cd = float(getattr(self.search_config, "handoff_prompt_cooldown_s", 20.0))
                            prompts_used = int(getattr(self, "_handoff_prompts_this_search", 0))
                            last_prompt = float(getattr(self, "_last_handoff_prompt_time", 0.0))
                            can_prompt = (
                                not getattr(self, "_pending_handoff_cam", None)
                                and prompts_used < max_prompts
                                and (now - last_prompt) >= prompt_cd
                            )
                            if can_prompt:
                                logger.info(
                                    f"[MULTI-CAM RECOVERY] Handoff UNCERTAIN on '{cid}' (Track={rec_track.track_id}, sim={rec_sim:.3f}). "
                                    f"Requesting human confirmation ({prompts_used + 1}/{max_prompts})."
                                )
                                self.target_manager.target.state = TargetState.UNCERTAIN
                                self.target_manager.target.last_known_box = rec_track.box
                                self._pending_handoff_cam = cid
                                self._pending_handoff_track = rec_track
                                self._pending_handoff_crop = rec_crop
                                self._pending_handoff_emb = rec_emb
                                self._pending_handoff_sim = rec_sim
                                self._pending_handoff_timestamp = now
                                self._last_handoff_prompt_time = now
                                self._handoff_prompts_this_search = prompts_used + 1
                                break
                            else:
                                self.search_manager.on_candidate_lost(cid)
                        else:
                            logger.debug(f"[MULTI-CAM RECOVERY] Candidate sighting on '{cid}' (Track={rec_track.track_id}, sim={rec_sim:.3f}), WAITING for more frames...")
                    else:
                        self.search_manager.on_candidate_lost(cid)

        # 6. Cross-Camera Handoff
        if candidate_recovered_cam and candidate_recovered_track:
            self._perform_handoff(candidate_recovered_cam, candidate_recovered_track, candidate_recovered_crop, candidate_recovered_emb)

        # 7. Gather Phase 2 Tasks: Annotation and Stream JPEG Compression (only for actively viewed streams)
        stream_viewers = getattr(self, "_stream_viewers", None) or {}

        def _task_annotate_and_encode(
            cid: str,
            role: str,
            worker: CameraWorker,
            frame: np.ndarray,
            track_res: Optional[TrackResult],
            target: Optional[Target],
            candidate_scores: Dict[int, float],
            encode_jpeg: bool,
        ):
            ann_frame = frame
            if role == "active":
                ann_frame = worker.annotate(frame, track_res or TrackResult(tracks=[]), target, candidate_similarities=candidate_scores or {})
            elif role == "search":
                ann_frame = worker.annotate(frame, track_res or TrackResult(tracks=[]), None)

            jpeg_buf = self._encode_stream_jpeg(ann_frame, quality=60) if encode_jpeg else None
            return cid, ann_frame, track_res, target if role == "active" else None, jpeg_buf

        phase2_tasks = []
        for cid, (_, role, frame, ts_ms, track_res) in phase1_results.items():
            if frame is not None:
                worker = self._workers.get(cid)
                if worker:
                    if role == "standby" and cid in self._nodes:
                        self._nodes[cid].last_frame = frame
                        if not self._nodes[cid].is_online:
                            self._nodes[cid].mark_online()

                    target_arg = self.target_manager.target if role == "active" else None
                    scores_arg = self._last_candidate_scores if role == "active" else None
                    encode_jpeg = stream_viewers.get(cid, 0) > 0
                    phase2_tasks.append((cid, role, worker, frame, track_res, target_arg, scores_arg, encode_jpeg))

        # 8. Finalize Results
        frame_cond, frame_seqs = self._ensure_frame_sync()
        completed_phase2 = []
        if len(phase2_tasks) == 1:
            try:
                completed_phase2.append(_task_annotate_and_encode(*phase2_tasks[0]))
            except Exception as e:
                logger.error(f"[MULTI-CAM] Annotation/Encoding error: {e}")
        elif phase2_tasks:
            phase2_futures = [self._executor.submit(_task_annotate_and_encode, *task_args) for task_args in phase2_tasks]
            for future in concurrent.futures.as_completed(phase2_futures):
                try:
                    completed_phase2.append(future.result())
                except Exception as e:
                    logger.error(f"[MULTI-CAM] Annotation/Encoding error: {e}")

        if completed_phase2:
            with frame_cond:
                for cid, ann_frame, track_res, tgt, jpeg_buf in completed_phase2:
                    if cid in self._nodes:
                        self._nodes[cid].last_frame = ann_frame
                    results[cid] = (ann_frame, track_res, tgt)
                    if jpeg_buf is not None:
                        self._latest_jpegs[cid] = jpeg_buf
                    else:
                        self._latest_jpegs.pop(cid, None)
                    frame_seqs[cid] = frame_seqs.get(cid, 0) + 1
                frame_cond.notify_all()

        # 9. Feed forensic clip recorder with the active camera's annotated frame
        # Fix A2: Only record when target is actually visible to avoid useless LOST frames
        if self.forensic_recorder.is_recording and active_cam_id:
            active_result = results.get(active_cam_id)
            if active_result and active_result[0] is not None:
                target = self.target_manager.target
                if target and target.state in (TargetState.TRACKING, TargetState.LOCKED, TargetState.OCCLUDED, TargetState.CONFIRMED):
                    self.forensic_recorder.feed_frame(
                        active_result[0],
                        active_cam_id,
                        time.time() * 1000.0,
                        target.state.value if target else "UNKNOWN",
                    )

        # 10. Memory Management: prune expired tracking maps & trim CUDA cache only under high VRAM pressure
        if self._frame_count % 300 == 0:
            self._prune_expired_cooldowns(now)
            used_mb, total_mb, _ = get_gpu_memory_info()
            if total_mb > 0.0 and (used_mb / total_mb) >= 0.85:
                trim_gpu_memory()

        return results

    def _prune_expired_cooldowns(self, now: float) -> None:
        """Bound runtime cooldown/history dictionaries during long sessions."""
        for attr in ("_rejected_handoff_cams", "_rejected_handoff_tracks", "_handoff_source_cooldowns"):
            d = getattr(self, attr, None)
            if d:
                expired = [k for k, until in d.items() if now >= until]
                for k in expired:
                    d.pop(k, None)

    def _reset_state_enabled(self) -> bool:
        return bool(getattr(getattr(self.config, "fixes", None), "reset_state_on_target_change", False))

    def _clear_pending_handoff(self) -> None:
        """Clear pending cross-camera handoff confirmation prompt payload."""
        self._pending_handoff_cam = None
        self._pending_handoff_track = None
        self._pending_handoff_crop = None
        self._pending_handoff_emb = None
        self._pending_handoff_sim = 0.0
        self._pending_handoff_timestamp = 0.0

    def _reset_handoff_throttles(self) -> None:
        """Clear handoff cooldown/prompt counters when operator resets or locks a target."""
        self._handoff_prompts_this_search = 0
        self._last_handoff_prompt_time = 0.0
        if getattr(self, "_rejected_handoff_cams", None) is not None:
            self._rejected_handoff_cams.clear()
        if getattr(self, "_rejected_handoff_tracks", None) is not None:
            self._rejected_handoff_tracks.clear()
        if getattr(self, "_handoff_source_cooldowns", None) is not None:
            self._handoff_source_cooldowns.clear()

    def _reset_target_runtime_state(self) -> None:
        """fixes.reset_state_on_target_change: forget decision state tied to the previous target."""
        self._switch_consensus.clear()
        self._current_track_misses = 0
        self._last_candidate_scores.clear()
        self._post_occlusion_reverify_pending = False
        self._locked_track_blurred = False
        self._clear_pending_handoff()
        self._reset_handoff_throttles()
        self._evidence_engine.clear()
        if getattr(self, "_bystander_history", None) is not None:
            self._bystander_history.clear()

    def apply_config_update(self, cfg: AppConfig) -> None:
        """Called by POST /api/settings after it edits the runtime config.
        With fixes.apply_settings_live on, thresholds copied at start-up are refreshed too."""
        if not getattr(getattr(cfg, "fixes", None), "apply_settings_live", False):
            return
        mt = float(cfg.reid.match_threshold)
        self.identity_manager.similarity_threshold = mt
        for engine in (self._evidence_engine, getattr(self.identity_manager, "evidence_engine", None)):
            if engine is not None and hasattr(engine, "min_similarity_threshold"):
                engine.min_similarity_threshold = mt
        tb = int(getattr(cfg.tracking, "track_buffer", 30))
        for worker in self._workers.values():
            tracker = getattr(worker, "tracker", None)
            if tracker is not None and hasattr(tracker, "track_buffer"):
                tracker.track_buffer = tb
        raw_interval = getattr(cfg.reid, "extract_interval_frames", 3)
        hp = self.get_hardware_profile()
        if raw_interval is None or str(raw_interval).lower().strip() == "auto" or int(raw_interval) <= 0:
            self.reid_interval = hp.reid_extract_interval
        else:
            self.reid_interval = int(raw_interval)
        logger.info(f"[SETTINGS] Applied live: match_threshold={mt:.3f}, track_buffer={tb}, reid_interval={self.reid_interval}")

    def _score_all_tracks_enabled(self) -> bool:
        return bool(getattr(getattr(self.config, "target", None), "score_all_tracks", False))

    def _blur_gate_scope(self) -> str:
        scope = str(getattr(getattr(self.config, "target", None), "blur_gate_scope", "none")).lower()
        return "all" if scope == "all" else "none"

    def _is_occluded(self, track: Track, all_tracks: List[Track], iou_threshold: float = 0.25) -> bool:
        """Detects whether a track's bounding box significantly overlaps with any other track in the scene."""
        if not all_tracks or len(all_tracks) <= 1:
            return False
        for other in all_tracks:
            if other.track_id == track.track_id:
                continue
            if track.box.iou(other.box) > iou_threshold:
                return True
        return False

    def _evaluate_active_camera_target(
        self,
        worker: CameraWorker,
        frame: np.ndarray,
        track_res: TrackResult,
        timestamp_ms: float,
        precomputed_candidates: Optional[List[Tuple[Track, np.ndarray, Embedding]]] = None,
    ) -> None:
        """
        Manages target tracking continuity, crowd occlusion awareness, anti-scooping protection,
        temporal consensus before lock-switching, real-time diagnostic telemetry, and gallery growth.
        
        State Machine vs Hysteresis Coexistence:
        - The TargetState machine (UNCERTAIN -> REJECTED -> SEARCHING) governs tracking degradation when 
          the primary target's similarity drops, acting as a graceful failure mechanism when no strong alternatives exist.
        - The Hysteresis logic (switch_margin, _switch_consensus) strictly governs "lock-stealing". It only activates
          when current_sim is low AND a highly confident alternative candidate is available, preventing oscillation.
        """
        target = self.target_manager.target
        if not self.target_manager.is_active() or target.state == TargetState.LOST_PERMANENTLY:
            self._last_candidate_scores.clear()
            self._switch_consensus.clear()
            self._current_track_misses = 0
            return
        if target.state == TargetState.UNCERTAIN and getattr(self, "_pending_handoff_cam", None):
            return

        # Capture state to detect transitions
        prev_target_state = target.state

        # 1. Identify currently locked track
        current_track: Optional[Track] = None
        if track_res is None:
            track_res = TrackResult(tracks=[])
        for track in track_res.tracks:
            if track.track_id == target.track_id:
                current_track = track
                break

        # Record any non-target tracks present simultaneously as bystanders
        if current_track is not None and self._active_camera_id:
            if getattr(self, "_bystander_history", None) is None:
                self._bystander_history = {}
            for tr in track_res.tracks:
                if tr.track_id != current_track.track_id:
                    self._bystander_history[(self._active_camera_id, tr.track_id)] = timestamp_ms
            if len(self._bystander_history) > 256:
                stale_keys = [
                    k for k, seen_ts in self._bystander_history.items()
                    if (timestamp_ms - seen_ts) >= 60000.0
                ]
                for k in stale_keys:
                    self._bystander_history.pop(k, None)

        # Always run ReID every frame when target is non-steady (LOST/UNCERTAIN/SEARCHING/REJECTED/LOCKED)
        is_recovery_state = target.state in (
            TargetState.LOST,
            TargetState.UNCERTAIN,
            TargetState.SEARCHING,
            TargetState.REJECTED,
            TargetState.LOCKED,
        )
        should_reid = (self.reid_interval <= 1) or (self._frame_count % self.reid_interval == 0) or is_recovery_state
        match_thresh = self.config.reid.match_threshold
        switch_margin = getattr(self.config.reid, "lock_switch_margin", 0.08)
        auto_thresh = self.config.reid.auto_add_threshold
        uncertain_min = getattr(self.config.reid, "uncertain_band_min", 0.73)
        uncertain_max = getattr(self.config.reid, "uncertain_band_max", 0.78)
        min_margin = getattr(self.config.reid, "min_margin", 0.05)

        # Detect crowd occlusion / overlap on the active target
        is_occluded = self._is_occluded(current_track, track_res.tracks, iou_threshold=0.25) if current_track is not None else False

        dl = getattr(self, "decision_logger", None)
        dl_active = bool(dl and dl.enabled)

        def _emit_decision_log(
            reason: str,
            cands_builder: Any,
            auto_adds_list: List[int],
            rollbacks_list: List[int],
        ) -> None:
            if not dl_active:
                return
            cands_list = cands_builder() if callable(cands_builder) else cands_builder
            dl.log({
                "frame_number": int(track_res.frame_id) if hasattr(track_res, "frame_id") and track_res.frame_id is not None else self._frame_count,
                "camera": self._active_camera_id or "camera_0",
                "timestamp": float(timestamp_ms),
                "state_before": prev_target_state.value if hasattr(prev_target_state, "value") else str(prev_target_state),
                "state_after": target.state.value if hasattr(target.state, "value") else str(target.state),
                "locked_track_id": target.track_id,
                "reason": reason,
                "candidates": cands_list,
                "auto_adds": auto_adds_list,
                "rollbacks": rollbacks_list,
                "forced_reverify": bool(force_reverify),
            })

        # target.score_all_tracks (Step 4): after an occlusion ends, force one full
        # re-verification of all candidates before trusting the tracker ID again; with
        # blur_gate_scope == "all" a blurred locked track defers the decision (not a miss).
        score_all_tracks = self._score_all_tracks_enabled()
        force_reverify = score_all_tracks and not is_occluded and (
            prev_target_state == TargetState.OCCLUDED or getattr(self, "_post_occlusion_reverify_pending", False)
        )
        if force_reverify:
            self._post_occlusion_reverify_pending = True
        deferred_blur = (
            score_all_tracks
            and self._blur_gate_scope() == "all"
            and getattr(self, "_locked_track_blurred", False)
            and current_track is not None
            and not is_occluded
        )

        # Case A: On frames where ReID is NOT evaluated
        if (not should_reid and not force_reverify) or self.identity.is_empty or deferred_blur:
            follow_reason = "DEFERRED_BLUR" if deferred_blur else "FOLLOW_ID"

            def _build_case_a_summary() -> List[Dict[str, Any]]:
                return [
                    {
                        "track_id": tr.track_id,
                        "box": [round(float(c), 1) for c in tr.box.as_xyxy()],
                        "blur_score": 100.0,
                        "filtered": False,
                        "filter_reason": None,
                        "effective_sim": 0.0,
                        "manual_sim": 0.0,
                        "auto_sim": 0.0,
                        "top3_gallery_indices": [],
                    }
                    for tr in track_res.tracks
                ]

            if current_track is not None:
                if is_occluded:
                    self.target_manager.mark_tracking(current_track, track_res.frame_id, timestamp_ms)
                    self.target_manager.target.state = TargetState.OCCLUDED
                    _emit_decision_log("OCCLUDED_FREEZE", _build_case_a_summary, [], [])
                elif target.state == TargetState.CONFIRMED:
                    self.target_manager.mark_confirmed(current_track, track_res.frame_id, timestamp_ms)
                    _emit_decision_log(follow_reason, _build_case_a_summary, [], [])
                elif target.state in (TargetState.TRACKING, TargetState.LOCKED, TargetState.OCCLUDED):
                    self.target_manager.mark_tracking(current_track, track_res.frame_id, timestamp_ms)
                    _emit_decision_log(follow_reason, _build_case_a_summary, [], [])
            elif current_track is None and target.state in (TargetState.TRACKING, TargetState.LOCKED, TargetState.OCCLUDED, TargetState.CONFIRMED):
                self._last_candidate_scores.clear()
                self.target_manager.mark_lost(timestamp_ms)
                _emit_decision_log("TARGET_LOST", _build_case_a_summary, [], [])
            return

        # Case B: On frames where ReID IS evaluated (or target is LOST / OCCLUDED)
        if score_all_tracks and not is_occluded:
            # This evaluation is the (forced or regular) full verification.
            self._post_occlusion_reverify_pending = False
        candidates_to_extract: List[Tuple[Track, np.ndarray]] = []
        embs: List[Embedding] = []

        if precomputed_candidates is not None:
            for track, crop, emb in precomputed_candidates:
                candidates_to_extract.append((track, crop))
                embs.append(emb)
        else:
            crops_list: List[np.ndarray] = []
            for track in track_res.tracks:
                c_crop = worker.extract_crop(frame, track.box)
                if c_crop is not None and c_crop.size > 0 and c_crop.shape[0] >= 12 and c_crop.shape[1] >= 12:
                    candidates_to_extract.append((track, c_crop))
                    crops_list.append(c_crop)

            if not crops_list:
                if target.state in (TargetState.TRACKING, TargetState.LOCKED, TargetState.OCCLUDED, TargetState.CONFIRMED):
                    self.target_manager.mark_lost(timestamp_ms)
                return

            try:
                embs = self.reid_extractor.extract_batch(crops_list)
            except Exception as e:
                logger.debug(f"[REID] Candidate batch extraction error: {e}")
                return

        if not candidates_to_extract:
            if target.state in (TargetState.TRACKING, TargetState.LOCKED, TargetState.OCCLUDED, TargetState.CONFIRMED):
                self.target_manager.mark_lost(timestamp_ms)
            return

        try:
            match_details = self.identity.match_batch_details(embs)
        except Exception as e:
            logger.debug(f"[REID] Gallery match error: {e}")
            return

        self._last_candidate_scores.clear()
        best_other_track: Optional[Track] = None
        best_other_crop: Optional[np.ndarray] = None
        best_other_emb: Optional[Embedding] = None
        best_other_sim = 0.0
        best_other_man_sim = 0.0

        current_sim = 0.0
        current_man_sim = 0.0
        current_crop: Optional[np.ndarray] = None
        current_emb: Optional[Embedding] = None

        cand_telemetry = []

        for (cand_track, cand_crop), cand_emb, (eff_sim, man_sim, auto_sim, _) in zip(candidates_to_extract, embs, match_details):
            eff_sim_f = float(eff_sim)
            man_sim_f = float(man_sim)
            self._last_candidate_scores[cand_track.track_id] = eff_sim_f
            cand_telemetry.append(f"#{cand_track.track_id}:{eff_sim_f:.2f}(m:{man_sim_f:.2f})")

            if current_track is not None and cand_track.track_id == current_track.track_id:
                current_sim = eff_sim_f
                current_man_sim = man_sim_f
                current_crop = cand_crop
                current_emb = cand_emb
            else:
                if eff_sim_f > best_other_sim:
                    best_other_sim = eff_sim_f
                    best_other_man_sim = man_sim_f
                    best_other_track = cand_track
                    best_other_crop = cand_crop
                    best_other_emb = cand_emb

        # Diagnostic telemetry
        cur_id_str = f"Track #{target.track_id} (sim={current_sim:.3f}, man={current_man_sim:.3f})" if (current_track and target.track_id) else "None (LOST)"
        logger.info(
            f"[REID] ActiveCam='{self._active_camera_id}' | Locked={cur_id_str} | "
            f"Candidates=[{', '.join(cand_telemetry)}] | Gallery=(man={self.identity.manual_count}, auto={self.identity.auto_count})"
        )

        # Build candidate decision logs lazily only when decision logging is enabled
        cand_match_map: Dict[int, Tuple[float, float, float, List[int]]] = {}
        if dl_active:
            for (cand_tr, _), (eff_s, man_s, auto_s, top3) in zip(candidates_to_extract, match_details):
                cand_match_map[cand_tr.track_id] = (
                    float(eff_s),
                    float(man_s),
                    float(auto_s),
                    list(top3) if isinstance(top3, (list, tuple)) else [],
                )

        def _build_cands_log() -> List[Dict[str, Any]]:
            if not dl_active:
                return []
            records = []
            for tr in track_res.tracks:
                eff_s, man_s, auto_s, top3 = cand_match_map.get(tr.track_id, (0.0, 0.0, 0.0, []))
                is_filt = False
                filt_reason = None
                b_score = 100.0
                c_crop = worker.extract_crop(frame, tr.box)
                if c_crop is None or c_crop.size == 0 or c_crop.shape[0] < 12 or c_crop.shape[1] < 12:
                    is_filt = True
                    filt_reason = "crop_too_small"
                    b_score = 0.0
                else:
                    try:
                        gray = cv2.cvtColor(c_crop, cv2.COLOR_BGR2GRAY)
                        b_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
                    except Exception:
                        pass
                    if b_score <= self.config.reid.min_sharpness and tr.track_id != target.track_id:
                        is_filt = True
                        filt_reason = "blur_low"

                records.append({
                    "track_id": tr.track_id,
                    "box": [round(float(c), 1) for c in tr.box.as_xyxy()],
                    "blur_score": round(float(b_score), 2),
                    "filtered": is_filt,
                    "filter_reason": filt_reason,
                    "effective_sim": round(eff_s, 4),
                    "manual_sim": round(man_s, 4),
                    "auto_sim": round(auto_s, 4),
                    "top3_gallery_indices": top3,
                })
            return records

        # Scenario 1: Target was actively tracking, locked, confirmed, uncertain or occluded
        if target.state in (TargetState.TRACKING, TargetState.LOCKED, TargetState.OCCLUDED, TargetState.CONFIRMED, TargetState.UNCERTAIN):
            if current_track is not None:
                if is_occluded:
                    # Crowd / Occlusion safeguard: maintain spatial lock, freeze gallery updates
                    self.target_manager.mark_tracking(current_track, track_res.frame_id, timestamp_ms)
                    self.target_manager.target.state = TargetState.OCCLUDED
                    self._current_track_misses = 0
                    self._switch_consensus.clear()
                    _emit_decision_log("OCCLUDED_FREEZE", _build_cands_log, [], [])
                    return

                # Normal non-occluded verification using Phase 1 logic
                # Check Top-2 margin if applicable
                margin = best_other_sim - current_sim if best_other_sim > current_sim else current_sim - best_other_sim
                has_ambiguity = (best_other_sim >= uncertain_min) and (margin < min_margin)
                
                if has_ambiguity:
                    self.target_manager.mark_uncertain(timestamp_ms)
                    self._current_track_misses += 1
                    _emit_decision_log("AMBIGUOUS", _build_cands_log, [], [])
                    return

                # Step 2 (target.switch_when_better): an incumbent above match_threshold no
                # longer wins automatically when another candidate clearly beats it.
                switch_when_better = bool(getattr(getattr(self.config, "target", None), "switch_when_better", False))
                better_alternative = (
                    switch_when_better
                    and best_other_track is not None
                    and best_other_sim >= match_thresh
                    and (best_other_sim - current_sim) >= switch_margin
                )

                if current_sim >= match_thresh and not better_alternative:
                    self._current_track_misses = 0
                    self._switch_consensus.clear()
                    self.target_manager.mark_confirmed(current_track, track_res.frame_id, timestamp_ms)

                    # With switch_when_better on, only enroll when the incumbent is clearly top-1.
                    incumbent_is_clear_top1 = (
                        not switch_when_better
                        or best_other_track is None
                        or (current_sim - best_other_sim) >= min_margin
                    )

                    auto_adds = []
                    # Auto-enrollment (strictly when clear and quality passes)
                    if incumbent_is_clear_top1 and current_crop is not None and current_emb is not None and current_sim >= auto_thresh:
                        self.identity.add_auto(
                            crop=current_crop,
                            embedding=current_emb,
                            candidate_similarity=current_sim,
                            camera_id=self._active_camera_id or "camera_0",
                            timestamp_ms=timestamp_ms,
                            frame_id=track_res.frame_id,
                            track_id=current_track.track_id,
                        )
                        auto_adds.append(current_track.track_id)
                    _emit_decision_log("CONFIRM_INCUMBENT", _build_cands_log, auto_adds, [])
                    return
                is_uncertain = (uncertain_min <= current_sim <= uncertain_max)
                has_superior_candidate = (
                    best_other_track is not None 
                    and best_other_sim >= match_thresh 
                    and (best_other_sim - current_sim) >= switch_margin
                )

                if is_uncertain and not has_superior_candidate:
                    self._current_track_misses += 1
                    self.target_manager.mark_uncertain(timestamp_ms)
                    _emit_decision_log("UNCERTAIN_INCUMBENT", _build_cands_log, [], [])
                    return
                
                # If we reach here, current_sim is either < uncertain_min, or we are in the 
                # uncertain band but a clearly superior candidate exists (bypassing the trap).
                # Check if genuine switch
                should_switch = False
                manual_anchor_pass = True
                if best_other_track is not None and best_other_sim >= match_thresh:
                    margin_switch = best_other_sim - current_sim
                    if margin_switch >= switch_margin:
                        other_tid = best_other_track.track_id
                        self._switch_consensus[other_tid] = self._switch_consensus.get(other_tid, 0) + 1

                        # Anti-scoop: verify switch candidate against manual gallery entries
                        manual_anchor_pass = True
                        if self.identity._manual_matrix is not None and len(self.identity._manual_entries) > 0:
                            manual_anchor_pass = best_other_man_sim >= max(0.55, match_thresh - 0.05)
                            if not manual_anchor_pass:
                                logger.info(
                                    f"[ANTI-SCOOP] Lock-switch to Track #{other_tid} REJECTED: "
                                    f"manual anchor check failed (sim_manual={best_other_man_sim:.3f})"
                                )
                                _emit_decision_log("REJECT", _build_cands_log, [], [])

                        if manual_anchor_pass:
                            # Immediate switch when margin is decisive or current track is very weak
                            if margin_switch >= 0.15 or current_sim < (match_thresh - 0.20):
                                should_switch = True
                            # Moderate consensus: 2 frames for clear margin
                            elif self._switch_consensus[other_tid] >= 2:
                                should_switch = True
                    else:
                        self._switch_consensus.clear()
                else:
                    self._switch_consensus.clear()

                if should_switch and best_other_track is not None:
                    logger.info(
                        f"[TARGET LOCK SWITCH] Camera '{self._active_camera_id}': Switching target lock from "
                        f"Track #{current_track.track_id} (sim={current_sim:.3f}) to Track #{best_other_track.track_id} "
                        f"(sim={best_other_sim:.3f}, man={best_other_man_sim:.3f})"
                    )
                    # Purge auto-enrolled entries from the deposed track AND any stale entries for the new track
                    self.identity.rollback_auto_entries(for_track_id=current_track.track_id)
                    self.identity.rollback_auto_entries(for_track_id=best_other_track.track_id)
                    rollbacks = [current_track.track_id, best_other_track.track_id]
                    self._switch_consensus.clear()
                    self._current_track_misses = 0

                    self.target_manager.reassociate_target(
                        track=best_other_track,
                        frame_id=track_res.frame_id,
                        timestamp_ms=timestamp_ms,
                    )
                    self.target_manager.mark_confirmed(best_other_track, track_res.frame_id, timestamp_ms)
                    auto_adds = []
                    if best_other_crop is not None and best_other_emb is not None and best_other_sim >= auto_thresh:
                        self.identity.add_auto(
                            crop=best_other_crop,
                            embedding=best_other_emb,
                            candidate_similarity=best_other_sim,
                            camera_id=self._active_camera_id or "camera_0",
                            timestamp_ms=timestamp_ms,
                            frame_id=track_res.frame_id,
                            track_id=best_other_track.track_id,
                        )
                        auto_adds.append(best_other_track.track_id)
                    _emit_decision_log("SWITCH", _build_cands_log, auto_adds, rollbacks)
                    return

                if better_alternative and current_sim >= match_thresh:
                    # The incumbent still matches the gallery: never count this as a miss.
                    if not manual_anchor_pass:
                        # Challenger failed the manual-anchor gate: keep the incumbent, no enrollment.
                        self._current_track_misses = 0
                        self.target_manager.mark_confirmed(current_track, track_res.frame_id, timestamp_ms)
                        _emit_decision_log("CONFIRM_INCUMBENT", _build_cands_log, [], [])
                    else:
                        # Waiting for switch consensus: hold the lock, flag it as uncertain.
                        self.target_manager.mark_uncertain(timestamp_ms)
                        _emit_decision_log("SWITCH_PENDING", _build_cands_log, [], [])
                    return

                self._current_track_misses += 1
                if self._current_track_misses >= 2:
                    logger.info(
                        f"[TARGET REJECTED] Track #{current_track.track_id} rejected after {self._current_track_misses} "
                        f"misses (sim={current_sim:.3f} < {uncertain_min:.3f})"
                    )
                    self.target_manager.mark_rejected(timestamp_ms)
                    self.target_manager.mark_searching(timestamp_ms)
                    _emit_decision_log("REJECT", _build_cands_log, [], [])
                else:
                    self.target_manager.mark_uncertain(timestamp_ms)
                    _emit_decision_log("UNCERTAIN_INCUMBENT", _build_cands_log, [], [])
            else:
                # Current track dropped out of view
                # Reacquisition is handled exclusively by Scenario 2 (evidence-gated)
                # to prevent false latching onto bystanders.
                self.target_manager.mark_lost(timestamp_ms)
                self.target_manager.mark_searching(timestamp_ms)
                _emit_decision_log("TARGET_LOST", _build_cands_log, [], [])

        # Scenario 2: Target was LOST, SEARCHING, or REJECTED — Evidence-gated reacquisition (anti-scoop)
        else:
            # Feed all candidates into the EvidenceEngine
            evidence_records = []
            all_sorted = []
            for (cand_track, cand_crop), cand_emb, (eff_sim, man_sim, auto_sim, _) in zip(
                candidates_to_extract, embs, match_details
            ):
                eff_sim_f = float(eff_sim)
                man_sim_f = float(man_sim)
                is_match = eff_sim_f >= self._reacquisition_threshold

                # Co-present bystander disqualification:
                # A person seen in the same frame alongside the target cannot be the target.
                bystander_hist = getattr(self, "_bystander_history", None) or {}
                last_seen_copresent = bystander_hist.get((self._active_camera_id or "", cand_track.track_id), 0.0)
                if last_seen_copresent > 0.0 and (timestamp_ms - last_seen_copresent) < 60000.0:
                    logger.info(
                        f"[ANTI-SCOOP] Track #{cand_track.track_id} was co-present with target on "
                        f"'{self._active_camera_id}' ({(timestamp_ms - last_seen_copresent)/1000.0:.1f}s ago). Disqualified as bystander."
                    )
                    is_match = False

                # Lone-bystander anti-scoop: Fix P-13
                # Do not arbitrarily penalize a lone person with +0.05. Use standard reacquisition threshold.
                lone_person = len(candidates_to_extract) == 1
                if lone_person:
                    lone_thresh = self._reacquisition_threshold
                    if eff_sim_f < lone_thresh:
                        is_match = False
                        logger.info(
                            f"[ANTI-SCOOP] Track #{cand_track.track_id} "
                            f"sim={eff_sim_f:.3f} < threshold={lone_thresh:.3f} | "
                            f"Refusing to lock onto single person in frame while target is LOST"
                        )

                # Manual anchor verification for reacquisition (Anti-Scoop Guard)
                if is_match and self.identity._manual_matrix is not None and len(self.identity._manual_entries) > 0:
                    manual_anchor_thresh = max(0.75, self._reacquisition_threshold - 0.02)
                    if man_sim_f < manual_anchor_thresh:
                        logger.info(
                            f"[ANTI-SCOOP] Reacquisition of Track #{cand_track.track_id} REJECTED: "
                            f"manual anchor check failed (sim_manual={man_sim_f:.3f} < {manual_anchor_thresh:.3f})"
                        )
                        is_match = False

                # Spatial boundary exit safeguard:
                # If target was lost while exiting the frame boundary on this camera,
                # do not reacquire an interior candidate that suddenly appears far from that exit boundary.
                if is_match and target.last_known_box is not None and self._active_camera_id:
                    w_active = self._get_or_create_worker(self._active_camera_id)
                    if w_active is not None and getattr(w_active, "_last_frame", None) is not None:
                        fh, fw = w_active._last_frame.shape[:2]
                        lb = target.last_known_box
                        was_at_edge = (lb.x1 <= 20 or lb.x2 >= fw - 20 or lb.y1 <= 20 or lb.y2 >= fh - 20)
                        if was_at_edge:
                            cb = cand_track.box
                            cand_at_edge = (cb.x1 <= 30 or cb.x2 >= fw - 30 or cb.y1 <= 30 or cb.y2 >= fh - 30)
                            dist_to_exit = ((cb.center[0] - lb.center[0])**2 + (cb.center[1] - lb.center[1])**2)**0.5
                            if not cand_at_edge and dist_to_exit > 120.0:
                                logger.info(
                                    f"[ANTI-SCOOP] Boundary exit guard: Rejecting Track #{cand_track.track_id} "
                                    f"(target exited boundary at {lb.center}, candidate is interior at {cb.center}, dist={dist_to_exit:.1f}px)"
                                )
                                is_match = False

                self._evidence_engine.register_observation(
                    track_id=cand_track.track_id,
                    frame_id=self._frame_count,
                    timestamp_ms=timestamp_ms,
                    crop_quality=1.0,
                    similarity=eff_sim_f,
                    margin=0.0,
                    is_match=is_match,
                    box=cand_track.box,
                )
                evidence_records.append((cand_track, eff_sim_f, is_match, 1.0))
                all_sorted.append((cand_track, cand_crop, cand_emb, eff_sim_f))

            # Prune stale tracks
            self._evidence_engine.prune_stale_tracks(
                [t.track_id for t in track_res.tracks],
                current_frame_id=self._frame_count,
                max_stale_frames=30,
            )

            # Evaluate through the EvidenceEngine
            if evidence_records:
                evidence_dec = self._evidence_engine.evaluate_all_candidates(
                    evidence_records,
                    target_identity_id="target_0",
                    current_tracked_id=target.track_id,
                    is_reacquisition=True,
                )

                if evidence_dec.is_confirmed and evidence_dec.best_track_id is not None:
                    # Find the confirmed track's data
                    confirmed_track = None
                    confirmed_sim = evidence_dec.best_score
                    for (ct, _cc, _ce, cs) in all_sorted:
                        if ct.track_id == evidence_dec.best_track_id:
                            confirmed_track = ct
                            confirmed_sim = cs
                            break

                    if confirmed_track is not None:
                        logger.info(
                            f"[TARGET REACQUIRED] Target reacquired on '{self._active_camera_id}' "
                            f"as Track #{confirmed_track.track_id} (sim={confirmed_sim:.3f}, "
                            f"evidence_score={evidence_dec.best_score:.3f}, "
                            f"reason={evidence_dec.decision_reason})"
                        )
                        # Fix B1: Purge old track's auto-entries to prevent gallery contamination
                        old_track_id = target.track_id
                        if old_track_id is not None:
                            self.identity.rollback_auto_entries(for_track_id=old_track_id)
                        self._switch_consensus.clear()
                        self._current_track_misses = 0
                        self.target_manager.reassociate_target(
                            track=confirmed_track,
                            frame_id=track_res.frame_id,
                            timestamp_ms=timestamp_ms,
                            decision=evidence_dec.verified_token,
                        )
                        if self.route_recorder and self._active_camera_id:
                            b = (int(confirmed_track.box.x1), int(confirmed_track.box.y1), int(confirmed_track.box.width), int(confirmed_track.box.height))
                            self.route_recorder.log_event(self._active_camera_id, confirmed_track.track_id, timestamp_ms, "enter", b, evidence_dec.best_score, False)
                        # Fix B3: Do NOT auto-enroll immediately on reacquisition.
                        # Let Scenario 1 (mark_confirmed path) handle auto-enrollment
                        # after the reacquired track passes match_thresh for several frames.
                        # This prevents gallery contamination from false reacquisitions.
                        _emit_decision_log("REACQ", _build_cands_log, [], [old_track_id] if old_track_id is not None else [])
                else:
                    if evidence_dec.diagnostic_log:
                        logger.debug(evidence_dec.diagnostic_log)
                    _emit_decision_log("REACQ_PENDING", _build_cands_log, [], [])
            else:
                _emit_decision_log("REJECT", _build_cands_log, [], [])

        new_target_state = target.state
        if prev_target_state in (TargetState.TRACKING, TargetState.LOCKED) and new_target_state == TargetState.LOST:
            if self.route_recorder and self._active_camera_id:
                self.route_recorder.log_event(self._active_camera_id, target.track_id, timestamp_ms, "exit", (0,0,0,0), 1.0, False)
            self.forensic_recorder.on_target_state_changed(prev_target_state.value, new_target_state.value, self._active_camera_id or "")
        elif prev_target_state in (TargetState.LOST, TargetState.SEARCHING, TargetState.RECOVERING) and new_target_state in (TargetState.TRACKING, TargetState.LOCKED):
            self.forensic_recorder.on_target_state_changed(prev_target_state.value, "TRACKING", self._active_camera_id or "")

    def _match_candidates_against_gallery(
        self,
        worker: CameraWorker,
        frame: np.ndarray,
        track_res: TrackResult,
        precomputed_candidates: Optional[List[Tuple[Track, np.ndarray, Embedding]]] = None,
    ) -> Tuple[Optional[Track], Optional[np.ndarray], Optional[Embedding], float]:
        """
        Extracts crops and embeddings for all candidate tracks in a frame
        and matches them against the target gallery via batch matrix multiply.
        """
        valid_candidates: List[Tuple[Track, np.ndarray, Embedding]] = []
        if precomputed_candidates is not None:
            valid_candidates = precomputed_candidates
        else:
            for track in track_res.tracks:
                crop = worker.extract_crop(frame, track.box)
                if crop is not None and crop.size > 0:
                    emb = self.reid_extractor.extract(crop)
                    valid_candidates.append((track, crop, emb))

        if not valid_candidates:
            return None, None, None, 0.0

        embs = [c[2] for c in valid_candidates]
        match_results = self.identity.match_batch(embs)

        # Find best candidate with margin check
        scores = [res[0] for res in match_results]
        ranked_indices = np.argsort(scores)[::-1]
        best_idx = int(ranked_indices[0])
        best_score = scores[best_idx]
        second_best_score = scores[ranked_indices[1]] if len(scores) > 1 else 0.0
        margin = best_score - second_best_score

        if best_score >= self.config.reid.match_threshold and margin >= self.config.reid.min_margin:
            best_track, best_crop, best_emb = valid_candidates[best_idx]
            return best_track, best_crop, best_emb, best_score

        return None, None, None, best_score

    def _activate_search_cameras(self, camera_ids: List[str]) -> None:
        """Activate AI processing on search cameras."""
        for cid in camera_ids:
            if cid in self._nodes:
                self._nodes[cid].activate_ai()
            self._get_or_create_worker(cid)

    def _deactivate_search_cameras(self) -> None:
        """Deactivate AI processing on search cameras."""
        for cid, node in self._nodes.items():
            if cid != self._active_camera_id and node.status == CameraStatus.SEARCHING:
                node.deactivate_ai()
                if getattr(self, "search_manager", None) is not None:
                    self.search_manager.on_search_complete(cid)

    def _perform_handoff(
        self,
        new_camera_id: str,
        recovered_track: Track,
        crop: Optional[np.ndarray] = None,
        embedding: Optional[Embedding] = None,
    ) -> None:
        """Executes active camera handoff to the newly recovered camera."""
        old_camera_id = self._active_camera_id
        suppressed_cam = getattr(self, "_suppressed_handoff_cam", None)
        suppressed_until = getattr(self, "_suppressed_handoff_until", 0.0)
        if suppressed_cam == new_camera_id and time.time() < suppressed_until:
            logger.info(
                f"[MULTI-CAM HANDOFF] Suppressing auto-handoff back to '{new_camera_id}' "
                f"because operator explicitly focused on '{self._active_camera_id}'"
            )
            return

        logger.info(
            f"[MULTI-CAM HANDOFF] Target recovered on '{new_camera_id}'! "
            f"Handing off active camera: '{old_camera_id}' -> '{new_camera_id}'"
        )

        if old_camera_id and old_camera_id in self._nodes:
            self._nodes[old_camera_id].mark_online()

        self._active_camera_id = new_camera_id
        if new_camera_id in self._nodes:
            self._nodes[new_camera_id].mark_active_target()

        # Reassociate target to the track on the new camera
        self.target_manager.reassociate_target(
            track=recovered_track,
            frame_id=0,
            timestamp_ms=time.time() * 1000.0,
        )

        # Fix B4: Do NOT auto-enroll immediately on cross-camera handoff.
        # Let Scenario 1 (mark_confirmed path) handle auto-enrollment
        # after the recovered track proves consistent for several frames.
        # This prevents gallery contamination from false handoffs.

        if self.playback_controller:
            self.playback_controller.record_auto_accept()

        # Notify forensic recorder of camera transit
        self.forensic_recorder.on_target_state_changed(
            "TRACKING", "TRANSIT", new_camera_id
        )

        # Fix A1: Feed search camera's frame to clip recorder right after handoff
        # so there's no visual gap in the forensic recording
        search_worker = self._workers.get(new_camera_id)
        if search_worker and search_worker._last_frame is not None:
            self.forensic_recorder.feed_frame(
                search_worker._last_frame,
                new_camera_id,
                time.time() * 1000.0,
                "TRACKING",
            )

        self._handoff_timestamp = time.time()
        self._transit_history.append({
            "camera_id": new_camera_id,
            "from_camera": old_camera_id,
            "timestamp": self._handoff_timestamp,
            "event": "HANDOFF",
            "track_id": recovered_track.track_id,
        })
        
        if self.route_recorder:
            b = (int(recovered_track.box.x1), int(recovered_track.box.y1), int(recovered_track.box.width), int(recovered_track.box.height))
            # Determine true stream timestamp rather than wall clock
            stream_ts = 0.0
            if self.playback_controller:
                stream_ts = self.playback_controller.current_time_ms
            elif new_camera_id in self._workers and self._workers[new_camera_id]._last_track_result:
                stream_ts = self._workers[new_camera_id]._last_track_result.timestamp_ms
            elif old_camera_id and old_camera_id in self._workers and self._workers[old_camera_id]._last_track_result:
                stream_ts = self._workers[old_camera_id]._last_track_result.timestamp_ms
            else:
                stream_ts = time.time() * 1000.0

            if old_camera_id:
                self.route_recorder.log_event(old_camera_id, recovered_track.track_id, stream_ts, "exit", (0,0,0,0), 1.0, False)
            self.route_recorder.log_event(new_camera_id, recovered_track.track_id, stream_ts, "handoff", b, 1.0, False)

        self._clear_pending_handoff()
        self._handoff_prompts_this_search = 0
        if old_camera_id and old_camera_id != new_camera_id:
            if not hasattr(self, "_handoff_source_cooldowns") or self._handoff_source_cooldowns is None:
                self._handoff_source_cooldowns = {}
            bounce_delay_s = max(5.0, float(getattr(self.search_config, "handoff_confirm_delay_s", 2.0)))
            self._handoff_source_cooldowns[old_camera_id] = self._handoff_timestamp + bounce_delay_s

        self.search_manager.reset()
        self._deactivate_search_cameras()
        self._target_lost_timestamp = 0.0

    def process_single_camera_frame(
        self, camera_id: str
    ) -> Optional[Tuple[np.ndarray, TrackResult, Optional[Target]]]:
        """Runs detection and tracking for a single camera (used in CAMERA_FOCUS state)."""
        self._sync_nodes_with_graph()
        worker = self._get_or_create_worker(camera_id)
        if worker and worker.camera.is_opened():
            success, frame, ts_ms = worker.read_frame()
            if success and frame is not None:
                self._nodes[camera_id].last_frame = frame
                det_res = self._default_detector_factory().detect(frame, timestamp_ms=ts_ms)
                track_res = worker.process_frame(frame, ts_ms, det_res)
                self._nodes[camera_id].fps = worker.fps
                ann_frame = worker.annotate(frame, track_res, self.target_manager.target)
                return ann_frame, track_res, self.target_manager.target
            else:
                self._nodes[camera_id].mark_offline()
        return None

    def read_monitoring_frames(self) -> Dict[str, np.ndarray]:
        """
        Grab a single live frame from each enabled camera WITHOUT running AI processing.
        Used by the MONITORING UI state.
        """
        self._sync_nodes_with_graph()
        frames: Dict[str, np.ndarray] = {}

        for cid, node in self._nodes.items():
            if not node.config.enabled:
                continue
            worker = self._get_or_create_worker(cid)
            if worker and worker.camera.is_opened():
                success, frame, _ = worker.read_frame()
                if success and frame is not None:
                    frames[cid] = frame
                    node.last_frame = frame
                    node.mark_online()
                else:
                    node.mark_offline()
        return frames

    @_serialized
    def set_active_camera(self, camera_id: str) -> bool:
        """Sets the active focused camera in the pipeline and ensures worker is initialized."""
        self._sync_nodes_with_graph()
        if camera_id in self._nodes:
            old_cam = self._active_camera_id
            if old_cam and old_cam in self._nodes and old_cam != camera_id:
                if self._nodes[old_cam].is_online:
                    self._nodes[old_cam].mark_online()
                self._suppressed_handoff_cam = old_cam
                self._suppressed_handoff_until = time.time() + 15.0

            self._active_camera_id = camera_id
            self._nodes[camera_id].mark_active_target()

            if hasattr(self, "search_manager") and self.search_manager.is_searching:
                self.search_manager.reset()
                self._deactivate_search_cameras()

            worker = self._get_or_create_worker(camera_id)
            if worker and worker.camera.is_opened():
                self._nodes[camera_id].mark_online()
                self._nodes[camera_id].mark_active_target()

            logger.info(f"[MULTI-CAM] Active camera manually switched to '{camera_id}'")
            return True
        return False

    @staticmethod
    def _point_tolerance(frame_w: int) -> float:
        """Compute a frame-width proportional proximity tolerance for target clicks."""
        return max(8.0, min(20.0, float(frame_w) * 0.03))

    @staticmethod
    def _encode_stream_jpeg(frame: Optional[np.ndarray], quality: int = 60) -> Optional[bytes]:
        """Encode a BGR frame for UI MJPEG streaming, downscaling wide frames to 800px max width."""
        if frame is None or not hasattr(frame, "shape"):
            return None
        try:
            h, w = frame.shape[:2]
            if w > 800:
                scale = 800.0 / w
                stream_frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
            else:
                stream_frame = frame
            ret, buf = cv2.imencode(".jpg", stream_frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
            if ret:
                return buf.tobytes()
        except Exception:
            pass
        return None

    def _ensure_frame_sync(self) -> Tuple[threading.Condition, Dict[str, int]]:
        """Lazily initialize frame condition/sequence map for minimal test harnesses built via __new__."""
        if not hasattr(self, "_frame_lock") or self._frame_lock is None:
            self._frame_lock = threading.Lock()
        if not hasattr(self, "_frame_cond") or self._frame_cond is None:
            self._frame_cond = threading.Condition(self._frame_lock)
        if not hasattr(self, "_frame_seqs") or self._frame_seqs is None:
            self._frame_seqs = {}
        return self._frame_cond, self._frame_seqs

    def has_camera(self, camera_id: str) -> bool:
        """Return True if the camera currently belongs to the active runtime topology."""
        return (camera_id in self._nodes) or (self.graph.get_node(camera_id) is not None)

    def get_camera_frame_seq(self, camera_id: str) -> Optional[int]:
        _, frame_seqs = self._ensure_frame_sync()
        with self._frame_lock:
            return frame_seqs.get(camera_id)

    def wait_for_camera_frame(self, camera_id: str, last_seq: Optional[int], timeout: float = 0.5) -> Optional[int]:
        """Wait for a new encoded frame sequence for `camera_id`, or wake immediately on graph/target changes."""
        frame_cond, frame_seqs = self._ensure_frame_sync()
        with frame_cond:
            cur_seq = frame_seqs.get(camera_id)
            if cur_seq is not None and cur_seq != last_seq:
                return cur_seq
            frame_cond.wait(timeout=timeout)
            return frame_seqs.get(camera_id)

    def register_stream_viewer(self, camera_id: str) -> None:
        """Mark a camera as having an active UI MJPEG stream subscriber."""
        frame_cond, _ = self._ensure_frame_sync()
        with frame_cond:
            if not hasattr(self, "_stream_viewers") or self._stream_viewers is None:
                self._stream_viewers = {}
            self._stream_viewers[camera_id] = self._stream_viewers.get(camera_id, 0) + 1

    def unregister_stream_viewer(self, camera_id: str) -> None:
        """Decrement active UI MJPEG stream subscriber count for a camera."""
        frame_cond, _ = self._ensure_frame_sync()
        with frame_cond:
            viewers = getattr(self, "_stream_viewers", None)
            if viewers and camera_id in viewers:
                rem = viewers[camera_id] - 1
                if rem <= 0:
                    viewers.pop(camera_id, None)
                else:
                    viewers[camera_id] = rem

    def get_camera_frame_jpeg(self, camera_id: str, quality: int = 75) -> Optional[bytes]:
        """Returns the latest frame-locked JPEG bytes for a camera feed, encoding lazily if uncached."""
        frame_cond, _ = self._ensure_frame_sync()
        with frame_cond:
            cached = self._latest_jpegs.get(camera_id)
            if cached is not None:
                return cached

        # Fallback to cached frames or active camera reader if available
        frame = None
        node = self._nodes.get(camera_id)
        if node is not None:
            frame = node.last_frame

        worker = self._workers.get(camera_id)
        if frame is None and worker is not None:
            frame = worker._last_frame
            if frame is None and getattr(worker, "camera", None) is not None:
                frame = getattr(worker.camera, "_latest_frame", None)

        if frame is not None:
            raw_bytes = self._encode_stream_jpeg(frame, quality=quality)
            if raw_bytes is not None:
                with frame_cond:
                    # Cache lazily-encoded JPEG if no newer frame arrived while encoding
                    cur_node = self._nodes.get(camera_id)
                    if cur_node is None or cur_node.last_frame is frame or cur_node.last_frame is None:
                        self._latest_jpegs[camera_id] = raw_bytes
                return raw_bytes
        return None

    def get_all_camera_cards(self) -> List[Dict[str, Any]]:
        """Returns structured metadata for all cameras in the surveillance grid."""
        cards = []
        progress = self.search_manager.get_progress()
        searching_cams = set(progress.active_cameras) if self.search_manager.is_searching else set()
        valid_graph_ids = sorted(list(self.graph.all_camera_ids()))

        for cid in valid_graph_ids:
            node = self._nodes.get(cid)
            cfg = node.config if node else self.graph.get_node(cid)
            if not cfg:
                continue
            is_active = (cid == self._active_camera_id)
            is_searching = (cid in searching_cams)
            
            if is_active and node and node.is_online:
                status_str = "ACTIVE"
            elif is_searching:
                status_str = f"SEARCHING (R={self.search_manager.get_progress().search_radius})"
            elif node and node.is_online:
                status_str = "STANDBY"
            elif cfg.enabled:
                status_str = "STANDBY"
            else:
                status_str = "OFFLINE"

            has_frame = (node.last_frame is not None) if node else False
            if not has_frame:
                has_frame = (cid in self._latest_jpegs)

            cards.append({
                "camera_id": cid,
                "name": cfg.name or cid,
                "source": cfg.source,
                "source_type": cfg.source_type.value if hasattr(cfg.source_type, "value") else str(cfg.source_type),
                "enabled": cfg.enabled,
                "is_active": is_active,
                "is_searching": is_searching,
                "status": status_str,
                "fps": round(node.fps, 1) if node else 0.0,
                "floor": cfg.floor,
                "zone": cfg.zone,
                "has_frame": has_frame,
            })
        return cards

    def stream(
        self,
    ) -> Generator[Dict[str, Tuple[Optional[np.ndarray], Optional[TrackResult], Optional[Target]]], None, None]:
        """Continuous generator yielding multi-camera step results."""
        self._is_running = True
        try:
            while self._is_running:
                results = self.step()
                # Yield to background threads (capture loops, UI handlers)
                # to prevent thread starvation under heavy inference loads
                time.sleep(0.005)
                yield results
        finally:
            self.stop()

    def _stop_workers_list(self, workers_list: List[Tuple[str, CameraWorker]]) -> None:
        """Stop multiple CameraWorkers in parallel so hardware camera releases never stack serially."""
        if not workers_list:
            return
        if len(workers_list) == 1:
            cid, worker = workers_list[0]
            try:
                worker.stop()
            except Exception as e:
                logger.debug(f"Error stopping worker '{cid}': {e}")
            return

        executor = getattr(self, "_executor", None)
        if executor is not None:
            try:
                futures = [executor.submit(worker.stop) for _, worker in workers_list]
                for fut in futures:
                    try:
                        fut.result()
                    except Exception as e:
                        logger.debug(f"Parallel worker stop error: {e}")
                return
            except RuntimeError:
                pass
        for cid, worker in workers_list:
            try:
                worker.stop()
            except Exception as e:
                logger.debug(f"Error stopping worker '{cid}': {e}")

    def _init_workers_parallel(self, cids: List[str]) -> Dict[str, CameraWorker]:
        """Initialize multiple enabled CameraWorkers concurrently so multi-camera loads scale ~1x."""
        initialized: Dict[str, CameraWorker] = {}
        if not cids:
            return initialized
        if len(cids) == 1:
            w = self._get_or_create_worker(cids[0])
            if w is not None:
                initialized[cids[0]] = w
            return initialized

        executor = getattr(self, "_executor", None)
        if executor is not None:
            try:
                fut_map = {executor.submit(self._get_or_create_worker, cid): cid for cid in cids}
                for fut, cid in fut_map.items():
                    try:
                        w = fut.result()
                        if w is not None:
                            initialized[cid] = w
                    except Exception as e:
                        logger.warning(f"[MULTI-CAM] Parallel worker init error for '{cid}': {e}")
                return initialized
            except RuntimeError:
                pass
        for cid in cids:
            w = self._get_or_create_worker(cid)
            if w is not None:
                initialized[cid] = w
        return initialized

    def _push_preview_frames(
        self,
        worker_map: Optional[Dict[str, CameraWorker]] = None,
        node_map: Optional[Dict[str, CameraNode]] = None,
    ) -> None:
        """Stage initial/seek video frames into node buffers & stream cache so UI renders immediately."""
        w_items = list((worker_map if worker_map is not None else self._workers).items())
        n_map = node_map if node_map is not None else self._nodes
        if not w_items:
            return

        stream_viewers = getattr(self, "_stream_viewers", None) or {}
        staged: Dict[str, Tuple[np.ndarray, Optional[bytes]]] = {}
        for cid, worker in w_items:
            cam = getattr(worker, "camera", None)
            if cam is None:
                continue
            frame = None
            if hasattr(cam, "peek_prefetched_frame"):
                frame = cam.peek_prefetched_frame()
            if frame is None and hasattr(cam, "prefetch_first_frame"):
                frame = cam.prefetch_first_frame()
            if frame is None:
                continue

            worker._last_frame = frame
            ann_frame = frame
            if hasattr(worker, "annotate"):
                try:
                    ann_frame = worker.annotate(frame, TrackResult(tracks=[]), None, candidate_similarities={})
                except Exception:
                    ann_frame = frame
            jpeg_buf = self._encode_stream_jpeg(ann_frame, quality=60) if stream_viewers.get(cid, 0) > 0 else None
            staged[cid] = (ann_frame, jpeg_buf)

        if not staged:
            return

        frame_cond, frame_seqs = self._ensure_frame_sync()
        with frame_cond:
            for cid, (ann_frame, jpeg_buf) in staged.items():
                node = n_map.get(cid)
                if node is not None:
                    node.last_frame = ann_frame
                if jpeg_buf is not None:
                    self._latest_jpegs[cid] = jpeg_buf
                else:
                    self._latest_jpegs.pop(cid, None)
                frame_seqs[cid] = frame_seqs.get(cid, 0) + 1
            frame_cond.notify_all()

    def seek_playback(self, timestamp_ms: float) -> float:
        """Seek playback timeline and immediately refresh UI frames even if paused."""
        pc = getattr(self, "playback_controller", None)
        if pc is None:
            return 0.0
        pc.seek(timestamp_ms)
        workers_snapshot = dict(self._workers)
        for worker in workers_snapshot.values():
            worker._last_track_result = None
            worker._last_frame_time = 0.0
        self._push_preview_frames(workers_snapshot)
        return float(pc.current_time_ms)

    def update_graph(self, new_graph: CameraGraph) -> None:
        """
        Dynamically updates the camera topology graph at runtime.
        Synchronizes camera nodes, stops removed/changed workers in parallel, spawns new workers
        concurrently, and stages immediate preview frames for video sources.
        """
        self._is_paused = True
        try:
            with self._pipeline_lock:
                logger.info(f"[MULTI-CAM] Dynamically updating camera topology graph ({len(new_graph.all_camera_ids())} cameras)...")
                self.graph = new_graph
                self.search_manager._graph = new_graph
                self.search_manager.reset()

                self.topology_version = getattr(self, "topology_version", 0) + 1

                all_new_ids = set(new_graph.all_camera_ids())
                old_video_sources = {
                    cid: node.config.source
                    for cid, node in self._nodes.items()
                    if node.config.source_type == SourceType.VIDEO_FILE
                }

                # Build temporary dicts for atomic swap
                new_workers = dict(self._workers)
                new_nodes = dict(self._nodes)
                new_annotators = dict(self._annotators)

                # 1. Detach removed workers first and stop them in parallel
                removed_workers: List[Tuple[str, CameraWorker]] = []
                for old_id in list(new_workers.keys()):
                    if old_id not in all_new_ids:
                        logger.info(f"[MULTI-CAM] Releasing removed camera worker '{old_id}'")
                        if getattr(self, "recording_manager", None):
                            self.recording_manager.stop_camera_recording(old_id)
                        if getattr(self, "playback_controller", None):
                            self.playback_controller.cameras.pop(old_id, None)
                        worker = new_workers.pop(old_id, None)
                        if worker is not None:
                            removed_workers.append((old_id, worker))

                for old_id in list(new_nodes.keys()):
                    if old_id not in all_new_ids:
                        new_nodes.pop(old_id, None)
                        new_annotators.pop(old_id, None)
                        with self._frame_lock:
                            self._latest_jpegs.pop(old_id, None)

                # 2. Sync nodes and detect source-changed/disabled existing workers to replace
                cids_to_init: List[str] = []
                for cid in sorted(all_new_ids):
                    node_cfg = new_graph.get_node(cid)
                    if not node_cfg:
                        continue
                    if cid in new_nodes:
                        old_cfg = new_nodes[cid].config
                        source_changed = (
                            str(old_cfg.source) != str(node_cfg.source)
                            or old_cfg.source_type != node_cfg.source_type
                        )
                        if (source_changed or not node_cfg.enabled) and cid in new_workers:
                            w = new_workers.pop(cid, None)
                            if w is not None:
                                if getattr(self, "recording_manager", None):
                                    self.recording_manager.stop_camera_recording(cid)
                                if getattr(self, "playback_controller", None):
                                    self.playback_controller.cameras.pop(cid, None)
                                removed_workers.append((cid, w))
                            with self._frame_lock:
                                self._latest_jpegs.pop(cid, None)
                            with self._worker_lock:
                                self._failed_worker_times.pop(cid, None)
                        new_nodes[cid].config = node_cfg
                        if not node_cfg.enabled:
                            new_nodes[cid].mark_disabled()
                        elif new_nodes[cid].status == CameraStatus.DISABLED:
                            new_nodes[cid].mark_offline()
                    else:
                        node = CameraNode(node_cfg)
                        if not node_cfg.enabled:
                            node.mark_disabled()
                        new_nodes[cid] = node
                        new_annotators[cid] = FrameAnnotator(
                            draw_fps=self.config.visualization.draw_fps,
                            draw_boxes=self.config.visualization.draw_boxes,
                            draw_ids=self.config.visualization.draw_ids,
                            box_thickness=self.config.visualization.box_thickness,
                            font_scale=self.config.visualization.font_scale,
                        )

                    if node_cfg.enabled and cid not in new_workers:
                        self._nodes[cid] = new_nodes[cid]
                        self._annotators[cid] = new_annotators[cid]
                        cids_to_init.append(cid)

                # Stop old/changed workers concurrently so slow webcams release in parallel
                self._stop_workers_list(removed_workers)

                has_video_sources = any(
                    cfg.enabled and (
                        cfg.source_type == SourceType.VIDEO_FILE
                        or str(cfg.source).lower().endswith((".mp4", ".avi", ".mkv"))
                    )
                    for cfg in (new_graph.get_node(cid) for cid in all_new_ids)
                    if cfg is not None
                )
                if has_video_sources and getattr(self, "playback_controller", None) is None:
                    from src.playback.controller import PlaybackController
                    self.playback_controller = PlaybackController()
                    self.playback_controller.set_config(self.config)

                if cids_to_init:
                    new_workers.update(self._init_workers_parallel(cids_to_init))

                # Keep PlaybackController aligned with active graph sources so switching
                # from paused/ended recorded videos back to live feeds resumes streaming.
                if not has_video_sources:
                    if getattr(self, "playback_controller", None) is not None:
                        try:
                            self.playback_controller.release_all()
                        except Exception as e:
                            logger.debug(f"Error releasing playback controller on live switch: {e}")
                        self.playback_controller = None
                elif getattr(self, "playback_controller", None) is not None:
                    new_video_sources = {
                        cid: cfg.source
                        for cid in all_new_ids
                        for cfg in (new_graph.get_node(cid),)
                        if cfg is not None and cfg.enabled and cfg.source_type == SourceType.VIDEO_FILE
                    }
                    self.playback_controller.max_duration_ms = max(
                        (cam.duration_ms for cam in self.playback_controller.cameras.values()),
                        default=0.0,
                    )
                    if (
                        old_video_sources != new_video_sources
                        or (
                            self.playback_controller.max_duration_ms > 0.0
                            and self.playback_controller.current_time_ms >= self.playback_controller.max_duration_ms
                        )
                    ):
                        if self.playback_controller.cameras:
                            self.playback_controller.seek(0.0)
                        else:
                            self.playback_controller.current_time_ms = 0.0

                # 3. Update active camera if previous active camera was deleted or disabled
                enabled_ids = [cid for cid in all_new_ids if new_nodes.get(cid) and new_nodes[cid].config.enabled]
                if self._active_camera_id not in enabled_ids:
                    self._active_camera_id = sorted(enabled_ids)[0] if enabled_ids else (sorted(list(all_new_ids))[0] if all_new_ids else None)
                    if self._active_camera_id:
                        logger.info(f"[MULTI-CAM] Active camera reassigned to '{self._active_camera_id}'")
                    else:
                        logger.info("[MULTI-CAM] No active camera remaining in graph.")

                # Atomic swap of dictionaries
                self._workers = new_workers
                self._nodes = new_nodes
                self._annotators = new_annotators
                frame_cond, frame_seqs = self._ensure_frame_sync()
                with frame_cond:
                    for old_id in list(frame_seqs.keys()):
                        if old_id not in all_new_ids:
                            frame_seqs.pop(old_id, None)
                    frame_cond.notify_all()

                # Push initial video frames immediately so UI exits placeholder without waiting for GPU warmup
                if has_video_sources:
                    self._push_preview_frames(new_workers, new_nodes)
        finally:
            self._is_paused = False

    def release_all_cameras(self) -> None:
        """Safely stops and releases all active camera capture handles in parallel."""
        logger.info("[MULTI-CAM] Releasing all camera capture handles...")
        if getattr(self, "recording_manager", None):
            for cid in list(self._workers.keys()):
                self.recording_manager.stop_camera_recording(cid)

        frame_cond, _ = self._ensure_frame_sync()
        with frame_cond:
            workers_to_stop = list(self._workers.items())
            self._workers.clear()
            self._latest_jpegs.clear()
            for node in self._nodes.values():
                node.last_frame = None
            frame_cond.notify_all()

        self._stop_workers_list(workers_to_stop)

        with self._worker_lock:
            self._initializing_workers.clear()
            self._failed_worker_times.clear()

    def restart_cameras(self) -> None:
        """Restarts active feeds fast: seeks video feeds to start cleanly, or re-initializes hardware sources."""
        logger.info("[MULTI-CAM] Executing camera restart sequence...")
        self._is_paused = True
        try:
            with self._pipeline_lock:
                enabled_nodes = [
                    (cid, self.graph.get_node(cid))
                    for cid in sorted(self.graph.all_camera_ids())
                ]
                enabled_nodes = [(cid, cfg) for cid, cfg in enabled_nodes if cfg is not None and cfg.enabled]
                has_hardware = any(
                    cfg.source_type not in (SourceType.VIDEO_FILE, SourceType.SYNTHETIC)
                    for _, cfg in enabled_nodes
                )

                # Fast path for purely file-based / synthetic playback: seek back to 0 and reset trackers in <50ms
                all_workers_open = (
                    len(enabled_nodes) > 0
                    and all(
                        cid in self._workers and self._workers[cid].camera.is_opened()
                        for cid, _ in enabled_nodes
                    )
                )
                if not has_hardware and all_workers_open:
                    self.clear_target()
                    self.search_manager.reset()
                    for worker in self._workers.values():
                        worker.tracker = self._tracker_factory()
                        worker._last_track_result = None
                        worker._last_frame_time = 0.0
                    if getattr(self, "playback_controller", None) is not None:
                        self.playback_controller.seek(0.0)
                        self.playback_controller.play()
                    self._push_preview_frames()
                    logger.info(f"[MULTI-CAM] Fast-restarted {len(self._workers)} video/synthetic camera(s).")
                    return

                self.release_all_cameras()
                if has_hardware:
                    time.sleep(0.25)  # allow OS USB/MSMF driver to settle only when hardware cameras exist
                if getattr(self, "playback_controller", None) is not None:
                    self.playback_controller.cameras.clear()
                    self.playback_controller.current_time_ms = 0.0
                self._sync_nodes_with_graph()
                cids_to_init = [cid for cid, _ in enabled_nodes]
                self._init_workers_parallel(cids_to_init)
                if getattr(self, "playback_controller", None) is not None and self.playback_controller.cameras:
                    self.playback_controller.seek(0.0)
                    self.playback_controller.play()
                self._push_preview_frames()
                logger.info(f"[MULTI-CAM] All cameras restarted. Re-initialized {len(self._workers)} camera workers.")
        finally:
            self._is_paused = False

    def pause_processing(self) -> None:
        """Safely pauses pipeline step loop and releases all camera handles for hardware probing."""
        logger.info("[MULTI-CAM] Pausing pipeline processing for hardware access...")
        self._is_paused = True
        with self._pipeline_lock:
            self.release_all_cameras()

    def resume_processing(self) -> None:
        """Restores camera handles and resumes pipeline step loop."""
        logger.info("[MULTI-CAM] Resuming pipeline processing...")
        with self._pipeline_lock:
            self.restart_cameras()
            self._is_paused = False


    @_serialized
    def confirm_handoff(self) -> bool:
        """Called by UI to explicitly confirm a pending handoff."""
        cid = getattr(self, "_pending_handoff_cam", None)
        if cid:
            track = getattr(self, "_pending_handoff_track", None)
            crop = getattr(self, "_pending_handoff_crop", None)
            emb = getattr(self, "_pending_handoff_emb", None)
            self._last_handoff_prompt_time = time.time()
            if track is not None:
                logger.info(f"[MULTI-CAM HANDOFF] Human CONFIRMED handoff to '{cid}' for Track #{track.track_id}")
                self._perform_handoff(cid, track, crop, emb)

            self._clear_pending_handoff()
            if self.playback_controller:
                self.playback_controller.play()
            return True
        return False

    def accept_handoff(self) -> bool:
        """Alias used by POST /api/handoff/confirm (the endpoint called a method that did not exist)."""
        return self.confirm_handoff()

    @_serialized
    def reject_handoff(self) -> bool:
        """Called by UI to reject a pending handoff and suppress immediate re-prompts."""
        cid = getattr(self, "_pending_handoff_cam", None)
        if cid:
            track = getattr(self, "_pending_handoff_track", None)
            logger.info(f"[MULTI-CAM HANDOFF] Human REJECTED handoff to '{cid}'")
            now = time.time()
            reject_cd = float(getattr(getattr(self, "search_config", None), "handoff_reject_cooldown_s", 30.0))
            if not hasattr(self, "_rejected_handoff_cams") or self._rejected_handoff_cams is None:
                self._rejected_handoff_cams = {}
            if not hasattr(self, "_rejected_handoff_tracks") or self._rejected_handoff_tracks is None:
                self._rejected_handoff_tracks = {}
            self._rejected_handoff_cams[cid] = now + reject_cd
            if track is not None:
                self._rejected_handoff_tracks[(cid, track.track_id)] = now + reject_cd
            self._last_handoff_prompt_time = now

            if self.target_manager.target.state == TargetState.UNCERTAIN:
                self.target_manager.target.state = TargetState.SEARCHING
            self.search_manager.on_candidate_lost(cid)
            self._clear_pending_handoff()

            if self.playback_controller:
                self.playback_controller.play()
            return True
        return False

    def export_forensic_clip(self, output_dir: Optional[str] = None) -> Optional[str]:
        """Exports the current forensic recording as an MP4. Returns the file path."""
        if not self.forensic_recorder.is_recording:
            return None
        out_dir = output_dir or self.config.forensic.export_dir
        os.makedirs(out_dir, exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(out_dir, f"forensic_clip_{timestamp}.mp4")
        return self.forensic_recorder.stop_and_export(output_path)

    def stop(self) -> None:
        """Stop all camera workers and release resources safely without deadlock."""
        with self._pipeline_lock:
            if not self._is_running and len(self._workers) == 0:
                return
            self._is_running = False
            self._is_paused = False

            # Stop continuous recording writers and retention daemon
            if getattr(self, "recording_manager", None):
                try:
                    self.recording_manager.stop_all()
                except Exception as e:
                    logger.debug(f"Error stopping recording manager: {e}")

            # Discard any in-progress forensic recording
            if self.forensic_recorder.is_recording:
                try:
                    if getattr(self, "forensic_recorder", None) and hasattr(self.forensic_recorder, "discard"):
                        self.forensic_recorder.discard()
                except Exception:
                    pass

            for worker in list(self._workers.values()):
                try:
                    worker.stop()
                except Exception as e:
                    logger.debug(f"Error stopping worker during pipeline stop: {e}")
                worker._last_frame = None
                worker._last_track_result = None
            self._workers.clear()

            try:
                self._executor.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass

            if self.playback_controller:
                try:
                    self.playback_controller.release_all()
                except Exception:
                    pass

            # Close decision logger if active
            if hasattr(self, "decision_logger") and self.decision_logger is not None:
                try:
                    self.decision_logger.close()
                except Exception:
                    pass

            # Persist target gallery on graceful shutdown
            if getattr(self.config, "storage", None) and self.config.storage.enabled:
                try:
                    self.identity.save_to_db(self.config.storage.db_path)
                except Exception:
                    pass

            # Drop retained frame arrays, JPEGs, and transient cooldown state
            for node in self._nodes.values():
                node.last_frame = None
            self._last_candidate_scores.clear()
            self._switch_consensus.clear()
            self._bystander_history.clear()
            self._rejected_handoff_cams.clear()
            self._rejected_handoff_tracks.clear()
            self._handoff_source_cooldowns.clear()
            self._clear_pending_handoff()

        frame_cond, frame_seqs = self._ensure_frame_sync()
        with frame_cond:
            self._latest_jpegs.clear()
            frame_seqs.clear()
            if hasattr(self, "_stream_viewers") and self._stream_viewers:
                self._stream_viewers.clear()
            frame_cond.notify_all()
        trim_gpu_memory()
        logger.info("[MULTI-CAM] Pipeline stopped.")

    def get_hardware_profile(self) -> HardwareProfile:
        """Return the resolved HardwareProfile for this pipeline (or detect on demand)."""
        hp = getattr(self, "hardware_profile", None)
        if hp is None:
            hp = detect_hardware_profile(
                requested_device=getattr(getattr(self.config, "inference", None), "device", "auto") if hasattr(self, "config") else "auto",
                engine_type=getattr(getattr(self.config, "inference", None), "engine_type", "auto") if hasattr(self, "config") else "auto",
                precision=getattr(getattr(self.config, "inference", None), "precision", "auto") if hasattr(self, "config") else "auto",
            )
            self.hardware_profile = hp
        return hp

    def profile_hardware(self=None) -> str:
        """Profile system hardware and return the recommended ReID model ID."""
        if self is not None and getattr(self, "hardware_profile", None) is not None:
            return self.hardware_profile.recommended_reid_model
        return detect_hardware_profile().recommended_reid_model

    def set_reid_model(self, model_name: str, auto_rollback: bool = True) -> bool:
        """Dynamically switches the ReID model at runtime via the modular ReID registry."""
        raw_request = (model_name or "").strip()
        if not raw_request:
            return False

        hp = self.get_hardware_profile()
        resolved_model = hp.recommended_reid_model if raw_request.lower() == "auto" else raw_request.lower()

        if not is_reid_model_supported(resolved_model):
            logger.warning(f"Unsupported ReID model: {model_name}")
            return False

        old_cfg_model = self.config.reid.model_name
        active_model_now = getattr(self.reid_extractor, "model_name", old_cfg_model)
        if active_model_now == resolved_model and old_cfg_model == raw_request.lower():
            return True

        self.pause_processing()
        try:
            logger.info(f"Switching ReID model from '{active_model_now}' to '{resolved_model}' (config='{raw_request}')")

            # 1. Clear target & gallery (embeddings are incompatible across models)
            self.clear_target()

            # 2. Re-initialize extractor using the hardware-adaptive factory
            new_extractor = create_reid_extractor(
                config=self.config,
                hardware_profile=hp,
                model_name_override=resolved_model,
            )

            # 3. Apply to pipeline & config
            self.reid_extractor = new_extractor
            self.config.reid.model_name = "auto" if raw_request.lower() == "auto" else new_extractor.model_name

            # 4. Apply to IdentityManager & align vector store dimension if needed
            if self.target_manager and self.target_manager.identity_manager:
                im = self.target_manager.identity_manager
                im.reid_extractor = new_extractor
                vs = getattr(im, "vector_store", None)
                if vs is not None and hasattr(vs, "clear"):
                    vs.clear()

            # 5. Apply to all existing Trackers
            for worker in self._workers.values():
                if hasattr(worker, "tracker") and worker.tracker:
                    worker.tracker.reid_extractor = new_extractor

            logger.info(f"Successfully switched ReID model to '{new_extractor.model_name}' ({new_extractor.active_backend}).")

        except Exception as e:
            logger.error(f"Failed to switch ReID model: {e}")
            self.config.reid.model_name = old_cfg_model
            return False
        finally:
            self.resume_processing()

        if auto_rollback:
            self._start_rollback_monitor(old_cfg_model, raw_request)

        return True

    def _start_rollback_monitor(self, old_model: str, new_model: str) -> None:
        """Starts a background thread to monitor FPS and rollback if performance degrades severely."""
        def monitor_loop():
            import time
            time.sleep(2)  # Give pipeline time to stabilize after unpause
            start_fps = self._current_fps
            logger.info(f"[ROLLBACK MONITOR] Starting FPS after switch: {start_fps:.1f}")
            
            check_duration = 10
            fps_samples = []
            
            for _ in range(check_duration):
                time.sleep(1)
                fps_samples.append(self._current_fps)
                
            avg_fps = sum(fps_samples) / len(fps_samples)
            logger.info(f"[ROLLBACK MONITOR] Avg FPS over {check_duration}s: {avg_fps:.1f}")
            
            # Trigger rollback if FPS is abysmally low (<10) OR drops by more than 50%
            if avg_fps < 10.0 or (start_fps > 10.0 and avg_fps < start_fps * 0.5):
                logger.warning(f"[ROLLBACK MONITOR] Severe lag detected (Avg: {avg_fps:.1f} FPS). Rolling back ReID model to {old_model}...")
                self.set_reid_model(old_model, auto_rollback=False)

        import threading
        t = threading.Thread(target=monitor_loop, daemon=True)
        t.start()
