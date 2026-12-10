"""Orchestrates playback across multiple VideoFileCameras.

UNUSED:
- PlaybackController.get_time (lines 182-185): Direct playback clock accessor retained as a convenience API alongside get_state().
"""

from __future__ import annotations

import concurrent.futures
import logging
import threading
import time
from typing import Dict, List, Tuple

from src.camera.video_file import VideoFileCamera

logger = logging.getLogger(__name__)


class PlaybackController:
    """
    Manages synchronized playback for multiple video files.
    Maintains a global clock, playback state, and speed.
    """

    def __init__(self) -> None:
        self.cameras: Dict[str, VideoFileCamera] = {}
        
        self.current_time_ms: float = 0.0
        self.max_duration_ms: float = 0.0
        self.playback_speed: float = 1.0
        
        self.is_playing: bool = False
        
        self._lock = threading.Lock()
        self._last_tick_time: float = 0.0
        self.mode: str = "playback"  # "playback" or "fast_scan"
        self.skip_zones = []  # List[Tuple[float, float]]
        self.stats = {
            "frames_processed": 0,
            "auto_accepted": 0,
            "human_interventions": 0,
            "start_time": 0.0
        }
        self.config = None



    def set_config(self, config):
        self.config = config


    def pause_for_human_review(self) -> None:
        """Pauses fast scan and rewinds to allow human operator to intervene."""
        if self.mode != "fast_scan":
            return
            
        self.mode = "playback"
        self.pause()
        self.stats["human_interventions"] += 1
        
        rewind_ms = self.config.playback.fast_scan_rewind_s * 1000 if self.config else 5000.0
        self.seek(self.current_time_ms - rewind_ms)
        logger.info("Paused fast scan for human review.")
        
    def record_auto_accept(self) -> None:
        if self.mode == "fast_scan":
            self.stats["auto_accepted"] += 1


    def start_fast_scan(self, skip_zones: List[Tuple[float, float]] = None):
        with self._lock:
            self.mode = "fast_scan"
            self.skip_zones = skip_zones or []
            self.is_playing = True
            self.stats["frames_processed"] = 0
            self.stats["auto_accepted"] = 0
            self.stats["human_interventions"] = 0
            self.stats["start_time"] = time.time()
            self._last_tick_time = time.time()
            logger.info("Fast scan started.")

    def add_camera(self, camera_id: str, camera: VideoFileCamera) -> None:
        """Adds a camera to be managed by the controller."""
        with self._lock:
            self.cameras[camera_id] = camera
            if hasattr(camera, "speed_multiplier"):
                camera.speed_multiplier = self.playback_speed
            if camera.duration_ms > self.max_duration_ms:
                self.max_duration_ms = camera.duration_ms

    def _seek_all_locked(self, target_ms: float) -> None:
        """Seek every managed video camera in parallel (caller holds self._lock)."""
        cams = list(self.cameras.values())
        if not cams:
            return
        if len(cams) == 1:
            cams[0].seek(target_ms)
            return
        max_workers = min(8, len(cams))
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="VideoSeek") as ex:
            futures = [ex.submit(cam.seek, target_ms) for cam in cams]
            for fut in futures:
                try:
                    fut.result()
                except Exception as e:
                    logger.debug(f"Parallel camera seek error: {e}")

    def play(self) -> None:
        """Starts or resumes playback."""
        with self._lock:
            if not self.is_playing:
                # If already at end of video, automatically restart from beginning
                if self.max_duration_ms > 0 and self.current_time_ms >= (self.max_duration_ms - 50.0):
                    self.current_time_ms = 0.0
                    self._seek_all_locked(0.0)
                self.is_playing = True
                self._last_tick_time = time.time()
                logger.info("Playback started.")

    def pause(self) -> None:
        """Pauses playback."""
        with self._lock:
            if self.is_playing:
                self.is_playing = False
                logger.info(f"Playback paused at {self.current_time_ms:.1f}ms.")

    def toggle_play_pause(self) -> None:
        """Toggles between play and pause."""
        with self._lock:
            if self.is_playing:
                self.is_playing = False
                logger.info(f"Playback paused at {self.current_time_ms:.1f}ms.")
            else:
                if self.max_duration_ms > 0 and self.current_time_ms >= (self.max_duration_ms - 50.0):
                    self.current_time_ms = 0.0
                    self._seek_all_locked(0.0)
                self.is_playing = True
                self._last_tick_time = time.time()
                logger.info("Playback resumed.")

    def seek(self, timestamp_ms: float) -> None:
        """Seeks all cameras to a specific timestamp concurrently."""
        with self._lock:
            self._last_tick_time = time.time()
            max_d = self.max_duration_ms if self.max_duration_ms > 0 else 1e9
            target_ms = max(0.0, min(timestamp_ms, max_d))
            self.current_time_ms = target_ms
            logger.info(f"Seeked to {self.current_time_ms:.1f}ms.")
            self._seek_all_locked(self.current_time_ms)
            self._last_tick_time = time.time()

    def set_speed(self, speed: float) -> None:
        """Sets the playback speed multiplier."""
        with self._lock:
            self.playback_speed = max(0.1, speed)
            for cam in self.cameras.values():
                if hasattr(cam, "speed_multiplier"):
                    cam.speed_multiplier = self.playback_speed
            if self.is_playing:
                self._last_tick_time = time.time()
            logger.info(f"Playback speed set to {self.playback_speed}x.")

    def step(self) -> None:
        """
        Advances the global clock if playing.
        Should be called frequently by the pipeline's main loop.
        """
        with self._lock:
            if not self.is_playing:
                return
                
            if self.mode == "fast_scan":
                self.stats["frames_processed"] += 1
                # Check skip zones
                for start_ms, end_ms in self.skip_zones:
                    if start_ms <= self.current_time_ms < end_ms:
                        self.current_time_ms = end_ms
                        self._seek_all_locked(self.current_time_ms)
                        break

            now = time.time()
            delta_s = now - self._last_tick_time
            self._last_tick_time = now

            # Advance time according to speed
            # In fast_scan, time is advanced by the frame timestamps via runtime pipeline, not clock delta.
            if self.mode == "playback":
                delta_ms = delta_s * 1000.0 * self.playback_speed
                self.current_time_ms += delta_ms
                
                # Catch-up logic: if a camera is lagging behind the global clock, skip frames.
                for cam in self.cameras.values():
                    if hasattr(cam, 'catch_up'):
                        cam.catch_up(self.current_time_ms)

            if self.current_time_ms >= self.max_duration_ms:
                self.current_time_ms = self.max_duration_ms
                self.is_playing = False
                logger.info("Playback reached end of videos.")

    def get_time(self) -> float:
        """Returns the current playback timestamp in milliseconds."""
        with self._lock:
            return self.current_time_ms

    def release_all(self) -> None:
        """Releases all managed video files."""
        with self._lock:
            self.is_playing = False
            for cam in self.cameras.values():
                cam.release()
            self.cameras.clear()
            self.current_time_ms = 0.0
            self.max_duration_ms = 0.0
