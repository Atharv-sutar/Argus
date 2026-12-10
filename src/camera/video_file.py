"""Camera acquisition module for recorded video files.

Supports low-overhead FFMPEG opening, single-pass keyframe seeking, optional background
all-intra seek proxies for legacy non-keyframe codecs (e.g., Indeo 5), and bounded
catch-up syncing with PlaybackController.

UNUSED:
- VideoFileCamera.read_at (lines 345-350): Random-access frame seek utility kept for offline inspection/testing; playback uses sequential read()/seek().
"""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Optional, Tuple
import numpy as np

try:
    import cv2
except ImportError:
    cv2 = None

from src.core.interfaces import BaseCamera

logger = logging.getLogger(__name__)

# Codecs/fourccs lacking fast dense keyframes in AVI/WMV containers (linear decode on seek)
_SLOW_SEEK_CODECS = frozenset({
    "IV50",
    "IV41",
    "IV32",
    "CVID",
    "MSVC",
    "CRAM",
    "WMV1",
    "WMV2",
    "WMV3",
    "MP43",
    "MP42",
    "DIV3",
})
_MAX_PROXY_SOURCE_BYTES = 200 * 1024 * 1024
_SEEK_CACHE_DIR = Path(tempfile.gettempdir()) / "argus_seek_cache"
_PROXY_BUILD_LOCK = threading.Lock()
_PROXY_BUILD_IN_FLIGHT: dict[str, threading.Event] = {}


def _open_cv_video_capture(path: str) -> Any:
    """Open a recorded video file preferring FFMPEG on Windows for fast container probing."""
    ffmpeg_backend = getattr(cv2, "CAP_FFMPEG", None)
    if ffmpeg_backend is not None:
        cap = cv2.VideoCapture(path, ffmpeg_backend)
        if cap is not None and cap.isOpened():
            return cap
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
    return cv2.VideoCapture(path)


def _extract_fourcc(cap: Any) -> str:
    try:
        raw = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
        return "".join(chr((raw >> (8 * i)) & 0xFF) for i in range(4)).upper()
    except Exception:
        return ""


def _proxy_cache_path_for(file_path: str) -> Optional[Path]:
    """Compute content-signature cache path for a slow-seek video file."""
    try:
        resolved = Path(file_path).resolve()
        st = resolved.stat()
        if st.st_size <= 0 or st.st_size > _MAX_PROXY_SOURCE_BYTES:
            return None
        key = f"{resolved}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8", errors="ignore")
        digest = hashlib.sha1(key).hexdigest()[:20]
        return _SEEK_CACHE_DIR / f"{digest}.avi"
    except OSError:
        return None


def _build_seek_proxy_file(file_path: str, dest_path: Path) -> Optional[str]:
    """Transcode slow-seek AVI/legacy file to an all-intra lossless proxy in background."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        return None
    if dest_path.is_file() and dest_path.stat().st_size > 0:
        return str(dest_path)

    with _PROXY_BUILD_LOCK:
        cache_key = str(dest_path)
        if dest_path.is_file() and dest_path.stat().st_size > 0:
            return cache_key
        in_flight = _PROXY_BUILD_IN_FLIGHT.get(cache_key)
        if in_flight is None:
            ev = threading.Event()
            _PROXY_BUILD_IN_FLIGHT[cache_key] = ev
            is_builder = True
        else:
            ev = in_flight
            is_builder = False

    if not is_builder:
        ev.wait(timeout=15.0)
        return str(dest_path) if dest_path.is_file() else None

    tmp_path = dest_path.with_name(f".tmp_{os.getpid()}_{threading.get_ident()}_{dest_path.name}")
    try:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        # Try lossless intra utvideo first (fastest parallel build & bit-exact), fall back to high-quality mjpeg
        for codec_args in (
            ["-c:v", "utvideo", "-g", "1", "-fps_mode", "cfr"],
            ["-c:v", "mjpeg", "-q:v", "2", "-g", "1", "-fps_mode", "cfr"],
        ):
            cmd = [ffmpeg_bin, "-y", "-v", "error", "-i", str(file_path), *codec_args, "-an", str(tmp_path)]
            res = subprocess.run(cmd, capture_output=True, timeout=60)
            if res.returncode == 0 and tmp_path.is_file() and tmp_path.stat().st_size > 0:
                os.replace(tmp_path, dest_path)
                logger.info(f"[VIDEO] Built all-intra fast-seek proxy for '{Path(file_path).name}' -> '{dest_path.name}'")
                return str(dest_path)
        return None
    except Exception as e:
        logger.debug(f"[VIDEO] Background seek proxy build skipped for '{file_path}': {e}")
        return None
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        with _PROXY_BUILD_LOCK:
            done_ev = _PROXY_BUILD_IN_FLIGHT.pop(str(dest_path), None)
            if done_ev is not None:
                done_ev.set()


class VideoFileCamera(BaseCamera):
    """
    Acquires video frames from a recorded video file.
    Does NOT run a background thread. Driven synchronously by a PlaybackController.
    """

    def __init__(self, file_path: str) -> None:
        self.file_path = file_path
        self._cap: Optional[Any] = None
        self._is_closed = False
        self._eof = False
        self._lock = threading.Lock()

        self.fps = 30.0
        self.speed_multiplier: float = 1.0
        self.total_frames = 0
        self.duration_ms = 0.0
        self._last_pos_msec: float = 0.0
        self._last_read_time: float = 0.0
        self._seek_gen: int = 0
        self._prefetched: Optional[Tuple[np.ndarray, float]] = None
        self._codec_fourcc: str = ""
        self._proxy_path: Optional[str] = None
        self._proxy_thread: Optional[threading.Thread] = None
        self._using_proxy: bool = False

        self._open_stream()

    def _open_stream(self) -> None:
        if cv2 is None:
            raise ImportError("OpenCV (cv2) is required.")

        with self._lock:
            try:
                self._cap = _open_cv_video_capture(self.file_path)
                if not self._cap or not self._cap.isOpened():
                    logger.error(f"Failed to open video file: {self.file_path}")
                    self._is_closed = True
                    return

                self.fps = self._cap.get(cv2.CAP_PROP_FPS) or 30.0
                self.total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                self._codec_fourcc = _extract_fourcc(self._cap)
                if self.fps > 0:
                    self.duration_ms = (self.total_frames / self.fps) * 1000.0

                logger.info(
                    f"Opened video file: {self.file_path} "
                    f"(FPS: {self.fps}, Codec: {self._codec_fourcc or 'UNKNOWN'}, Duration: {self.duration_ms:.1f}ms)"
                )
            except Exception as e:
                logger.error(f"Exception opening video file {self.file_path}: {e}")
                self._is_closed = True
                return

        self._maybe_prepare_seek_proxy()

    def _maybe_prepare_seek_proxy(self) -> None:
        """Prepare or asynchronously build an all-intra fast-seek proxy for legacy slow-seek codecs."""
        if self._codec_fourcc not in _SLOW_SEEK_CODECS:
            return
        cache_path = _proxy_cache_path_for(self.file_path)
        if cache_path is None:
            return
        if cache_path.is_file() and cache_path.stat().st_size > 0:
            self._proxy_path = str(cache_path)
            return
        if "PYTEST_CURRENT_TEST" in os.environ or not shutil.which("ffmpeg"):
            return

        def _bg_build() -> None:
            built = _build_seek_proxy_file(self.file_path, cache_path)
            if built and not self._is_closed:
                self._proxy_path = built

        self._proxy_thread = threading.Thread(target=_bg_build, daemon=True, name="VideoSeekProxy")
        self._proxy_thread.start()

    def _activate_proxy_locked(self) -> bool:
        """Swap underlying VideoCapture to the cached fast-seek all-intra proxy (caller holds _lock)."""
        if self._using_proxy or not self._proxy_path or not os.path.isfile(self._proxy_path):
            return False
        proxy_cap = _open_cv_video_capture(self._proxy_path)
        if proxy_cap is None or not proxy_cap.isOpened():
            return False
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
        self._cap = proxy_cap
        self._using_proxy = True
        p_fps = proxy_cap.get(cv2.CAP_PROP_FPS)
        p_frames = int(proxy_cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if p_fps and p_fps > 0:
            self.fps = float(p_fps)
        if p_frames > 0:
            self.total_frames = p_frames
        if self.fps > 0 and self.total_frames > 0:
            self.duration_ms = (self.total_frames / self.fps) * 1000.0
        return True

    def is_opened(self) -> bool:
        with self._lock:
            return not self._is_closed and self._cap is not None and self._cap.isOpened()

    def peek_prefetched_frame(self) -> Optional[np.ndarray]:
        """Return currently staged seek/initial frame without consuming it."""
        with self._lock:
            if self._prefetched is not None:
                return self._prefetched[0]
            return None

    def prefetch_first_frame(self) -> Optional[np.ndarray]:
        """Stage frame 0 in memory so UI displays video immediately on load or restart."""
        with self._lock:
            if self._is_closed or self._cap is None or not self._cap.isOpened():
                return None
            if self._prefetched is not None:
                return self._prefetched[0]
            try:
                pos_msec = float(self._cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                ok, frame = self._cap.read()
                if ok and frame is not None:
                    self._last_pos_msec = pos_msec
                    self._prefetched = (frame, pos_msec)
                    self._eof = False
                    return frame
            except Exception:
                pass
            return None

    def read(self) -> Tuple[bool, Optional[np.ndarray], float]:
        """
        Standard BaseCamera read(). Reads the next sequential frame without holding locks while pacing.
        """
        with self._lock:
            if self._is_closed or self._cap is None or not self._cap.isOpened():
                return False, None, 0.0
            if self._prefetched is not None:
                frame, pos_msec = self._prefetched
                self._prefetched = None
                self._last_pos_msec = pos_msec
                self._last_read_time = time.time()
                self._eof = False
                return True, frame, pos_msec
            gen = self._seek_gen
            last_read = self._last_read_time
            eff_fps = (self.fps or 30.0) * max(0.1, float(getattr(self, "speed_multiplier", 1.0)))
            target_interval = 1.0 / eff_fps

        if last_read > 0.0:
            remain = target_interval - (time.time() - last_read)
            if remain > 0.001:
                time.sleep(remain)

        with self._lock:
            if self._is_closed or self._cap is None:
                return False, None, 0.0

            # If a seek arrived while sleeping, serve the seek target frame immediately.
            if self._prefetched is not None or self._seek_gen != gen:
                if self._prefetched is not None:
                    frame, pos_msec = self._prefetched
                    self._prefetched = None
                    self._last_pos_msec = pos_msec
                    self._last_read_time = time.time()
                    self._eof = False
                    return True, frame, pos_msec

            try:
                pos_msec = float(self._cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            except Exception:
                pos_msec = 0.0

            success, frame = self._cap.read()
            self._last_read_time = time.time()
            if not success or frame is None:
                self._eof = True
                return False, None, pos_msec

            self._last_pos_msec = pos_msec
            self._eof = False
            return True, frame, pos_msec

    def seek(self, timestamp_ms: float) -> bool:
        """
        Seeks to a specific timestamp using a single fast-seek pass (or all-intra proxy when ready),
        stages the landed frame for immediate UI preview, and clamps cleanly near VFR EOF boundaries.
        """
        if self._is_closed:
            return False

        with self._lock:
            self._seek_gen += 1
            self._prefetched = None
            self._last_read_time = 0.0

            # If background build nearly finished right after load (<350ms), wait briefly once on non-trivial seeks
            if (
                not self._using_proxy
                and self._proxy_path is None
                and timestamp_ms > 500.0
                and self._proxy_thread is not None
                and self._proxy_thread.is_alive()
            ):
                self._lock.release()
                try:
                    self._proxy_thread.join(timeout=2.0)
                finally:
                    self._lock.acquire()
                if self._is_closed:
                    return False

            if timestamp_ms > 0.0 and self._proxy_path and not self._using_proxy:
                self._activate_proxy_locked()

            if self._cap is None or not self._cap.isOpened():
                self._cap = _open_cv_video_capture(self._proxy_path if self._using_proxy and self._proxy_path else self.file_path)
                if self._cap is None or not self._cap.isOpened():
                    return False

            max_d = self.duration_ms if self.duration_ms > 0 else 1e9
            target_ms = max(0.0, min(float(timestamp_ms), max_d))
            fps = self.fps or 30.0
            target_frame = max(0, int((target_ms / 1000.0) * fps))
            if self.total_frames > 0:
                target_frame = min(target_frame, max(0, self.total_frames - 1))

            try:
                # Single-pass frame seek avoids the 2x decode penalty of setting both POS_FRAMES and POS_MSEC
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
                pos_msec = float(self._cap.get(cv2.CAP_PROP_POS_MSEC) or target_ms)
                ok, frame = self._cap.read()

                # VFR legacy AVI containers (e.g. EPFL IV50) report padded frame counts past actual EOF;
                # clamp backward proportionally so 85-99% seeks land cleanly on the last valid scene.
                if (not ok or frame is None) and target_frame > 0:
                    for scale in (0.88, 0.78):
                        fallback_frame = max(0, int(target_frame * scale))
                        self._cap.set(cv2.CAP_PROP_POS_FRAMES, fallback_frame)
                        pos_msec = float(self._cap.get(cv2.CAP_PROP_POS_MSEC) or target_ms * scale)
                        ok, frame = self._cap.read()
                        if ok and frame is not None:
                            break

                if ok and frame is not None:
                    self._last_pos_msec = pos_msec
                    self._prefetched = (frame, pos_msec)
                    self._eof = False
                    return True

                # Reopen capture stream if OpenCV demuxer entered an unseekable EOF lock
                src = self._proxy_path if (self._using_proxy and self._proxy_path) else self.file_path
                self._cap.release()
                self._cap = _open_cv_video_capture(src)
                if self._cap is not None and self._cap.isOpened():
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, min(target_frame, max(0, self.total_frames - 2)))
                    ok2, frame2 = self._cap.read()
                    if ok2 and frame2 is not None:
                        pos2 = float(self._cap.get(cv2.CAP_PROP_POS_MSEC) or target_ms)
                        self._last_pos_msec = pos2
                        self._prefetched = (frame2, pos2)
                        self._eof = False
                        return True
                return False
            except Exception as e:
                logger.debug(f"Seek failed for {self.file_path}: {e}")
                return False

    def catch_up(self, target_ms: float) -> None:
        """Fast-forwards sequentially until the camera reaches target_ms, using fast seek for large jumps."""
        if self._is_closed or self._eof or self.fps <= 0:
            return

        lag_ms = float(target_ms) - self._last_pos_msec
        frame_duration = 1000.0 / self.fps
        if lag_ms <= frame_duration * 2.5:
            return

        # For huge jumps (> 2s behind) with an all-intra proxy, random seek in <10ms beats grabbing frames
        if lag_ms > 2000.0 and (self._using_proxy or self._proxy_path):
            self.seek(target_ms)
            return

        with self._lock:
            if self._cap is None or not self._cap.isOpened() or self._eof:
                return
            try:
                pos_msec = self._last_pos_msec
                max_grabs = 24  # Bounded per step to keep frame timing responsive without UI stalls
                grabs = 0
                while target_ms - pos_msec > frame_duration * 1.5 and grabs < max_grabs:
                    if not self._cap.grab():
                        self._eof = True
                        break
                    grabs += 1
                    new_pos = float(self._cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                    if new_pos <= pos_msec:
                        pos_msec += frame_duration
                    else:
                        pos_msec = new_pos
                self._last_pos_msec = pos_msec
                if grabs > 0:
                    self._prefetched = None
            except Exception:
                pass

    def read_at(self, timestamp_ms: float) -> Tuple[bool, Optional[np.ndarray], float]:
        """Seeks to the given timestamp and reads the frame."""
        self.seek(timestamp_ms)
        return self.read()

    def release(self) -> None:
        self._is_closed = True
        self._seek_gen += 1
        with self._lock:
            self._prefetched = None
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None
        logger.info(f"Released video file: {self.file_path}")
