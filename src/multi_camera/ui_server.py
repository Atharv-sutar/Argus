"""Lightweight HTTP server and REST API for the interactive Camera Mapping UI.

UNUSED ROUTES (retained as operational/diagnostic REST APIs; no active web UI caller):
- GET /api/recording/stats (lines 618-630)
- GET /api/recording/segments (lines 632-647)
- GET /api/undo/stack (lines 649-654)
- GET /api/forensic/status (lines 817-822)
"""

from __future__ import annotations

import base64
import concurrent.futures
import hashlib
import hmac
import ipaddress
import json
import logging
import math
import os
import re
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import zipfile
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    np = None

from src.core.multi_camera_types import (
    CameraEdgeConfig,
    CameraNodeConfig,
    EdgeDirection,
    SourceType,
)
from src.multi_camera.camera_graph import CameraGraph
from src.camera.directory_loader import auto_load_video_directory
from src.playback.annotations import Annotation, AnnotationStore
from src.case.manager import CaseManager, resolve_safe_case_dir, validate_case_id
from src.audit.logger import AuditLogger, AuditEventType
from src.case.evidence_exporter import EvidenceExporter
import uuid
from datetime import datetime, timezone

logger = logging.getLogger("argus.ui_server")

STATIC_DIR = Path(__file__).parent / "static"

_MAX_JSON_BODY_BYTES = 10 * 1024 * 1024  # 10 MB
_MAX_DISCOVER_RANGE = 20
_MAX_DISCOVER_INDEX = 64
_MAX_QUERY_LIMIT = 1000
_ALLOWED_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
_CANONICAL_LOCAL_HOSTS = {
    "127.0.0.1": "127.0.0.1",
    "localhost": "localhost",
    "::1": "[::1]",
}
_ALLOWED_FORENSIC_VIDEO_EXTS = {".mp4", ".avi", ".mkv", ".mov", ".webm"}
_ALLOWED_EVIDENCE_DOWNLOAD_EXTS = {".zip", ".mp4", ".avi", ".mkv", ".mov", ".webm", ".png", ".json"}
_MAX_PNG_B64_BYTES = 8 * 1024 * 1024  # ~6 MB decoded PNG
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_AUTH_SESSION_COOKIE = "argus_session"
_AUTH_SESSION_TTL_S = 8 * 3600
_AUTH_RATE_WINDOW_S = 60.0
_AUTH_MAX_FAILURES = 5
_AUTH_PUBLIC_API_PATHS = {"/api/auth/status", "/api/auth/login", "/api/auth/logout"}
_AUTH_LOCK = threading.Lock()
_AUTH_SESSIONS: Dict[str, float] = {}
_AUTH_FAILURES: Dict[str, List[float]] = {}
_METADATA_HOSTS = {
    "169.254.169.254",
    "169.254.170.2",
    "100.100.100.200",
    "metadata.google.internal",
    "metadata.goog",
    "metadata",
    "fd00:ec2::254",
}
_STATIC_MIME_TYPES: Dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".htm": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
    ".webp": "image/webp",
    ".woff": "font/woff",
    ".woff2": "font/woff2",
    ".ttf": "font/ttf",
    ".map": "application/json",
}


def _sanitize_header_filename(name: str, fallback: str = "download") -> str:
    """Sanitize a filename for safe inclusion in Content-Disposition headers."""
    clean = re.sub(r"[^A-Za-z0-9._-]", "_", str(name)).lstrip(".")
    clean = clean.replace("\r", "").replace("\n", "")
    return clean or fallback


def _contains_control_or_crlf(value: str) -> bool:
    return any(ch in value for ch in ("\r", "\n", "\x00"))


def _is_disallowed_ip_address(ip_obj: Union[ipaddress.IPv4Address, ipaddress.IPv6Address]) -> bool:
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped
    if ip_obj.is_link_local or ip_obj.is_unspecified or ip_obj.is_multicast:
        return True
    ip_str = str(ip_obj).lower()
    if ip_str in ("169.254.169.254", "169.254.170.2", "100.100.100.200", "fd00:ec2::254"):
        return True
    return False


def _is_safe_network_stream_url(url: str) -> bool:
    """Allow only http(s)/rtsp URLs and block cloud metadata / link-local endpoints."""
    if not isinstance(url, str) or _contains_control_or_crlf(url):
        return False
    try:
        parsed = urllib.parse.urlparse(url.strip())
    except Exception:
        return False
    if parsed.scheme.lower() not in ("http", "https", "rtsp"):
        return False
    host = (parsed.hostname or "").lower().strip().rstrip(".")
    if not host or host in _METADATA_HOSTS:
        return False

    # Check standard IPv4/IPv6 literals (including IPv4-mapped IPv6)
    try:
        ip_obj = ipaddress.ip_address(host)
        if _is_disallowed_ip_address(ip_obj):
            return False
        return True
    except ValueError:
        pass

    # Check non-canonical numeric/octal/hex IPv4 forms accepted by socket.inet_aton (e.g. 0xa9fea9fe, 2852039166)
    try:
        packed = socket.inet_aton(host)
        ip_obj = ipaddress.IPv4Address(packed)
        if _is_disallowed_ip_address(ip_obj):
            return False
    except OSError:
        pass

    return True

_SHUTDOWN_EVENT = threading.Event()


def is_shutdown_requested() -> bool:
    """Returns True if a system shutdown has been requested."""
    return _SHUTDOWN_EVENT.is_set()


_PROBE_CODE = (
    "import cv2, json, os, sys\n"
    "os.environ['OPENCV_LOG_LEVEL'] = 'SILENT'\n"
    "try:\n"
    "    if hasattr(cv2, 'setLogLevel'):\n"
    "        cv2.setLogLevel(0)\n"
    "    idx = int(sys.argv[1])\n"
    "    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY] if sys.platform.startswith('win') else [cv2.CAP_ANY]\n"
    "    for backend in backends:\n"
    "        try:\n"
    "            cap = cv2.VideoCapture(idx, backend) if backend is not None else cv2.VideoCapture(idx)\n"
    "            if cap and cap.isOpened():\n"
    "                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640\n"
    "                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480\n"
    "                raw_fps = cap.get(cv2.CAP_PROP_FPS)\n"
    "                fps = int(raw_fps) if (raw_fps and raw_fps > 0) else 30\n"
    "                ret, frame = cap.read()\n"
    "                cap.release()\n"
    "                if ret and frame is not None and frame.size > 0:\n"
    "                    print(json.dumps({'source': idx, 'width': w, 'height': h, 'fps': fps}))\n"
    "                    sys.exit(0)\n"
    "            if cap:\n"
    "                cap.release()\n"
    "        except Exception:\n"
    "            pass\n"
    "except Exception:\n"
    "    pass\n"
    "sys.exit(1)\n"
)


_CACHED_CAMERA_NAMES: Optional[List[str]] = None
_CACHE_TIMESTAMP: float = 0.0


def _get_windows_camera_friendly_names() -> List[str]:
    """Retrieves hardware friendly names of connected cameras on Windows, ordered by USB physical then virtual."""
    global _CACHED_CAMERA_NAMES, _CACHE_TIMESTAMP
    now = time.time()
    if _CACHED_CAMERA_NAMES is not None and (now - _CACHE_TIMESTAMP) < 15.0:
        return _CACHED_CAMERA_NAMES

    if not sys.platform.startswith("win"):
        return []

    try:
        cmd = [
            "powershell", "-NoProfile", "-NonInteractive", "-Command",
            "Get-PnpDevice -Class Camera | Select-Object FriendlyName, Status, InstanceId | ConvertTo-Json"
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=4.0)
        if res.returncode == 0 and res.stdout.strip():
            raw = json.loads(res.stdout)
            if isinstance(raw, dict):
                raw = [raw]
            ok_devs = [d for d in raw if d.get("Status") == "OK" and d.get("FriendlyName")]
            # Sort physical USB devices first (matching DirectShow index 0..N), then virtual/network devices
            ok_devs.sort(key=lambda d: 0 if d.get("InstanceId", "").startswith("USB") else 1)
            names = [d["FriendlyName"].strip() for d in ok_devs]
            _CACHED_CAMERA_NAMES = names
            _CACHE_TIMESTAMP = now
            return names
    except Exception as e:
        logger.debug(f"[PROBE] Could not retrieve Windows camera friendly names: {e}")
    return []


def _probe_single_device(idx: int, timeout: float = 6.0, friendly_names: Optional[List[str]] = None) -> Optional[Dict[str, Any]]:
    """Probes a single camera index in an isolated subprocess with strict timeout."""
    if _SHUTDOWN_EVENT.is_set():
        return None
    t0 = time.time()
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _PROBE_CODE, str(idx)],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        elapsed = time.time() - t0
        if proc.returncode == 0 and proc.stdout.strip():
            data = None
            for line in proc.stdout.strip().splitlines():
                line = line.strip()
                if line.startswith("{") and line.endswith("}"):
                    try:
                        data = json.loads(line)
                        break
                    except json.JSONDecodeError:
                        continue
            if data is not None:
                w = data.get("width", 640)
                h = data.get("height", 480)
                fps = data.get("fps", 30)
                if friendly_names and idx < len(friendly_names):
                    cam_name = friendly_names[idx]
                else:
                    cam_name = f"Webcam {idx}"
                logger.info(f"[PROBE] Webcam index {idx} ('{cam_name}'): SUCCESS ({w}x{h} @ {fps}fps, took {elapsed:.2f}s)")
                return {
                    "source": idx,
                    "name": cam_name,
                    "source_type": "webcam",
                    "width": w,
                    "height": h,
                    "fps": fps,
                    "status": "available",
                }
            else:
                logger.debug(f"[PROBE] Webcam index {idx}: output was not valid JSON (took {elapsed:.2f}s): {proc.stdout.strip()}")
        else:
            logger.debug(f"[PROBE] Webcam index {idx}: device absent / unreadable (took {elapsed:.2f}s)")
    except subprocess.TimeoutExpired:
        elapsed = time.time() - t0
        logger.debug(f"[PROBE] Webcam index {idx}: probe timed out after {elapsed:.2f}s (device busy or invalid)")
    except Exception as e:
        elapsed = time.time() - t0
        logger.debug(f"[PROBE] Webcam index {idx}: error (took {elapsed:.2f}s): {e}")
    return None


def probe_local_webcams(
    start_index: int = 0,
    end_index: int = 4,
    pipeline: Any = None,
    timeout_per_index: float = 6.0,
    max_indices: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Parallel probe of local webcam devices with strict per-device timeout in isolated subprocesses.
    Skips indices already in use by the live pipeline to prevent device lockups while retrieving their active properties.
    """
    if _SHUTDOWN_EVENT.is_set():
        return []

    if max_indices is not None:
        end_index = start_index + max_indices

    cameras: List[Dict[str, Any]] = []
    t_start = time.time()
    logger.info(f"[TOPOLOGY/PROBE] Starting hardware camera probe (indices {start_index}..{end_index - 1})...")

    friendly_names = _get_windows_camera_friendly_names()
    if friendly_names:
        logger.info(f"[TOPOLOGY/PROBE] Windows camera device inventory: {friendly_names}")

    in_use_indices = set()
    if pipeline is not None and getattr(pipeline, "_nodes", None):
        for node in pipeline._nodes.values():
            if getattr(node, "config", None) and getattr(node.config, "enabled", False):
                st = getattr(node.config, "source_type", None)
                st_val = st.value if hasattr(st, "value") else str(st).lower().strip()
                if st_val in ("webcam", "local", "usb"):
                    try:
                        in_use_indices.add(int(node.config.source))
                    except (ValueError, TypeError):
                        pass

    if not _SHUTDOWN_EVENT.is_set():
        indices_to_probe: List[int] = []
        for idx in range(start_index, end_index):
            if _SHUTDOWN_EVENT.is_set():
                break

            if idx in in_use_indices:
                logger.info(f"[TOPOLOGY/PROBE] Index {idx} is active in live pipeline")
                base_name = friendly_names[idx] if (friendly_names and idx < len(friendly_names)) else f"Webcam {idx}"
                w, h = 640, 480
                if pipeline is not None and getattr(pipeline, "_nodes", None):
                    for node in pipeline._nodes.values():
                        try:
                            if int(node.config.source) == idx:
                                if getattr(node.config, "name", None):
                                    base_name = node.config.name
                                if getattr(node.config, "width", None):
                                    w = node.config.width
                                if getattr(node.config, "height", None):
                                    h = node.config.height
                                break
                        except (ValueError, TypeError):
                            pass
                cameras.append({
                    "source": idx,
                    "name": f"{base_name} (Active)",
                    "source_type": "webcam",
                    "width": w,
                    "height": h,
                    "fps": 30,
                    "status": "active",
                })
            else:
                indices_to_probe.append(idx)

        if indices_to_probe:
            # On Windows, keep workers <= 2 to prevent COM/DirectShow hardware driver contention hangs
            worker_limit = 2 if sys.platform.startswith("win") else 4
            max_workers = min(len(indices_to_probe), worker_limit)
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_idx = {
                    executor.submit(_probe_single_device, idx, timeout_per_index, friendly_names): idx
                    for idx in indices_to_probe
                }
                for future in concurrent.futures.as_completed(future_to_idx):
                    if _SHUTDOWN_EVENT.is_set():
                        break
                    try:
                        res = future.result()
                        if res is not None:
                            cameras.append(res)
                    except Exception as e:
                        logger.debug(f"[TOPOLOGY/PROBE] Error in probe future: {e}")

        # Sort discovered cameras by integer source index
        cameras.sort(key=lambda c: int(c["source"]) if isinstance(c["source"], int) or str(c["source"]).isdigit() else str(c["source"]))

    total_elapsed = time.time() - t_start
    cam_names = [c["name"] for c in cameras]
    logger.info(f"[TOPOLOGY/PROBE] Probe finished in {total_elapsed:.2f}s. Discovered {len(cameras)} camera(s): {cam_names}")
    return cameras


class MappingAPIHandler(BaseHTTPRequestHandler):
    """HTTP Request Handler for camera mapping UI static files and REST endpoints."""

    server_version = "Argus"
    sys_version = ""

    graph_file: Path = Path("configs/camera_graph.json")
    runtime_pipeline = None  # Optional MultiCameraPipeline reference
    graph_lock = threading.Lock()
    annotation_store = None
    default_annotation_db_path: str = "case_db.sqlite"
    default_identity_db_path: Optional[str] = None
    case_manager = None
    export_status = {}
    auth_required: bool = True
    access_token: Optional[str] = None

    def log_message(self, format: str, *args: Any) -> None:
        # Route standard HTTP access logs to debug file log
        logger.debug(f"[HTTP ACCESS] {self.address_string()} - {format % args}")

    def _get_server_port(self) -> Optional[int]:
        return getattr(self.server, "server_port", None) if self.server is not None else None

    def _get_expected_token(self) -> Optional[str]:
        env_tok = os.environ.get("ARGUS_ADMIN_TOKEN")
        if env_tok:
            return env_tok
        return self.access_token

    def _extract_session_id(self) -> Optional[str]:
        raw_cookie = self.headers.get("Cookie")
        if not raw_cookie:
            return None
        try:
            jar = SimpleCookie()
            jar.load(raw_cookie)
            morsel = jar.get(_AUTH_SESSION_COOKIE)
            return morsel.value if morsel else None
        except Exception:
            return None

    def _has_valid_session_cookie(self) -> bool:
        sid = self._extract_session_id()
        if not sid:
            return False
        now = time.time()
        with _AUTH_LOCK:
            # Prune expired sessions opportunistically
            expired = [k for k, exp in _AUTH_SESSIONS.items() if exp <= now]
            for k in expired:
                _AUTH_SESSIONS.pop(k, None)
            for stored_sid, exp in _AUTH_SESSIONS.items():
                if hmac.compare_digest(sid, stored_sid) and exp > now:
                    return True
        return False

    def _create_session(self) -> str:
        sid = secrets.token_urlsafe(32)
        with _AUTH_LOCK:
            _AUTH_SESSIONS[sid] = time.time() + _AUTH_SESSION_TTL_S
        return sid

    def _revoke_session(self) -> None:
        sid = self._extract_session_id()
        if not sid:
            return
        with _AUTH_LOCK:
            for stored_sid in list(_AUTH_SESSIONS.keys()):
                if hmac.compare_digest(sid, stored_sid):
                    _AUTH_SESSIONS.pop(stored_sid, None)

    def _is_login_rate_limited(self, client_ip: str) -> bool:
        now = time.time()
        cutoff = now - _AUTH_RATE_WINDOW_S
        with _AUTH_LOCK:
            hits = [t for t in _AUTH_FAILURES.get(client_ip, []) if t > cutoff]
            if hits:
                _AUTH_FAILURES[client_ip] = hits
            else:
                _AUTH_FAILURES.pop(client_ip, None)
            return len(hits) >= _AUTH_MAX_FAILURES

    def _record_login_failure(self, client_ip: str) -> None:
        now = time.time()
        cutoff = now - _AUTH_RATE_WINDOW_S
        with _AUTH_LOCK:
            hits = [t for t in _AUTH_FAILURES.get(client_ip, []) if t > cutoff]
            hits.append(now)
            _AUTH_FAILURES[client_ip] = hits

    def _clear_login_failures(self, client_ip: str) -> None:
        with _AUTH_LOCK:
            _AUTH_FAILURES.pop(client_ip, None)

    def _has_valid_bearer_token(self) -> bool:
        expected_token = self._get_expected_token()
        if not expected_token:
            return False
        auth_header = self.headers.get("Authorization") or ""
        return hmac.compare_digest(auth_header, f"Bearer {expected_token}")

    def _is_authenticated_credential(self) -> bool:
        return self._has_valid_bearer_token() or self._has_valid_session_cookie()

    def _is_valid_local_host_and_port(self, raw_host: str) -> bool:
        """Validate Host header against loopback hosts (blocks DNS rebinding)."""
        if not raw_host or _contains_control_or_crlf(raw_host):
            return False
        try:
            parsed = urllib.parse.urlparse(f"http://{raw_host.strip()}")
        except Exception:
            return False
        if parsed.username is not None or parsed.password is not None:
            return False
        if parsed.path or parsed.params or parsed.query or parsed.fragment:
            return False
        hostname = (parsed.hostname or "").lower()
        if hostname not in _ALLOWED_LOCAL_HOSTS:
            return False
        server_port = self._get_server_port()
        if parsed.port is not None and server_port is not None and parsed.port != server_port:
            return False
        return True

    def _parse_allowed_local_origin(
        self,
        origin_or_url: str,
        require_origin_only: bool = False,
    ) -> Optional[str]:
        """Validate Origin or Referer URL and return a canonical Origin string without user chars."""
        if not origin_or_url or _contains_control_or_crlf(origin_or_url):
            return None
        stripped = origin_or_url.strip()
        if stripped.lower() == "null":
            return None
        try:
            parsed = urllib.parse.urlparse(stripped)
        except Exception:
            return None
        if parsed.username is not None or parsed.password is not None:
            return None
        scheme_lower = parsed.scheme.lower()
        if scheme_lower == "http":
            scheme = "http"
        elif scheme_lower == "https":
            scheme = "https"
        else:
            return None
        if require_origin_only and (parsed.path or parsed.params or parsed.query or parsed.fragment):
            return None
        hostname = (parsed.hostname or "").lower()
        canonical_host = _CANONICAL_LOCAL_HOSTS.get(hostname)
        if canonical_host is None:
            return None
        try:
            port = parsed.port
        except ValueError:
            return None
        server_port = self._get_server_port()
        if port is not None and server_port is not None and port != server_port:
            return None
        if port is not None:
            return f"{scheme}://{canonical_host}:{int(port)}"
        return f"{scheme}://{canonical_host}"

    def _is_allowed_local_origin(self, origin_or_url: str, require_origin_only: bool = False) -> bool:
        """Validate Origin or Referer URL belongs to the local UI origin."""
        return self._parse_allowed_local_origin(origin_or_url, require_origin_only=require_origin_only) is not None

    def _get_allowed_cors_origin(self) -> Optional[str]:
        origin = self.headers.get("Origin")
        if not origin:
            return None
        return self._parse_allowed_local_origin(origin, require_origin_only=True)

    def _send_security_headers(self, no_store: bool = False) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Referrer-Policy", "same-origin")
        self.send_header("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self' 'unsafe-inline'; "
            "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
            "font-src 'self' https://fonts.gstatic.com data:; "
            "img-src 'self' data: blob:; connect-src 'self'; "
            "frame-ancestors 'none'; base-uri 'self'; form-action 'self'",
        )
        if no_store:
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, private")
            self.send_header("Pragma", "no-cache")

    def _send_cors_headers(self, methods: str = "GET, POST, PUT, DELETE, OPTIONS") -> None:
        allowed_origin = self._get_allowed_cors_origin()
        if allowed_origin:
            self.send_header("Access-Control-Allow-Origin", allowed_origin)
            self.send_header("Access-Control-Allow-Credentials", "true")
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", methods)
            self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")

    def _check_access(self, check_csrf: bool = False, is_api: bool = True, is_public_auth_endpoint: bool = False) -> Optional[HTTPStatus]:
        """Return None if authorized, or HTTPStatus (403 for origin/CSRF/remote blocks, 401 for missing auth)."""
        token_valid = self._has_valid_bearer_token()
        is_local_client = self.client_address[0] in ("127.0.0.1", "::1", "localhost")
        if not is_local_client and not token_valid:
            return HTTPStatus.FORBIDDEN

        host_header = self.headers.get("Host")
        if not token_valid:
            if host_header is not None and not self._is_valid_local_host_and_port(host_header):
                return HTTPStatus.FORBIDDEN
            if host_header is None and self.request_version != "HTTP/1.0":
                return HTTPStatus.FORBIDDEN

        if check_csrf and not token_valid:
            sec_fetch_site = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
            if sec_fetch_site == "cross-site":
                return HTTPStatus.FORBIDDEN
            origin = self.headers.get("Origin")
            if origin is not None:
                if not self._is_allowed_local_origin(origin, require_origin_only=True):
                    return HTTPStatus.FORBIDDEN
            else:
                referer = self.headers.get("Referer")
                if referer is not None and not self._is_allowed_local_origin(referer, require_origin_only=False):
                    return HTTPStatus.FORBIDDEN

        if is_api and not is_public_auth_endpoint and self.auth_required and self._get_expected_token():
            if not self._is_authenticated_credential():
                return HTTPStatus.UNAUTHORIZED

        return None

    def _is_authorized(self, check_csrf: bool = False, is_api: bool = True, is_public_auth_endpoint: bool = False) -> bool:
        """Enforce loopback/token authorization, Host validation, browser CSRF checks, and session auth."""
        return self._check_access(
            check_csrf=check_csrf,
            is_api=is_api,
            is_public_auth_endpoint=is_public_auth_endpoint,
        ) is None

    def _reject_access(self, status: HTTPStatus, message: str = "Unauthorized") -> None:
        if status == HTTPStatus.UNAUTHORIZED:
            body = json.dumps({"success": False, "error": "Authentication required", "auth_required": True}).encode("utf-8")
            self.send_response(HTTPStatus.UNAUTHORIZED)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("WWW-Authenticate", 'Bearer realm="Argus"')
            self._send_security_headers(no_store=True)
            self._send_cors_headers("GET, POST, PUT, DELETE, OPTIONS")
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(status, message)

    def _read_json_body(self) -> Optional[Dict[str, Any]]:
        """Safely read and parse a bounded JSON object body. Sends error and returns None on failure."""
        raw_len = self.headers.get("Content-Length", "0")
        try:
            content_length = int(raw_len)
        except (ValueError, TypeError):
            self._send_json({"success": False, "error": "Invalid Content-Length"}, status=HTTPStatus.BAD_REQUEST)
            return None

        if content_length < 0:
            self._send_json({"success": False, "error": "Negative Content-Length"}, status=HTTPStatus.BAD_REQUEST)
            return None
        if content_length > _MAX_JSON_BODY_BYTES:
            self._send_json({"success": False, "error": "Request body too large"}, status=HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return None

        body = self.rfile.read(content_length) if content_length > 0 else b""
        if not body:
            return {}
        try:
            payload = json.loads(body.decode("utf-8"))
        except Exception:
            self._send_json({"success": False, "error": "Invalid JSON body"}, status=HTTPStatus.BAD_REQUEST)
            return None
        if not isinstance(payload, dict):
            self._send_json({"success": False, "error": "JSON payload must be an object"}, status=HTTPStatus.BAD_REQUEST)
            return None
        return payload

    def _get_allowed_forensic_roots(self) -> List[Path]:
        roots = [Path("exports").resolve()]
        if self.runtime_pipeline is not None:
            export_dir = getattr(getattr(getattr(self.runtime_pipeline, "config", None), "forensic", None), "export_dir", None)
            if export_dir:
                roots.append(Path(export_dir).resolve())
        if self.case_manager is not None and getattr(self.case_manager, "cases_dir", None):
            roots.append(Path(self.case_manager.cases_dir).resolve())
        return roots

    def _get_allowed_media_roots(self) -> List[Path]:
        """Return directory roots allowed for HTTP-triggered local media discovery/switching."""
        roots = [
            Path.cwd().resolve(),
            Path(tempfile.gettempdir()).resolve(),
        ]
        env_roots = os.environ.get("ARGUS_ALLOWED_MEDIA_ROOTS", "")
        for item in env_roots.split(os.pathsep):
            cleaned = item.strip()
            if cleaned:
                try:
                    roots.append(Path(cleaned).resolve())
                except Exception:
                    pass
        if self.runtime_pipeline is not None:
            cfg = getattr(self.runtime_pipeline, "config", None)
            for maybe_dir in (
                getattr(getattr(cfg, "recording", None), "output_dir", None),
                getattr(getattr(cfg, "forensic", None), "export_dir", None),
            ):
                if maybe_dir:
                    try:
                        roots.append(Path(maybe_dir).resolve())
                    except Exception:
                        pass
        if self.case_manager is not None and getattr(self.case_manager, "cases_dir", None):
            try:
                roots.append(Path(self.case_manager.cases_dir).resolve())
            except Exception:
                pass
        return roots

    def _resolve_confined_path(self, raw_path: str, allowed_roots: List[Path]) -> Optional[Path]:
        """Normalize an untrusted local path and verify containment within allowed_roots."""
        cleaned = str(raw_path).strip().strip('"').strip("'")
        if not cleaned or _contains_control_or_crlf(cleaned):
            return None

        norm_cand = os.path.normpath(os.path.abspath(cleaned))

        for root in allowed_roots:
            root_abs = os.path.normpath(os.path.abspath(str(root)))
            root_prefix = root_abs if root_abs.endswith(os.sep) else root_abs + os.sep
            root_real = os.path.realpath(root_abs)
            real_prefix = root_real if root_real.endswith(os.sep) else root_real + os.sep

            if os.name == "nt":
                cand_cf = os.path.normcase(norm_cand)
                root_cf = os.path.normcase(root_abs)
                prefix_cf = os.path.normcase(root_prefix)
                if cand_cf == root_cf:
                    return Path(root_real)
                if not cand_cf.startswith(prefix_cf):
                    continue
                rel_tail = norm_cand[len(root_prefix):]
            else:
                if norm_cand == root_abs:
                    return Path(root_real)
                if not norm_cand.startswith(root_prefix):
                    continue
                rel_tail = norm_cand[len(root_prefix):]

            anchored = os.path.normpath(os.path.join(root_abs, rel_tail))
            if anchored.startswith(root_prefix):
                real_cand = os.path.realpath(anchored)
                if real_cand.startswith(real_prefix):
                    return Path(real_cand)
        return None

    def _validate_graph_sources(self, graph: CameraGraph) -> List[str]:
        """Validate all camera stream URLs and local video paths in a CameraGraph."""
        errors: List[str] = []
        media_roots = self._get_allowed_media_roots()
        for cam_node in graph._nodes.values():
            if isinstance(cam_node.source, str):
                if "://" in cam_node.source:
                    if not _is_safe_network_stream_url(cam_node.source):
                        errors.append(f"Disallowed URL scheme or host for camera '{cam_node.camera_id}'")
                elif cam_node.source_type == SourceType.VIDEO_FILE:
                    if self._resolve_confined_path(cam_node.source, media_roots) is None:
                        errors.append(f"Video path outside allowed media roots for camera '{cam_node.camera_id}'")
        return errors

    def _build_pending_handoff_payload(self) -> Optional[Dict[str, Any]]:
        if self.runtime_pipeline is None:
            return None
        p_cam = getattr(self.runtime_pipeline, "_pending_handoff_cam", None)
        t_state = getattr(self.runtime_pipeline, "target_state", "UNSELECTED")
        if p_cam and t_state == "UNCERTAIN":
            return {
                "camera_id": p_cam,
                "similarity": getattr(self.runtime_pipeline, "_pending_handoff_sim", 0.0),
            }
        return None

    def _send_json(self, data: Any, status: int = HTTPStatus.OK, extra_headers: Optional[Dict[str, str]] = None) -> None:
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self._send_security_headers(no_store=True)
        self._send_cors_headers("GET, POST, PUT, DELETE, OPTIONS")
        if extra_headers:
            for k, v in extra_headers.items():
                if not _contains_control_or_crlf(k) and not _contains_control_or_crlf(v):
                    self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _decode_png_b64(self, raw_b64: Optional[str]) -> Optional[bytes]:
        """Validate and decode an optional base64 PNG data URL or raw base64 string."""
        if not raw_b64 or not isinstance(raw_b64, str):
            return None
        cleaned = raw_b64.strip()
        if cleaned.startswith("data:image/png;base64,"):
            cleaned = cleaned.split(",", 1)[1].strip()
        if len(cleaned) > _MAX_PNG_B64_BYTES:
            raise ValueError("PNG payload exceeds maximum allowed size")
        try:
            raw = base64.b64decode(cleaned, validate=True)
        except Exception as e:
            raise ValueError(f"Invalid PNG base64 encoding: {e}")
        if not raw.startswith(_PNG_MAGIC):
            raise ValueError("Provided image payload is not a valid PNG")
        return raw

    def _find_static_asset_by_rel(self, norm_rel: str) -> Optional[Path]:
        """Locate an existing non-symlink file inside STATIC_DIR matching normalized relative path."""
        real_root = os.path.realpath(os.path.abspath(str(STATIC_DIR)))
        real_prefix = real_root if real_root.endswith(os.sep) else real_root + os.sep
        norm_rel_cf = norm_rel.lower() if os.name == "nt" else norm_rel

        for entry in Path(real_root).rglob("*"):
            if entry.is_symlink() or not entry.is_file():
                continue
            entry_real = os.path.realpath(str(entry))
            if not entry_real.startswith(real_prefix):
                continue
            entry_rel = Path(entry_real).relative_to(real_root).as_posix()
            if (entry_rel.lower() if os.name == "nt" else entry_rel) == norm_rel_cf:
                return Path(entry_real)
        return None

    def _send_static_asset(self, unquoted_path: str) -> None:
        if _contains_control_or_crlf(unquoted_path) or "\\" in unquoted_path:
            logger.warning(f"[SECURITY] Blocked invalid static path request: {unquoted_path}")
            self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
            return
        rel_path = "index.html" if unquoted_path in ("/", "") else unquoted_path.lstrip("/")
        if not rel_path or os.path.isabs(rel_path) or ":" in rel_path:
            logger.warning(f"[SECURITY] Blocked non-relative static path attempt: {unquoted_path}")
            self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
            return

        static_root = os.path.normpath(os.path.abspath(str(STATIC_DIR)))
        static_prefix = static_root if static_root.endswith(os.sep) else static_root + os.sep
        fullpath = os.path.normpath(os.path.join(static_root, rel_path))
        if not fullpath.startswith(static_prefix):
            logger.warning(f"[SECURITY] Blocked static path traversal attempt: {unquoted_path}")
            self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
            return

        norm_rel = os.path.relpath(fullpath, static_root).replace("\\", "/")
        asset_path = self._find_static_asset_by_rel(norm_rel)
        if asset_path is None:
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return

        mime_type = _STATIC_MIME_TYPES.get(asset_path.suffix.lower(), "application/octet-stream")
        try:
            content = asset_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", mime_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-cache")
            self._send_security_headers()
            self.end_headers()
            self.wfile.write(content)
        except Exception as e:
            logger.error(f"[HTTP] Failed to read static file '{asset_path}': {e}")
            self.send_error(HTTPStatus.INTERNAL_SERVER_ERROR, "Internal server error")

    def _send_file(self, file_path: Path) -> None:
        """Compatibility wrapper validating file_path inside STATIC_DIR before serving."""
        static_root = os.path.normpath(os.path.abspath(str(STATIC_DIR)))
        static_prefix = static_root if static_root.endswith(os.sep) else static_root + os.sep
        fullpath = os.path.normpath(os.path.abspath(str(file_path)))
        if not fullpath.startswith(static_prefix):
            logger.warning(f"[SECURITY] Blocked static path traversal attempt: {file_path}")
            self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
            return
        rel = os.path.relpath(fullpath, static_root).replace("\\", "/")
        self._send_static_asset(f"/{rel}")

    def do_OPTIONS(self) -> None:
        parsed_url = urllib.parse.urlparse(self.path)
        is_api = parsed_url.path.startswith("/api/")
        is_public = parsed_url.path in _AUTH_PUBLIC_API_PATHS
        denial = self._check_access(check_csrf=False, is_api=False if is_public else is_api, is_public_auth_endpoint=True)
        if denial is not None:
            self._reject_access(denial, "Unauthorized")
            return
        self.send_response(HTTPStatus.NO_CONTENT)
        self._send_security_headers(no_store=True)
        self._send_cors_headers("GET, POST, PUT, DELETE, OPTIONS")
        self.end_headers()

    def do_GET(self) -> None:
        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path
        is_api = path.startswith("/api/")
        is_public_auth = path in _AUTH_PUBLIC_API_PATHS
        denial = self._check_access(check_csrf=False, is_api=is_api, is_public_auth_endpoint=is_public_auth)
        if denial is not None:
            logger.warning(f"[SECURITY] Unauthorized GET request to {self.path} from {self.address_string()} ({denial})")
            self._reject_access(denial, "Unauthorized")
            return
        try:
            query = urllib.parse.parse_qs(parsed_url.query)

            # --- Authentication Status ---
            if path == "/api/auth/status":
                auth_needed = bool(self.auth_required and self._get_expected_token())
                self._send_json({
                    "authenticated": (not auth_needed) or self._is_authenticated_credential(),
                    "auth_required": auth_needed,
                })
                return

            # --- REST Endpoints ---
            if path == "/api/cameras/discover":
                try:
                    start_idx = max(0, min(_MAX_DISCOVER_INDEX, int(query.get("start", ["0"])[0])))
                    end_idx = max(start_idx + 1, int(query.get("end", ["4"])[0]))
                    end_idx = min(end_idx, start_idx + _MAX_DISCOVER_RANGE, _MAX_DISCOVER_INDEX + 1)
                except (ValueError, TypeError):
                    start_idx = 0
                    end_idx = 4
                logger.info(f"[TOPOLOGY/DISCOVERY] [GET /api/cameras/discover] Hardware scan initiated (indices {start_idx}-{end_idx}) from {self.address_string()}")
                webcams = probe_local_webcams(start_index=start_idx, end_index=end_idx, pipeline=self.runtime_pipeline)
                logger.info(f"[TOPOLOGY/DISCOVERY] Returning {len(webcams)} discovered camera(s) to {self.address_string()}")
                self._send_json({"cameras": webcams})
                return

            elif path == "/api/settings/reid":
                if self.runtime_pipeline is not None:
                    from src.reid import get_reid_model_catalog
                    hp = self.runtime_pipeline.get_hardware_profile()
                    current_model = self.runtime_pipeline.config.reid.model_name
                    recommended = self.runtime_pipeline.profile_hardware()
                    active_model = getattr(self.runtime_pipeline.reid_extractor, "model_name", current_model)
                    active_backend = getattr(self.runtime_pipeline.reid_extractor, "active_backend", "")
                    det_backend = getattr(getattr(self.runtime_pipeline, "_shared_detector", None), "active_model_path", "")
                    self._send_json({
                        "current_model": current_model,
                        "active_model": active_model,
                        "active_backend": active_backend,
                        "recommended": recommended,
                        "hardware": hp.to_telemetry_dict(
                            detector_backend=str(det_backend),
                            reid_model=str(active_model),
                            reid_backend=str(active_backend),
                        ),
                        "options": get_reid_model_catalog(hp),
                    })
                else:
                    self.send_error(503, "Pipeline not ready")
                return

            elif path == "/api/cameras/live":
                if self.runtime_pipeline is not None:
                    cards = self.runtime_pipeline.get_all_camera_cards()
                    active_cam = self.runtime_pipeline.active_camera_id
                    card_summary = [f"{c['camera_id']}:{c['status']}(fps={c.get('fps',0):.1f},frame={c.get('has_frame')})" for c in cards]
                    logger.debug(f"[LIVE MATRIX] [GET /api/cameras/live] Returning {len(cards)} card(s), active='{active_cam}'. Details: {card_summary}")
                    self._send_json({"cameras": cards, "active_camera": active_cam})
                elif self.graph_file.is_file():
                    try:
                        with self.graph_lock:
                            graph = CameraGraph.load(self.graph_file)
                            data = graph.to_dict()
                        cams = []
                        for c in data.get("cameras", []):
                            cams.append({
                                "camera_id": c.get("camera_id"),
                                "name": c.get("name"),
                                "source": c.get("source"),
                                "source_type": c.get("source_type", "webcam"),
                                "enabled": c.get("enabled", True),
                                "is_active": False,
                                "is_searching": False,
                                "status": "STANDBY",
                                "fps": 0.0,
                                "floor": c.get("floor"),
                                "zone": c.get("zone"),
                                "has_frame": False,
                            })
                        logger.debug(f"[LIVE MATRIX] [GET /api/cameras/live] Returning {len(cams)} static graph camera(s)")
                        self._send_json({"cameras": cams, "active_camera": None})
                    except Exception as e:
                        logger.warning(f"[LIVE MATRIX] [GET /api/cameras/live] Error loading fallback graph: {e}")
                        self._send_json({"cameras": [], "active_camera": None})
                else:
                    self._send_json({"cameras": [], "active_camera": None})
                return

            elif path.startswith("/api/camera/") and path.endswith("/stream"):
                parts = path.strip("/").split("/")
                if len(parts) == 4 and parts[0] == "api" and parts[1] == "camera" and parts[3] == "stream":
                    cam_id = parts[2]
                    logger.info(f"[LIVE MATRIX] [STREAM START] Client {self.address_string()} connected to MJPEG stream for '{cam_id}'")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.send_header("Cache-Control", "no-cache, private, no-store, must-revalidate")
                    self.send_header("Pragma", "no-cache")
                    self.send_header("Expires", "0")
                    self._send_security_headers()
                    self._send_cors_headers("GET, OPTIONS")
                    self.end_headers()

                    reg_fn = getattr(self.runtime_pipeline, "register_stream_viewer", None) if self.runtime_pipeline is not None else None
                    unreg_fn = getattr(self.runtime_pipeline, "unregister_stream_viewer", None) if self.runtime_pipeline is not None else None
                    if callable(reg_fn):
                        reg_fn(cam_id)

                    try:
                        last_frame_id = None
                        placeholder_sent = False
                        last_changed_time = time.time()
                        placeholder_bytes: Optional[bytes] = None
                        wait_fn = getattr(self.runtime_pipeline, "wait_for_camera_frame", None) if self.runtime_pipeline is not None else None
                        frame_cond = getattr(self.runtime_pipeline, "_frame_cond", None) if self.runtime_pipeline is not None else None
                        can_cond_wait = callable(wait_fn) and isinstance(frame_cond, threading.Condition)

                        while not _SHUTDOWN_EVENT.is_set() and (self.runtime_pipeline is None or getattr(self.runtime_pipeline, "is_running", True)):
                            if self.runtime_pipeline is not None:
                                has_cam_fn = getattr(self.runtime_pipeline, "has_camera", None)
                                if callable(has_cam_fn) and has_cam_fn(cam_id) is False:
                                    logger.info(f"[LIVE MATRIX] Closing stream for removed camera '{cam_id}'")
                                    break

                            frame_seq = None
                            frame_bytes = None
                            is_placeholder = False

                            if self.runtime_pipeline is not None:
                                frame_seq = getattr(self.runtime_pipeline, "get_camera_frame_seq", lambda c: None)(cam_id)
                            is_stale = (time.time() - last_changed_time > 2.0)

                            # Skip encoding and streaming if the frame hasn't changed and is not stale
                            if frame_seq is not None and last_frame_id == frame_seq and not is_stale:
                                if can_cond_wait:
                                    wait_fn(cam_id, last_frame_id, timeout=0.4)
                                else:
                                    time.sleep(0.025)
                                continue

                            if self.runtime_pipeline is not None:
                                frame_bytes = self.runtime_pipeline.get_camera_frame_jpeg(cam_id, quality=75)

                            if frame_bytes is None:
                                is_placeholder = True
                                # Do not spin or blind-sleep for 500ms if placeholder already sent; wake on _frame_cond immediately
                                if placeholder_sent and not is_stale:
                                    if can_cond_wait:
                                        wait_fn(cam_id, frame_seq, timeout=0.4)
                                    else:
                                        time.sleep(0.05)
                                    continue

                                if placeholder_bytes is None and cv2 is not None and np is not None:
                                    blank = np.zeros((360, 640, 3), dtype=np.uint8)
                                    blank[:] = (18, 22, 32)
                                    cv2.rectangle(blank, (0, 0), (639, 359), (45, 55, 75), 1)
                                    cv2.putText(blank, f"STANDBY [{cam_id}]", (190, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 242, 254), 1, cv2.LINE_AA)
                                    cv2.putText(blank, "Awaiting signal / Target tracking", (170, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (130, 145, 165), 1, cv2.LINE_AA)
                                    _, buf = cv2.imencode(".jpg", blank, [cv2.IMWRITE_JPEG_QUALITY, 50])
                                    placeholder_bytes = buf.tobytes()
                                frame_bytes = placeholder_bytes

                            if frame_bytes is not None:
                                current_id = frame_seq if (frame_seq is not None and not is_placeholder) else ("placeholder" if is_placeholder else len(frame_bytes))
                                if is_placeholder:
                                    placeholder_sent = True
                                    last_changed_time = time.time()
                                else:
                                    placeholder_sent = False
                                    if current_id != last_frame_id:
                                        last_frame_id = current_id
                                        last_changed_time = time.time()
                                    elif frame_seq is not None and (time.time() - last_changed_time > 5.0):
                                        pipeline_running = getattr(self.runtime_pipeline, "is_running", True) if self.runtime_pipeline else True
                                        if cv2 is not None and np is not None and not pipeline_running:
                                            blank = np.zeros((360, 640, 3), dtype=np.uint8)
                                            cv2.putText(blank, f"STALE - RECONNECTING [{cam_id}]", (120, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
                                            _, buf = cv2.imencode(".jpg", blank, [cv2.IMWRITE_JPEG_QUALITY, 50])
                                            frame_bytes = buf.tobytes()

                                header = (
                                    b"--frame\r\n"
                                    b"Content-Type: image/jpeg\r\n"
                                    b"Content-Length: " + str(len(frame_bytes)).encode("ascii") + b"\r\n\r\n"
                                )
                                self.wfile.write(header + frame_bytes + b"\r\n")
                                self.wfile.flush()

                            if is_placeholder:
                                if can_cond_wait:
                                    wait_fn(cam_id, frame_seq, timeout=0.4)
                                else:
                                    time.sleep(0.05)
                            elif frame_seq is None:
                                time.sleep(0.03)

                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError, OSError):
                        pass
                    except Exception as e:
                        logger.debug(f"[LIVE MATRIX] Stream client disconnected for camera '{cam_id}': {e}")
                    finally:
                        if callable(unreg_fn):
                            unreg_fn(cam_id)
                        logger.info(f"[LIVE MATRIX] [STREAM END] Client {self.address_string()} disconnected from MJPEG stream for '{cam_id}'")
                    return

            elif path.startswith("/api/camera/") and (path.endswith("/frame.jpg") or path.endswith("/frame")):
                parts = path.strip("/").split("/")
                if len(parts) >= 3:
                    cam_id = parts[2]
                    frame_bytes = None
                    if self.runtime_pipeline is not None:
                        frame_bytes = self.runtime_pipeline.get_camera_frame_jpeg(cam_id, quality=75)

                    if frame_bytes is None:
                        if cv2 is not None and np is not None:
                            blank = np.zeros((360, 640, 3), dtype=np.uint8)
                            cv2.putText(blank, f"STANDBY [{cam_id}]", (200, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 242, 254), 1, cv2.LINE_AA)
                            _, buf = cv2.imencode(".jpg", blank, [cv2.IMWRITE_JPEG_QUALITY, 50])
                            frame_bytes = buf.tobytes()

                    if frame_bytes is not None:
                        self.send_response(HTTPStatus.OK)
                        self.send_header("Content-Type", "image/jpeg")
                        self.send_header("Content-Length", str(len(frame_bytes)))
                        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
                        self._send_security_headers()
                        self._send_cors_headers("GET, OPTIONS")
                        self.end_headers()
                        self.wfile.write(frame_bytes)
                    else:
                        self.send_error(HTTPStatus.NOT_FOUND, f"No frame available for camera '{cam_id}'")
                    return

            elif path == "/api/graph/export":
                map_name = query.get("name", ["Argus Topology Map"])[0]
                map_desc = query.get("description", [""])[0]
                graph_obj = None
                if self.graph_file.is_file():
                    with self.graph_lock:
                        g = CameraGraph.load(self.graph_file)
                        if g.node_count() > 0:
                            graph_obj = g
                if graph_obj is None and self.runtime_pipeline is not None and getattr(self.runtime_pipeline, "graph", None):
                    graph_obj = self.runtime_pipeline.graph
                if graph_obj is None:
                    graph_obj = CameraGraph()
                pkg = graph_obj.to_standard_package(name=map_name, description=map_desc)
                body = json.dumps(pkg, indent=2).encode("utf-8")
                dl_name = _sanitize_header_filename(f"{re.sub(r'[^A-Za-z0-9._-]+', '_', map_name).strip('_') or 'argus_topology'}.topology.json", "argus_topology.json")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Content-Disposition", f'attachment; filename="{dl_name}"')
                self._send_security_headers(no_store=True)
                self._send_cors_headers("GET, OPTIONS")
                self.end_headers()
                self.wfile.write(body)
                return

            elif path == "/api/evidence/download":
                req_name = query.get("file", [""])[0]
                if not req_name or _contains_control_or_crlf(req_name):
                    self.send_error(HTTPStatus.BAD_REQUEST, "Missing or invalid 'file' parameter")
                    return
                if os.path.basename(req_name) != req_name or "/" in req_name or "\\" in req_name or ".." in req_name:
                    self.send_error(HTTPStatus.FORBIDDEN, "Access denied")
                    return
                _, ext = os.path.splitext(req_name)
                if ext.lower() not in _ALLOWED_EVIDENCE_DOWNLOAD_EXTS:
                    self.send_error(HTTPStatus.FORBIDDEN, "Unsupported file type")
                    return
                safe_file: Optional[Path] = None
                for root in self._get_allowed_forensic_roots():
                    root_real = Path(os.path.realpath(str(root)))
                    cand = Path(os.path.realpath(str(root_real / req_name)))
                    if cand.parent == root_real and cand.is_relative_to(root_real) and cand.is_file():
                        safe_file = cand
                        break
                if safe_file is None:
                    self.send_error(HTTPStatus.NOT_FOUND, "Evidence file not found")
                    return
                mime_map = {
                    ".zip": "application/zip",
                    ".mp4": "video/mp4",
                    ".avi": "video/x-msvideo",
                    ".mkv": "video/x-matroska",
                    ".png": "image/png",
                    ".json": "application/json; charset=utf-8",
                }
                file_size = safe_file.stat().st_size
                dl_name = _sanitize_header_filename(safe_file.name, "evidence_bundle.zip")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", mime_map.get(safe_file.suffix.lower(), "application/octet-stream"))
                self.send_header("Content-Length", str(file_size))
                self.send_header("Content-Disposition", f'attachment; filename="{dl_name}"')
                self._send_security_headers(no_store=True)
                self.end_headers()
                with open(safe_file, "rb") as f:
                    while True:
                        chunk = f.read(1024 * 1024)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                return

            elif path == "/api/graph":
                logger.info(f"[TOPOLOGY] [GET /api/graph] Reading topology from '{self.graph_file.resolve()}' (exists={self.graph_file.is_file()})")
                graph_data = None

                # 1. Try loading from self.graph_file
                if self.graph_file.is_file():
                    try:
                        with self.graph_lock:
                            graph = CameraGraph.load(self.graph_file)
                            if graph.node_count() > 0:
                                graph_data = graph.to_dict()
                    except Exception as e:
                        logger.warning(f"[TOPOLOGY] Error reading graph file '{self.graph_file}': {e}")

                # 2. If empty, try runtime_pipeline's graph
                if (graph_data is None or not graph_data.get("cameras")) and self.runtime_pipeline is not None and getattr(self.runtime_pipeline, "graph", None):
                    try:
                        r_graph = self.runtime_pipeline.graph
                        if r_graph.node_count() > 0:
                            graph_data = r_graph.to_dict()
                            logger.info(f"[TOPOLOGY] Populated topology from runtime pipeline: {r_graph.node_count()} camera(s)")
                            with self.graph_lock:
                                r_graph.save(self.graph_file)
                    except Exception as e:
                        logger.warning(f"[TOPOLOGY] Error reading runtime pipeline graph: {e}")

                # 3. If still empty, try default configs/camera_graph.json
                default_cfg = Path("configs/camera_graph.json")
                if (graph_data is None or not graph_data.get("cameras")) and default_cfg.is_file() and default_cfg.resolve() != self.graph_file.resolve():
                    try:
                        d_graph = CameraGraph.load(default_cfg)
                        if d_graph.node_count() > 0:
                            graph_data = d_graph.to_dict()
                            logger.info(f"[TOPOLOGY] Populated topology from default config '{default_cfg}': {d_graph.node_count()} camera(s)")
                            with self.graph_lock:
                                d_graph.save(self.graph_file)
                    except Exception as e:
                        logger.warning(f"[TOPOLOGY] Error reading default graph file '{default_cfg}': {e}")

                if graph_data and graph_data.get("cameras"):
                    cams = graph_data.get("cameras", [])
                    edges = graph_data.get("edges", [])
                    logger.info(f"[TOPOLOGY] Loaded topology: {len(cams)} cameras ({[c.get('camera_id') for c in cams]}), {len(edges)} edges")
                    self._send_json(graph_data)
                else:
                    logger.info("[TOPOLOGY] No cameras found in topology graph or pipeline. Returning default empty topology.")
                    self._send_json({"version": 1, "cameras": [], "edges": [], "background_map": None})
                return

            elif path == "/api/settings":
                if self.runtime_pipeline is not None:
                    self._send_json(self.runtime_pipeline.config.to_dict())
                else:
                    self._send_json({"error": "Pipeline not running"}, status=HTTPStatus.SERVICE_UNAVAILABLE)
                return

            elif path == "/api/status":
                if self.runtime_pipeline is not None:
                    telemetry = self.runtime_pipeline.get_telemetry()
                    import dataclasses
                    status_data = dataclasses.asdict(telemetry)
                    status_data["pending_handoff"] = self._build_pending_handoff_payload()
                    self._send_json(status_data)
                else:
                    self._send_json({
                        "active_camera_id": None,
                        "target_state": "UNSELECTED",
                        "target_track_id": None,
                        "transit_history": [],
                        "search_progress": None,
                        "camera_statuses": {},
                        "candidate_scores": {},
                        "gallery_size": 0,
                        "gallery_max": 100,
                        "gallery_manual": 0,
                        "gallery_auto": 0,
                        "fps": 0.0,
                        "gpu_memory_mb": 0.0,
                        "uptime_s": 0.0,
                        "hardware_info": None,
                    })
                return

            elif path == "/api/recording/stats":
                if self.runtime_pipeline is not None and getattr(self.runtime_pipeline, "recording_manager", None):
                    self._send_json(self.runtime_pipeline.recording_manager.get_storage_stats())
                else:
                    self._send_json({
                        "enabled": False,
                        "active_cameras": [],
                        "total_segments": 0,
                        "storage_used_bytes": 0,
                        "storage_used_mb": 0.0,
                        "storage_used_gb": 0.0,
                    })
                return

            elif path == "/api/recording/segments":
                if self.runtime_pipeline is not None and getattr(self.runtime_pipeline, "recording_manager", None):
                    camera_id = query.get("camera_id", [None])[0]
                    try:
                        start_ms = float(query.get("start_ms", [0.0])[0]) if "start_ms" in query else None
                        end_ms = float(query.get("end_ms", [0.0])[0]) if "end_ms" in query else None
                        limit = max(1, min(_MAX_QUERY_LIMIT, int(query.get("limit", [50])[0])))
                    except (ValueError, TypeError):
                        self._send_json({"success": False, "error": "Invalid query parameter"}, status=HTTPStatus.BAD_REQUEST)
                        return
                    segments = self.runtime_pipeline.recording_manager.index.query_segments(
                        camera_id=camera_id,
                        start_time_ms=start_ms,
                        end_time_ms=end_ms,
                        limit=limit,
                    )
                    self._send_json({"segments": segments})
                else:
                    self._send_json({"segments": []})
                return

            elif path == "/api/undo/stack":
                if self.runtime_pipeline is not None and getattr(self.runtime_pipeline, "undo_stack", None):
                    self._send_json(self.runtime_pipeline.undo_stack.get_state())
                else:
                    self._send_json({"can_undo": False, "can_redo": False, "last_action_name": None, "next_redo_name": None})
                return

            elif path.startswith("/api/cases/") and path.endswith("/export/status"):
                parts = path.strip("/").split("/")
                if len(parts) != 5:
                    self._send_json({"success": False, "error": "Invalid export status path"}, status=HTTPStatus.BAD_REQUEST)
                    return
                raw_case_id = urllib.parse.unquote(parts[2])
                try:
                    case_id = validate_case_id(raw_case_id)
                except ValueError as e:
                    self._send_json({"success": False, "error": str(e)}, status=HTTPStatus.BAD_REQUEST)
                    return
                status = self.export_status.get(case_id, {"status": "none"})
                self._send_json(status)
                return

            elif path.startswith("/api/cases/") and path.endswith("/export/download"):
                parts = path.strip("/").split("/")
                if len(parts) != 5:
                    self.send_error(HTTPStatus.BAD_REQUEST, "Invalid export download path")
                    return
                raw_case_id = urllib.parse.unquote(parts[2])
                try:
                    case_id = validate_case_id(raw_case_id)
                except ValueError as e:
                    self.send_error(HTTPStatus.BAD_REQUEST, str(e))
                    return
                status = self.export_status.get(case_id, {})
                if status.get("status") == "completed" and status.get("zip_path"):
                    exports_root = os.path.realpath(os.path.abspath("exports"))
                    exports_prefix = exports_root if exports_root.endswith(os.sep) else exports_root + os.sep
                    zip_real = os.path.realpath(str(status["zip_path"]))
                    if zip_real.startswith(exports_prefix) and os.path.isfile(zip_real):
                        zip_path = Path(zip_real)
                        safe_fname = _sanitize_header_filename(zip_path.name, "evidence.zip").replace("\r", "").replace("\n", "")
                        disp_header = f'attachment; filename="{safe_fname}"'.replace("\r", "").replace("\n", "")
                        self.send_response(200)
                        self.send_header('Content-Type', 'application/zip')
                        self.send_header('Content-Disposition', disp_header)
                        self.send_header('Content-Length', str(zip_path.stat().st_size))
                        self._send_security_headers()
                        self.end_headers()
                        with open(zip_path, 'rb') as f:
                            while True:
                                chunk = f.read(1024 * 1024)
                                if not chunk:
                                    break
                                self.wfile.write(chunk)
                        return
                self.send_error(404, "Export not found or not ready")
                return

            elif path == "/api/cases":
                if self.case_manager:
                    cases = [c.to_dict() for c in self.case_manager.list_cases()]
                    self._send_json({"cases": cases, "active_case": self.case_manager.active_case.case_id if self.case_manager.active_case else None})
                else:
                    self._send_json({"cases": []})
                return

            elif path == "/api/audit/log":
                if hasattr(self, 'audit_logger') and self.audit_logger:
                    try:
                        limit = max(1, min(_MAX_QUERY_LIMIT, int(query.get("limit", ["100"])[0])))
                        offset = max(0, int(query.get("offset", ["0"])[0]))
                    except (ValueError, TypeError):
                        self._send_json({"success": False, "error": "Invalid pagination parameter"}, status=HTTPStatus.BAD_REQUEST)
                        return
                    logs = self.audit_logger.get_logs(limit=limit, offset=offset)
                    self._send_json({"success": True, "logs": logs})
                else:
                    self._send_json({"success": False, "logs": []})
                return

            elif path == "/api/playback/stats":
                if self.runtime_pipeline is not None and getattr(self.runtime_pipeline, 'playback_controller', None):
                    pc = self.runtime_pipeline.playback_controller
                    stats = dict(pc.stats)
                    stats["current_time_ms"] = pc.current_time_ms
                    stats["max_duration_ms"] = pc.max_duration_ms
                    stats["is_playing"] = pc.is_playing
                    stats["speed"] = pc.playback_speed
                    self._send_json({"success": True, "stats": stats, "mode": pc.mode})
                else:
                    self._send_json({"success": False, "error": "Playback controller not found"}, status=HTTPStatus.BAD_REQUEST)
                return

            elif path == "/api/annotations":
                if self.annotation_store:
                    cam_id = query.get("camera_id", [None])[0]
                    if cam_id:
                        annos = self.annotation_store.get_by_camera(cam_id)
                    else:
                        annos = self.annotation_store.get_all()
                    self._send_json([a.to_dict() for a in annos])
                else:
                    self._send_json([])
                return

            elif path == "/api/target/gallery":
                if self.runtime_pipeline is not None:
                    gallery = self.runtime_pipeline.gallery
                    max_items = getattr(gallery, "max_size", 100)
                    thumbnails = gallery.get_thumbnails(max_count=max_items)
                    self._send_json({
                        "size": gallery.size,
                        "max_size": max_items,
                        "manual_count": gallery.manual_count,
                        "auto_count": gallery.auto_count,
                        "thumbnails": thumbnails,
                    })
                else:
                    self._send_json({
                        "size": 0,
                        "max_size": 100,
                        "manual_count": 0,
                        "auto_count": 0,
                        "thumbnails": [],
                    })
                return

            elif path == "/api/stream/events":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "keep-alive")
                self._send_security_headers()
                self._send_cors_headers("GET, OPTIONS")
                self.end_headers()

                import dataclasses
                last_gallery_sig: Any = object()
                try:
                    while not _SHUTDOWN_EVENT.is_set() and (self.runtime_pipeline is None or getattr(self.runtime_pipeline, "is_running", True)):
                        if self.runtime_pipeline is not None:
                            gallery = self.runtime_pipeline.gallery
                            pending_handoff = self._build_pending_handoff_payload()

                            telemetry = self.runtime_pipeline.get_telemetry()
                            event_data = dataclasses.asdict(telemetry)
                            if gallery is not None:
                                crop_keys = tuple(sorted(getattr(gallery, "_entry_crops", {}).keys()))
                                cur_sig = (gallery.size, gallery.manual_count, gallery.auto_count, crop_keys)
                                if cur_sig != last_gallery_sig:
                                    max_items = getattr(gallery, "max_size", 100)
                                    thumbnails = gallery.get_thumbnails(max_count=max_items)
                                    last_gallery_sig = cur_sig
                                    event_data["gallery"] = {
                                        "size": gallery.size,
                                        "max_size": gallery.max_size,
                                        "manual_count": gallery.manual_count,
                                        "auto_count": gallery.auto_count,
                                        "thumbnails": thumbnails,
                                    }
                                else:
                                    event_data["gallery"] = {
                                        "size": gallery.size,
                                        "max_size": gallery.max_size,
                                        "manual_count": gallery.manual_count,
                                        "auto_count": gallery.auto_count,
                                        "unchanged": True,
                                    }
                            event_data["pending_handoff"] = pending_handoff
                            event_data["topology_version"] = getattr(self.runtime_pipeline.graph, "topology_version", 1)
                            if getattr(self.runtime_pipeline, "playback_controller", None) is not None:
                                pc = self.runtime_pipeline.playback_controller
                                event_data["playback"] = {
                                    "current_time_ms": pc.current_time_ms,
                                    "max_duration_ms": pc.max_duration_ms,
                                    "is_playing": pc.is_playing,
                                    "speed": pc.playback_speed,
                                }

                            payload = json.dumps(event_data)
                            self.wfile.write(f"data: {payload}\n\n".encode("utf-8"))
                            self.wfile.flush()

                        time.sleep(0.2)  # 5Hz telemetry updates
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError, OSError):
                    pass
                except Exception as e:
                    logger.debug(f"[SSE] Client disconnected: {e}")
                return

            elif path == "/api/preview":
                source_param = query.get("source", ["0"])[0]
                source_type = query.get("type", ["webcam"])[0]
                logger.info(f"[TOPOLOGY/PREVIEW] [GET /api/preview] Snapshot requested for source='{source_param}', type='{source_type}' from {self.address_string()}")

                frame_bytes = self._capture_preview_jpeg(source_param, source_type)
                if frame_bytes is not None:
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(frame_bytes)))
                    self.send_header("Cache-Control", "no-cache")
                    self._send_security_headers()
                    self._send_cors_headers("GET, OPTIONS")
                    self.end_headers()
                    self.wfile.write(frame_bytes)
                else:
                    logger.warning(f"[TOPOLOGY/PREVIEW] Preview capture failed for source='{source_param}'")
                    self.send_error(HTTPStatus.SERVICE_UNAVAILABLE, "Could not capture preview from source")
                return

            elif path == "/api/forensic/status":
                if self.runtime_pipeline is not None and hasattr(self.runtime_pipeline, 'forensic_recorder'):
                    self._send_json(self.runtime_pipeline.forensic_recorder.status)
                else:
                    self._send_json({"recording": False, "duration_s": 0, "frames": 0, "camera_id": ""})
                return

            elif path == "/api/forensic/download":
                file_path_str = query.get("path", [""])[0]
                if not file_path_str or _contains_control_or_crlf(file_path_str):
                    self.send_error(HTTPStatus.BAD_REQUEST, "Missing or invalid 'path' query parameter")
                    return

                candidate_abs = os.path.normpath(os.path.abspath(file_path_str))
                candidate_cf = os.path.normcase(candidate_abs)
                _, ext = os.path.splitext(candidate_abs)
                is_allowed_ext = ext.lower() in _ALLOWED_FORENSIC_VIDEO_EXTS

                allowed_roots = self._get_allowed_forensic_roots()
                recorded_export = self.export_status.get("forensic_export", {}).get("path")
                safe_download_path: Optional[Path] = None
                matched_recorded = False
                if recorded_export:
                    rec_real = os.path.realpath(str(recorded_export))
                    if os.path.normcase(rec_real) == candidate_cf:
                        matched_recorded = True
                        safe_download_path = Path(rec_real)

                matched_root_pairs: List[tuple[str, str]] = []
                for root in allowed_roots:
                    root_abs = os.path.normpath(os.path.abspath(str(root)))
                    root_prefix = root_abs if root_abs.endswith(os.sep) else root_abs + os.sep
                    if candidate_cf.startswith(os.path.normcase(root_prefix)):
                        matched_root_pairs.append((root_abs, os.path.realpath(root_abs)))

                in_allowed_root = bool(matched_root_pairs)
                if not ((in_allowed_root or matched_recorded) and is_allowed_ext):
                    logger.warning(f"[SECURITY] Blocked forensic download outside allowed export roots: {file_path_str}")
                    self.send_error(HTTPStatus.FORBIDDEN, "Access denied")
                    return

                if safe_download_path is None:
                    for root_abs, root_real in matched_root_pairs:
                        if not os.path.isdir(root_real):
                            continue
                        real_prefix = root_real if root_real.endswith(os.sep) else root_real + os.sep
                        rel_target = os.path.relpath(candidate_abs, root_abs)
                        target_cf = os.path.normcase(os.path.normpath(os.path.join(root_real, rel_target)))
                        for entry in Path(root_real).rglob("*"):
                            if entry.is_symlink() or not entry.is_file():
                                continue
                            if entry.suffix.lower() not in _ALLOWED_FORENSIC_VIDEO_EXTS:
                                continue
                            entry_real = os.path.realpath(str(entry))
                            if entry_real.startswith(real_prefix) and os.path.normcase(entry_real) == target_cf:
                                safe_download_path = Path(entry_real)
                                break
                        if safe_download_path is not None:
                            break

                if safe_download_path is None or not safe_download_path.is_file():
                    self.send_error(HTTPStatus.NOT_FOUND, "Forensic clip file not found")
                    return
                try:
                    file_size = safe_download_path.stat().st_size
                    safe_name = _sanitize_header_filename(safe_download_path.name, "forensic_clip.mp4").replace("\r", "").replace("\n", "")
                    disp_header = f'attachment; filename="{safe_name}"'.replace("\r", "").replace("\n", "")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Content-Length", str(file_size))
                    self.send_header("Content-Disposition", disp_header)
                    self.send_header("Cache-Control", "no-cache")
                    self._send_security_headers()
                    self.end_headers()
                    with open(safe_download_path, "rb") as f:
                        while True:
                            chunk = f.read(1024 * 1024)
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                except Exception as e:
                    logger.error(f"[FORENSIC] Download error: {e}")
                return

            # --- Static File Serving ---
            unquoted_path = urllib.parse.unquote(path)
            self._send_static_asset(unquoted_path)
        except Exception as err:
            logger.exception(f"[HTTP GET ERROR] {err}")
            try:
                self.send_error(HTTPStatus.INTERNAL_SERVER_ERROR, "Internal server error")
            except Exception:
                pass
            return


    def do_PUT(self) -> None:
        denial = self._check_access(check_csrf=True, is_api=True)
        if denial is not None:
            self._reject_access(denial, "Unauthorized")
            return
        try:
            parsed_url = urllib.parse.urlparse(self.path)
            path = parsed_url.path
            payload = self._read_json_body()
            if payload is None:
                return

            if path.startswith("/api/annotations/"):
                anno_id = urllib.parse.unquote(path.split("/")[-1])
                if self.annotation_store:
                    ok = self.annotation_store.update(anno_id, str(payload.get("text", "")), payload.get("annotation_type"))
                    self._send_json({"success": ok})
                else:
                    self._send_json({"success": False}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            self.send_error(HTTPStatus.NOT_FOUND)
        except Exception as err:
            logger.exception(f"[HTTP PUT ERROR] {err}")
            self._send_json({"success": False, "error": "Internal server error"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_DELETE(self) -> None:
        denial = self._check_access(check_csrf=True, is_api=True)
        if denial is not None:
            self._reject_access(denial, "Unauthorized")
            return
        try:
            parsed_url = urllib.parse.urlparse(self.path)
            path = parsed_url.path
            if path.startswith("/api/cases/"):
                parts = path.strip("/").split("/")
                if len(parts) != 3:
                    self._send_json({"success": False, "error": "Invalid case path"}, status=HTTPStatus.BAD_REQUEST)
                    return
                raw_case_id = urllib.parse.unquote(parts[2])
                try:
                    case_id = validate_case_id(raw_case_id)
                except ValueError as e:
                    self._send_json({"success": False, "error": str(e)}, status=HTTPStatus.BAD_REQUEST)
                    return
                if self.case_manager:
                    self.case_manager.delete_case(case_id)
                    self._send_json({"success": True})
                return

            elif path.startswith("/api/annotations/"):
                anno_id = urllib.parse.unquote(path.split("/")[-1])
                if self.annotation_store:
                    ok = self.annotation_store.remove(anno_id)
                    self._send_json({"success": ok})
                else:
                    self._send_json({"success": False}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            self.send_error(HTTPStatus.NOT_FOUND)
        except Exception as err:
            logger.exception(f"[HTTP DELETE ERROR] {err}")
            self._send_json({"success": False, "error": "Internal server error"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    def _audit(self, event_type: AuditEventType, details: str):
        if hasattr(self, 'audit_logger') and self.audit_logger:
            self.audit_logger.log(event_type=event_type, detail={"message": details, "user_id": "operator"})

    def do_POST(self) -> None:
        parsed_url = urllib.parse.urlparse(self.path)
        path = parsed_url.path
        is_public_auth = path in _AUTH_PUBLIC_API_PATHS
        denial = self._check_access(check_csrf=True, is_api=True, is_public_auth_endpoint=is_public_auth)
        if denial is not None:
            logger.warning(f"[SECURITY] Unauthorized POST request to {self.path} from {self.address_string()} ({denial})")
            self._reject_access(denial, "Unauthorized administrative access")
            return

        payload = self._read_json_body()
        if payload is None:
            return
        content_length = int(self.headers.get("Content-Length", 0) or 0)

        # --- Authentication Endpoints ---
        if path == "/api/auth/login":
            client_ip = self.client_address[0]
            if self._is_login_rate_limited(client_ip):
                self._audit(AuditEventType.SYSTEM_ERROR if hasattr(AuditEventType, "SYSTEM_ERROR") else AuditEventType.INVESTIGATION_START, f"Rate-limited login attempts from {client_ip}")
                self._send_json(
                    {"success": False, "error": "Too many failed attempts. Please wait 60 seconds."},
                    status=HTTPStatus.TOO_MANY_REQUESTS,
                    extra_headers={"Retry-After": str(int(_AUTH_RATE_WINDOW_S))},
                )
                return

            expected = self._get_expected_token()
            if not self.auth_required or not expected:
                sid = self._create_session()
                cookie = f"{_AUTH_SESSION_COOKIE}={sid}; HttpOnly; SameSite=Strict; Path=/; Max-Age={_AUTH_SESSION_TTL_S}"
                self._send_json({"success": True, "authenticated": True}, extra_headers={"Set-Cookie": cookie})
                return

            provided = str(payload.get("token", "") or "")
            if provided and hmac.compare_digest(provided, expected):
                self._clear_login_failures(client_ip)
                sid = self._create_session()
                cookie = f"{_AUTH_SESSION_COOKIE}={sid}; HttpOnly; SameSite=Strict; Path=/; Max-Age={_AUTH_SESSION_TTL_S}"
                logger.info(f"[SECURITY] Operator authenticated successfully from {client_ip}")
                self._send_json({"success": True, "authenticated": True}, extra_headers={"Set-Cookie": cookie})
            else:
                self._record_login_failure(client_ip)
                logger.warning(f"[SECURITY] Failed operator login attempt from {client_ip}")
                self._send_json({"success": False, "error": "Invalid operator access key"}, status=HTTPStatus.UNAUTHORIZED)
            return

        elif path == "/api/auth/logout":
            self._revoke_session()
            clear_cookie = f"{_AUTH_SESSION_COOKIE}=; HttpOnly; SameSite=Strict; Path=/; Max-Age=0"
            self._send_json({"success": True, "authenticated": False}, extra_headers={"Set-Cookie": clear_cookie})
            return

        if path == "/api/settings/reid":
            model_name = payload.get("model_name")
            logger.info(f"[SETTINGS] [POST /api/settings/reid] Changing ReID model to '{model_name}' requested from {self.address_string()}")
            if self.runtime_pipeline is not None and model_name:
                success = self.runtime_pipeline.set_reid_model(model_name=model_name, auto_rollback=True)
                if success:
                    self._send_json({"status": "success", "model": self.runtime_pipeline.config.reid.model_name})
                else:
                    self.send_error(500, "Failed to switch model")
            else:
                self.send_error(400, "Invalid request or pipeline not ready")
            return

        elif path == "/api/camera/select_active":
            cam_id = payload.get("camera_id")
            logger.info(f"[LIVE MATRIX] [POST /api/camera/select_active] Switching active camera to '{cam_id}' requested from {self.address_string()}")
            if self.runtime_pipeline is not None and cam_id:
                ok = self.runtime_pipeline.set_active_camera(cam_id)
                logger.info(f"[LIVE MATRIX] Set active camera '{cam_id}' -> result={ok} (now active='{self.runtime_pipeline.active_camera_id}')")
                self._send_json({"success": ok, "active_camera": self.runtime_pipeline.active_camera_id})
            else:
                self._send_json({"success": False, "error": "Pipeline not active or invalid camera_id"}, status=HTTPStatus.BAD_REQUEST)
            return

        elif path == "/api/forensic/export":
            if self.runtime_pipeline is not None and hasattr(self.runtime_pipeline, 'forensic_recorder'):
                if not self.runtime_pipeline.forensic_recorder.is_recording:
                    self._send_json({"success": False, "error": "No forensic recording in progress"}, status=HTTPStatus.BAD_REQUEST)
                    return
                
                export_status_key = "forensic_export"
                self.export_status[export_status_key] = {"status": "running"}

                def run_forensic_export():
                    try:
                        result_path = self.runtime_pipeline.export_forensic_clip()
                        if result_path:
                            self.export_status[export_status_key] = {"status": "completed", "path": result_path}
                        else:
                            self.export_status[export_status_key] = {"status": "error", "error": "Export returned no path"}
                    except Exception as e:
                        logger.error(f"[FORENSIC] Export failed: {e}")
                        self.export_status[export_status_key] = {"status": "error", "error": str(e)}

                threading.Thread(target=run_forensic_export, daemon=True).start()
                self._send_json({"success": True, "status": "running"})
            else:
                self._send_json({"success": False, "error": "Pipeline not active"}, status=HTTPStatus.BAD_REQUEST)
            return

        elif path == "/api/forensic/export/status":
            export_status_key = "forensic_export"
            status = self.export_status.get(export_status_key, {"status": "idle"})
            self._send_json(status)
            return

        elif path == "/api/cameras/restart":
            logger.info(f"[LIVE MATRIX] [POST /api/cameras/restart] Camera restart requested from {self.address_string()}")
            if self.runtime_pipeline is not None:
                # Reload graph file only if its definition changed; avoid tearing down and rebuilding twice
                graph_updated = False
                if self.graph_file.is_file():
                    try:
                        with self.graph_lock:
                            fresh_graph = CameraGraph.load(self.graph_file)
                        current_graph = getattr(self.runtime_pipeline, "graph", None)
                        if current_graph is None or fresh_graph.to_dict() != current_graph.to_dict():
                            self.runtime_pipeline.update_graph(fresh_graph)
                            graph_updated = True
                    except Exception as e:
                        logger.warning(f"[LIVE MATRIX] Could not reload graph before restart: {e}")
                if graph_updated:
                    # Ensure file playback resets cleanly to start if graph was reloaded
                    pc = getattr(self.runtime_pipeline, "playback_controller", None)
                    if pc is not None:
                        seek_fn = getattr(self.runtime_pipeline, "seek_playback", None)
                        if callable(seek_fn):
                            seek_fn(0.0)
                        else:
                            pc.seek(0.0)
                        pc.play()
                else:
                    self.runtime_pipeline.restart_cameras()
                cards = self.runtime_pipeline.get_all_camera_cards()
                logger.info(f"[LIVE MATRIX] All cameras restarted. Active workers: {len(self.runtime_pipeline._workers)}, cards: {len(cards)}")
                self._send_json({
                    "success": True,
                    "message": "All cameras restarted successfully",
                    "cameras": cards,
                    "active_camera": self.runtime_pipeline.active_camera_id,
                })
            else:
                self._send_json({"success": False, "error": "Runtime pipeline not active"}, status=HTTPStatus.BAD_REQUEST)
            return

        elif path == "/api/graph":
            logger.info(f"[TOPOLOGY] [POST /api/graph] Topology save requested from {self.address_string()} ({content_length} bytes)")
            try:
                cam_ids = [c.get("camera_id") for c in payload.get("cameras", [])]
                edges_count = len(payload.get("edges", []))
                logger.info(f"[TOPOLOGY] Received graph with {len(cam_ids)} cameras ({cam_ids}) and {edges_count} edges")
                logger.debug(f"[TOPOLOGY] Full payload JSON: {json.dumps(payload, indent=2)}")

                graph = CameraGraph.from_dict(payload)
                errors = graph.validate()
                errors.extend(self._validate_graph_sources(graph))
                if errors:
                    logger.warning(f"[TOPOLOGY] Graph validation failed: {errors}")
                    self._send_json({"success": False, "errors": errors}, status=HTTPStatus.BAD_REQUEST)
                    return

                with self.graph_lock:
                    graph.save(self.graph_file)
                logger.info(f"[TOPOLOGY] Graph saved successfully to '{self.graph_file.resolve()}'")

                # Dynamically sync running pipeline with updated topology graph
                if self.runtime_pipeline is not None:
                    logger.info("[TOPOLOGY] Updating live pipeline with new graph topology...")
                    self.runtime_pipeline.update_graph(graph)
                    logger.info(f"[TOPOLOGY] Live pipeline synced: {len(self.runtime_pipeline._nodes)} nodes configured, active camera='{self.runtime_pipeline.active_camera_id}'")

                self._send_json({"success": True, "message": "Graph saved and live pipeline updated successfully"})
            except Exception as e:
                logger.exception(f"[TOPOLOGY] Exception during graph save: {e}")
                self._send_json({"success": False, "error": "Failed to save graph"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        elif path == "/api/graph/validate":
            logger.info(f"[TOPOLOGY] [POST /api/graph/validate] Validating graph from {self.address_string()}...")
            try:
                graph, _ = CameraGraph.from_standard_package(payload, auto_link=False)
                errors = graph.validate()
                errors.extend(self._validate_graph_sources(graph))
                logger.info(f"[TOPOLOGY] Validation result: valid={len(errors) == 0}, errors={errors}")
                self._send_json({"valid": len(errors) == 0, "errors": errors})
            except Exception as e:
                logger.warning(f"[TOPOLOGY] Exception during validation: {e}")
                self._send_json({"valid": False, "errors": [str(e)]})
            return

        elif path == "/api/graph/import":
            logger.info(f"[TOPOLOGY] [POST /api/graph/import] Standardized map import requested from {self.address_string()}")
            try:
                pkg = payload.get("package") if isinstance(payload.get("package"), dict) else payload
                mode = str(payload.get("mode", "replace")).lower().strip()
                if mode not in ("replace", "merge"):
                    self._send_json({"success": False, "error": "mode must be 'replace' or 'merge'"}, status=HTTPStatus.BAD_REQUEST)
                    return
                auto_link = bool(payload.get("auto_link", True))
                rules = payload.get("rules") if isinstance(payload.get("rules"), dict) else None

                imported_graph, auto_linked = CameraGraph.from_standard_package(pkg, auto_link=auto_link, rules=rules)
                if mode == "merge":
                    with self.graph_lock:
                        base_graph = CameraGraph.load(self.graph_file) if self.graph_file.is_file() else CameraGraph()
                    if base_graph.node_count() == 0 and self.runtime_pipeline is not None and getattr(self.runtime_pipeline, "graph", None):
                        base_graph = CameraGraph.from_dict(self.runtime_pipeline.graph.to_dict())
                    added_n, updated_n, added_e = base_graph.merge_from(imported_graph, auto_link=auto_link, rules=rules)
                    final_graph = base_graph
                    auto_linked = added_e
                else:
                    final_graph = imported_graph
                    added_n = final_graph.node_count()
                    updated_n = 0

                errors = final_graph.validate()
                errors.extend(self._validate_graph_sources(final_graph))
                if errors:
                    self._send_json({"success": False, "errors": errors, "error": "; ".join(errors)}, status=HTTPStatus.BAD_REQUEST)
                    return

                with self.graph_lock:
                    final_graph.save(self.graph_file)
                if self.runtime_pipeline is not None:
                    self.runtime_pipeline.update_graph(final_graph)

                self._send_json({
                    "success": True,
                    "mode": mode,
                    "cameras_added": added_n,
                    "cameras_updated": updated_n,
                    "edges_auto_linked": auto_linked,
                    "graph": final_graph.to_standard_package(),
                })
            except ValueError as e:
                self._send_json({"success": False, "error": str(e)}, status=HTTPStatus.BAD_REQUEST)
            except Exception as e:
                logger.exception(f"[TOPOLOGY] Exception during graph import: {e}")
                self._send_json({"success": False, "error": "Failed to import topology map"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        elif path == "/api/graph/auto_link":
            logger.info(f"[TOPOLOGY] [POST /api/graph/auto_link] Auto-linking topology requested from {self.address_string()}")
            try:
                rules = payload.get("rules") if isinstance(payload.get("rules"), dict) else None
                with self.graph_lock:
                    if self.graph_file.is_file():
                        graph = CameraGraph.load(self.graph_file)
                    elif self.runtime_pipeline is not None and getattr(self.runtime_pipeline, "graph", None):
                        graph = CameraGraph.from_dict(self.runtime_pipeline.graph.to_dict())
                    else:
                        graph = CameraGraph()
                    added_edges = graph.auto_link_cameras(rules=rules)
                    errors = graph.validate()
                    if errors:
                        self._send_json({"success": False, "errors": errors}, status=HTTPStatus.BAD_REQUEST)
                        return
                    graph.save(self.graph_file)
                if self.runtime_pipeline is not None:
                    self.runtime_pipeline.update_graph(graph)
                self._send_json({
                    "success": True,
                    "edges_added": added_edges,
                    "graph": graph.to_standard_package(),
                })
            except Exception as e:
                logger.exception(f"[TOPOLOGY] Exception during auto-link: {e}")
                self._send_json({"success": False, "error": "Failed to auto-link cameras"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        elif path == "/api/evidence/export":
            include_video = bool(payload.get("include_video", False))
            include_target_path = bool(payload.get("include_target_path", False))
            include_topology_map = bool(payload.get("include_topology_map", False))
            include_gallery_audit = bool(payload.get("include_gallery_audit", False))

            if not any((include_video, include_target_path, include_topology_map, include_gallery_audit)):
                self._send_json({"success": False, "error": "Select at least one evidence item to export."}, status=HTTPStatus.BAD_REQUEST)
                return

            try:
                target_path_png = self._decode_png_b64(payload.get("target_path_png_b64")) if include_target_path else None
                topology_map_png = self._decode_png_b64(payload.get("topology_map_png_b64")) if include_topology_map else None
            except ValueError as e:
                self._send_json({"success": False, "error": str(e)}, status=HTTPStatus.BAD_REQUEST)
                return

            export_roots = self._get_allowed_forensic_roots()
            out_dir = export_roots[0]
            out_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            uid = uuid.uuid4().hex[:6]
            warnings: List[str] = []
            included_items: List[str] = []
            bundle_files: List[tuple[str, bytes]] = []

            # 1. Topology Map (standardized argus.topology JSON + rendered PNG)
            if include_topology_map:
                graph_obj = None
                if self.runtime_pipeline is not None and getattr(self.runtime_pipeline, "graph", None):
                    graph_obj = self.runtime_pipeline.graph
                elif self.graph_file.is_file():
                    with self.graph_lock:
                        graph_obj = CameraGraph.load(self.graph_file)
                if graph_obj is None:
                    graph_obj = CameraGraph()
                pkg = graph_obj.to_standard_package(name="Evidence Topology Snapshot")
                bundle_files.append(("topology_map.topology.json", json.dumps(pkg, indent=2).encode("utf-8")))
                if topology_map_png is not None:
                    bundle_files.append(("topology_map.png", topology_map_png))
                included_items.append("topology_map")

            # 2. Target Path (transit history JSON + rendered flowchart PNG)
            if include_target_path:
                trail_data: List[Any] = []
                if self.runtime_pipeline is not None:
                    raw_trail = getattr(self.runtime_pipeline, "_transit_history", None)
                    if raw_trail is not None:
                        trail_data = list(raw_trail)
                trail_payload = {
                    "exported_at": datetime.now(timezone.utc).isoformat(),
                    "active_camera_id": getattr(self.runtime_pipeline, "active_camera_id", None) if self.runtime_pipeline else None,
                    "transit_history": trail_data,
                }
                bundle_files.append(("target_path.json", json.dumps(trail_payload, indent=2, default=str).encode("utf-8")))
                if target_path_png is not None:
                    bundle_files.append(("target_path.png", target_path_png))
                included_items.append("target_path")

            # 3. Gallery & Audit Log
            if include_gallery_audit:
                if hasattr(self, "audit_logger") and self.audit_logger is not None:
                    ok_chain, chain_err = self.audit_logger.verify_chain()
                    tmp_audit = out_dir / f".tmp_audit_{uid}.json"
                    try:
                        self.audit_logger.export_as_json(str(tmp_audit))
                        bundle_files.append(("audit_log.json", tmp_audit.read_bytes()))
                        bundle_files.append((
                            "audit_chain_verification.txt",
                            f"Audit chain valid: {ok_chain}\nError: {chain_err or 'None'}\nVerified at: {datetime.now(timezone.utc).isoformat()}\n".encode("utf-8"),
                        ))
                    finally:
                        if tmp_audit.exists():
                            tmp_audit.unlink()
                if self.runtime_pipeline is not None and getattr(self.runtime_pipeline, "gallery", None):
                    gallery = self.runtime_pipeline.gallery
                    thumbs = gallery.get_thumbnails(max_count=getattr(gallery, "max_size", 100))
                    gallery_meta = []
                    for idx, t in enumerate(thumbs):
                        entry_copy = {k: v for k, v in t.items() if k != "image_b64"}
                        b64 = t.get("image_b64")
                        if isinstance(b64, str) and b64:
                            try:
                                img_bytes = base64.b64decode(b64)
                                crop_name = f"gallery/crop_{idx:03d}_{_sanitize_header_filename(str(t.get('camera_id', 'cam')))}.jpg"
                                bundle_files.append((crop_name, img_bytes))
                                entry_copy["file"] = crop_name
                            except Exception:
                                pass
                        gallery_meta.append(entry_copy)
                    bundle_files.append(("gallery_manifest.json", json.dumps(gallery_meta, indent=2, default=str).encode("utf-8")))
                included_items.append("gallery_audit")

            # 4. Forensic Video Clip
            if include_video:
                video_added = False
                if self.runtime_pipeline is not None and hasattr(self.runtime_pipeline, "forensic_recorder"):
                    if self.runtime_pipeline.forensic_recorder.is_recording:
                        clip_path_str = self.runtime_pipeline.export_forensic_clip()
                        if clip_path_str and Path(clip_path_str).is_file():
                            clip_path = Path(clip_path_str)
                            bundle_files.append((f"video/{_sanitize_header_filename(clip_path.name, 'evidence.mp4')}", clip_path.read_bytes()))
                            video_added = True
                if not video_added:
                    warnings.append("No active forensic video clip was recorded; video item was skipped.")
                else:
                    included_items.append("video")

            if not bundle_files:
                self._send_json({
                    "success": False,
                    "error": warnings[0] if warnings else "No evidence artifacts available to export.",
                    "warnings": warnings,
                }, status=HTTPStatus.BAD_REQUEST)
                return

            # Add SHA-256 chain-of-custody manifest
            manifest_files = []
            for arcname, content in bundle_files:
                manifest_files.append({
                    "path": arcname,
                    "sha256": hashlib.sha256(content).hexdigest(),
                    "size_bytes": len(content),
                })
            manifest = {
                "package_version": 2,
                "format": "argus.evidence",
                "exported_at": datetime.now(timezone.utc).isoformat(),
                "included_components": {
                    "video": include_video,
                    "target_path": include_target_path,
                    "topology_map": include_topology_map,
                    "gallery_audit": include_gallery_audit,
                },
                "warnings": warnings,
                "files": manifest_files,
            }
            bundle_files.append(("manifest.json", json.dumps(manifest, indent=2).encode("utf-8")))

            zip_name = _sanitize_header_filename(f"ARGUS_EVIDENCE_{stamp}_{uid}.zip", "ARGUS_EVIDENCE.zip")
            zip_path = (out_dir / zip_name).resolve()
            if zip_path.parent != out_dir.resolve() or not zip_path.is_relative_to(out_dir.resolve()):
                self._send_json({"success": False, "error": "Invalid export path"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                return

            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                for arcname, content in bundle_files:
                    zf.writestr(arcname, content)

            self._send_json({
                "success": True,
                "filename": zip_name,
                "download_url": f"/api/evidence/download?file={urllib.parse.quote(zip_name)}",
                "included_items": included_items,
                "file_count": len(bundle_files),
                "warnings": warnings,
            })
            return

        elif path == "/api/settings":
            if self.runtime_pipeline is not None:
                try:
                    # Update configuration fields based on payload
                    cfg = self.runtime_pipeline.config
                    
                    if "multi_camera" in payload:
                        mc_pl = payload["multi_camera"]
                        search_pl = mc_pl.get("search", mc_pl) if isinstance(mc_pl, dict) else {}
                        if "max_radius" in search_pl:
                            rad_val = int(search_pl["max_radius"])
                            if not (1 <= rad_val <= 20):
                                raise ValueError("max_radius must be between 1 and 20")
                            cfg.multi_camera.search.max_radius = rad_val
                        elif "max_search_radius" in search_pl:
                            rad_val = int(search_pl["max_search_radius"])
                            if not (1 <= rad_val <= 20):
                                raise ValueError("max_search_radius must be between 1 and 20")
                            cfg.multi_camera.search.max_radius = rad_val
                        if "total_recovery_timeout" in search_pl:
                            timeout_val = float(search_pl["total_recovery_timeout"])
                            if not math.isfinite(timeout_val) or timeout_val <= 0.0 or timeout_val > 3600.0:
                                raise ValueError("total_recovery_timeout must be finite and in (0, 3600]")
                            if getattr(getattr(cfg, "fixes", None), "apply_settings_live", False):
                                # The dataclass field is total_recovery_timeout_s; the legacy line
                                # below sets an attribute nothing reads.
                                cfg.multi_camera.search.total_recovery_timeout_s = timeout_val
                            else:
                                cfg.multi_camera.search.total_recovery_timeout = timeout_val
                            
                    if "reid" in payload:
                        reid_pl = payload["reid"]
                        if "match_threshold" in reid_pl:
                            thresh_val = float(reid_pl["match_threshold"])
                            if not math.isfinite(thresh_val) or not (0.0 <= thresh_val <= 1.0):
                                raise ValueError("match_threshold must be between 0.0 and 1.0")
                            cfg.reid.match_threshold = thresh_val
                            
                    if "tracking" in payload:
                        track_pl = payload["tracking"]
                        if "track_buffer" in track_pl:
                            buf_val = int(track_pl["track_buffer"])
                            if not (1 <= buf_val <= 1000):
                                raise ValueError("track_buffer must be between 1 and 1000")
                            cfg.tracking.track_buffer = buf_val
                            
                    # Save to default.yaml
                    cfg.save("configs/default.yaml")
                    if hasattr(self.runtime_pipeline, "apply_config_update"):
                        self.runtime_pipeline.apply_config_update(cfg)
                    self._audit(AuditEventType.CONFIG_CHANGE, "Advanced settings updated")
                    self._send_json({"success": True, "message": "Settings updated"})
                except Exception as e:
                    import logging
                    logging.getLogger(__name__).exception(f"[SETTINGS] Failed to update settings: {e}")
                    self._send_json({"success": False, "error": str(e)}, status=HTTPStatus.BAD_REQUEST)
            else:
                self._send_json({"success": False, "error": "Pipeline not running"}, status=HTTPStatus.SERVICE_UNAVAILABLE)
            return

        elif path == "/api/undo":
            if self.runtime_pipeline is not None:
                res = self.runtime_pipeline.undo_last_action()
                if res:
                    self._audit(AuditEventType.UNDO, "Reverted last target action")
                    self._send_json({"success": True, "action": res})
                else:
                    self._send_json({"success": False, "error": "Nothing to undo"}, status=HTTPStatus.BAD_REQUEST)
            else:
                self._send_json({"success": False, "error": "Pipeline not active"}, status=HTTPStatus.BAD_REQUEST)
            return
            
        elif path == "/api/redo":
            if self.runtime_pipeline is not None:
                res = self.runtime_pipeline.redo_last_action()
                if res:
                    self._send_json({"success": True, "action": res})
                else:
                    self._send_json({"success": False, "error": "Nothing to redo"}, status=HTTPStatus.BAD_REQUEST)
            else:
                self._send_json({"success": False, "error": "Pipeline not active"}, status=HTTPStatus.BAD_REQUEST)
            return

        elif path == "/api/cases":
            if self.case_manager:
                try:
                    raw_case_id = payload.get("case_id")
                    if not raw_case_id:
                        self._send_json({"success": False, "error": "case_id required"}, status=HTTPStatus.BAD_REQUEST)
                        return
                    case_id = validate_case_id(str(raw_case_id))
                    case = self.case_manager.create_case(
                        case_id=case_id,
                        mode=payload.get("mode", "live"),
                        operator=payload.get("operator", ""),
                        notes=payload.get("notes", "")
                    )
                    self._send_json({"success": True, "case": case.to_dict()})
                except Exception as e:
                    self._send_json({"success": False, "error": str(e)}, status=HTTPStatus.BAD_REQUEST)
            return

        elif path.startswith("/api/cases/") and path.endswith("/open"):
            parts = path.strip("/").split("/")
            if len(parts) != 4:
                self._send_json({"success": False, "error": "Invalid case path"}, status=HTTPStatus.BAD_REQUEST)
                return
            if self.case_manager:
                raw_case_id = urllib.parse.unquote(parts[2])
                try:
                    case_id = validate_case_id(raw_case_id)
                    # Switch cases
                    case = self.case_manager.open_case(case_id)
                    case_dir = self.case_manager.get_active_case_dir()
                    
                    # Update active paths
                    if self.annotation_store:
                        if not self.default_annotation_db_path:
                            type(self).default_annotation_db_path = getattr(self.annotation_store, "db_path", "case_db.sqlite")
                        self.annotation_store.set_db_path(str(case_dir / "annotations.db"))

                    if self.runtime_pipeline and getattr(self.runtime_pipeline, "identity_manager", None):
                        im = self.runtime_pipeline.identity_manager
                        if self.default_identity_db_path is None:
                            type(self).default_identity_db_path = (
                                getattr(im, "db_path", None)
                                or getattr(getattr(getattr(self.runtime_pipeline, "config", None), "storage", None), "db_path", None)
                            )
                        if hasattr(im, "set_db_path"):
                            im.set_db_path(str(case_dir / "gallery" / "entries.db"))
                            
                    self._send_json({"success": True, "case": case.to_dict()})
                except Exception as e:
                    self._send_json({"success": False, "error": str(e)}, status=HTTPStatus.BAD_REQUEST)
            return


        elif path == "/api/playback/play":
            if self.runtime_pipeline is not None and getattr(self.runtime_pipeline, 'playback_controller', None):
                self.runtime_pipeline.playback_controller.play()
                self._send_json({"success": True, "is_playing": True})
            else:
                self._send_json({"success": False, "error": "Playback controller not found"}, status=HTTPStatus.BAD_REQUEST)
            return

        elif path == "/api/playback/pause":
            if self.runtime_pipeline is not None and getattr(self.runtime_pipeline, 'playback_controller', None):
                self.runtime_pipeline.playback_controller.pause()
                self._send_json({"success": True, "is_playing": False})
            else:
                self._send_json({"success": False, "error": "Playback controller not found"}, status=HTTPStatus.BAD_REQUEST)
            return

        elif path == "/api/playback/toggle":
            if self.runtime_pipeline is not None and getattr(self.runtime_pipeline, 'playback_controller', None):
                pc = self.runtime_pipeline.playback_controller
                pc.toggle_play_pause()
                self._send_json({"success": True, "is_playing": pc.is_playing})
            else:
                self._send_json({"success": False, "error": "Playback controller not found"}, status=HTTPStatus.BAD_REQUEST)
            return

        elif path == "/api/playback/speed":
            try:
                speed = float(payload.get("speed", 1.0))
            except (ValueError, TypeError):
                self._send_json({"success": False, "error": "Invalid speed value"}, status=HTTPStatus.BAD_REQUEST)
                return
            if self.runtime_pipeline is not None and getattr(self.runtime_pipeline, 'playback_controller', None):
                pc = self.runtime_pipeline.playback_controller
                pc.set_speed(speed)
                self._send_json({"success": True, "speed": pc.playback_speed})
            else:
                self._send_json({"success": False, "error": "Playback controller not found"}, status=HTTPStatus.BAD_REQUEST)
            return

        elif path == "/api/playback/seek":
            if self.runtime_pipeline is not None and getattr(self.runtime_pipeline, 'playback_controller', None):
                pc = self.runtime_pipeline.playback_controller
                try:
                    if "time_ms" in payload:
                        time_ms = float(payload["time_ms"])
                    elif "ratio" in payload:
                        time_ms = float(payload["ratio"]) * pc.max_duration_ms
                    else:
                        time_ms = 0.0
                except (ValueError, TypeError):
                    self._send_json({"success": False, "error": "Invalid seek position"}, status=HTTPStatus.BAD_REQUEST)
                    return
                seek_fn = getattr(self.runtime_pipeline, "seek_playback", None)
                if callable(seek_fn):
                    actual_ms = seek_fn(time_ms)
                else:
                    pc.seek(time_ms)
                    actual_ms = pc.current_time_ms
                self._send_json({"success": True, "current_time_ms": actual_ms})
            else:
                self._send_json({"success": False, "error": "Playback controller not found"}, status=HTTPStatus.BAD_REQUEST)
            return

        elif path == "/api/playback/fast-scan/start":
            try:
                data = payload
                skip_zones = data.get("skip_zones", [])
                if self.runtime_pipeline is not None and getattr(self.runtime_pipeline, 'playback_controller', None):
                    self.runtime_pipeline.playback_controller.start_fast_scan(skip_zones)
                    self._send_json({"success": True})
                else:
                    self._send_json({"success": False, "error": "Playback controller not found"}, status=HTTPStatus.BAD_REQUEST)
            except Exception as e:
                logger.exception(f"[PLAYBACK] Fast scan start failed: {e}")
                self._send_json({"success": False, "error": "Failed to start fast scan"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        elif path == "/api/playback/fast-scan/pause":
            if self.runtime_pipeline is not None and getattr(self.runtime_pipeline, 'playback_controller', None):
                self.runtime_pipeline.playback_controller.mode = "playback"
                self.runtime_pipeline.playback_controller.pause()
                self._send_json({"success": True})
            else:
                self._send_json({"success": False, "error": "Playback controller not found"}, status=HTTPStatus.BAD_REQUEST)
            return

        elif path == "/api/playback/stats":
            if self.runtime_pipeline is not None and getattr(self.runtime_pipeline, 'playback_controller', None):
                pc = self.runtime_pipeline.playback_controller
                stats = dict(pc.stats)
                stats["current_time_ms"] = pc.current_time_ms
                stats["max_duration_ms"] = pc.max_duration_ms
                stats["is_playing"] = pc.is_playing
                stats["speed"] = pc.playback_speed
                self._send_json({"success": True, "stats": stats, "mode": pc.mode})
            else:
                self._send_json({"success": False, "error": "Playback controller not found"}, status=HTTPStatus.BAD_REQUEST)
            return

        elif path.startswith("/api/cases/") and path.endswith("/export"):
            parts = path.strip("/").split("/")
            if len(parts) != 4:
                self._send_json({"success": False, "error": "Invalid case export path"}, status=HTTPStatus.BAD_REQUEST)
                return
            raw_case_id = urllib.parse.unquote(parts[2])
            try:
                case_id = validate_case_id(raw_case_id)
            except ValueError as e:
                self._send_json({"success": False, "error": str(e)}, status=HTTPStatus.BAD_REQUEST)
                return
            if self.case_manager:
                cm = self.case_manager
                include_video = bool(payload.get("include_video", True))
                include_target_path = bool(payload.get("include_target_path", True))
                include_topology_map = bool(payload.get("include_topology_map", True))
                include_gallery_audit = bool(payload.get("include_gallery_audit", True))
                if not any((include_video, include_target_path, include_topology_map, include_gallery_audit)):
                    self._send_json({"success": False, "error": "Select at least one evidence item to export."}, status=HTTPStatus.BAD_REQUEST)
                    return
                extra_files: Dict[str, bytes] = {}
                try:
                    tp_png = self._decode_png_b64(payload.get("target_path_png_b64")) if include_target_path else None
                    tm_png = self._decode_png_b64(payload.get("topology_map_png_b64")) if include_topology_map else None
                    if tp_png is not None:
                        extra_files["target_path.png"] = tp_png
                    if tm_png is not None:
                        extra_files["topology_map.png"] = tm_png
                except ValueError as e:
                    self._send_json({"success": False, "error": str(e)}, status=HTTPStatus.BAD_REQUEST)
                    return
                try:
                    case = cm.open_case(case_id)  # just to get the metadata
                    self.export_status[case_id] = {"status": "running"}
                    
                    def run_export():
                        try:
                            case_dir = resolve_safe_case_dir(cm.cases_dir, case_id)
                            
                            # 1. Save route.json
                            if hasattr(self, 'runtime_pipeline') and self.runtime_pipeline and self.runtime_pipeline.route_recorder:
                                self.runtime_pipeline.route_recorder.save_json(str(case_dir / "route.json"))
                                
                                # 2. Stitch journey video
                                from src.playback.journey_stitcher import JourneyStitcher
                                video_sources = {}
                                for cid, node in self.runtime_pipeline._nodes.items():
                                    if node.config.source_type in ("video", "video_file"):
                                        video_sources[cid] = node.config.source
                                
                                events = self.runtime_pipeline.route_recorder.get_events()
                                out_path = str(case_dir / f"journey_{case_id}.mp4")
                                stitched = False

                                final_ts = None
                                if getattr(self.runtime_pipeline, 'playback_controller', None):
                                    final_ts = self.runtime_pipeline.playback_controller.current_time_ms

                                if video_sources and events:
                                    stitcher = JourneyStitcher(video_sources, output_path=out_path)
                                    stitched = stitcher.stitch_journey(events, final_time_ms=final_ts)

                                # If stitcher produced no output (e.g. webcams/live feeds), fall back to forensic clip recorder
                                if not stitched and hasattr(self.runtime_pipeline, 'forensic_recorder') and self.runtime_pipeline.forensic_recorder.is_recording:
                                    try:
                                        self.runtime_pipeline.export_forensic_clip(out_path)
                                    except Exception as ex:
                                        logger.warning(f"Forensic clip fallback export failed: {ex}")
                                
                                # 3. Generate Report
                                from src.playback.report import RouteReporter
                                reporter = RouteReporter(output_path=str(case_dir / "report.txt"))
                                reporter.generate_report(events)
                            
                            # 4. Export (selective checkboxes supported)
                            exporter = EvidenceExporter(cm.cases_dir, "exports")
                            zip_path = exporter.export(
                                case,
                                include_video=include_video,
                                include_target_path=include_target_path,
                                include_topology_map=include_topology_map,
                                include_gallery_audit=include_gallery_audit,
                                extra_files=extra_files or None,
                            )
                            self.export_status[case_id] = {"status": "completed", "zip_path": zip_path}
                        except Exception as e:
                            logger.error(f"Export failed: {e}")
                            self.export_status[case_id] = {"status": "error", "error": str(e)}
                            
                    threading.Thread(target=run_export, daemon=True).start()
                    self._send_json({"success": True, "status": "running"})
                except Exception as e:
                    self._send_json({"success": False, "error": str(e)}, status=HTTPStatus.BAD_REQUEST)
            return

        elif path.startswith("/api/cases/") and path.endswith("/close"):
            if self.case_manager:
                self.case_manager.close_case()
                if self.annotation_store:
                    self.annotation_store.set_db_path(self.default_annotation_db_path)
                if self.runtime_pipeline and getattr(self.runtime_pipeline, "identity_manager", None):
                    im = self.runtime_pipeline.identity_manager
                    default_id_db = (
                        self.default_identity_db_path
                        or getattr(getattr(getattr(self.runtime_pipeline, "config", None), "storage", None), "db_path", None)
                    )
                    if default_id_db and hasattr(im, "set_db_path"):
                        im.set_db_path(str(default_id_db))
                self._send_json({"success": True})
            return

        elif path == "/api/annotations":
            if self.annotation_store:
                try:
                    anno = Annotation(
                        annotation_id=str(uuid.uuid4()),
                        timestamp_ms=float(payload.get("timestamp_ms", 0.0)),
                        camera_id=payload.get("camera_id", ""),
                        text=payload.get("text", ""),
                        created_at=datetime.now(timezone.utc).isoformat(),
                        bbox=tuple(payload.get("bbox")) if payload.get("bbox") else None,
                        annotation_type=payload.get("annotation_type", "note")
                    )
                    self.annotation_store.add(anno)
                    self._send_json({"success": True, "annotation_id": anno.annotation_id})
                except Exception as e:
                    self._send_json({"success": False, "error": str(e)}, status=HTTPStatus.BAD_REQUEST)
            else:
                self._send_json({"success": False}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        elif path.startswith("/api/annotations/") and self.command == "PUT":
            # Note: Do PUT logic in do_PUT typically, but if routing from POST or handling via PUT
            pass

        elif path == "/api/target/select":
            cam_id = payload.get("camera_id")
            track_id = payload.get("track_id")
            x = payload.get("x")
            y = payload.get("y")
            start_new = payload.get("start_new", False)
            logger.info(f"[TARGET] [POST /api/target/select] Target selection on camera '{cam_id}' (track_id={track_id}, x={x}, y={y}, start_new={start_new})")

            if self.runtime_pipeline is not None and cam_id:
                self.runtime_pipeline.set_active_camera(cam_id)
                selected_id = None
                
                is_active = self.runtime_pipeline.target_manager.is_active()
                t_state = getattr(getattr(self.runtime_pipeline.target_manager, "target", None), "state", None)
                from src.core.types import TargetState as _TS
                can_correct = is_active and t_state not in (_TS.UNSELECTED, _TS.REJECTED, _TS.LOST_PERMANENTLY)
                is_correction = can_correct and not start_new
                
                try:
                    if track_id is not None:
                        tid = int(track_id)
                        if is_correction:
                            ok = self.runtime_pipeline.correct_target_by_id(cam_id, tid)
                        else:
                            ok = self.runtime_pipeline.select_target_by_id(cam_id, tid)
                        selected_id = tid if ok else None
                    elif (x is not None and y is not None) or ("norm_x" in payload and "norm_y" in payload):
                        norm_x = payload.get("norm_x")
                        norm_y = payload.get("norm_y")
                        norm_x = float(norm_x) if norm_x is not None else None
                        norm_y = float(norm_y) if norm_y is not None else None
                        px_x = float(x) if x is not None else 0.0
                        px_y = float(y) if y is not None else 0.0
                        if is_correction:
                            selected_id = self.runtime_pipeline.correct_target_on_camera(cam_id, px_x, px_y, norm_x=norm_x, norm_y=norm_y)
                        else:
                            selected_id = self.runtime_pipeline.select_target_on_camera(cam_id, px_x, px_y, norm_x=norm_x, norm_y=norm_y)
                except (ValueError, TypeError):
                    self._send_json({"success": False, "error": "Invalid target selection coordinates or track_id"}, status=HTTPStatus.BAD_REQUEST)
                    return

                logger.info(f"[TARGET] Target locked: ID={selected_id}, ActiveCam='{self.runtime_pipeline.active_camera_id}', Correction={is_correction}")
                if selected_id is not None:
                    if is_correction:
                        self._audit(AuditEventType.HUMAN_CORRECTION, f"Target corrected to ID={selected_id} on {cam_id}")
                    else:
                        self._audit(AuditEventType.TARGET_SELECTED, f"Target selected: ID={selected_id} on {cam_id}")
                self._send_json({
                    "success": True,
                    "target_locked": (selected_id is not None),
                    "selected_id": selected_id,
                    "camera_id": cam_id,
                    "active_camera": self.runtime_pipeline.active_camera_id,
                })
            else:
                self._send_json({"success": False, "error": "Runtime pipeline not active or missing camera_id"}, status=HTTPStatus.BAD_REQUEST)
            return

        elif path == "/api/target/add_sample":
            logger.info(f"[TARGET] [POST /api/target/add_sample] Manual sample capture requested from {self.address_string()}")
            if self.runtime_pipeline is not None:
                cam_id = payload.get("camera_id")
                ok = self.runtime_pipeline.add_manual_target_sample(cam_id)
                if ok:
                    self._audit(AuditEventType.GALLERY_ADD, f"Manual sample captured from {cam_id}")
                logger.info(f"[TARGET] Manual sample captured on '{cam_id}' -> success={ok}, gallery size={self.runtime_pipeline.gallery.size}")
                self._send_json({
                    "success": ok,
                    "size": self.runtime_pipeline.gallery.size,
                    "manual_count": self.runtime_pipeline.gallery.manual_count,
                    "auto_count": self.runtime_pipeline.gallery.auto_count,
                })
            else:
                self._send_json({"success": False, "error": "Runtime pipeline not active"}, status=HTTPStatus.BAD_REQUEST)
            return

        elif path == "/api/target/clear":
            logger.info(f"[TARGET] [POST /api/target/clear] Target clear requested from {self.address_string()}")
            if self.runtime_pipeline is not None:
                self.runtime_pipeline.clear_target()
                self._audit(AuditEventType.GALLERY_CLEAR, "Target and gallery cleared")
            self._send_json({"success": True, "message": "Target cleared"})
            return

        elif path == "/api/handoff/confirm":
            if self.runtime_pipeline is not None:
                self.runtime_pipeline.accept_handoff()
                self._audit(AuditEventType.HANDOFF_ACCEPTED, "Operator confirmed uncertain handoff")
                self._send_json({"success": True})
            else:
                self._send_json({"success": False}, status=HTTPStatus.BAD_REQUEST)
            return

        elif path == "/api/handoff/reject":
            if self.runtime_pipeline is not None:
                self.runtime_pipeline.reject_handoff()
                self._audit(AuditEventType.HANDOFF_REJECTED, "Operator rejected uncertain handoff")
                self._send_json({"success": True})
            else:
                self._send_json({"success": False}, status=HTTPStatus.BAD_REQUEST)
            return

        elif path == "/api/target/gallery/delete":
            entry_id = payload.get("entry_id")
            logger.info(f"[TARGET] [POST /api/target/gallery/delete] Deleting gallery entry '{entry_id}'")
            if self.runtime_pipeline is not None:
                if entry_id:
                    ok = self.runtime_pipeline.gallery.remove_entry(entry_id)
                    if ok:
                        self._audit(AuditEventType.GALLERY_REMOVE, f"Gallery entry deleted: {entry_id}")
                    self._send_json({
                        "success": ok,
                        "size": self.runtime_pipeline.gallery.size,
                        "manual_count": self.runtime_pipeline.gallery.manual_count,
                        "auto_count": self.runtime_pipeline.gallery.auto_count,
                    })
                else:
                    self._send_json({"success": False, "error": "Missing entry_id"}, status=HTTPStatus.BAD_REQUEST)
            else:
                self._send_json({"success": False, "error": "Runtime pipeline not active"}, status=HTTPStatus.BAD_REQUEST)
            return
        elif path == "/api/cameras/load_directory":
            dir_path = payload.get("directory") or payload.get("path")
            try:
                transit_s = float(payload.get("transit_time_s", 5.0))
            except (ValueError, TypeError):
                self._send_json({"success": False, "error": "Invalid transit_time_s value"}, status=HTTPStatus.BAD_REQUEST)
                return
            if not math.isfinite(transit_s) or transit_s < 0.0:
                self._send_json({"success": False, "error": "transit_time_s must be non-negative"}, status=HTTPStatus.BAD_REQUEST)
                return
            if not dir_path or not isinstance(dir_path, str):
                self._send_json({"success": False, "error": "Missing 'directory' parameter in payload"}, status=HTTPStatus.BAD_REQUEST)
                return
            safe_dir = self._resolve_confined_path(dir_path, self._get_allowed_media_roots())
            if safe_dir is None:
                logger.warning(f"[SECURITY] Blocked video directory outside allowed media roots: {dir_path}")
                self._send_json(
                    {
                        "success": False,
                        "error": "Directory path is outside allowed media roots (set ARGUS_ALLOWED_MEDIA_ROOTS to authorize external folders)",
                    },
                    status=HTTPStatus.FORBIDDEN,
                )
                return
            try:
                new_graph = auto_load_video_directory(safe_dir, default_transit_time_s=transit_s)
                with self.graph_lock:
                    new_graph.save(self.graph_file)
                if self.runtime_pipeline is not None:
                    self.runtime_pipeline.clear_target()
                    self.runtime_pipeline.update_graph(new_graph)
                    if getattr(self.runtime_pipeline, "playback_controller", None) is not None:
                        self.runtime_pipeline.playback_controller.play()
                    cams = sorted(list(new_graph.all_camera_ids()))
                    if cams:
                        self.runtime_pipeline.set_active_camera(cams[0])
                all_cams = sorted(list(new_graph.all_camera_ids()))
                self._audit(AuditEventType.CONFIG_CHANGE, f"Loaded video directory: {safe_dir} ({len(all_cams)} cameras)")
                logger.info(f"[SERVER] Auto-loaded video directory '{safe_dir}' with {len(all_cams)} cameras: {all_cams}")
                self._send_json({
                    "success": True,
                    "message": f"Successfully loaded {len(all_cams)} camera video(s)",
                    "count": len(all_cams),
                    "cameras": all_cams,
                    "active_camera": self.runtime_pipeline.active_camera_id if self.runtime_pipeline else (all_cams[0] if all_cams else None),
                })
            except (FileNotFoundError, ValueError) as e:
                logger.warning(f"[SERVER] Invalid video directory '{safe_dir}': {e}")
                self._send_json({"success": False, "error": str(e)}, status=HTTPStatus.BAD_REQUEST)
            except Exception as e:
                logger.exception(f"[SERVER] Error loading video directory '{safe_dir}': {e}")
                self._send_json({"success": False, "error": "Failed to load video directory"}, status=HTTPStatus.BAD_REQUEST)
            return

        elif path == "/api/cameras/apply_discovered":
            raw_cams = payload.get("cameras")
            if not raw_cams:
                raw_cams = probe_local_webcams(pipeline=self.runtime_pipeline)
            if not raw_cams or not isinstance(raw_cams, list):
                self._send_json({"success": False, "error": "No cameras discovered to apply"}, status=HTTPStatus.BAD_REQUEST)
                return

            try:
                new_graph = CameraGraph()
                added_cams = []
                media_roots = self._get_allowed_media_roots()
                for idx, c in enumerate(raw_cams):
                    if not isinstance(c, dict):
                        self._send_json({"success": False, "error": "Invalid camera entry"}, status=HTTPStatus.BAD_REQUEST)
                        return
                    raw_src = c.get("source", idx)
                    try:
                        src_val: Any = int(raw_src)
                    except (ValueError, TypeError):
                        src_val = str(raw_src).strip()
                        if "://" in src_val:
                            if not _is_safe_network_stream_url(src_val):
                                self._send_json({"success": False, "error": "Disallowed stream URL scheme or host"}, status=HTTPStatus.BAD_REQUEST)
                                return
                        elif src_val.lower() != "synthetic":
                            safe_src = self._resolve_confined_path(src_val, media_roots)
                            if safe_src is None:
                                self._send_json({"success": False, "error": "Camera media path outside allowed roots"}, status=HTTPStatus.FORBIDDEN)
                                return
                            src_val = str(safe_src)

                    clean_name = str(c.get("name", f"Camera {idx}")).replace(" (Active)", "").replace(" (In Use)", "").replace(" (Offline / In Use)", "").strip()
                    cid = f"cam_{idx}"
                    node_cfg = CameraNodeConfig(
                        camera_id=cid,
                        name=clean_name,
                        source=src_val,
                        source_type=SourceType.WEBCAM if isinstance(src_val, int) else SourceType.RTSP,
                        enabled=True,
                        position_x=220.0 + (idx * 260.0),
                        position_y=160.0,
                    )
                    new_graph.add_node(node_cfg)
                    added_cams.append(cid)

                # Connect all added cameras bidirectionally
                if len(added_cams) >= 2:
                    for i in range(len(added_cams)):
                        for j in range(i + 1, len(added_cams)):
                            new_graph.add_edge(CameraEdgeConfig(
                                source_camera_id=added_cams[i],
                                target_camera_id=added_cams[j],
                                direction=EdgeDirection.BIDIRECTIONAL,
                            ))

                with self.graph_lock:
                    new_graph.save(self.graph_file)

                if self.runtime_pipeline is not None:
                    self.runtime_pipeline.clear_target()
                    self.runtime_pipeline.update_graph(new_graph)
                    if added_cams:
                        self.runtime_pipeline.set_active_camera(added_cams[0])

                self._audit(AuditEventType.CONFIG_CHANGE, f"Applied {len(added_cams)} discovered hardware cameras to live topology")
                logger.info(f"[SERVER] Applied {len(added_cams)} discovered cameras to live topology: {added_cams}")
                self._send_json({
                    "success": True,
                    "applied": len(added_cams),
                    "cameras": added_cams,
                    "active_camera": added_cams[0] if added_cams else None
                })
            except Exception as e:
                logger.exception(f"[SERVER] Failed to apply discovered cameras: {e}")
                self._send_json({"success": False, "error": "Failed to apply discovered cameras"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        elif path == "/api/system/switch_source":
            if self.runtime_pipeline is None:
                self._send_json({"success": False, "error": "Runtime pipeline not active"}, status=HTTPStatus.BAD_REQUEST)
                return
            
            mode = payload.get("mode", "live")
            cam_id = payload.get("camera_id", "cam_0")
            
            source_val: Any = 0
            source_type = "webcam"
            safe_local_media: Optional[Path] = None
            is_network_url = False
            
            if mode == "video":
                raw_path = payload.get("source")
                file_path = str(raw_path).strip().strip('"').strip("'") if raw_path is not None else ""
                if not file_path or _contains_control_or_crlf(file_path):
                    self._send_json({"success": False, "error": "No valid file path provided"}, status=HTTPStatus.BAD_REQUEST)
                    return
                if "://" in file_path:
                    if not _is_safe_network_stream_url(file_path):
                        self._send_json({"success": False, "error": "Disallowed stream URL scheme or host"}, status=HTTPStatus.BAD_REQUEST)
                        return
                    is_network_url = True
                    source_val = file_path
                    source_type = "rtsp"
                else:
                    safe_local_media = self._resolve_confined_path(file_path, self._get_allowed_media_roots())
                    if safe_local_media is None:
                        logger.warning(f"[SECURITY] Blocked switch_source path outside allowed media roots: {file_path}")
                        self._send_json(
                            {
                                "success": False,
                                "error": "Media path is outside allowed media roots (set ARGUS_ALLOWED_MEDIA_ROOTS to authorize external folders)",
                            },
                            status=HTTPStatus.FORBIDDEN,
                        )
                        return
                    source_val = str(safe_local_media)
                    source_type = "video_file"

            try:
                if mode == "video" and not is_network_url and safe_local_media is not None and safe_local_media.is_dir():
                    new_graph = auto_load_video_directory(safe_local_media)
                    with self.graph_lock:
                        new_graph.save(self.graph_file)
                    self.runtime_pipeline.clear_target()
                    self.runtime_pipeline.update_graph(new_graph)
                    if getattr(self.runtime_pipeline, "playback_controller", None) is not None:
                        self.runtime_pipeline.playback_controller.play()
                    all_cams = sorted(list(new_graph.all_camera_ids()))
                    if all_cams:
                        self.runtime_pipeline.set_active_camera(all_cams[0])
                    logger.info(f"[SERVER] Switched system to video directory {safe_local_media} ({len(all_cams)} cameras)")
                    self._send_json({"success": True, "mode": mode, "updated": all_cams, "count": len(all_cams)})
                    return

                if mode == "live":
                    # Check if graph currently has video file cameras that should be replaced with live webcams
                    with self.graph_lock:
                        curr_graph = CameraGraph.load(self.graph_file) if self.graph_file.is_file() else None
                    has_video_nodes = False
                    if curr_graph:
                        for cid in curr_graph.all_camera_ids():
                            n = curr_graph.get_node(cid)
                            if n and (n.source_type == SourceType.VIDEO_FILE or str(n.source).lower().endswith(('.mp4', '.avi', '.mkv'))):
                                has_video_nodes = True
                                break
                    if has_video_nodes:
                        # Cleanly purge video files and reinstate live hardware webcams
                        probed = probe_local_webcams(pipeline=self.runtime_pipeline)
                        if not probed:
                            self._send_json(
                                {"success": False, "error": "No live hardware webcams detected while switching from recorded playback."},
                                status=HTTPStatus.BAD_REQUEST,
                            )
                            return

                        new_graph = CameraGraph()
                        for idx, c in enumerate(probed):
                            cid = f"cam_{idx}"
                            clean_name = str(c.get("name", f"Webcam {idx}")).replace(" (Active)", "").replace(" (In Use)", "").strip()
                            new_graph.add_node(CameraNodeConfig(
                                camera_id=cid,
                                name=clean_name,
                                source=int(c.get("source", idx)),
                                source_type=SourceType.WEBCAM,
                                enabled=True,
                                position_x=220.0 + (idx * 260.0),
                                position_y=160.0,
                            ))
                        if new_graph.node_count() >= 2:
                            ids = list(new_graph.all_camera_ids())
                            for i in range(len(ids)):
                                for j in range(i + 1, len(ids)):
                                    new_graph.add_edge(CameraEdgeConfig(
                                        source_camera_id=ids[i],
                                        target_camera_id=ids[j],
                                        direction=EdgeDirection.BIDIRECTIONAL,
                                    ))
                        with self.graph_lock:
                            new_graph.save(self.graph_file)
                        self.runtime_pipeline.clear_target()
                        self.runtime_pipeline.update_graph(new_graph)
                        all_cams = list(new_graph.all_camera_ids())
                        if all_cams:
                            self.runtime_pipeline.set_active_camera(all_cams[0])
                        self._send_json({"success": True, "mode": "live", "updated": all_cams})
                        return

                with self.graph_lock:
                    if not self.graph_file.is_file():
                        self._send_json({"success": False, "error": "No graph file found"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                        return

                    graph_dict = CameraGraph.load(self.graph_file).to_dict()
                    updated_cameras = []
                    cameras_list = graph_dict.get("cameras", [])

                    for cam in cameras_list:
                        if cam.get("camera_id") == cam_id:
                            cam["source"] = source_val
                            cam["source_type"] = source_type
                            updated_cameras.append(cam_id)
                            break

                    if not updated_cameras and cameras_list:
                        cameras_list[0]["source"] = source_val
                        cameras_list[0]["source_type"] = source_type
                        updated_cameras.append(cameras_list[0].get("camera_id", cam_id))

                    if not updated_cameras:
                        self._send_json({"success": False, "error": f"Camera '{cam_id}' not found in graph"}, status=HTTPStatus.BAD_REQUEST)
                        return

                    new_graph = CameraGraph.from_dict(graph_dict)
                    new_graph.save(self.graph_file)
                    self.runtime_pipeline.clear_target()
                    self.runtime_pipeline.update_graph(new_graph)
                    if mode == "video" and getattr(self.runtime_pipeline, "playback_controller", None) is not None:
                        self.runtime_pipeline.playback_controller.play()

                    logger.info(f"[SERVER] Switched sources for {updated_cameras} to {mode}")
                    self._send_json({"success": True, "mode": mode, "updated": updated_cameras})
                    
            except Exception as e:
                logger.exception(f"[SERVER] Failed to switch source: {e}")
                self._send_json({"success": False, "error": "Failed to switch source"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        elif path == "/api/audit/clear":
            if hasattr(self, 'audit_logger') and self.audit_logger:
                self.audit_logger.clear()
                self._send_json({"success": True, "message": "Audit trail cleared."})
            else:
                self._send_json({"success": False, "error": "Audit logger not available"}, status=HTTPStatus.BAD_REQUEST)
            return

        elif path == "/api/system/quit":
            logger.info(f"[SERVER] Safe shutdown requested via /api/system/quit endpoint from {self.address_string()}")
            _SHUTDOWN_EVENT.set()
            try:
                self._send_json({"success": True, "message": "Argus Surveillance shutting down cleanly."})
            except Exception:
                pass

            def _instant_shutdown():
                time.sleep(0.08)
                if self.runtime_pipeline is not None:
                    try:
                        self.runtime_pipeline.stop()
                    except Exception as e:
                        logger.warning(f"Error stopping pipeline: {e}")
                if self.server is not None:
                    try:
                        self.server.shutdown()
                    except Exception:
                        pass
                    try:
                        self.server.server_close()
                    except Exception:
                        pass
                logger.info("[SERVER] All pipeline workers and camera handles released. Process exiting cleanly.")
                time.sleep(0.05)
                if "PYTEST_CURRENT_TEST" not in os.environ:
                    os._exit(0)

            # Hard watchdog timer to guarantee process never stays alive in background
            def _watchdog():
                time.sleep(3.0)
                if "PYTEST_CURRENT_TEST" not in os.environ:
                    logger.warning("[SERVER] Watchdog timeout reached during shutdown. Forcing exit.")
                    os._exit(0)

            threading.Thread(target=_instant_shutdown, daemon=True, name="shutdown_thread").start()
            threading.Thread(target=_watchdog, daemon=True, name="shutdown_watchdog").start()
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Endpoint not found")

    def _capture_preview_jpeg(self, source_param: str, source_type: str) -> Optional[bytes]:
        """Capture a single test frame as JPEG, reusing pipeline frame if available."""
        if source_type == "synthetic" or source_param == "synthetic":
            if cv2 is not None and np is not None:
                img = np.zeros((360, 640, 3), dtype=np.uint8)
                img[:] = (20, 24, 36)
                cv2.putText(img, "SYNTHETIC TEST CAMERA", (180, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 240, 255), 2, cv2.LINE_AA)
                cv2.rectangle(img, (220, 190), (420, 320), (0, 255, 128), 2)
                cv2.putText(img, "Target Simulator Active", (230, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
                return buf.tobytes()

        # Reuse existing pipeline capture if source is already managed by pipeline
        if self.runtime_pipeline is not None:
            for cid, node in getattr(self.runtime_pipeline, "_nodes", {}).items():
                if str(node.config.source) == source_param or cid == source_param:
                    jpeg = self.runtime_pipeline.get_camera_frame_jpeg(cid)
                    if jpeg:
                        return jpeg

        if cv2 is None:
            return None

        src_str = str(source_param).strip()
        if "://" in src_str and not _is_safe_network_stream_url(src_str):
            logger.warning(f"[SECURITY] Blocked unsafe preview stream URL: {src_str}")
            return None

        is_url = src_str.lower().startswith(("http://", "https://", "rtsp://"))
        if is_url:
            if not _is_safe_network_stream_url(src_str):
                return None
            src = src_str
        elif source_type == "rtsp":
            return None
        elif source_type == "webcam" or src_str.isdigit():
            try:
                src = int(src_str)
            except (ValueError, TypeError):
                return None
        else:
            safe_preview = self._resolve_confined_path(src_str, self._get_allowed_media_roots())
            if safe_preview is None:
                logger.warning(f"[SECURITY] Blocked preview local path outside allowed media roots: {src_str}")
                return None
            src = str(safe_preview)

        # If it's a webcam integer index that is already in use by active pipeline, don't re-open it
        if isinstance(src, int) and self.runtime_pipeline is not None:
            for cid, node in getattr(self.runtime_pipeline, "_nodes", {}).items():
                try:
                    if int(node.config.source) == src:
                        return self.runtime_pipeline.get_camera_frame_jpeg(cid)
                except (ValueError, TypeError):
                    pass

        cap = None
        try:
            if isinstance(src, int) and sys.platform.startswith("win"):
                cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
                if not cap or not cap.isOpened():
                    if cap:
                        cap.release()
                    cap = cv2.VideoCapture(src, cv2.CAP_MSMF)
                if not cap or not cap.isOpened():
                    if cap:
                        cap.release()
                    cap = cv2.VideoCapture(src)
            else:
                cap = cv2.VideoCapture(src)
                # Auto-detect IP Webcam endpoint for HTTP/HTTPS roots
                if (not cap or not cap.isOpened()) and isinstance(src, str) and src.lower().startswith(("http://", "https://")):
                    try:
                        parsed = urllib.parse.urlparse(src)
                        if parsed.path in ("", "/"):
                            candidate = src.rstrip("/") + "/video"
                            alt_cap = cv2.VideoCapture(candidate)
                            if alt_cap and alt_cap.isOpened():
                                if cap:
                                    cap.release()
                                cap = alt_cap
                                src = candidate
                            elif alt_cap:
                                alt_cap.release()
                    except Exception:
                        pass
            if hasattr(cv2, "CAP_PROP_OPEN_TIMEOUT_MSEC"):
                cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 2500)
            if hasattr(cv2, "CAP_PROP_READ_TIMEOUT_MSEC"):
                cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 2500)

            if not cap or not cap.isOpened():
                return None

            ret, frame = cap.read()
            cap.release()
            cap = None

            if not ret or frame is None:
                return None

            h, w = frame.shape[:2]
            if w > 640:
                scale = 640.0 / w
                frame = cv2.resize(frame, (640, int(h * scale)))

            ret, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if not ret:
                return None
            return buf.tobytes()
        except Exception:
            return None
        finally:
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass


class ArgusHTTPServer(ThreadingHTTPServer):
    """Threading HTTP server with graceful client disconnection handling and daemon threads."""
    daemon_threads = True

    def handle_error(self, request: Any, client_address: Any) -> None:
        exc_type, exc_val, _ = sys.exc_info()
        if exc_type in (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, TimeoutError, OSError):
            logger.debug(f"Client disconnected gracefully from {client_address}")
            return
        logger.debug(f"HTTP Server exception from {client_address}: {exc_val}")


def run_ui_server(
    port: int = 8765,
    graph_file: str = "configs/camera_graph.json",
    pipeline=None,
    block: bool = True,
    require_auth: bool = True,
    access_token: Optional[str] = None,
) -> ArgusHTTPServer:
    """Starts the Camera Mapping UI server with fail-closed session/token authentication."""
    MappingAPIHandler.graph_file = Path(graph_file)
    MappingAPIHandler.runtime_pipeline = pipeline
    MappingAPIHandler.annotation_store = AnnotationStore()
    MappingAPIHandler.default_annotation_db_path = MappingAPIHandler.annotation_store.db_path
    MappingAPIHandler.default_identity_db_path = (
        getattr(getattr(pipeline, "identity_manager", None), "db_path", None)
        or getattr(getattr(getattr(pipeline, "config", None), "storage", None), "db_path", None)
    )
    MappingAPIHandler.case_manager = CaseManager("cases")

    # Configure operator authentication token (env ARGUS_ADMIN_TOKEN or freshly generated 256-bit key)
    resolved_token = access_token or os.environ.get("ARGUS_ADMIN_TOKEN") or (secrets.token_urlsafe(32) if require_auth else None)
    MappingAPIHandler.auth_required = bool(require_auth)
    MappingAPIHandler.access_token = resolved_token

    # Reset transient sessions from any previous server instance
    with _AUTH_LOCK:
        _AUTH_SESSIONS.clear()
        _AUTH_FAILURES.clear()

    # Initialize global audit logger
    audit_db = Path("cases") / "audit.db"
    audit_db.parent.mkdir(parents=True, exist_ok=True)
    MappingAPIHandler.audit_logger = AuditLogger(audit_db)

    server = ArgusHTTPServer(("127.0.0.1", port), MappingAPIHandler)
    server.argus_access_token = resolved_token  # type: ignore[attr-defined]
    logger.info(f"Camera Mapping UI server running at http://127.0.0.1:{port}")
    if require_auth and resolved_token and "PYTEST_CURRENT_TEST" not in os.environ:
        print("=" * 68)
        print(" [ARGUS SECURITY] Operator Access Key (required to unlock UI/API):")
        print(f"   {resolved_token}")
        print("   Tip: Auto-launched browser signs in automatically via #token.")
        print("=" * 68)

    if block:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            logger.info("UI server stopping...")
        finally:
            try:
                server.server_close()
            except Exception:
                pass
            if "PYTEST_CURRENT_TEST" not in os.environ:
                time.sleep(0.1)
                os._exit(0)
    else:
        def _serve_loop():
            try:
                server.serve_forever()
            except Exception:
                pass

        t = threading.Thread(target=_serve_loop, daemon=True, name="ui_server_thread")
        t.start()

    return server
