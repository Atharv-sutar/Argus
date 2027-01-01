"""Unit tests for security hardening across HTTP server, storage, and model loading."""

from __future__ import annotations

from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from src.case.evidence_exporter import EvidenceExporter
from src.case.manager import CaseManager, validate_case_id
from src.core.multi_camera_types import CameraNodeConfig, SourceType
from src.forensic.clip_recorder import ForensicClipRecorder
from src.identity.manager import IdentityManager
from src.multi_camera.camera_graph import CameraGraph
from src.multi_camera.ui_server import (
    MappingAPIHandler,
    _AUTH_FAILURES,
    _AUTH_LOCK,
    _AUTH_SESSIONS,
)
from src.recording.retention_manager import RetentionManager
from src.recording.segment_index import SegmentIndex
from src.recording.segment_writer import SegmentWriter
from src.reid.backbones.osnet import (
    OSNET_SHA256,
    OSNET_URLS,
    _load_pretrained_weights,
    osnet_x0_25,
)


class _MockSocket:
    def __init__(self, data: bytes) -> None:
        self.data = data
        self.output = BytesIO()

    def makefile(self, mode: str, bufsize: int = -1):
        if "r" in mode:
            return BytesIO(self.data)
        return self.output

    def sendall(self, data: bytes) -> None:
        self.output.write(data)

    def send(self, data: bytes) -> int:
        self.output.write(data)
        return len(data)


def _dispatch_raw_http(
    raw_request: bytes,
    client_addr: tuple[str, int] = ("127.0.0.1", 50000),
) -> bytes:
    sock = _MockSocket(raw_request)
    MappingAPIHandler(sock, client_addr, None)
    return sock.output.getvalue()


def _http_request(
    method: str,
    target: str,
    headers: dict[str, str] | None = None,
    body: bytes = b"",
    client_addr: tuple[str, int] = ("127.0.0.1", 50000),
) -> bytes:
    hdrs = {"Host": "127.0.0.1"}
    if headers:
        hdrs.update(headers)
    if body and "Content-Length" not in hdrs:
        hdrs["Content-Length"] = str(len(body))
    lines = [f"{method} {target} HTTP/1.1"]
    for k, v in hdrs.items():
        lines.append(f"{k}: {v}")
    raw = ("\r\n".join(lines) + "\r\n\r\n").encode("utf-8") + body
    return _dispatch_raw_http(raw, client_addr=client_addr)


@pytest.fixture
def isolated_handler_state(tmp_path):
    saved = (
        MappingAPIHandler.graph_file,
        MappingAPIHandler.runtime_pipeline,
        MappingAPIHandler.annotation_store,
        MappingAPIHandler.default_annotation_db_path,
        MappingAPIHandler.default_identity_db_path,
        MappingAPIHandler.case_manager,
        getattr(MappingAPIHandler, "audit_logger", None),
        dict(MappingAPIHandler.export_status),
        MappingAPIHandler.auth_required,
        MappingAPIHandler.access_token,
    )
    MappingAPIHandler.graph_file = tmp_path / "camera_graph.json"
    MappingAPIHandler.runtime_pipeline = None
    MappingAPIHandler.annotation_store = None
    MappingAPIHandler.case_manager = CaseManager(str(tmp_path / "cases"))
    MappingAPIHandler.audit_logger = None
    MappingAPIHandler.export_status = {}
    MappingAPIHandler.auth_required = False
    MappingAPIHandler.access_token = None
    with _AUTH_LOCK:
        _AUTH_SESSIONS.clear()
        _AUTH_FAILURES.clear()
    try:
        yield tmp_path
    finally:
        with _AUTH_LOCK:
            _AUTH_SESSIONS.clear()
            _AUTH_FAILURES.clear()
        (
            MappingAPIHandler.graph_file,
            MappingAPIHandler.runtime_pipeline,
            MappingAPIHandler.annotation_store,
            MappingAPIHandler.default_annotation_db_path,
            MappingAPIHandler.default_identity_db_path,
            MappingAPIHandler.case_manager,
            MappingAPIHandler.audit_logger,
            MappingAPIHandler.export_status,
            MappingAPIHandler.auth_required,
            MappingAPIHandler.access_token,
        ) = saved


def test_static_path_traversal_blocked(isolated_handler_state):
    for bad_path in (
        "/../../configs/default.yaml",
        "/%2e%2e/%2e%2e/configs/default.yaml",
        "/..\\..\\configs\\default.yaml",
    ):
        resp = _http_request("GET", bad_path)
        assert b"403 Forbidden" in resp

    ok_resp = _http_request("GET", "/js/api.js")
    assert b"200 OK" in ok_resp
    assert b"X-Content-Type-Options: nosniff" in ok_resp
    assert b"X-Frame-Options: DENY" in ok_resp


def test_forensic_download_confined_to_export_roots(isolated_handler_state, tmp_path):
    outside_file = tmp_path / "secret.txt"
    outside_file.write_text("sensitive", encoding="utf-8")

    export_dir = tmp_path / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    valid_clip = export_dir / "forensic_clip_test.mp4"
    valid_clip.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    non_video_export = export_dir / "notes.txt"
    non_video_export.write_text("not a video", encoding="utf-8")

    MappingAPIHandler.runtime_pipeline = SimpleNamespace(
        config=SimpleNamespace(forensic=SimpleNamespace(export_dir=str(export_dir)))
    )

    resp_outside = _http_request("GET", f"/api/forensic/download?path={outside_file}")
    assert resp_outside.startswith(b"HTTP/1.0 403 ")

    resp_txt = _http_request("GET", f"/api/forensic/download?path={non_video_export}")
    assert resp_txt.startswith(b"HTTP/1.0 403 ")

    resp_valid = _http_request("GET", f"/api/forensic/download?path={valid_clip}")
    assert b"200 OK" in resp_valid
    assert b"ftypmp42" in resp_valid


def test_case_id_validation_blocks_traversal(tmp_path):
    cm = CaseManager(str(tmp_path / "cases"))
    exporter = EvidenceExporter(str(tmp_path / "cases"), str(tmp_path / "exports"))
    sentinel = tmp_path / "do_not_delete"
    sentinel.mkdir()
    (sentinel / "keep.txt").write_text("keep", encoding="utf-8")

    for bad_id in ("..", ".", "../do_not_delete", "a/b", "a\\b", "C:evil", "", "bad\x00id"):
        with pytest.raises(ValueError):
            validate_case_id(bad_id)
        with pytest.raises(ValueError):
            cm.create_case(bad_id, mode="live")
        with pytest.raises(ValueError):
            cm.delete_case(bad_id)

    assert (sentinel / "keep.txt").is_file()

    valid_case = cm.create_case("CASE-2026_01", mode="live")
    zip_path = Path(exporter.export(valid_case))
    assert zip_path.is_file()
    assert zip_path.resolve().is_relative_to((tmp_path / "exports").resolve())


def test_case_endpoints_reject_traversal_case_ids(isolated_handler_state):
    bad_post = _http_request(
        "POST",
        "/api/cases",
        headers={"Content-Type": "application/json"},
        body=json.dumps({"case_id": "../escape"}).encode("utf-8"),
    )
    assert b"400 Bad Request" in bad_post

    bad_del = _http_request("DELETE", "/api/cases/..")
    assert b"400 Bad Request" in bad_del


def test_cors_csrf_host_and_auth_enforcement(isolated_handler_state, monkeypatch):
    # 1. Cross-origin GET must not receive wildcard CORS
    cross_get = _http_request("GET", "/api/status", headers={"Origin": "https://evil.example"})
    assert b"200 OK" in cross_get
    assert b"Access-Control-Allow-Origin: *" not in cross_get
    assert b"Access-Control-Allow-Origin: https://evil.example" not in cross_get

    # Same-origin local GET receives reflected local origin
    local_get = _http_request("GET", "/api/status", headers={"Origin": "http://127.0.0.1"})
    assert b"Access-Control-Allow-Origin: http://127.0.0.1" in local_get

    # 2. Cross-site POSTs blocked via Origin, Sec-Fetch-Site, Referer, or Host
    for hdrs in (
        {"Origin": "https://evil.example"},
        {"Origin": "null"},
        {"Sec-Fetch-Site": "cross-site"},
        {"Referer": "https://evil.example/attack.html"},
        {"Host": "evil.attacker.com:8765"},
    ):
        resp = _http_request("POST", "/api/target/clear", headers=hdrs, body=b"{}")
        assert resp.startswith(b"HTTP/1.0 403 ")

    # 3. Remote client without valid token rejected even on GET
    remote_get = _http_request("GET", "/api/status", client_addr=("10.0.0.99", 55555))
    assert remote_get.startswith(b"HTTP/1.0 403 ")

    # 4. Remote client with valid ARGUS_ADMIN_TOKEN authorized
    monkeypatch.setenv("ARGUS_ADMIN_TOKEN", "secret-token-value")
    authed_get = _http_request(
        "GET",
        "/api/status",
        headers={"Authorization": "Bearer secret-token-value"},
        client_addr=("10.0.0.99", 55555),
    )
    assert b"200 OK" in authed_get


def test_request_body_bounds_and_url_scheme_filtering(isolated_handler_state):
    bad_len = _http_request(
        "POST",
        "/api/target/clear",
        headers={"Content-Length": "-5"},
    )
    assert b"400 Bad Request" in bad_len

    huge_len = _http_request(
        "POST",
        "/api/target/clear",
        headers={"Content-Length": str(50 * 1024 * 1024)},
    )
    assert b"413 Request Entity Too Large" in huge_len

    non_dict = _http_request(
        "POST",
        "/api/target/clear",
        headers={"Content-Type": "application/json"},
        body=b"[1, 2, 3]",
    )
    assert b"400 Bad Request" in non_dict

    bad_url_graph = {
        "cameras": [
            {
                "camera_id": "cam_0",
                "name": "Evil URL",
                "source": "file:///etc/passwd",
                "source_type": "rtsp",
                "enabled": True,
            }
        ],
        "edges": [],
    }
    resp_graph = _http_request(
        "POST",
        "/api/graph",
        headers={"Content-Type": "application/json"},
        body=json.dumps(bad_url_graph).encode("utf-8"),
    )
    assert b"400 Bad Request" in resp_graph

    metadata_url_graph = {
        "cameras": [
            {
                "camera_id": "cam_0",
                "name": "Metadata SSRF",
                "source": "http://169.254.169.254/latest/meta-data/",
                "source_type": "rtsp",
                "enabled": True,
            }
        ],
        "edges": [],
    }
    resp_meta = _http_request(
        "POST",
        "/api/graph",
        headers={"Content-Type": "application/json"},
        body=json.dumps(metadata_url_graph).encode("utf-8"),
    )
    assert b"400 Bad Request" in resp_meta


def test_discover_range_clamped(isolated_handler_state, monkeypatch):
    captured = {}

    def _fake_probe(start_index=0, end_index=4, pipeline=None, **kwargs):
        captured["start"] = start_index
        captured["end"] = end_index
        return []

    monkeypatch.setattr("src.multi_camera.ui_server.probe_local_webcams", _fake_probe)
    resp = _http_request("GET", "/api/cameras/discover?start=0&end=99999")
    assert b"200 OK" in resp
    assert captured["start"] == 0
    assert captured["end"] <= 20


def test_camera_id_and_storage_path_confinement(tmp_path):
    g = CameraGraph()
    g.add_node(CameraNodeConfig(camera_id="../evil", name="Bad", source="synthetic", source_type=SourceType.SYNTHETIC))
    errors = g.validate()
    assert any("Invalid camera_id" in e for e in errors)

    writer = SegmentWriter(camera_id="../escape", output_dir=str(tmp_path / "rec"))
    with pytest.raises(ValueError):
        writer._get_segment_path(__import__("datetime").datetime.now(), "12345678")

    rec_dir = tmp_path / "rec"
    rec_dir.mkdir()
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"keep")
    idx = SegmentIndex(db_path=str(rec_dir / "seg.db"))
    rm = RetentionManager(segment_index=idx, output_dir=str(rec_dir))
    assert rm._delete_segment_file_and_record({"segment_id": "s1", "file_path": str(outside)}) is True
    assert outside.is_file()

    im = IdentityManager(reid_extractor=None, crops_dir=str(tmp_path / "crops"))
    crop = np.full((64, 32, 3), 120, dtype=np.uint8)
    saved_path = Path(im._save_crop_to_disk(crop, identity_id="../../escape", entry_id="../e1", timestamp_ms=100.0))
    assert saved_path.is_file()
    assert saved_path.resolve().is_relative_to((tmp_path / "crops").resolve())


def test_forensic_spill_uses_unique_temp_files(monkeypatch):
    rec = ForensicClipRecorder(target_fps=10.0, resolution=(64, 64), max_memory_frames=2)
    rec.start_recording(1, "cam_0")
    frame = np.zeros((64, 64, 3), dtype=np.uint8)
    rec.feed_frame(frame, "cam_0", 0.0, "TRACKING")
    rec.feed_frame(frame, "cam_0", 200.0, "TRACKING")
    if rec._spill_path:
        assert "argus_forensic_spill_" in Path(rec._spill_path).name
        assert Path(rec._spill_path).name != f"argus_forensic_spill_{int(__import__('time').time())}.avi"
    rec.discard()


_CANARY_INVOKED = False


def _canary_fn():
    global _CANARY_INVOKED
    _CANARY_INVOKED = True
    return {}


class _UnsafePicklePayload:
    def __reduce__(self):
        return (_canary_fn, ())


def test_osnet_rejects_unsafe_pickle_checkpoint(tmp_path, monkeypatch):
    global _CANARY_INVOKED
    _CANARY_INVOKED = False
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    bad_ckpt = ckpt_dir / "osnet_x0_25_msmt17.pt"
    torch.save({"bad": _UnsafePicklePayload()}, bad_ckpt)

    monkeypatch.setattr("src.reid.backbones.osnet.OSNET_URLS", {})
    model = osnet_x0_25(pretrained=False)
    report = _load_pretrained_weights(model, "osnet_x0_25_msmt17", require_pretrained=False)
    assert _CANARY_INVOKED is False
    assert report["ok"] is False
    assert report["loaded"] == 0


def test_osnet_urls_all_have_sha256_pins():
    assert OSNET_URLS
    for model_key in OSNET_URLS:
        digest = OSNET_SHA256.get(model_key, "")
        assert len(digest) == 64
        int(digest, 16)


def test_osnet_rejects_tampered_and_unpinned_before_torch_load(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("src.reid.backbones.osnet.OSNET_URLS", {})

    torch_load_calls = []

    def _forbid_torch_load(*args, **kwargs):
        torch_load_calls.append((args, kwargs))
        raise AssertionError("torch.load must not be called for unpinned or tampered checkpoints")

    monkeypatch.setattr(torch, "load", _forbid_torch_load)

    # 1. Tampered local checkpoint for a pinned key
    tampered = ckpt_dir / "osnet_x0_25_msmt17.pt"
    tampered.write_bytes(b"corrupted-checkpoint-payload")
    model = osnet_x0_25(pretrained=False)
    report_tampered = _load_pretrained_weights(model, "osnet_x0_25_msmt17", require_pretrained=False)
    assert report_tampered["ok"] is False
    assert report_tampered["loaded"] == 0
    assert torch_load_calls == []

    # 2. Unpinned model key
    unpinned = ckpt_dir / "osnet_unpinned.pt"
    unpinned.write_bytes(b"arbitrary-bytes")
    report_unpinned = _load_pretrained_weights(model, "osnet_unpinned", require_pretrained=False)
    assert report_unpinned["ok"] is False
    assert report_unpinned["loaded"] == 0
    assert torch_load_calls == []


def test_osnet_rejects_tampered_remote_download_before_torch_load(tmp_path, monkeypatch):
    import hashlib
    import urllib.request

    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    good_bytes = b"expected-checkpoint-bytes"
    tampered_bytes = b"attacker-checkpoint-bytes"
    monkeypatch.setattr(
        "src.reid.backbones.osnet.OSNET_SHA256",
        {"osnet_x0_25_msmt17": hashlib.sha256(good_bytes).hexdigest()},
    )
    monkeypatch.setattr(
        "src.reid.backbones.osnet.OSNET_URLS",
        {"osnet_x0_25_msmt17": "https://example.invalid/osnet_x0_25_msmt17.pt"},
    )

    class _FakeResp:
        def __init__(self, payload: bytes) -> None:
            self._buf = BytesIO(payload)

        def read(self, n: int = -1) -> bytes:
            return self._buf.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=60.0: _FakeResp(tampered_bytes))
    monkeypatch.setattr(
        torch,
        "load",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("torch.load must not be called")),
    )

    model = osnet_x0_25(pretrained=False)
    report = _load_pretrained_weights(model, "osnet_x0_25_msmt17", require_pretrained=False)
    assert report["ok"] is False
    assert report["loaded"] == 0
    assert not (ckpt_dir / "osnet_x0_25_msmt17.pt").exists()
    assert not (ckpt_dir / "osnet_x0_25_msmt17.pt.part").exists()


def test_osnet_loads_matching_pinned_sha256_checkpoint(tmp_path, monkeypatch):
    import hashlib

    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(tmp_path))
    ckpt_dir = tmp_path / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("src.reid.backbones.osnet.OSNET_URLS", {})

    ref_model = osnet_x0_25(pretrained=False)
    ckpt_path = ckpt_dir / "osnet_x0_25_msmt17.pt"
    torch.save(ref_model.state_dict(), ckpt_path)
    digest = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    monkeypatch.setattr("src.reid.backbones.osnet.OSNET_SHA256", {"osnet_x0_25_msmt17": digest})

    target_model = osnet_x0_25(pretrained=False)
    report = _load_pretrained_weights(target_model, "osnet_x0_25_msmt17", require_pretrained=True)
    assert report["ok"] is True
    assert report["loaded"] == report["expected"]
    assert report["source"] == str(ckpt_path)


def test_frontend_xss_sanitization_present():
    static_dir = Path("src/multi_camera/static/js")
    api_js = (static_dir / "api.js").read_text(encoding="utf-8")
    app_js = (static_dir / "app.js").read_text(encoding="utf-8")
    camera_js = (static_dir / "camera.js").read_text(encoding="utf-8")

    assert "escapeHtml(" in api_js
    assert "window.appInstance" not in app_js
    assert "window.clearTargetFn" not in app_js
    assert 'onclick="window.app.toggleCameraState' not in app_js
    assert "API.escapeHtml(" in app_js
    assert "API.escapeHtml(" in camera_js


def test_http_response_splitting_and_origin_hardening(isolated_handler_state):
    # Origin with userinfo, path, folded whitespace/CRLF, or query must not be reflected in Access-Control-Allow-Origin
    for bad_origin in (
        "http://evil.com@127.0.0.1",
        "http://127.0.0.1/some/path",
        "http://127.0.0.1\r\n Set-Cookie: evil=1",
        "http://127.0.0.1:8765/%0d%0aSet-Cookie:evil=1",
        "http://127.0.0.1:8765?x=1",
    ):
        resp_get = _http_request("GET", "/api/status", headers={"Origin": bad_origin})
        assert b"Access-Control-Allow-Origin" not in resp_get
        assert b"Set-Cookie: evil=1" not in resp_get

        resp_post = _http_request("POST", "/api/target/clear", headers={"Origin": bad_origin}, body=b"{}")
        assert resp_post.startswith(b"HTTP/1.0 403 ")

    # Direct parser check ensures raw CR/LF/NUL characters are rejected
    assert MappingAPIHandler._parse_allowed_local_origin(
        SimpleNamespace(_get_server_port=lambda: 8765),
        "http://127.0.0.1\r\nSet-Cookie: evil=1",
        require_origin_only=True,
    ) is None

    # Host header with userinfo, path, or folded CRLF must be blocked
    for bad_host in ("evil@127.0.0.1", "127.0.0.1/path", "127.0.0.1\r\n X-Inject: 1"):
        resp = _http_request("GET", "/api/status", headers={"Host": bad_host})
        assert resp.startswith(b"HTTP/1.0 403 ")

    # Static assets use explicit allowlisted MIME types
    resp_js = _http_request("GET", "/js/api.js")
    assert b"200 OK" in resp_js
    assert b"Content-Type: application/javascript; charset=utf-8" in resp_js


def test_ssrf_obfuscated_metadata_ips_blocked(isolated_handler_state):
    from src.multi_camera.ui_server import _is_safe_network_stream_url

    assert _is_safe_network_stream_url("rtsp://192.168.1.50:554/stream1") is True
    assert _is_safe_network_stream_url("http://127.0.0.1:8080/video") is True

    for bad_url in (
        "http://2852039166/latest/meta-data/",
        "http://0xa9fea9fe/latest/meta-data/",
        "http://[::ffff:169.254.169.254]/latest/meta-data/",
        "http://[fe80::1]/latest",
        "http://100.100.100.200/latest/meta-data/",
        "http://0.0.0.0:8080/video",
        "rtsp://192.168.1.50/live\r\nInject: 1",
    ):
        assert _is_safe_network_stream_url(bad_url) is False

    resp_apply = _http_request(
        "POST",
        "/api/cameras/apply_discovered",
        headers={"Content-Type": "application/json"},
        body=json.dumps({"cameras": [{"source": "http://0xa9fea9fe/latest/", "name": "Evil"}]}).encode("utf-8"),
    )
    assert b"400 Bad Request" in resp_apply


def test_media_directory_and_preview_confinement(isolated_handler_state, tmp_path, monkeypatch):
    # Create a path guaranteed outside cwd and tempdir
    outside_dir = Path.cwd().resolve().parent / "_argus_outside_test_dir"
    resp_load = _http_request(
        "POST",
        "/api/cameras/load_directory",
        headers={"Content-Type": "application/json"},
        body=json.dumps({"directory": str(outside_dir)}).encode("utf-8"),
    )
    assert resp_load.startswith(b"HTTP/1.0 403 ")

    # Allowed directory inside tmp_path succeeds
    media_dir = tmp_path / "media"
    media_dir.mkdir()
    (media_dir / "cam0.mp4").write_bytes(b"mock")
    resp_ok = _http_request(
        "POST",
        "/api/cameras/load_directory",
        headers={"Content-Type": "application/json"},
        body=json.dumps({"directory": str(media_dir)}).encode("utf-8"),
    )
    assert b"200 OK" in resp_ok

    # switch_source also rejects outside media paths
    MappingAPIHandler.runtime_pipeline = SimpleNamespace(
        clear_target=lambda: None,
        update_graph=lambda g: None,
        set_active_camera=lambda c: True,
        playback_controller=None,
    )
    resp_sw = _http_request(
        "POST",
        "/api/system/switch_source",
        headers={"Content-Type": "application/json"},
        body=json.dumps({"mode": "video", "camera_id": "cam_0", "source": str(outside_dir)}).encode("utf-8"),
    )
    assert resp_sw.startswith(b"HTTP/1.0 403 ")

    # /api/preview sets security headers for synthetic source and blocks outside files
    resp_prev_syn = _http_request("GET", "/api/preview?source=synthetic&type=synthetic")
    assert b"200 OK" in resp_prev_syn
    assert b"X-Content-Type-Options: nosniff" in resp_prev_syn
    assert b"X-Frame-Options: DENY" in resp_prev_syn

    resp_prev_out = _http_request("GET", f"/api/preview?source={outside_dir / 'secret.mp4'}&type=video_file")
    assert resp_prev_out.startswith(b"HTTP/1.0 503 ")

    # /api/graph rejects video_file outside allowed media roots
    bad_vid_graph = {
        "cameras": [
            {
                "camera_id": "cam_0",
                "name": "Outside Video",
                "source": str(outside_dir / "secret.mp4"),
                "source_type": "video_file",
                "enabled": True,
            }
        ],
        "edges": [],
    }
    resp_graph = _http_request(
        "POST",
        "/api/graph",
        headers={"Content-Type": "application/json"},
        body=json.dumps(bad_vid_graph).encode("utf-8"),
    )
    assert b"400 Bad Request" in resp_graph


def test_settings_validation_rejects_out_of_range_values(isolated_handler_state):
    from src.core.config import AppConfig

    MappingAPIHandler.runtime_pipeline = SimpleNamespace(config=AppConfig())
    for bad_payload in (
        {"reid": {"match_threshold": 1.5}},
        {"reid": {"match_threshold": float("nan")}},
        {"multi_camera": {"search": {"max_radius": 0}}},
        {"tracking": {"track_buffer": -5}},
    ):
        resp = _http_request(
            "POST",
            "/api/settings",
            headers={"Content-Type": "application/json"},
            body=json.dumps(bad_payload).encode("utf-8"),
        )
        assert b"400 Bad Request" in resp


def _extract_response_headers(resp: bytes) -> dict[str, str]:
    head = resp.split(b"\r\n\r\n", 1)[0].decode("utf-8", errors="replace")
    headers: dict[str, str] = {}
    for line in head.split("\r\n")[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return headers


def test_fail_closed_auth_sessions_and_rate_limiting(isolated_handler_state):
    token = "test-operator-key-0123456789abcdef"
    MappingAPIHandler.auth_required = True
    MappingAPIHandler.access_token = token

    # 1. Static shell stays reachable with hardened security headers (CSP + Permissions-Policy)
    static_resp = _http_request("GET", "/index.html")
    assert b"200 OK" in static_resp
    static_hdrs = _extract_response_headers(static_resp)
    assert "content-security-policy" in static_hdrs
    assert "frame-ancestors 'none'" in static_hdrs["content-security-policy"]
    assert "permissions-policy" in static_hdrs

    # 2. Public auth status reports unauthenticated without leaking token
    status_resp = _http_request("GET", "/api/auth/status")
    assert b"200 OK" in status_resp
    status_body = json.loads(status_resp.split(b"\r\n\r\n", 1)[1])
    assert status_body["auth_required"] is True
    assert status_body["authenticated"] is False
    assert token.encode("utf-8") not in status_resp
    assert "no-store" in _extract_response_headers(status_resp).get("cache-control", "")

    # 3. Every sensitive API endpoint rejects unauthenticated LOOPBACK requests with 401
    for method, target in (
        ("GET", "/api/camera/cam_0/stream"),
        ("GET", "/api/camera/cam_0/frame.jpg"),
        ("GET", "/api/target/gallery"),
        ("GET", "/api/stream/events"),
        ("GET", "/api/graph"),
        ("GET", "/api/graph/export"),
        ("GET", "/api/status"),
        ("GET", "/api/audit/log"),
        ("GET", "/api/cases"),
        ("GET", "/api/evidence/download?file=ARGUS_EVIDENCE.zip"),
        ("POST", "/api/evidence/export"),
        ("POST", "/api/graph/import"),
        ("POST", "/api/graph/auto_link"),
        ("POST", "/api/system/quit"),
    ):
        resp = _http_request(
            method,
            target,
            headers={"Content-Type": "application/json"} if method == "POST" else None,
            body=b"{}" if method == "POST" else b"",
        )
        assert resp.startswith(b"HTTP/1.0 401 "), f"Expected 401 for {method} {target}, got {resp[:40]!r}"
        assert b'WWW-Authenticate: Bearer realm="Argus"' in resp

    # 4. Bearer token unlocks APIs directly
    bearer_resp = _http_request("GET", "/api/status", headers={"Authorization": f"Bearer {token}"})
    assert b"200 OK" in bearer_resp

    # 5. Wrong token fails with 401; valid token issues HttpOnly SameSite=Strict session cookie
    bad_login = _http_request(
        "POST",
        "/api/auth/login",
        headers={"Content-Type": "application/json"},
        body=json.dumps({"token": "wrong-key"}).encode("utf-8"),
    )
    assert bad_login.startswith(b"HTTP/1.0 401 ")

    ok_login = _http_request(
        "POST",
        "/api/auth/login",
        headers={"Content-Type": "application/json"},
        body=json.dumps({"token": token}).encode("utf-8"),
    )
    assert b"200 OK" in ok_login
    set_cookie = _extract_response_headers(ok_login).get("set-cookie", "")
    assert "argus_session=" in set_cookie
    assert "HttpOnly" in set_cookie
    assert "SameSite=Strict" in set_cookie
    cookie_pair = set_cookie.split(";", 1)[0]

    # Cookie unlocks sensitive GET/POST endpoints and /api/auth/status reports authenticated
    cookie_status = _http_request("GET", "/api/status", headers={"Cookie": cookie_pair})
    assert b"200 OK" in cookie_status
    auth_status = _http_request("GET", "/api/auth/status", headers={"Cookie": cookie_pair})
    assert json.loads(auth_status.split(b"\r\n\r\n", 1)[1])["authenticated"] is True

    # 6. Logout revokes the session cookie immediately
    logout_resp = _http_request(
        "POST",
        "/api/auth/logout",
        headers={"Content-Type": "application/json", "Cookie": cookie_pair},
        body=b"{}",
    )
    assert b"200 OK" in logout_resp
    after_logout = _http_request("GET", "/api/status", headers={"Cookie": cookie_pair})
    assert after_logout.startswith(b"HTTP/1.0 401 ")

    # 7. Repeated failed logins trigger HTTP 429 rate limiting with Retry-After
    for _ in range(5):
        r = _http_request(
            "POST",
            "/api/auth/login",
            headers={"Content-Type": "application/json"},
            body=json.dumps({"token": "bad-attempt"}).encode("utf-8"),
        )
        assert r.startswith(b"HTTP/1.0 401 ")

    locked = _http_request(
        "POST",
        "/api/auth/login",
        headers={"Content-Type": "application/json"},
        body=json.dumps({"token": token}).encode("utf-8"),
    )
    assert locked.startswith(b"HTTP/1.0 429 ")
    assert "retry-after" in _extract_response_headers(locked)
