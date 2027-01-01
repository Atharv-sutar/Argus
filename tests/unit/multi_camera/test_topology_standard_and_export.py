"""Unit tests for standardized argus.topology exchange, auto-linking, and selective evidence export."""

from __future__ import annotations

import base64
import hashlib
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile

import pytest

from src.case.evidence_exporter import EvidenceExporter
from src.case.manager import CaseManager
from src.multi_camera.camera_graph import (
    CameraGraph,
    TOPOLOGY_FORMAT,
    TOPOLOGY_SCHEMA_VERSION,
)
from src.multi_camera.ui_server import MappingAPIHandler, _AUTH_FAILURES, _AUTH_LOCK, _AUTH_SESSIONS
from src.core.multi_camera_types import CameraNodeConfig, EdgeType, SourceType

# Minimal valid 1x1 transparent PNG
_MINIMAL_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


class _MockSocket:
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


def _http_request(
    method: str,
    target: str,
    headers: dict[str, str] | None = None,
    body: bytes = b"",
) -> tuple[bytes, bytes]:
    hdrs = {"Host": "127.0.0.1"}
    if headers:
        hdrs.update(headers)
    if body and "Content-Length" not in hdrs:
        hdrs["Content-Length"] = str(len(body))
    lines = [f"{method} {target} HTTP/1.1"]
    for k, v in hdrs.items():
        lines.append(f"{k}: {v}")
    raw = ("\r\n".join(lines) + "\r\n\r\n").encode("utf-8") + body
    sock = _MockSocket(raw)
    MappingAPIHandler(sock, ("127.0.0.1", 50123), None)
    data = sock.output.getvalue()
    head, _, payload = data.partition(b"\r\n\r\n")
    return head, payload


@pytest.fixture
def authed_handler(tmp_path):
    token = "unit-test-token-abcdef"
    saved = (
        MappingAPIHandler.graph_file,
        MappingAPIHandler.runtime_pipeline,
        MappingAPIHandler.annotation_store,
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
    MappingAPIHandler.auth_required = True
    MappingAPIHandler.access_token = token
    with _AUTH_LOCK:
        _AUTH_SESSIONS.clear()
        _AUTH_FAILURES.clear()
    try:
        yield tmp_path, {"Authorization": f"Bearer {token}"}
    finally:
        with _AUTH_LOCK:
            _AUTH_SESSIONS.clear()
            _AUTH_FAILURES.clear()
        (
            MappingAPIHandler.graph_file,
            MappingAPIHandler.runtime_pipeline,
            MappingAPIHandler.annotation_store,
            MappingAPIHandler.case_manager,
            MappingAPIHandler.audit_logger,
            MappingAPIHandler.export_status,
            MappingAPIHandler.auth_required,
            MappingAPIHandler.access_token,
        ) = saved


def test_standard_topology_package_round_trip_and_validation():
    g = CameraGraph()
    g.add_node(CameraNodeConfig(camera_id="cam_a", name="Lobby A", source="synthetic", source_type=SourceType.SYNTHETIC, zone="lobby", floor="1", position_x=100, position_y=100))
    g.add_node(CameraNodeConfig(camera_id="cam_b", name="Lobby B", source="synthetic", source_type=SourceType.SYNTHETIC, zone="lobby", floor="1", position_x=220, position_y=100))
    g.add_node(CameraNodeConfig(camera_id="cam_c", name="Hall C", source="synthetic", source_type=SourceType.SYNTHETIC, zone="hall", floor="1", position_x=450, position_y=100))

    pkg = g.to_standard_package(name="Campus Floor 1", description="Standard test map")
    assert pkg["format"] == TOPOLOGY_FORMAT
    assert pkg["schema_version"] == TOPOLOGY_SCHEMA_VERSION
    assert pkg["metadata"]["name"] == "Campus Floor 1"
    assert pkg["metadata"]["camera_count"] == 3
    assert "auto_link_rules" in pkg

    loaded, auto_linked = CameraGraph.from_standard_package(pkg, auto_link=True)
    assert loaded.node_count() == 3
    assert auto_linked >= 2
    assert loaded.get_edge("cam_a", "cam_b").edge_type == EdgeType.OVERLAP
    assert loaded.get_edge("cam_a", "cam_c").edge_type == EdgeType.ADJACENT

    # Legacy v1 format without "format" field remains importable
    legacy = {"version": 1, "cameras": pkg["cameras"], "edges": []}
    legacy_graph, legacy_added = CameraGraph.from_standard_package(legacy, auto_link=True)
    assert legacy_graph.node_count() == 3
    assert legacy_added >= 2

    # Invalid format or unsupported schema version rejected
    with pytest.raises(ValueError, match="Unsupported topology format"):
        CameraGraph.from_standard_package({"format": "other.format", "cameras": []})
    with pytest.raises(ValueError, match="Unsupported topology schema_version"):
        CameraGraph.from_standard_package({"format": TOPOLOGY_FORMAT, "schema_version": 99, "cameras": []})


def test_auto_link_fallback_chain_and_merge():
    g1 = CameraGraph()
    g1.add_node(CameraNodeConfig(camera_id="c1", name="One", source="synthetic", source_type=SourceType.SYNTHETIC, position_x=0, position_y=0))
    g1.add_node(CameraNodeConfig(camera_id="c2", name="Two", source="synthetic", source_type=SourceType.SYNTHETIC, position_x=0, position_y=0))
    added = g1.auto_link_cameras(rules={"match_zone": False, "match_floor": False, "max_distance_px": 0, "connect_unlinked": True})
    assert added == 1
    assert g1.edge_count() == 1
    # Positions were laid out cleanly instead of overlapping at (0, 0)
    assert g1.get_node("c1").position_x != g1.get_node("c2").position_x

    g2 = CameraGraph()
    g2.add_node(CameraNodeConfig(camera_id="c2", name="Two Updated", source="synthetic", source_type=SourceType.SYNTHETIC, position_x=400, position_y=140, floor="2"))
    g2.add_node(CameraNodeConfig(camera_id="c3", name="Three", source="synthetic", source_type=SourceType.SYNTHETIC, position_x=520, position_y=140, floor="2"))
    added_n, updated_n, added_e = g1.merge_from(g2, auto_link=True)
    assert (added_n, updated_n) == (1, 1)
    assert added_e >= 1
    assert g1.get_node("c2").name == "Two Updated"
    assert g1.get_edge("c2", "c3") is not None


def test_graph_export_import_and_auto_link_endpoints(authed_handler):
    _, auth = authed_handler
    pkg = {
        "format": TOPOLOGY_FORMAT,
        "schema_version": TOPOLOGY_SCHEMA_VERSION,
        "cameras": [
            {"camera_id": "cam_0", "name": "Gate", "source": "synthetic", "source_type": "synthetic", "zone": "entry", "position_x": 100, "position_y": 100},
            {"camera_id": "cam_1", "name": "Desk", "source": "synthetic", "source_type": "synthetic", "zone": "entry", "position_x": 240, "position_y": 100},
        ],
        "edges": [],
    }
    head, body = _http_request(
        "POST",
        "/api/graph/import",
        headers={"Content-Type": "application/json", **auth},
        body=json.dumps({"mode": "replace", "auto_link": True, "package": pkg}).encode("utf-8"),
    )
    assert b"200 OK" in head
    res = json.loads(body)
    assert res["success"] is True
    assert res["edges_auto_linked"] >= 1
    assert res["graph"]["format"] == TOPOLOGY_FORMAT

    # Merge a third camera on the same floor/proximity
    pkg_extra = {
        "format": TOPOLOGY_FORMAT,
        "schema_version": TOPOLOGY_SCHEMA_VERSION,
        "cameras": [
            {"camera_id": "cam_2", "name": "Hall", "source": "synthetic", "source_type": "synthetic", "position_x": 380, "position_y": 100},
        ],
        "edges": [],
    }
    head_m, body_m = _http_request(
        "POST",
        "/api/graph/import",
        headers={"Content-Type": "application/json", **auth},
        body=json.dumps({"mode": "merge", "auto_link": True, "package": pkg_extra}).encode("utf-8"),
    )
    assert b"200 OK" in head_m
    res_m = json.loads(body_m)
    assert res_m["cameras_added"] == 1
    assert len(res_m["graph"]["cameras"]) == 3

    # Export returns standardized attachment JSON
    head_e, body_e = _http_request("GET", "/api/graph/export?name=Site%20Map", headers=auth)
    assert b"200 OK" in head_e
    assert b"attachment;" in head_e
    exported = json.loads(body_e)
    assert exported["format"] == TOPOLOGY_FORMAT
    assert exported["metadata"]["name"] == "Site Map"
    assert len(exported["cameras"]) == 3

    # SSRF source inside imported topology is rejected with 400
    bad_pkg = {
        "format": TOPOLOGY_FORMAT,
        "schema_version": TOPOLOGY_SCHEMA_VERSION,
        "cameras": [
            {"camera_id": "cam_evil", "name": "Bad", "source": "http://169.254.169.254/latest/meta-data/", "source_type": "rtsp"},
        ],
        "edges": [],
    }
    head_bad, _ = _http_request(
        "POST",
        "/api/graph/import",
        headers={"Content-Type": "application/json", **auth},
        body=json.dumps({"mode": "replace", "package": bad_pkg}).encode("utf-8"),
    )
    assert b"400 Bad Request" in head_bad

    # Auto-link endpoint succeeds on existing saved graph
    head_al, body_al = _http_request(
        "POST",
        "/api/graph/auto_link",
        headers={"Content-Type": "application/json", **auth},
        body=b"{}",
    )
    assert b"200 OK" in head_al
    assert json.loads(body_al)["success"] is True


def test_selective_evidence_exporter_and_manifest(tmp_path):
    cm = CaseManager(str(tmp_path / "cases"))
    case = cm.create_case("SEL-001", mode="live")
    case_dir = tmp_path / "cases" / "SEL-001"
    (case_dir / "journey_SEL-001.mp4").write_bytes(b"fake-video")
    (case_dir / "route.json").write_text('{"events": []}', encoding="utf-8")
    (case_dir / "report.txt").write_text("route report", encoding="utf-8")
    (case_dir / "topology.json").write_text('{"cameras": []}', encoding="utf-8")

    exporter = EvidenceExporter(str(tmp_path / "cases"), str(tmp_path / "exports"))

    with pytest.raises(ValueError):
        exporter.export(
            case,
            include_video=False,
            include_target_path=False,
            include_topology_map=False,
            include_gallery_audit=False,
        )

    zip_path = Path(
        exporter.export(
            case,
            include_video=False,
            include_target_path=True,
            include_topology_map=True,
            include_gallery_audit=False,
            extra_files={"../escape.png": _MINIMAL_PNG, "topology_map.png": _MINIMAL_PNG},
        )
    )
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert "journey_video.mp4" not in names
        assert "route.json" in names
        assert "route_report.txt" in names
        assert "topology.json" in names
        assert "topology_map.png" in names
        assert "escape.png" in names  # basename-sanitized inside ZIP root
        assert "../escape.png" not in names
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert manifest["package_version"] == 2
        assert manifest["included_components"] == {
            "video": False,
            "target_path": True,
            "topology_map": True,
            "gallery_audit": False,
        }


def test_evidence_export_and_download_endpoints(authed_handler, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _, auth = authed_handler
    export_dir = tmp_path / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    MappingAPIHandler.runtime_pipeline = SimpleNamespace(
        config=SimpleNamespace(forensic=SimpleNamespace(export_dir=str(export_dir))),
        graph=CameraGraph(),
        active_camera_id="cam_0",
        _transit_history=[{"from": "cam_0", "to": "cam_1", "timestamp": 12.5}],
        gallery=None,
    )

    # Empty selection rejected
    head_empty, _ = _http_request(
        "POST",
        "/api/evidence/export",
        headers={"Content-Type": "application/json", **auth},
        body=json.dumps({}).encode("utf-8"),
    )
    assert b"400 Bad Request" in head_empty

    # Invalid PNG magic bytes rejected
    bad_png_b64 = base64.b64encode(b"not-a-png").decode("ascii")
    head_png, _ = _http_request(
        "POST",
        "/api/evidence/export",
        headers={"Content-Type": "application/json", **auth},
        body=json.dumps({"include_topology_map": True, "topology_map_png_b64": bad_png_b64}).encode("utf-8"),
    )
    assert b"400 Bad Request" in head_png

    # Valid selective export produces downloadable ZIP with verified SHA-256 manifest
    valid_png_data_url = "data:image/png;base64," + base64.b64encode(_MINIMAL_PNG).decode("ascii")
    head_ok, body_ok = _http_request(
        "POST",
        "/api/evidence/export",
        headers={"Content-Type": "application/json", **auth},
        body=json.dumps({
            "include_video": False,
            "include_target_path": True,
            "include_topology_map": True,
            "include_gallery_audit": False,
            "target_path_png_b64": valid_png_data_url,
            "topology_map_png_b64": valid_png_data_url,
        }).encode("utf-8"),
    )
    assert b"200 OK" in head_ok
    res = json.loads(body_ok)
    assert res["success"] is True
    assert set(res["included_items"]) == {"target_path", "topology_map"}

    # Traversal and disallowed extensions blocked on download
    head_trav, _ = _http_request("GET", "/api/evidence/download?file=../secret.zip", headers=auth)
    assert head_trav.startswith(b"HTTP/1.0 403 ")
    head_ext, _ = _http_request("GET", "/api/evidence/download?file=notes.txt", headers=auth)
    assert head_ext.startswith(b"HTTP/1.0 403 ")

    # Valid download returns exact ZIP with matching SHA-256 entries
    head_dl, zip_bytes = _http_request("GET", res["download_url"], headers=auth)
    assert b"200 OK" in head_dl
    assert b"application/zip" in head_dl
    with zipfile.ZipFile(BytesIO(zip_bytes), "r") as zf:
        names = set(zf.namelist())
        assert {"topology_map.topology.json", "topology_map.png", "target_path.json", "target_path.png", "manifest.json"} <= names
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        for entry in manifest["files"]:
            actual_sha = hashlib.sha256(zf.read(entry["path"])).hexdigest()
            assert actual_sha == entry["sha256"]
