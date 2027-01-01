from contextlib import closing
import hashlib
import sqlite3
from pathlib import Path

from src.audit.logger import AuditEventType, AuditLogger


def test_audit_legacy_compatibility(tmp_path: Path):
    db = tmp_path / "legacy_audit.db"
    al = AuditLogger(db)
    al.log(AuditEventType.INVESTIGATION_START, {"case": "C1"})
    al.log(AuditEventType.TARGET_LOCKED, {"sim": 0.85}, camera_id="cam_0", track_id=4)
    al.log(AuditEventType.HANDOFF_ACCEPTED, {"sim": 0.81}, camera_id="cam_1", track_id=9)

    ok, err = al.verify_chain()
    assert ok and err is None


def test_audit_hmac_and_external_anchor_tamper_detection(tmp_path: Path):
    key = b"argus-test-secret-hmac-key-32byte"

    def seed_db(tag: str):
        db = tmp_path / f"{tag}.db"
        anchor = tmp_path / f"{tag}.anchor.json"
        al = AuditLogger(db, hmac_key=key, anchor_path=anchor)
        for i in range(6):
            al.log(
                AuditEventType.REID_MATCH,
                {"step": i, "sim": round(0.75 + 0.02 * i, 3)},
                camera_id=f"cam_{i % 3}",
                track_id=10 + i,
            )
        return al, db, anchor

    # Clean chain verifies
    al, _, _ = seed_db("clean")
    ok, err = al.verify_chain(require_anchor=True)
    assert ok and err is None

    # 1. Naive payload edit
    al, db, _ = seed_db("payload_edit")
    with closing(sqlite3.connect(db)) as c:
        c.execute("UPDATE audit_log SET detail_json = '{\"step\": 99}' WHERE id = 3")
        c.commit()
    ok, _ = al.verify_chain(require_anchor=True)
    assert not ok

    # 2. Metadata column edit (camera_id / track_id bound in HMAC v2)
    al, db, _ = seed_db("col_edit")
    with closing(sqlite3.connect(db)) as c:
        c.execute("UPDATE audit_log SET camera_id = 'cam_99', track_id = 777 WHERE id = 2")
        c.commit()
    ok, _ = al.verify_chain(require_anchor=True)
    assert not ok

    # 3. Middle deletion
    al, db, _ = seed_db("mid_del")
    with closing(sqlite3.connect(db)) as c:
        c.execute("DELETE FROM audit_log WHERE id = 4")
        c.commit()
    ok, _ = al.verify_chain(require_anchor=True)
    assert not ok

    # 4. Tail truncation (caught by external anchor even when prefix hashes remain self-consistent)
    al, db, _ = seed_db("tail_trunc")
    with closing(sqlite3.connect(db)) as c:
        c.execute("DELETE FROM audit_log WHERE id >= 5")
        c.commit()
    ok_no_anchor, _ = AuditLogger(db, hmac_key=key).verify_chain(require_anchor=False)
    ok_with_anchor, err_anchor = al.verify_chain(require_anchor=True)
    assert ok_no_anchor
    assert not ok_with_anchor and "truncation" in (err_anchor or "").lower()

    # 5. Reordering rows
    al, db, _ = seed_db("reorder")
    with closing(sqlite3.connect(db)) as c:
        rows = c.execute(
            "SELECT id, timestamp_utc, event_type, camera_id, track_id, detail_json, prev_hash, row_hash "
            "FROM audit_log WHERE id IN (2, 3) ORDER BY id"
        ).fetchall()
        r2, r3 = rows
        c.execute(
            "UPDATE audit_log SET timestamp_utc=?, event_type=?, camera_id=?, track_id=?, detail_json=?, prev_hash=?, row_hash=? WHERE id=2",
            r3[1:],
        )
        c.execute(
            "UPDATE audit_log SET timestamp_utc=?, event_type=?, camera_id=?, track_id=?, detail_json=?, prev_hash=?, row_hash=? WHERE id=3",
            r2[1:],
        )
        c.commit()
    ok, _ = al.verify_chain(require_anchor=True)
    assert not ok

    # 6. Full DB rewrite adversary (controls SQLite file but lacks hmac_key / external anchor)
    al, db, _ = seed_db("full_rewrite")
    with closing(sqlite3.connect(db)) as c:
        c.row_factory = sqlite3.Row
        c.execute("UPDATE audit_log SET detail_json = '{\"step\": 0, \"forged\": true}' WHERE id = 1")
        prev = AuditLogger.GENESIS_HASH
        for row in c.execute("SELECT * FROM audit_log ORDER BY id ASC").fetchall():
            raw = f"{row['timestamp_utc']}|{row['event_type']}|{row['detail_json']}|{prev}"
            rh = hashlib.sha256(raw.encode("utf-8")).hexdigest()
            c.execute("UPDATE audit_log SET prev_hash=?, row_hash=? WHERE id=?", (prev, rh, row["id"]))
            prev = rh
        c.commit()
    ok_rewritten, _ = al.verify_chain(require_anchor=True)
    assert not ok_rewritten
