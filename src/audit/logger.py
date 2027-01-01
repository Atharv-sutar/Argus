"""
Forensic Audit Logger module for immutable chain-of-custody tracking.
"""

from __future__ import annotations

from contextlib import closing
import hashlib
import hmac
import json
import logging
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from enum import Enum


logger = logging.getLogger(__name__)

class AuditEventType(str, Enum):
    INVESTIGATION_START = "INVESTIGATION_START"
    INVESTIGATION_END = "INVESTIGATION_END"
    TARGET_SELECTED = "TARGET_SELECTED"
    TARGET_LOCKED = "TARGET_LOCKED"
    TARGET_LOST = "TARGET_LOST"
    SEARCH_START = "SEARCH_START"
    SEARCH_EXPAND = "SEARCH_EXPAND"
    REID_MATCH = "REID_MATCH"
    HANDOFF_PROPOSED = "HANDOFF_PROPOSED"
    HANDOFF_ACCEPTED = "HANDOFF_ACCEPTED"
    HANDOFF_REJECTED = "HANDOFF_REJECTED"
    HUMAN_CORRECTION = "HUMAN_CORRECTION"
    GALLERY_ADD = "GALLERY_ADD"
    GALLERY_REMOVE = "GALLERY_REMOVE"
    GALLERY_CLEAR = "GALLERY_CLEAR"
    CONFIG_CHANGE = "CONFIG_CHANGE"
    ANNOTATION_ADD = "ANNOTATION_ADD"
    UNDO = "UNDO"
    REDO = "REDO"


class AuditLogger:
    """Appends events to a SQLite database with hash-chaining and optional HMAC/anchor verification.

    Security note:
        An unkeyed local SHA-256 chain detects accidental corruption or naive row edits,
        but does not stop an adversary with write access to ``audit.db`` from rewriting the
        entire chain. Supplying an out-of-band ``hmac_key`` (held outside the database, e.g.
        via secret env/HSM) and ``anchor_path`` prevents undetected chain rewrites, column
        tampering, reordering, middle deletions, and tail truncations.
    """

    GENESIS_HASH = hashlib.sha256(b"AUDIT_LOG_GENESIS").hexdigest()

    def __init__(
        self,
        db_path: Path,
        hmac_key: Optional[Union[bytes, str]] = None,
        anchor_path: Optional[Union[Path, str]] = None,
    ):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if hmac_key is None:
            env_key = os.environ.get("ARGUS_AUDIT_HMAC_KEY")
            hmac_key = env_key.encode("utf-8") if env_key else None
        elif isinstance(hmac_key, str):
            hmac_key = hmac_key.encode("utf-8")
        self._hmac_key: Optional[bytes] = hmac_key
        self.anchor_path: Optional[Path] = Path(anchor_path) if anchor_path is not None else None
        self._lock = threading.Lock()
        self._init_db()

    def _init_db(self) -> None:
        with self._lock:
            with closing(sqlite3.connect(self.db_path)) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS audit_log (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp_utc TEXT NOT NULL,
                        event_type TEXT NOT NULL,
                        camera_id TEXT,
                        track_id INTEGER,
                        detail_json TEXT NOT NULL,
                        prev_hash TEXT NOT NULL,
                        row_hash TEXT NOT NULL
                    )
                """)
                conn.commit()

    @staticmethod
    def _normalize_key(hmac_key: Optional[Union[bytes, str]]) -> Optional[bytes]:
        if hmac_key is None:
            return None
        return hmac_key.encode("utf-8") if isinstance(hmac_key, str) else hmac_key

    def _compute_hash(
        self,
        timestamp: str,
        event_type: str,
        detail_json: str,
        prev_hash: str,
        camera_id: Optional[str] = None,
        track_id: Optional[int] = None,
        hmac_key: Optional[bytes] = None,
    ) -> str:
        eff_key = hmac_key if hmac_key is not None else self._hmac_key
        if eff_key is not None:
            cam_s = "" if camera_id is None else str(camera_id)
            trk_s = "" if track_id is None else str(track_id)
            raw = f"v2|{timestamp}|{event_type}|{cam_s}|{trk_s}|{detail_json}|{prev_hash}"
            return hmac.new(eff_key, raw.encode("utf-8"), hashlib.sha256).hexdigest()
        raw = f"{timestamp}|{event_type}|{detail_json}|{prev_hash}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    @staticmethod
    def _compute_anchor_mac(
        key: bytes, row_count: int, last_id: int, head_hash: str, updated_utc: str
    ) -> str:
        msg = f"anchor|v2|{row_count}|{last_id}|{head_hash}|{updated_utc}".encode("utf-8")
        return hmac.new(key, msg, hashlib.sha256).hexdigest()

    def _write_anchor(
        self,
        row_count: int,
        last_id: int,
        head_hash: str,
        updated_utc: str,
    ) -> None:
        if self.anchor_path is None:
            return
        self.anchor_path.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "version": 2,
            "row_count": int(row_count),
            "last_id": int(last_id),
            "head_hash": head_hash,
            "updated_utc": updated_utc,
        }
        if self._hmac_key is not None:
            payload["anchor_mac"] = self._compute_anchor_mac(
                self._hmac_key, int(row_count), int(last_id), head_hash, updated_utc
            )
        tmp = self.anchor_path.with_suffix(self.anchor_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
        tmp.replace(self.anchor_path)

    def _get_last_hash(self, cursor: sqlite3.Cursor) -> str:
        cursor.execute("SELECT row_hash FROM audit_log ORDER BY id DESC LIMIT 1")
        row = cursor.fetchone()
        return row[0] if row else self.GENESIS_HASH

    def log(
        self,
        event_type: AuditEventType,
        detail: Dict[str, Any],
        camera_id: Optional[str] = None,
        track_id: Optional[int] = None
    ) -> None:
        """Log an event securely with hash-chaining."""
        timestamp_utc = datetime.now(timezone.utc).isoformat()
        detail_json = json.dumps(detail, sort_keys=True)
        
        with self._lock:
            try:
                with closing(sqlite3.connect(self.db_path)) as conn:
                    cursor = conn.cursor()
                    prev_hash = self._get_last_hash(cursor)
                    row_hash = self._compute_hash(
                        timestamp_utc,
                        event_type.value,
                        detail_json,
                        prev_hash,
                        camera_id=camera_id,
                        track_id=track_id,
                    )

                    cursor.execute("""
                        INSERT INTO audit_log
                        (timestamp_utc, event_type, camera_id, track_id, detail_json, prev_hash, row_hash)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                    """, (timestamp_utc, event_type.value, camera_id, track_id, detail_json, prev_hash, row_hash))
                    last_id = int(cursor.lastrowid or 0)
                    cursor.execute("SELECT COUNT(*) FROM audit_log")
                    row_count = int(cursor.fetchone()[0])
                    conn.commit()
                    self._write_anchor(row_count, last_id, row_hash, timestamp_utc)
            except Exception as e:
                logger.error(f"Failed to write to audit log: {e}")

    def get_logs(self, limit: int = 100, offset: int = 0) -> List[Dict[str, Any]]:
        """Retrieve recent logs, primarily for UI viewing."""
        logs = []
        with self._lock:
            try:
                with closing(sqlite3.connect(self.db_path)) as conn:
                    conn.row_factory = sqlite3.Row
                    cursor = conn.cursor()
                    cursor.execute("""
                        SELECT * FROM audit_log 
                        ORDER BY id DESC LIMIT ? OFFSET ?
                    """, (limit, offset))
                    
                    for row in cursor.fetchall():
                        detail_obj = json.loads(row["detail_json"])
                        logs.append({
                            "id": row["id"],
                            "timestamp_utc": row["timestamp_utc"],
                            "timestamp": row["timestamp_utc"],
                            "event_type": row["event_type"],
                            "camera_id": row["camera_id"],
                            "track_id": row["track_id"],
                            "detail": detail_obj,
                            "details": detail_obj,
                            "valid": True # Verification is separate
                        })
            except Exception as e:
                logger.error(f"Failed to read audit log: {e}")
        return logs

    def clear(self) -> None:
        """Clear all audit log entries."""
        with self._lock:
            try:
                with closing(sqlite3.connect(self.db_path)) as conn:
                    cursor = conn.cursor()
                    cursor.execute("DELETE FROM audit_log")
                    conn.commit()
                    self._write_anchor(0, 0, self.GENESIS_HASH, datetime.now(timezone.utc).isoformat())
            except Exception as e:
                logger.error(f"Failed to clear audit log: {e}")

    def verify_chain(
        self,
        hmac_key: Optional[Union[bytes, str]] = None,
        anchor_path: Optional[Union[Path, str]] = None,
        require_anchor: bool = False,
    ) -> Tuple[bool, Optional[str]]:
        """Verify audit log integrity by recalculating all hashes and optional external anchor.

        Returns ``(is_valid, error_message)``.
        """
        eff_key = self._normalize_key(hmac_key) if hmac_key is not None else self._hmac_key
        eff_anchor = Path(anchor_path) if anchor_path is not None else self.anchor_path

        with self._lock:
            try:
                with closing(sqlite3.connect(self.db_path)) as conn:
                    conn.row_factory = sqlite3.Row
                    cursor = conn.cursor()
                    cursor.execute("SELECT * FROM audit_log ORDER BY id ASC")

                    expected_prev = self.GENESIS_HASH
                    row_count = 0
                    last_id = 0
                    for row in cursor.fetchall():
                        if not hmac.compare_digest(row["prev_hash"], expected_prev):
                            return False, f"Broken chain at row {row['id']}: prev_hash mismatch"

                        computed_hash = self._compute_hash(
                            row["timestamp_utc"],
                            row["event_type"],
                            row["detail_json"],
                            row["prev_hash"],
                            camera_id=row["camera_id"],
                            track_id=row["track_id"],
                            hmac_key=eff_key,
                        )

                        if not hmac.compare_digest(row["row_hash"], computed_hash):
                            return False, f"Tampered data at row {row['id']}: row_hash mismatch"

                        expected_prev = computed_hash
                        row_count += 1
                        last_id = int(row["id"])

                if eff_anchor is not None:
                    if not eff_anchor.exists():
                        if require_anchor:
                            return False, f"Missing external audit anchor: {eff_anchor}"
                    else:
                        anchor = json.loads(eff_anchor.read_text(encoding="utf-8"))
                        if eff_key is not None:
                            mac = anchor.get("anchor_mac", "")
                            exp_mac = self._compute_anchor_mac(
                                eff_key,
                                int(anchor.get("row_count", -1)),
                                int(anchor.get("last_id", -1)),
                                str(anchor.get("head_hash", "")),
                                str(anchor.get("updated_utc", "")),
                            )
                            if not hmac.compare_digest(str(mac), exp_mac):
                                return False, "External audit anchor MAC verification failed"
                        if int(anchor.get("row_count", -1)) != row_count:
                            return False, (
                                f"Audit truncation/insertion detected against anchor: "
                                f"expected {anchor.get('row_count')} rows, found {row_count}"
                            )
                        if row_count > 0 and int(anchor.get("last_id", -1)) != last_id:
                            return False, (
                                f"Audit last_id mismatch against anchor: "
                                f"expected {anchor.get('last_id')}, found {last_id}"
                            )
                        if not hmac.compare_digest(str(anchor.get("head_hash", "")), expected_prev):
                            return False, "Audit head_hash mismatch against external anchor"
                elif require_anchor:
                    return False, "No external anchor configured"

                return True, None
            except Exception as e:
                logger.error(f"Failed to verify audit log: {e}")
                return False, str(e)


    def export_as_json(self, output_path: str) -> None:
        """Export the audit log to a human-readable JSON format."""
        with self._lock:
            try:
                with closing(sqlite3.connect(self.db_path)) as conn:
                    cursor = conn.cursor()
                    cursor.execute("SELECT id, timestamp_utc, event_type, camera_id, track_id, detail_json FROM audit_log ORDER BY id ASC")
                    entries = []
                    for row in cursor:
                        entries.append({
                            "id": row[0],
                            "timestamp": row[1],
                            "event": row[2],
                            "camera_id": row[3],
                            "track_id": row[4],
                            "detail": json.loads(row[5])
                        })
                with open(output_path, "w", encoding="utf-8") as f:
                    json.dump(entries, f, indent=4)
            except Exception as e:
                logger.error(f"Failed to export audit log: {e}")
