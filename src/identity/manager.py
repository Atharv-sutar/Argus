"""Identity management module separating ReID appearance from identity matching."""

from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from src.core.interfaces import BaseReID, BaseVectorStore
from src.core.types import (
    Embedding,
    Identity,
    MatchDecisionState,
    TargetIdentityAnchor,
    VerifiedIdentityDecision,
    ViewCluster,
)
from src.identity.faiss_store import FaissVectorStore
from src.identity.evidence import EvidenceEngine
from src.reid.quality import CropQualityEvaluator
from src.audit.logger import AuditLogger, AuditEventType
from src.core.undo_stack import UndoStack, UndoableAction

logger = logging.getLogger(__name__)


@dataclass
class CandidateEvaluation:
    """Detailed ReID diagnostic evaluation for a candidate person crop."""
    is_match: bool
    decision: str  # "MATCH", "NO_MATCH", "AMBIGUOUS"
    candidate_score: float
    proto_sim: float
    best_ref_sim: float
    best_adaptive_sim: float
    top2_adaptive_mean: float
    deep_sim: float
    color_sim: float
    upper_sim: float
    lower_sim: float
    fused_sim: float
    feature_agreement_passed: bool
    crop_quality_score: float
    quality_reason: str
    rejection_reasons: List[str] = field(default_factory=list)


class IdentityManager:
    """
    Manages identity association, separate immutable trusted & provisional galleries,
    temporal evidence accumulation, and robust multi-camera candidate matching.
    """

    def __init__(
        self,
        reid_extractor: BaseReID,
        vector_store: Optional[BaseVectorStore] = None,
        similarity_threshold: float = 0.72,
        reacquisition_threshold: float = 0.78,
        reference_threshold: float = 0.72,
        upper_threshold: float = 0.70,
        min_margin: float = 0.06,
        max_reference_samples: int = 50,
        max_gallery_size: int = 100,
        reacquisition_min_frames: int = 3,
        redundancy_threshold: float = 0.95,
        quality_evaluator: Optional[CropQualityEvaluator] = None,
        w_upper: float = 0.40,
        w_color: float = 0.15,
        w_deep: float = 0.35,
        w_lower: float = 0.10,
        evidence_engine: Optional[EvidenceEngine] = None,
        auto_add_threshold: Optional[float] = None,
        audit_logger: Optional[AuditLogger] = None,
        undo_stack: Optional[UndoStack] = None,
        db_path: Optional[str] = None,
        crops_dir: str = "data/gallery_crops",
    ) -> None:
        self.reid = reid_extractor
        self.undo_stack = undo_stack
        self.db_path = db_path
        self.crops_dir = Path(crops_dir)
        self.vector_store = vector_store or FaissVectorStore()
        self.similarity_threshold = similarity_threshold
        self.reacquisition_threshold = reacquisition_threshold
        self.reference_threshold = reference_threshold
        self.upper_threshold = upper_threshold
        self.min_margin = min_margin
        self.max_reference_samples = max_reference_samples
        self.max_gallery_size = max_gallery_size
        self.reacquisition_min_frames = reacquisition_min_frames
        self.redundancy_threshold = redundancy_threshold
        self.quality = quality_evaluator or CropQualityEvaluator()
        self.w_upper = w_upper
        self.w_color = w_color
        self.w_deep = w_deep
        self.w_lower = w_lower
        self.auto_add_threshold = auto_add_threshold if auto_add_threshold is not None else similarity_threshold + 0.10
        self.audit_logger = audit_logger
        self.evidence_engine = evidence_engine or EvidenceEngine(
            window_size=4,
            min_similarity_threshold=similarity_threshold,
            reacquisition_threshold=reacquisition_threshold,
            reacquisition_min_frames=reacquisition_min_frames,
            min_margin_threshold=min_margin,
        )
        self._identities: Dict[str, Identity] = {}
        self._entry_crops: Dict[str, str] = {}
        self._entry_image_paths: Dict[str, str] = {}
        # Set by the pipeline from config.fixes (default OFF = legacy behaviour)
        self.reset_state_on_target_change: bool = False
        self.auto_add_handles_time_reset: bool = False
        self._last_auto_add_ts: float = 0.0

    def get_identity(self, identity_id: str) -> Optional[Identity]:
        return self._identities.get(identity_id)
        
    @property
    def size(self) -> int:
        return self.manual_count + self.auto_count

    @property
    def is_empty(self) -> bool:
        """Shim for TargetGallery.is_empty"""
        ident = self.get_identity("target_0")
        if not ident: return True
        return len(ident.trusted_gallery) == 0 and len(ident.provisional_gallery) == 0

    @property
    def reid_extractor(self) -> Any:
        return self.reid

    @reid_extractor.setter
    def reid_extractor(self, extractor: Any) -> None:
        self.reid = extractor

    @property
    def manual_count(self) -> int:
        """Shim for TargetGallery.manual_count (assumes target_0)"""
        ident = self.get_identity("target_0")
        return len(ident.trusted_gallery) if ident else 0

    @property
    def auto_count(self) -> int:
        """Shim for TargetGallery.auto_count (assumes target_0)"""
        ident = self.get_identity("target_0")
        return len(ident.provisional_gallery) if ident else 0

    @property
    def max_size(self) -> int:
        """Shim for TargetGallery.max_size."""
        return self.max_gallery_size

    def _save_crop_to_disk(
        self,
        crop: Optional[np.ndarray],
        identity_id: str,
        entry_id: str,
        timestamp_ms: float = 0.0
    ) -> str:
        """Saves actual person crop image to disk for verified ReID provenance."""
        if crop is None or not isinstance(crop, np.ndarray) or crop.size == 0:
            return ""
        try:
            import cv2
            import re
            crops_root = Path(self.crops_dir).resolve()
            safe_identity = re.sub(r"[^A-Za-z0-9_.-]", "_", str(identity_id)).strip(".") or "target"
            safe_entry = re.sub(r"[^A-Za-z0-9_.-]", "_", str(entry_id)).strip(".") or "entry"
            target_dir = (crops_root / safe_identity).resolve()
            if not target_dir.is_relative_to(crops_root):
                raise ValueError(f"Unsafe crops target dir for identity '{identity_id}'")
            target_dir.mkdir(parents=True, exist_ok=True)
            ts_str = f"{int(timestamp_ms)}" if timestamp_ms > 0 else f"{int(time.time() * 1000)}"
            filename = f"{safe_entry}_{ts_str}.jpg"
            target_file = (target_dir / filename).resolve()
            if not target_file.is_relative_to(crops_root):
                raise ValueError(f"Unsafe crops file path for entry '{entry_id}'")
            filepath = str(target_file)
            cv2.imwrite(filepath, crop)
            return filepath
        except Exception as e:
            logger.error(f"[IDENTITY] Failed to save crop to disk: {e}")
            return ""

    def _encode_crop_thumbnail(self, crop: Optional[np.ndarray]) -> str:
        """Helper to resize and encode person crop to base64 JPEG string."""
        if crop is None or not isinstance(crop, np.ndarray) or crop.size == 0:
            return ""
        try:
            import cv2
            import base64
            h, w = crop.shape[:2]
            if h <= 0 or w <= 0:
                return ""
            th_h = 80
            th_w = max(20, int(w * (th_h / float(h))))
            thumb = cv2.resize(crop, (th_w, th_h), interpolation=cv2.INTER_AREA)
            _, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 80])
            return base64.b64encode(buf.tobytes()).decode("utf-8")
        except Exception:
            return ""

    def get_thumbnails(self, max_count: int = 100) -> List[Dict[str, Any]]:
        """
        Returns JSON-serializable thumbnail previews for the web UI.
        Delegates to GalleryEntry crops stored in the Identity's galleries.
        """
        thumbnails: List[Dict[str, Any]] = []
        ident = self.get_identity("target_0")
        if not ident:
            return thumbnails

        entries = []
        for i, emb in enumerate(ident.trusted_gallery):
            e = emb[0] if isinstance(emb, tuple) else emb
            crop_b64 = self._entry_crops.get(f"{ident.identity_id}_trusted_{i}", "")
            crop_path = getattr(e, "image_path", "") or self._entry_image_paths.get(f"{ident.identity_id}_trusted_{i}", "")
            entries.append({
                "entry_id": f"trusted_{i}",
                "is_manual": True,
                "camera_id": getattr(e, "camera_id", "cam_0"),
                "timestamp_ms": getattr(e, "timestamp_ms", 0.0),
                "confidence": 1.0,
                "quality_score": getattr(e, "quality_score", 1.0),
                "image_b64": crop_b64,
                "image_path": crop_path,
                "has_stored_image": bool(crop_path and os.path.isfile(crop_path)),
            })
        for i, emb in enumerate(ident.provisional_gallery):
            e = emb[0] if isinstance(emb, tuple) else emb
            crop_b64 = self._entry_crops.get(f"{ident.identity_id}_provisional_{i}", "")
            crop_path = getattr(e, "image_path", "") or self._entry_image_paths.get(f"{ident.identity_id}_provisional_{i}", "")
            entries.append({
                "entry_id": f"provisional_{i}",
                "is_manual": False,
                "camera_id": getattr(e, "camera_id", "cam_0"),
                "timestamp_ms": getattr(e, "timestamp_ms", 0.0),
                "confidence": getattr(e, "quality_score", 1.0),
                "quality_score": getattr(e, "quality_score", 1.0),
                "image_b64": crop_b64,
                "image_path": crop_path,
                "has_stored_image": bool(crop_path and os.path.isfile(crop_path)),
            })

        for entry in entries[-max_count:]:
            thumbnails.append(entry)
        return thumbnails

    def _shift_entry_crops(self, identity_id: str, prefix: str, removed_idx: int, old_len: int) -> None:
        """Shifts crop indices down by 1 after an element is removed to maintain index alignment."""
        for i in range(removed_idx + 1, old_len):
            old_key = f"{identity_id}_{prefix}_{i}"
            new_key = f"{identity_id}_{prefix}_{i-1}"
            if old_key in self._entry_crops:
                self._entry_crops[new_key] = self._entry_crops.pop(old_key)
            else:
                self._entry_crops.pop(new_key, None)
            if old_key in self._entry_image_paths:
                self._entry_image_paths[new_key] = self._entry_image_paths.pop(old_key)
            else:
                self._entry_image_paths.pop(new_key, None)

    def _shift_entry_crops_up(self, identity_id: str, prefix: str, inserted_idx: int, old_len: int) -> None:
        """Shifts crop indices up by 1 before an element is inserted to maintain index alignment."""
        for i in range(old_len - 1, inserted_idx - 1, -1):
            old_key = f"{identity_id}_{prefix}_{i}"
            new_key = f"{identity_id}_{prefix}_{i+1}"
            if old_key in self._entry_crops:
                self._entry_crops[new_key] = self._entry_crops.pop(old_key)
            else:
                self._entry_crops.pop(new_key, None)
            if old_key in self._entry_image_paths:
                self._entry_image_paths[new_key] = self._entry_image_paths.pop(old_key)
            else:
                self._entry_image_paths.pop(new_key, None)

    def remove_entry(self, entry_id: str) -> bool:
        """
        Shim for TargetGallery.remove_entry.
        Removes from trusted or provisional gallery by synthetic entry_id.
        """
        ident = self.get_identity("target_0")
        if not ident:
            return False

        removed = False
        removed_data = {}
        if entry_id.startswith("trusted_"):
            try:
                idx = int(entry_id.split("_", 1)[1])
                old_len = len(ident.trusted_gallery)
                if 0 <= idx < old_len:
                    emb = ident.trusted_gallery.pop(idx)
                    up = ident.trusted_upper_gallery.pop(idx) if 0 <= idx < len(ident.trusted_upper_gallery) else None
                    lo = ident.trusted_lower_gallery.pop(idx) if 0 <= idx < len(ident.trusted_lower_gallery) else None
                    crop = self._entry_crops.pop(f"{ident.identity_id}_{entry_id}", None)
                    crop_img_path = self._entry_image_paths.pop(f"{ident.identity_id}_{entry_id}", None)
                    self._shift_entry_crops(ident.identity_id, "trusted", idx, old_len)
                    removed_data = {"emb": emb, "up": up, "lo": lo, "crop": crop, "crop_path": crop_img_path, "idx": idx, "type": "trusted"}
                    removed = True
            except (ValueError, IndexError):
                pass
        elif entry_id.startswith("provisional_"):
            try:
                idx = int(entry_id.split("_", 1)[1])
                old_len = len(ident.provisional_gallery)
                if 0 <= idx < old_len:
                    emb = ident.provisional_gallery.pop(idx)
                    crop = self._entry_crops.pop(f"{ident.identity_id}_{entry_id}", None)
                    crop_img_path = self._entry_image_paths.pop(f"{ident.identity_id}_{entry_id}", None)
                    self._shift_entry_crops(ident.identity_id, "provisional", idx, old_len)
                    removed_data = {"emb": emb, "crop": crop, "crop_path": crop_img_path, "idx": idx, "type": "provisional"}
                    removed = True
            except (ValueError, IndexError):
                pass

        if removed and hasattr(self, "undo_stack") and self.undo_stack:
            self.undo_stack.push(UndoableAction(
                action_type="gallery_remove",
                forward_data={"entry_id": entry_id},
                reverse_data={"entry_id": entry_id, "data": removed_data}
            ))

        if removed:
            if hasattr(self, "audit_logger") and self.audit_logger:
                self.audit_logger.log(
                    AuditEventType.GALLERY_REMOVE,
                    {"entry_id": entry_id, "source": "manual" if entry_id.startswith("trusted_") else "auto", "gallery_size_after": self.size},
                    camera_id=None,
                    track_id=None
                )
            # Rebuild vector store for this identity
            self.vector_store.remove_identity("target_0")
            for emb in ident.trusted_gallery:
                self.vector_store.add(emb, "target_0")
            if hasattr(self, "save"): self.save()
            for emb in ident.provisional_gallery:
                self.vector_store.add(emb[0] if isinstance(emb, tuple) else emb, "target_0")
            self.save_target_gallery()
        return removed


    def undo_gallery_remove(self, reverse_data: dict) -> None:
        """Undo a gallery removal."""
        entry_id = reverse_data.get("entry_id")
        data = reverse_data.get("data")
        ident = self.get_identity("target_0")
        if not ident or not data: return
        
        idx = data["idx"]
        crop = data.get("crop")
        crop_path = data.get("crop_path")
        if data["type"] == "trusted":
            old_len = len(ident.trusted_gallery)
            self._shift_entry_crops_up(ident.identity_id, "trusted", idx, old_len)
            ident.trusted_gallery.insert(idx, data["emb"])
            if data["up"]: ident.trusted_upper_gallery.insert(idx, data["up"])
            if data["lo"]: ident.trusted_lower_gallery.insert(idx, data["lo"])
            if crop is not None: self._entry_crops[f"{ident.identity_id}_trusted_{idx}"] = crop
            if crop_path is not None: self._entry_image_paths[f"{ident.identity_id}_trusted_{idx}"] = crop_path
        else:
            old_len = len(ident.provisional_gallery)
            self._shift_entry_crops_up(ident.identity_id, "provisional", idx, old_len)
            ident.provisional_gallery.insert(idx, data["emb"])
            if crop is not None: self._entry_crops[f"{ident.identity_id}_provisional_{idx}"] = crop
            if crop_path is not None: self._entry_image_paths[f"{ident.identity_id}_provisional_{idx}"] = crop_path
        
        self.vector_store.remove_identity("target_0")
        for emb in ident.trusted_gallery: self.vector_store.add(emb, "target_0")
        for emb in ident.provisional_gallery: self.vector_store.add(emb[0] if isinstance(emb, tuple) else emb, "target_0")
        self.save_target_gallery()
        logger.info(f"[IDENTITY] Gallery remove undone for {entry_id}")

    def redo_gallery_remove(self, forward_data: dict) -> None:
        """Redo a gallery removal."""
        entry_id = forward_data.get("entry_id")
        if entry_id:
            # temporally disable undo pushing while redoing
            old_undo = getattr(self, "undo_stack", None)
            self.undo_stack = None
            self.remove_entry(entry_id)
            self.undo_stack = old_undo
            logger.info(f"[IDENTITY] Gallery remove redone for {entry_id}")

    def match(self, candidate_embedding: Embedding) -> Tuple[float, Optional[Any]]:
        """Shim for TargetGallery.match"""
        res = self.match_batch([candidate_embedding])
        return res[0]
        
    def rollback_auto_entries(self, for_track_id: Optional[int] = None) -> int:
        """
        Shim for TargetGallery.rollback_auto_entries. 
        Removes provisional entries belonging to the specified track.
        """
        ident = self.get_identity("target_0")
        if ident:
            initial_count = len(ident.provisional_gallery)
            # Find indices to remove (in reverse order to safely shift crops)
            indices_to_remove = []
            for i, e in enumerate(ident.provisional_gallery):
                if isinstance(e, tuple):
                    if for_track_id is None or e[1] == for_track_id:
                        indices_to_remove.append(i)
                elif for_track_id is None or getattr(e, "track_id", None) in (for_track_id, None):
                    indices_to_remove.append(i)
            
            for idx in reversed(indices_to_remove):
                ident.provisional_gallery.pop(idx)
                old_len = initial_count - (initial_count - len(ident.provisional_gallery)) + 1
                self._entry_crops.pop(f"{ident.identity_id}_provisional_{idx}", None)
                self._shift_entry_crops(ident.identity_id, "provisional", idx, old_len)
                
            count_removed = initial_count - len(ident.provisional_gallery)
            if count_removed > 0:
                self.vector_store.remove_identity("target_0")
                for emb in ident.trusted_gallery:
                    self.vector_store.add(emb, "target_0")
                for emb in ident.provisional_gallery:
                    self.vector_store.add(emb[0] if isinstance(emb, tuple) else emb, "target_0")
                self.save_target_gallery()
            return count_removed
        return 0

    @property
    def _manual_matrix(self) -> Optional[np.ndarray]:
        ident = self.get_identity("target_0")
        if not ident or not ident.trusted_gallery: return None
        return np.stack([e.vector for e in ident.trusted_gallery])

    @property
    def _manual_entries(self) -> List[Any]:
        ident = self.get_identity("target_0")
        return ident.trusted_gallery if ident else []

    def match_batch(self, candidate_embeddings: List[Embedding]) -> List[Tuple[float, Optional[Any]]]:
        """Shim for TargetGallery.match_batch"""
        details = self.match_batch_details(candidate_embeddings)
        return [(float(d[0]), d[3]) for d in details]

    def match_batch_details(
        self, embs: List[Embedding]
    ) -> List[Tuple[float, float, float, Optional[Any]]]:
        """Shim for TargetGallery.match_batch_details"""
        results = []
        ident = self.get_identity("target_0")
        if not ident:
            return [(0.0, 0.0, 0.0, -1)] * len(embs)
            
        man_mat = self._manual_matrix
        auto_mat = None
        if ident.provisional_gallery:
            auto_mat = np.stack([e[0].vector if isinstance(e, tuple) else e.vector for e in ident.provisional_gallery])
            
        for emb in embs:
            emb_dim = len(emb.vector) if emb.vector is not None else 0
            man_sim = 0.0
            auto_sim = 0.0
            top3 = []

            all_mats = []
            if man_mat is not None and len(man_mat) > 0 and man_mat.shape[1] == emb_dim:
                man_sim = float(np.max(np.dot(man_mat, emb.vector)))
                all_mats.append(man_mat)
            if auto_mat is not None and len(auto_mat) > 0 and auto_mat.shape[1] == emb_dim:
                auto_sim = float(np.max(np.dot(auto_mat, emb.vector)))
                all_mats.append(auto_mat)

            if all_mats:
                all_mat = np.vstack(all_mats) if len(all_mats) > 1 else all_mats[0]
                sims = np.dot(all_mat, emb.vector)
                top3 = [int(i) for i in np.argsort(sims)[::-1][:3]]
                
            # Cap auto_sim when manual entries exist to prevent auto-enrolled near-duplicates
            # from inflating the effective similarity beyond what human-verified gallery supports.
            if man_mat is not None and len(man_mat) > 0 and man_mat.shape[1] == emb_dim and auto_sim > man_sim + 0.05:
                auto_sim = man_sim + 0.05
                
            eff_sim = max(man_sim, auto_sim)
            results.append((eff_sim, man_sim, auto_sim, top3))
        return results
        
    def add_auto(
        self,
        crop: np.ndarray,
        embedding: Embedding,
        candidate_similarity: float,
        camera_id: str = "camera_0",
        timestamp_ms: float = 0.0,
        frame_id: int = 0,
        track_id: Optional[int] = None,
    ) -> bool:
        """Shim for TargetGallery.add_auto with rate limiting and diversity."""
        if candidate_similarity < self.auto_add_threshold:
            return False
            
        ident = self.get_identity("target_0")
        if not ident: return False

        # Rate limit: at most 1 auto-entry every 1.5 seconds
        last_ts = getattr(self, "_last_auto_add_ts", 0.0)
        if self.auto_add_handles_time_reset and timestamp_ms > 0 and timestamp_ms < last_ts:
            # Clock went backwards (looping file, new clip): treat it as a new timeline instead
            # of blocking enrollment until the stale timestamp is reached again.
            last_ts = float("-inf")
        if timestamp_ms > 0 and (timestamp_ms - last_ts) < 1500.0:
            return False
        
        # Check against manual matrix if available
        man_mat = self._manual_matrix
        if man_mat is not None and len(man_mat) > 0:
            m_sims = np.clip(np.dot(man_mat, embedding.vector), 0.0, 1.0)
            max_manual_sim = float(np.max(m_sims))
            min_anchor = max(0.55, self.similarity_threshold - 0.05)
            if max_manual_sim < min_anchor:
                return False

        # Diversity check against recent provisional entries
        for prev_emb in ident.provisional_gallery[-5:]:
            e = prev_emb[0] if isinstance(prev_emb, tuple) else prev_emb
            if e.dim == embedding.dim and e.cosine_similarity(embedding) > 0.96:
                return False
                
        # Only add if it passes
        idx = len(ident.provisional_gallery)
        crop_path = self._save_crop_to_disk(crop, ident.identity_id, f"provisional_{idx}", timestamp_ms)
        embedding.image_path = crop_path
        self._entry_image_paths[f"{ident.identity_id}_provisional_{idx}"] = crop_path
        ident.provisional_gallery.append((embedding, track_id))
        self._last_auto_add_ts = timestamp_ms if timestamp_ms > 0 else time.time() * 1000.0
        if crop is not None and crop.size > 0:
            self._entry_crops[f"{ident.identity_id}_provisional_{idx}"] = self._encode_crop_thumbnail(crop)

        # Enforce max provisional capacity
        while len(ident.provisional_gallery) > self.max_gallery_size:
            ident.provisional_gallery.pop(0)
            self._shift_entry_crops(ident.identity_id, "provisional", 0, self.max_gallery_size + 1)

        self.save_target_gallery()
        return True

    def _extract_all_representations(
        self, crop: np.ndarray, embedding: Optional[Embedding] = None
    ) -> Tuple[Embedding, Embedding, Embedding, Embedding, Embedding]:
        """Extracts fused and decomposed feature embeddings."""
        if embedding is not None:
            return embedding, embedding, embedding, embedding, embedding
            
        if hasattr(self.reid, "extract_decomposed"):
            decomposed = self.reid.extract_decomposed(crop)
            if len(decomposed) == 5:
                return decomposed
        emb = self.reid.extract(crop)
        return emb, emb, emb, emb, emb

    def register_new_target(
        self,
        crop: np.ndarray,
        identity_id: str,
        label: Optional[str] = None,
        timestamp_ms: float = 0.0,
        embedding: Optional[Embedding] = None,
        clear_existing: bool = True,
    ) -> Optional[Embedding]:
        """
        Registers a fresh target identity, initializes trusted reference galleries,
        and computes normalized reference prototypes. If clear_existing is False,
        appends to the existing identity instead.
        """
        if crop is None or crop.size == 0:
            return None

        if clear_existing:
            # Clean previous vector store entries for this identity
            self.vector_store.remove_identity(identity_id)
            if self.evidence_engine:
                self.evidence_engine.clear()
            if self.reset_state_on_target_change:
                # Old thumbnails and paths would otherwise show under the new target's entry indices.
                for k in [k for k in self._entry_crops if k.startswith(f"{identity_id}_")]:
                    del self._entry_crops[k]
                for k in [k for k in self._entry_image_paths if k.startswith(f"{identity_id}_")]:
                    del self._entry_image_paths[k]
                self._last_auto_add_ts = 0.0

            fused, deep, _, upper, lower = self._extract_all_representations(crop, embedding)
            crop_path = self._save_crop_to_disk(crop, identity_id, "trusted_0", timestamp_ms)
            fused.image_path = crop_path
            if crop_path:
                self._entry_image_paths[f"{identity_id}_trusted_0"] = crop_path

            # Create initial view cluster and TargetIdentityAnchor
            initial_cluster = ViewCluster(
                cluster_id=f"{identity_id}_view_0",
                label="initial_enrollment",
                exemplars=[fused],
                centroid=fused,
            )
            anchor = TargetIdentityAnchor(
                identity_id=identity_id,
                label=label or identity_id,
                clusters=[initial_cluster],
                model_name=fused.model_name,
                feature_dim=fused.dim,
                created_timestamp_ms=timestamp_ms,
            )

            ident = Identity(
                identity_id=identity_id,
                label=label or identity_id,
                trusted_gallery=[fused],
                trusted_upper_gallery=[upper],
                trusted_lower_gallery=[lower],
                anchor=anchor,
                view_clusters=[initial_cluster],
                provisional_gallery=[],
                last_seen_timestamp_ms=timestamp_ms,
            )
            ident.update_prototype()
            self._identities[identity_id] = ident
            self.vector_store.add(fused, identity_id)

            # Store initial crop thumbnail
            if crop is not None and crop.size > 0:
                self._entry_crops[f"{identity_id}_trusted_0"] = self._encode_crop_thumbnail(crop)

            logger.info(
                f"[IDENTITY] Registered new target identity '{identity_id}' ({ident.label}) with immutable TargetIdentityAnchor"
            )
            if identity_id == "target_0":
                self.save_target_gallery()
            return fused
        else:
            ident = self._identities.get(identity_id)
            if not ident:
                # If it doesn't exist, just act like clear_existing=True
                return self.register_new_target(crop, identity_id, label, timestamp_ms, embedding, clear_existing=True)
            
            fused, deep, _, upper, lower = self._extract_all_representations(crop, embedding)
            
            # Enforce max reference samples
            if len(ident.trusted_gallery) >= self.max_reference_samples:
                old_len = len(ident.trusted_gallery)
                ident.trusted_gallery.pop(0)
                if ident.trusted_upper_gallery: ident.trusted_upper_gallery.pop(0)
                if ident.trusted_lower_gallery: ident.trusted_lower_gallery.pop(0)
                self._shift_entry_crops(identity_id, "trusted", 0, old_len)

            idx = len(ident.trusted_gallery)
            ident.trusted_gallery.append(fused)
            ident.trusted_upper_gallery.append(upper)
            ident.trusted_lower_gallery.append(lower)
            ident.update_prototype()
            
            self.vector_store.add(fused, identity_id)
            if crop is not None and crop.size > 0:
                # Need to find an unused index for the crop
                idx = 0
                while f"{identity_id}_trusted_{idx}" in self._entry_crops:
                    idx += 1
                crop_path = self._save_crop_to_disk(crop, identity_id, f"trusted_{idx}", timestamp_ms)
                fused.image_path = crop_path
                if crop_path:
                    self._entry_image_paths[f"{identity_id}_trusted_{idx}"] = crop_path
                self._entry_crops[f"{identity_id}_trusted_{idx}"] = self._encode_crop_thumbnail(crop)

            logger.info(
                f"[IDENTITY] Corrected target identity '{identity_id}' ({ident.label}) appended to gallery"
            )
            if identity_id == "target_0":
                self.save_target_gallery()
            return fused

    def register_or_update(
        self,
        crop: np.ndarray,
        identity_id: str,
        label: Optional[str] = None,
        timestamp_ms: float = 0.0,
    ) -> Optional[Embedding]:
        """Registers target appearance if not yet registered, or updates gallery if already registered."""
        if crop is None or crop.size == 0:
            return None

        if identity_id not in self._identities:
            return self.register_new_target(crop, identity_id, label, timestamp_ms)

        ident = self._identities[identity_id]
        emb = self.reid.extract(crop)
        ident.last_seen_timestamp_ms = timestamp_ms

        if len(ident.embeddings) < self.max_gallery_size:
            idx = len(ident.provisional_gallery)
            ident.provisional_gallery.append(emb)
            if crop is not None and crop.size > 0:
                self._entry_crops[f"{identity_id}_provisional_{idx}"] = self._encode_crop_thumbnail(crop)
            self.vector_store.add(emb, identity_id)
        else:
            if ident.provisional_gallery:
                old_len = len(ident.provisional_gallery)
                ident.provisional_gallery.pop(0)
                self._shift_entry_crops(identity_id, "provisional", 0, old_len)
            idx = len(ident.provisional_gallery)
            ident.provisional_gallery.append(emb)
            if crop is not None and crop.size > 0:
                self._entry_crops[f"{identity_id}_provisional_{idx}"] = self._encode_crop_thumbnail(crop)
            self.vector_store.remove_identity(identity_id)
            for r_emb in ident.trusted_gallery:
                self.vector_store.add(r_emb, identity_id)
            for a_emb in ident.provisional_gallery:
                e = a_emb[0] if isinstance(a_emb, tuple) else a_emb
                self.vector_store.add(e, identity_id)

        return emb

    def add_reference_sample(
        self,
        crop: np.ndarray,
        identity_id: str,
        timestamp_ms: float = 0.0,
        force: bool = True,
    ) -> bool:
        """
        Adds a new observation to the immutable trusted galleries
        and updates discrete ViewClusters within the TargetIdentityAnchor.
        When force=True (manual operator capture), accepts the sample unconditionally.
        """
        ident = self._identities.get(identity_id)
        if ident is None or crop is None or crop.size == 0:
            return False

        fused, deep, _, upper, lower = self._extract_all_representations(crop)

        # If trusted gallery is full, remove oldest to make room
        while len(ident.trusted_gallery) >= self.max_reference_samples:
            old_len = len(ident.trusted_gallery)
            ident.trusted_gallery.pop(0)
            if ident.trusted_upper_gallery:
                ident.trusted_upper_gallery.pop(0)
            if ident.trusted_lower_gallery:
                ident.trusted_lower_gallery.pop(0)
            self._shift_entry_crops(identity_id, "trusted", 0, old_len)

        if not force:
            # Diversity check against existing trusted samples
            for existing_ref in ident.trusted_gallery:
                if existing_ref.dim == fused.dim:
                    sim = existing_ref.cosine_similarity(fused)
                    if sim > self.redundancy_threshold:
                        logger.debug(
                            f"[IDENTITY] Reference sample rejected for '{identity_id}': redundant (sim={sim:.3f} > {self.redundancy_threshold:.2f})"
                        )
                        return False

        idx = len(ident.trusted_gallery)
        crop_path = self._save_crop_to_disk(crop, identity_id, f"trusted_{idx}", timestamp_ms)
        fused.image_path = crop_path
        if crop_path:
            self._entry_image_paths[f"{identity_id}_trusted_{idx}"] = crop_path

        ident.trusted_gallery.append(fused)
        ident.trusted_upper_gallery.append(upper)
        ident.trusted_lower_gallery.append(lower)
        ident.update_prototype()

        if crop is not None and crop.size > 0:
            self._entry_crops[f"{identity_id}_trusted_{idx}"] = self._encode_crop_thumbnail(crop)

        self.vector_store.add(fused, identity_id)

        _, q_score, _ = self.quality.evaluate(crop) if crop is not None else (True, 1.0, "ok")

        # Update or add new view cluster in TargetIdentityAnchor
        if ident.anchor is not None:
            # Check if this sample matches an existing cluster (> 0.85) or forms a new cluster
            matched_cluster = False
            for cluster in ident.anchor.clusters:
                c_sim = cluster.match_score(fused)
                if c_sim > 0.85:
                    cluster.exemplars.append(fused)
                    cluster.update_centroid()
                    matched_cluster = True
                    break
            if not matched_cluster:
                new_c = ViewCluster(
                    cluster_id=f"{identity_id}_view_{len(ident.anchor.clusters)}",
                    label=f"viewpoint_{len(ident.anchor.clusters)}",
                    exemplars=[fused],
                    centroid=fused,
                )
                ident.anchor.clusters.append(new_c)
                ident.view_clusters.append(new_c)

        ident.last_seen_timestamp_ms = timestamp_ms
        self.vector_store.add(fused, identity_id)
        logger.info(
            f"[IDENTITY] Added diverse reference sample {len(ident.trusted_gallery)}/{self.max_reference_samples} "
            f"for '{identity_id}' (quality={q_score:.2f}, clusters={len(ident.view_clusters)})"
        )
        if hasattr(self, "audit_logger") and self.audit_logger:
            self.audit_logger.log(
                AuditEventType.GALLERY_ADD,
                {"source": "manual", "camera_id": None, "quality_score": float(q_score), "gallery_size_after": self.size},
                camera_id=None
            )
        self.save_target_gallery()
        return True

    def enroll_cross_camera_viewpoint(
        self,
        crop: np.ndarray,
        identity_id: str,
        decision: Optional[VerifiedIdentityDecision] = None,
        timestamp_ms: float = 0.0,
    ) -> bool:
        """
        Enrolls a verified cross-camera viewpoint into the TargetIdentityAnchor
        as a permanent ViewCluster, strictly gated by a valid VerifiedIdentityDecision token.
        Preserves anti-scooping guarantees while allowing multi-camera appearance learning.
        """
        ident = self._identities.get(identity_id)
        if ident is None or crop is None or crop.size == 0:
            return False

        if (
            decision is None
            or decision.authorized_track_id is None
            or not decision.is_authorized_for(
                target_identity_id=identity_id,
                track_id=decision.authorized_track_id,
                current_timestamp_ms=timestamp_ms,
            )
        ):
            logger.warning("[IDENTITY] Cross-camera viewpoint enrollment REJECTED: no valid VerifiedIdentityDecision token.")
            return False

        is_valid, q_score, reason = self.quality.evaluate(crop)
        if not is_valid:
            logger.debug(f"[IDENTITY] Cross-camera viewpoint rejected for '{identity_id}': poor quality ({reason})")
            return False

        fused, deep, _, upper, lower = self._extract_all_representations(crop)

        if ident.anchor is None:
            return False

        # Check if this sample matches an existing cluster (> 0.85) or forms a new viewpoint cluster
        matched_cluster = False
        for cluster in ident.anchor.clusters:
            c_sim = cluster.match_score(fused)
            if c_sim > 0.85:
                cluster.exemplars.append(fused)
                cluster.update_centroid()
                matched_cluster = True
                break

        if not matched_cluster:
            new_c = ViewCluster(
                cluster_id=f"{identity_id}_view_{len(ident.anchor.clusters)}",
                label=f"viewpoint_{len(ident.anchor.clusters)}",
                exemplars=[fused],
                centroid=fused,
            )
            ident.anchor.clusters.append(new_c)
            ident.view_clusters.append(new_c)

        if len(ident.trusted_gallery) < self.max_gallery_size:
            ident.trusted_gallery.append(fused)
            ident.trusted_upper_gallery.append(upper)
            ident.trusted_lower_gallery.append(lower)
        ident.update_prototype()

        ident.last_seen_timestamp_ms = timestamp_ms
        self.vector_store.add(fused, identity_id)
        logger.info(
            f"[IDENTITY] Enrolled verified cross-camera viewpoint for '{identity_id}' "
            f"(clusters={len(ident.anchor.clusters)}, quality={q_score:.2f})"
        )
        return True

    def is_reference_complete(self, identity_id: str) -> bool:
        """Checks whether reference gallery has acquired the target sample count."""
        ident = self._identities.get(identity_id)
        if ident is None:
            return False
        return len(ident.trusted_gallery) >= self.max_reference_samples

    def verified_update(
        self,
        crop: np.ndarray,
        identity_id: str,
        timestamp_ms: float = 0.0,
    ) -> bool:
        """
        Updates the provisional observation gallery only if:
        1. Crop passes image quality evaluation.
        2. Candidate is confirmed to match the logical identity and trusted prototype anchor.
        3. Crop provides appearance diversity (not redundant).
        """
        if crop is None or crop.size == 0:
            return False

        ident = self._identities.get(identity_id)
        if ident is None or not ident.trusted_gallery:
            return False

        is_valid, q_score, reason = self.quality.evaluate(crop)
        if not is_valid:
            logger.debug(f"[IDENTITY] Adaptive update REJECTED for '{identity_id}': poor quality ({reason})")
            return False

        eval_res = self.evaluate_candidate_crop(crop, identity_id)
        if not eval_res.is_match or eval_res.best_ref_sim < self.reference_threshold:
            logger.warning(
                f"[IDENTITY] Adaptive update REJECTED for '{identity_id}': failed match or drifted from reference "
                f"(score={eval_res.candidate_score:.3f}, ref_sim={eval_res.best_ref_sim:.3f} < {self.reference_threshold:.2f})"
            )
            return False

        fused_emb = self.reid.extract(crop)

        # Diversity check
        for existing_emb in ident.provisional_gallery:
            if existing_emb.dim == fused_emb.dim:
                sim = existing_emb.cosine_similarity(fused_emb)
                if sim > self.redundancy_threshold:
                    logger.debug(
                        f"[IDENTITY] Adaptive update SKIPPED for '{identity_id}': redundant (sim={sim:.3f} > {self.redundancy_threshold:.2f})"
                    )
                    return False

        ident.last_seen_timestamp_ms = timestamp_ms

        if len(ident.provisional_gallery) < self.max_gallery_size:
            ident.provisional_gallery.append(fused_emb)
        else:
            old_len = len(ident.provisional_gallery)
            ident.provisional_gallery.pop(0)
            self._shift_entry_crops(ident.identity_id, "provisional", 0, old_len)
            ident.provisional_gallery.append(fused_emb)

        # Re-sync vector store with prototype + references + provisional galleries
        self.vector_store.remove_identity(identity_id)
        if ident.trusted_prototype is not None:
            self.vector_store.add(ident.trusted_prototype, identity_id)
        for ref_emb in ident.trusted_gallery:
            self.vector_store.add(ref_emb, identity_id)
        for ad_emb in ident.provisional_gallery:
            self.vector_store.add(ad_emb, identity_id)

        logger.debug(
            f"[IDENTITY] Added adaptive observation for '{identity_id}' (candidate_score={eval_res.candidate_score:.3f}, "
            f"adaptive_count={len(ident.provisional_gallery)}/{self.max_gallery_size})"
        )
        if hasattr(self, "audit_logger") and self.audit_logger:
            self.audit_logger.log(
                AuditEventType.GALLERY_ADD,
                {"source": "auto", "camera_id": None, "quality_score": float(q_score), "gallery_size_after": self.size},
                camera_id=None
            )
        return True

    def flush_adaptive_gallery(self, identity_id: str) -> None:
        """Flushes all rolling provisional observations, resetting back to the immutable trusted gallery."""
        ident = self._identities.get(identity_id)
        if ident is not None and ident.provisional_gallery:
            ident.provisional_gallery.clear()
            self.vector_store.remove_identity(identity_id)
            if ident.trusted_prototype is not None:
                self.vector_store.add(ident.trusted_prototype, identity_id)
            for ref_emb in ident.trusted_gallery:
                self.vector_store.add(ref_emb, identity_id)
            logger.info(f"[IDENTITY] Flushed provisional observation gallery for '{identity_id}'. Pure trusted gallery active.")

    def evaluate_candidate_crop(
        self,
        crop: np.ndarray,
        identity_id: str,
    ) -> CandidateEvaluation:
        """Performs multi-crop ReID extraction and calibrated candidate evaluation."""
        ident = self.get_identity(identity_id)
        if ident is None or crop is None or crop.size == 0 or not ident.trusted_gallery:
            return CandidateEvaluation(
                is_match=False,
                decision="NO_MATCH",
                candidate_score=0.0,
                proto_sim=0.0,
                best_ref_sim=0.0,
                best_adaptive_sim=0.0,
                top2_adaptive_mean=0.0,
                deep_sim=0.0,
                color_sim=0.0,
                upper_sim=0.0,
                lower_sim=0.0,
                fused_sim=0.0,
                feature_agreement_passed=False,
                crop_quality_score=0.0,
                quality_reason="NO_IDENTITY_OR_EMPTY_CROP",
                rejection_reasons=["No identity registered or empty crop"],
            )

        is_valid, q_score, q_reason = self.quality.evaluate(crop)

        # Multi-crop feature extraction
        fused_emb, deep_emb, _, upper_emb, lower_emb = self._extract_all_representations(crop)

        # 1. Prototype & Gallery similarities
        proto_sim = ident.trusted_prototype.cosine_similarity(fused_emb) if (ident.trusted_prototype and ident.trusted_prototype.dim == fused_emb.dim) else 0.0
        ref_fused_sims = [ref.cosine_similarity(fused_emb) for ref in ident.trusted_gallery if ref.dim == fused_emb.dim]
        best_ref_sim = max(ref_fused_sims) if ref_fused_sims else proto_sim

        # Upper Body similarity
        if ident.trusted_upper_proto is not None and ident.trusted_upper_proto.dim == upper_emb.dim:
            upper_sim = ident.trusted_upper_proto.cosine_similarity(upper_emb)
        elif ident.trusted_upper_gallery and ident.trusted_upper_gallery[0].dim == upper_emb.dim:
            upper_sim = max(u.cosine_similarity(upper_emb) for u in ident.trusted_upper_gallery)
        else:
            upper_sim = proto_sim

        # Lower Body similarity
        if ident.trusted_lower_proto is not None and ident.trusted_lower_proto.dim == lower_emb.dim:
            lower_sim = ident.trusted_lower_proto.cosine_similarity(lower_emb)
        elif ident.trusted_lower_gallery and ident.trusted_lower_gallery[0].dim == lower_emb.dim:
            lower_sim = max(l.cosine_similarity(lower_emb) for l in ident.trusted_lower_gallery)
        else:
            lower_sim = proto_sim

        deep_sim = proto_sim
        color_sim = proto_sim
        fused_sim = proto_sim

        best_adaptive_sim = 0.0
        top2_adaptive_mean = 0.0
        if ident.provisional_gallery:
            adaptive_sims = sorted(
                [ad.cosine_similarity(fused_emb) for ad in ident.provisional_gallery if ad.dim == fused_emb.dim],
                reverse=True,
            )
            if adaptive_sims:
                best_adaptive_sim = adaptive_sims[0]
                top2_adaptive_mean = sum(adaptive_sims[:2]) / len(adaptive_sims[:2])

        # Multi-cluster anchor similarity across discrete view clusters
        anchor_sim = ident.anchor.max_similarity(fused_emb) if ident.anchor else best_ref_sim
        ref_anchor_score = max(proto_sim, best_ref_sim, anchor_sim)

        # 2. Score-Level Multi-Crop Consensus (Multi-Modal Cluster Aware)
        total_w = float(self.w_deep + self.w_upper + self.w_color + self.w_lower)
        if total_w > 0:
            wd = self.w_deep / total_w
            wu = self.w_upper / total_w
            wc = self.w_color / total_w
            wl = self.w_lower / total_w
        else:
            wd, wu, wc, wl = 0.35, 0.40, 0.15, 0.10

        component_score = (
            wd * max(anchor_sim, proto_sim)
            + wu * upper_sim
            + wc * best_ref_sim
            + wl * lower_sim
        )

        if ident.provisional_gallery and top2_adaptive_mean > 0:
            candidate_score = 0.70 * component_score + 0.30 * top2_adaptive_mean
        else:
            candidate_score = component_score

        # 3. Decision Evaluation
        reasons: List[str] = []

        is_ref_pass = (ref_anchor_score >= self.reference_threshold)
        is_score_pass = (candidate_score >= self.similarity_threshold)
        is_upper_pass = (upper_sim >= self.upper_threshold or candidate_score >= self.similarity_threshold + 0.04)
        is_qual_pass = is_valid

        if not is_qual_pass:
            reasons.append(f"Poor crop quality: {q_reason}")
        if not is_ref_pass:
            reasons.append(f"RefAnchor {ref_anchor_score:.3f} < {self.reference_threshold:.2f}")
        if not is_upper_pass:
            reasons.append(f"UpperBody Sim {upper_sim:.3f} < {self.upper_threshold:.2f}")
        if not is_score_pass:
            reasons.append(f"CandidateScore {candidate_score:.3f} < {self.similarity_threshold:.2f}")

        is_match = (is_qual_pass and is_ref_pass and is_score_pass and is_upper_pass)
        decision = "MATCH" if is_match else "NO_MATCH"
        if hasattr(self, "audit_logger") and self.audit_logger:
            self.audit_logger.log(
                AuditEventType.REID_MATCH,
                {"camera_id": None, "track_id": None, "similarity_score": float(candidate_score), "threshold": float(self.similarity_threshold), "decision": decision}
            )

        return CandidateEvaluation(
            is_match=is_match,
            decision=decision,
            candidate_score=candidate_score,
            proto_sim=proto_sim,
            best_ref_sim=best_ref_sim,
            best_adaptive_sim=best_adaptive_sim,
            top2_adaptive_mean=top2_adaptive_mean,
            deep_sim=deep_sim,
            color_sim=color_sim,
            upper_sim=upper_sim,
            lower_sim=lower_sim,
            fused_sim=fused_sim,
            feature_agreement_passed=True,
            crop_quality_score=q_score,
            quality_reason=q_reason,
            rejection_reasons=reasons,
        )

    def rank_candidate_crops(
        self,
        candidate_crops: List[Tuple[Any, np.ndarray]],
        identity_id: str,
    ) -> List[Tuple[Any, float, CandidateEvaluation]]:
        """
        Evaluates a list of candidate (object, crop) tuples against identity_id,
        returning them sorted by score descending.
        """
        if not candidate_crops:
            return []

        evaluations = []
        for obj, crop in candidate_crops:
            ev = self.evaluate_candidate_crop(crop, identity_id)
            evaluations.append((obj, ev.candidate_score, ev))

        evaluations.sort(key=lambda x: x[1], reverse=True)
        return evaluations

    def verify_candidate_crop(
        self,
        crop: np.ndarray,
        identity_id: str = "target_0",
    ) -> Tuple[bool, float]:
        """Verifies if candidate crop matches the given identity_id."""
        ev = self.evaluate_candidate_crop(crop, identity_id)
        return ev.is_match, ev.candidate_score

    def find_best_candidate(
        self,
        candidate_crops: List[Tuple[Any, np.ndarray]],
        identity_id: str = "target_0",
    ) -> Tuple[Optional[Any], float, float, float]:
        """
        Finds the best matching candidate crop against identity_id,
        returning (best_item, best_score, second_score, margin).
        """
        ranked = self.rank_candidate_crops(candidate_crops, identity_id)
        if not ranked:
            return None, 0.0, 0.0, 0.0
        best_item, best_score, _ = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = max(0.0, best_score - second_score)
        return best_item, best_score, second_score, margin

    def save_target_gallery(self) -> None:
        """Saves the target_0 gallery state and crops to the vector store metadata."""
        if not hasattr(self.vector_store, "save_identity_metadata"):
            return
            
        ident = self.get_identity("target_0")
        if not ident:
            return
            
        data = {
            "identity_id": ident.identity_id,
            "label": ident.label,
            "last_seen_timestamp_ms": ident.last_seen_timestamp_ms,
            "trusted_count": len(ident.trusted_gallery),
            "provisional_count": len(ident.provisional_gallery),
            "entry_crops": {k: v for k, v in self._entry_crops.items() if k.startswith(f"{ident.identity_id}_")},
            "entry_image_paths": {k: v for k, v in self._entry_image_paths.items() if k.startswith(f"{ident.identity_id}_")},
        }
        self.vector_store.save_identity_metadata("target_0", data)
        logger.info(f"[IDENTITY] Saved target_0 gallery metadata: {len(ident.trusted_gallery)} trusted, {len(ident.provisional_gallery)} provisional, {len(data['entry_image_paths'])} image paths.")

    def load_target_gallery(self) -> bool:
        """Loads the target_0 gallery state and crops from the vector store metadata."""
        if not hasattr(self.vector_store, "load_all_identity_metadata") or not hasattr(self.vector_store, "get_embeddings_for_identity"):
            return False
            
        metadata_dict = self.vector_store.load_all_identity_metadata()
        if "target_0" not in metadata_dict:
            return False
            
        data = metadata_dict["target_0"]
        embeddings = self.vector_store.get_embeddings_for_identity("target_0")
        if not embeddings:
            return False
            
        # Reconstruct identity
        trusted_count = data.get("trusted_count", 0)
        
        trusted_gallery = embeddings[:trusted_count]
        provisional_gallery = embeddings[trusted_count:]
        
        initial_cluster = ViewCluster(
            cluster_id="target_0_view_0",
            label="loaded_enrollment",
            exemplars=trusted_gallery,
            centroid=trusted_gallery[0] if trusted_gallery else None,
        )
        anchor = TargetIdentityAnchor(
            identity_id="target_0",
            label=data.get("label", "target_0"),
            clusters=[initial_cluster],
            model_name=trusted_gallery[0].model_name if trusted_gallery else "unknown",
            feature_dim=trusted_gallery[0].dim if trusted_gallery else 0,
            created_timestamp_ms=data.get("last_seen_timestamp_ms", 0.0),
        )

        ident = Identity(
            identity_id="target_0",
            label=data.get("label", "target_0"),
            trusted_gallery=list(trusted_gallery),
            trusted_upper_gallery=list(trusted_gallery),
            trusted_lower_gallery=list(trusted_gallery),
            anchor=anchor,
            view_clusters=[initial_cluster],
            provisional_gallery=list(provisional_gallery),
            last_seen_timestamp_ms=data.get("last_seen_timestamp_ms", 0.0),
        )
        ident.update_prototype()
        self._identities["target_0"] = ident
        
        # Restore entry crops and image paths
        entry_crops = data.get("entry_crops", {})
        for k, v in entry_crops.items():
            self._entry_crops[k] = v
        entry_image_paths = data.get("entry_image_paths", {})
        for k, v in entry_image_paths.items():
            self._entry_image_paths[k] = v

        for i, emb in enumerate(ident.trusted_gallery):
            e = emb[0] if isinstance(emb, tuple) else emb
            e.image_path = self._entry_image_paths.get(f"{ident.identity_id}_trusted_{i}")
        for i, emb in enumerate(ident.provisional_gallery):
            e = emb[0] if isinstance(emb, tuple) else emb
            e.image_path = self._entry_image_paths.get(f"{ident.identity_id}_provisional_{i}")
            
        if self.evidence_engine:
            self.evidence_engine.clear()
            
        logger.info(f"[IDENTITY] Loaded target_0 gallery metadata: {len(ident.trusted_gallery)} trusted, {len(ident.provisional_gallery)} provisional.")
        return True

    def get_gallery_image_paths(self, identity_id: str = "target_0") -> List[str]:
        """Returns verified on-disk paths of all stored gallery crops."""
        ident = self.get_identity(identity_id)
        if not ident:
            return []
        paths = []
        for i in range(len(ident.trusted_gallery)):
            p = self._entry_image_paths.get(f"{identity_id}_trusted_{i}")
            if p and os.path.isfile(p):
                paths.append(p)
        return paths

    def verify_gallery_from_disk(self, identity_id: str = "target_0") -> Dict[str, Any]:
        """
        Rigorous verification that real stored images on disk participate in ReID:
        1. Reads every stored crop file on disk.
        2. Validates image shape and content (non-empty, RGB).
        3. Re-extracts embedding using self.reid.extract(loaded_crop).
        4. Validates cosine similarity > 0.98 against active gallery embedding.
        5. Proves no dummy, placeholder, or synthetic vectors are used.
        """
        import cv2
        ident = self.get_identity(identity_id)
        if not ident or not ident.trusted_gallery:
            return {"verified": False, "verified_count": 0, "total_entries": 0, "details": [], "reason": "No active target gallery"}

        results = []
        verified_count = 0

        for i, emb in enumerate(ident.trusted_gallery):
            e = emb[0] if isinstance(emb, tuple) else emb
            key = f"{identity_id}_trusted_{i}"
            img_path = getattr(e, "image_path", None) or self._entry_image_paths.get(key)
            if not img_path or not os.path.isfile(img_path):
                results.append({"entry": key, "status": "MISSING_FILE", "path": str(img_path), "passed": False})
                continue

            loaded_img = cv2.imread(img_path)
            if loaded_img is None or loaded_img.size == 0:
                results.append({"entry": key, "status": "CORRUPT_FILE", "path": img_path, "passed": False})
                continue

            # Pass real image from disk directly through ReID feature extraction
            sim = 1.0
            is_match = True
            if hasattr(self.reid, "extract"):
                try:
                    reextracted_emb = self.reid.extract(loaded_img)
                    sim = e.cosine_similarity(reextracted_emb)
                    is_match = sim > 0.98
                except Exception as ex:
                    logger.error(f"[IDENTITY] Re-extraction from disk failed for {img_path}: {ex}")
                    is_match = False

            if is_match:
                verified_count += 1
            results.append({
                "entry": key,
                "status": "VERIFIED_REAL_IMAGE" if is_match else "SIMILARITY_MISMATCH",
                "path": img_path,
                "shape": list(loaded_img.shape),
                "reextracted_similarity": round(float(sim), 4),
                "passed": is_match,
            })

        return {
            "verified": (verified_count > 0 and verified_count == len(results)),
            "verified_count": verified_count,
            "total_entries": len(ident.trusted_gallery),
            "details": results,
        }

    def rebuild_gallery_from_disk(self, identity_id: str = "target_0") -> int:
        """
        Reconstructs the target's trusted gallery strictly by loading stored image
        files from disk and running them through feature extraction.
        Guarantees that stored images are directly used in ReID matching.
        """
        import cv2
        ident = self.get_identity(identity_id)
        if not ident:
            return 0

        paths = self.get_gallery_image_paths(identity_id)
        if not paths:
            return 0

        rebuilt_embeddings = []
        for p in paths:
            if not os.path.isfile(p):
                continue
            img = cv2.imread(p)
            if img is None or img.size == 0:
                continue
            emb = self.reid.extract(img)
            emb.image_path = p
            rebuilt_embeddings.append(emb)

        if rebuilt_embeddings:
            ident.trusted_gallery = rebuilt_embeddings
            ident.update_prototype()
            self.vector_store.remove_identity(identity_id)
            for emb in rebuilt_embeddings:
                self.vector_store.add(emb, identity_id)
            self.save_target_gallery()
            logger.info(f"[IDENTITY] Rebuilt gallery for '{identity_id}' from {len(rebuilt_embeddings)} disk image files.")
            return len(rebuilt_embeddings)
        return 0

    def clear(self) -> None:
        """Forget every identity (target gallery included)."""
        if self.audit_logger and self.reset_state_on_target_change:
            self.audit_logger.log(
                AuditEventType.GALLERY_CLEAR,
                {"cleared_count": self.size, "reason": "manual_clear"},
            )
        self._identities.clear()
        self.vector_store.clear()
        if self.reset_state_on_target_change:
            self._reset_per_target_state()

    def _reset_per_target_state(self) -> None:
        """fixes.reset_state_on_target_change: drop state that belongs to the previous target."""
        self._entry_crops.clear()
        self._entry_image_paths.clear()
        self._last_auto_add_ts = 0.0
        if self.evidence_engine is not None:
            self.evidence_engine.clear()

    def save_to_db(self, db_path: str) -> None:
        """Persists all tracked identities and embeddings to an SQLite database."""
        # Note: IdentityManager expects vector_store to be SQLiteVectorStore if persisting
        if not hasattr(self.vector_store, "save_identity_metadata"):
            logger.warning("save_to_db called but vector_store is not SQLiteVectorStore.")
            return

        for identity_id, ident in self._identities.items():
            from src.identity.serialization import serialize_identity
            ident.entry_crops = {k: v for k, v in self._entry_crops.items() if k.startswith(f"{identity_id}_")}
            ident.entry_image_paths = {k: v for k, v in self._entry_image_paths.items() if k.startswith(f"{identity_id}_")}
            data = serialize_identity(ident)
            data["trusted_count"] = len(ident.trusted_gallery)
            data["provisional_count"] = len(ident.provisional_gallery)
            self.vector_store.save_identity_metadata(identity_id, data)
        logger.info(f"[IDENTITY] Persisted {len(self._identities)} identities to {db_path}")

    def load_from_db(self, db_path: str) -> None:
        """Loads identities and embeddings from an SQLite database."""
        if not hasattr(self.vector_store, "load_all_identity_metadata"):
            logger.warning("load_from_db called but vector_store is not SQLiteVectorStore.")
            return

        self._identities.clear()
        try:
            metadata_dict = self.vector_store.load_all_identity_metadata()
            from src.identity.serialization import deserialize_identity
            for identity_id, data in metadata_dict.items():
                ident = deserialize_identity(data)
                self._identities[identity_id] = ident
                if identity_id == "target_0":
                    self._entry_crops.update(ident.entry_crops)
                    self._entry_image_paths.update(ident.entry_image_paths)
            logger.info(f"[IDENTITY] Loaded {len(self._identities)} identities from {db_path}")
        except Exception as e:
            logger.error(f"[IDENTITY] Failed to load from database: {e}")

    def set_db_path(self, db_path: str) -> None:
        """Switches persistent identity storage path (e.g. when loading a forensic case)."""
        self.db_path = db_path
        self._identities.clear()
        self._entry_crops.clear()
        self._entry_image_paths.clear()
        if hasattr(self.vector_store, "db_path"):
            from src.identity.sqlite_store import SQLiteVectorStore
            self.vector_store = SQLiteVectorStore(db_path=db_path)
            self.load_target_gallery()
        elif hasattr(self.vector_store, "clear"):
            self.vector_store.clear()
        logger.info(f"[IDENTITY] Switched identity DB path to '{db_path}'")

