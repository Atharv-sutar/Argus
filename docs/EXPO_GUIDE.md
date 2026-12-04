# Argus — Project Expo Quick Reference & Tech Guide

> **Quick-scan guide for presenting Argus at a Project Expo**: project pitch, how ReID/storage/comparison work under the hood, and a grouped breakdown of every technology in the stack.

---

## 1. Project Introduction (30-Second Pitch)

**Argus** is an AI-powered **real-time multi-camera surveillance and person re-identification (ReID) operations center**. Instead of running heavy AI models blindly on every connected camera 24/7, Argus tracks a human-selected person on one active camera and uses a **camera topology graph** to search only physically reachable neighboring cameras (`R1 -> R2 -> R3`) when the person leaves view.

**Why it stands out:**
- **Smart Compute Scaling**: Runs full detection + tracking + ReID only on active and searching cameras, and auto-tunes precision (`FP16`/`TF32`), batch sizes, and engines (TensorRT / CUDA ONNX / PyTorch / CPU) from runtime hardware detection (`GTX`, `RTX`, or CPU).
- **Protected Identity Memory**: Separates operator-confirmed target anchors from auto-collected angles so crowds or bystanders cannot hijack the target lock ("anti-scoop" protection).
- **End-to-End Investigation Ready**: Streams live feeds to a web dashboard, records continuous NVR clips, logs a tamper-evident SHA-256 audit trail, and exports forensic MP4 + ZIP evidence bundles.

---

## 2. How the System Works

### End-to-End Pipeline Flow

1. **Single-Camera Tracking Loop**
   ```text
   Camera Frame -> YOLO11 Person Detection -> BoT-SORT Tracking -> Target Lock Check -> ReID Match -> Annotated MJPEG Stream
   ```
2. **Cross-Camera Recovery Loop (When Target Exits View)**
   ```text
   Target Lost -> SearchManager Activates Hop Radius (R1 -> R2 -> R3)
       -> Batched YOLO + ReID on Reachable Neighbors (Gated by Min Physical Transit Time)
       -> Multi-Frame EvidenceEngine Confirms Identity + Margin -> Active Camera Handoff
   ```

---

### A. How Person Re-Identification (ReID) Works

ReID recognizes the *same person* across different cameras, angles, and tracker ID resets using clothing and body appearance rather than motion alone:

1. **Quality Gating (`CropQualityEvaluator`)**: Before running ReID, candidate bounding-box crops are checked for minimum pixel dimensions (`16x35`), valid aspect ratio, and Laplacian edge sharpness (`min_sharpness: 12.0`) to ignore severe blur or tiny fragments.
2. **Aspect-Preserved Letterboxing**: Each crop is padded with border replication (`cv2.BORDER_REPLICATE`) to a `1:2` (`256x128`) tensor without squashing proportions, converted to RGB, and normalized with ImageNet mean/std while preserving natural clothing color cues.
3. **Multi-Part Feature Extraction**: The extractor (`person_reid_youtu` 768-D by default, or OSNet / MobileNetV3) turns crops into numerical vectors. When building or evaluating detailed anchors, it batches **Full Body**, **Upper Torso (top 55%)**, and **Lower Body (bottom 45%)** crops and fuses them (`0.60 * full + 0.25 * upper + 0.15 * lower`).
4. **L2 Normalization & Event-Driven Cadence**: Every embedding vector is L2-normalized (`||v|| = 1`). During stable tracking, ReID runs periodically to save GPU/CPU compute, automatically switching to every-frame extraction during occlusion, uncertainty, target loss, or multi-camera search.

---

### B. How Target Data Is Stored

Argus uses a **two-tier protected gallery** in memory backed by **FAISS + SQLite + disk storage**:

1. **Trusted Gallery (`trusted_gallery`, up to 50 samples)**: Stores human-verified crops from the operator's initial click, target corrections, and manual `+ Angle` captures, anchored in an immutable `TargetIdentityAnchor` with discrete `ViewCluster` centroids so auto-updates cannot drift away from the original person.
2. **Provisional Gallery (`provisional_gallery`, total gallery cap `100`)**: Automatically enrolls high-confidence sightings (`auto_add_threshold: 0.74`) to adapt to walking poses and lighting changes across cameras, tagged by track ID so mistaken entries can be cleanly rolled back.
3. **FAISS Vector Index (`FaissVectorStore`)**: Indexes all L2-normalized target embeddings in `IndexIDMap(IndexFlatIP)` for fast inner-product vector lookup across saved identities.
4. **SQLite & File-System Persistence**:
   - **`data/identities.db` (`SQLiteVectorStore`)**: Persists Base64-encoded `float32` embeddings alongside target gallery metadata JSON across restarts.
   - **`data/gallery_crops/`**: Stores raw cropped target images for visual operator review and gallery rebuild verification.
   - **`cases/` & `cases/audit.db`**: Stores case metadata, video timeline annotations, and a SHA-256 hash-chained `AuditLogger` table plus exported ZIP/MP4 evidence under `exports/` and 24/7 NVR clips under `recordings/`.

---

### C. How Targets Are Compared (Matching & Anti-Scoop Protection)

To avoid locking onto look-alike bystanders during occlusion or camera transitions, target comparison applies four layered safeguards:

1. **Cosine Similarity via Vector Dot Product**: Because every stored and candidate embedding is L2-normalized, similarity reduces to fast vectorized NumPy dot products (`np.dot(gallery_matrix, candidate_vec)`) against both the trusted matrix and provisional matrix.
2. **Trusted-Anchor Capping & Body-Region Scoring**:
   - During multi-track batch scoring (`match_batch_details`), provisional auto-similarity (`auto_sim`) is capped at `manual_sim + 0.05` whenever manual anchors exist so auto-added frames never outvote human seeds.
   - Detailed candidate verification (`evaluate_candidate_crop`) weights Full/Anchor (`0.35`), Upper Torso (`0.40`), Best Reference (`0.15`), and Lower Body (`0.10`), plus provisional top-2 mean (`30%` blend when available).
3. **Multi-Frame Margin & Evidence Consensus (`EvidenceEngine`)**: A candidate must beat thresholds (`match_threshold: 0.60`, `reacquisition_threshold: 0.65`), lead the runner-up person by `min_margin: 0.10`, and sustain consensus across multiple frames (`confirmation_frames: 3`) before locking or triggering cross-camera handoff.
4. **Bystander Disqualification & Physical Transit Gating**: Non-target tracks previously seen co-present with the target in the same camera are disqualified as bystanders ("Anti-Scoop"), and neighboring cameras reject matches occurring faster than the graph's shortest physical transit time.

---

## 3. Technologies Used (Grouped Quick Reference)

### Computer Vision & AI Inference

- **YOLO11 (`ultralytics`)** : Detects people in camera frames with bounding boxes; auto-selects `.engine`, `.pt`, or `.onnx` weights for the GPU/CPU.
- **BoT-SORT** : Tracks per-camera person IDs across frames using a Kalman filter, optical-flow motion compensation (GMC), and appearance EMA.
- **SciPy (`linear_sum_assignment`)** : Solves optimal 1-to-1 Hungarian assignment between active trajectories and incoming person detections.
- **person_reid_youtu (`ONNX`)** : Default 768-D ReID network extracting discriminative appearance vectors to re-identify targets across cameras.
- **OSNet (`x1.0` / `x0.25`)** : Multi-scale PyTorch ReID backbones auto-selected for high-VRAM GPUs or compact CPU environments.
- **MobileNetV3-Small (`torchvision`)** : Lightweight 576-D feature extractor fallback for constrained hardware profiles.
- **OpenCV (`cv2`)** : Captures webcam/RTSP/video feeds (MJPG), checks blur, pads crops, draws tracking overlays, and encodes JPEG/MP4 media.
- **PyTorch & TorchVision** : Executes neural inference on CUDA, MPS, or CPU with adaptive FP16/TF32 precision scaling.
- **ONNX Runtime & NVIDIA TensorRT (Optional)** : Accelerates YOLO/ReID via CUDA, TensorRT (when installed), or CPU providers with cached engines (`models/trt_cache`).
- **NumPy** : Vectorizes L2 normalization, cosine similarity dot products, IoU matrices, and tensor preprocessing without Python loops.

### Data, Vector Search & Persistence

- **FAISS (`IndexFlatIP` + `IndexIDMap`)** : In-memory vector index performing fast inner-product (cosine) search over target appearance embeddings.
- **SQLite (`sqlite3`)** : Embedded DB persisting embeddings (`data/identities.db`), gallery JSON, annotations, NVR indexes, and audit logs (`cases/audit.db`).
- **PyYAML & JSON** : Stores system thresholds (`configs/default.yaml`), camera topology graphs (`configs/camera_graph.json`), and case metadata.
- **Local NVR & Evidence Export (`zipfile` + `hashlib`)** : Records 300s rotating MP4 segments (`recordings/`), target clips, and SHA-256 verified ZIP bundles (`exports/`).

### Backend & Multi-Camera Orchestration

- **Python (`threading` & `ThreadPoolExecutor`)** : Runs parallel frame acquisition, batched cross-camera AI inference, and background video recording writers.
- **ThreadingHTTPServer (Python stdlib)** : Serves the web dashboard, REST APIs, MJPEG feeds, and live SSE telemetry on port `8765` with zero heavy framework deps.
- **Graph Search Manager (`Topology BFS`)** : Expands camera search by hop distance (`R1 -> R2 -> R3`), gated by minimum physical transit time between cameras.

### Frontend & Operator Dashboard

- **HTML5 & CSS3** : Builds the dark-mode Live Matrix grid, HUD telemetry chips, playback scrubber, gallery panel, and case modals.
- **Vanilla JavaScript (ES6+)** : Handles target click/clear controls, keyboard shortcuts, REST calls, and capped (`<= 3`) MJPEG connections.
- **HTML5 Canvas 2D** : Renders the interactive Topology Map editor, search radius rings, and live cross-camera transit paths.
- **MJPEG & Server-Sent Events (SSE)** : Streams low-latency video tiles over HTTP and pushes real-time state, FPS, and search telemetry (`/api/stream/events`).

### Launchers & Quality Assurance

- **PowerShell & Batch (`run.ps1` / `run.bat`)** : One-click launchers that manage `.venv`, verify dependencies, log GPU/CPU tiers, and open the dashboard.
- **Pytest** : Executes automated unit and integration tests (`tests/unit`, `tests/integration`) covering ReID, topology, playback, and HTTP APIs.

---

## 4. 1-Minute Expo Demo Script

1. **Launch Demo**: Run `.\run.ps1 --video-dir "test_footage/EPFL campus"` (or `.\run.ps1` for live webcams) to open `http://127.0.0.1:8765`.
2. **Select Target**: Point out active/standby feeds, then **`Shift+Click`** a person in `campus4_c0` to seed `target_0` in the Trusted Gallery.
3. **Explain ReID & Storage**: Show the right-hand **Target Gallery** (Manual anchor vs Auto-enrolled crops) and explain cosine comparison + anti-scoop margin guards.
4. **Show Topology Handoff**: Switch to **Topology View** (press `2`) to show adjacent hop search (`R = 1`), minimum transit time edges, and live transit trail updates as the person crosses cameras.
5. **Clear & Switch Live**: Press `c` (or click **Clear**) to purge the target gallery cleanly, and highlight how hardware profiling dynamically scales models and NVR/forensic export keeps evidence intact.
