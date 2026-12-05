# Argus — IEEE Research Paper Reference & Findings Guide

> **Purpose**: A comprehensive, fact-checked, plagiarism-safe engineering and literature reference for preparing an **IEEE research manuscript** based on **Argus** (real-time multi-camera person tracking, topology-guided recovery, protected ReID, and forensic evidence logging).
>
> **Important**: Every performance figure, threshold, model metric, and failure mode recorded here has been verified directly against source files, configuration defaults, evaluation reports, and commit benchmarks in this repository. Recommended external experiments needed prior to peer-reviewed submission are explicitly separated in Section 7.

---

## 1. Choosing the Right IEEE Format & Template

IEEE publishes under three primary manuscript layouts. Submitting in the wrong document class or omitting format-specific metadata commonly triggers administrative desk rejection before peer review.

### 1.1 Format Comparison Matrix

| Criterion | IEEEtran Conference (Recommended First Target) | IEEE Transactions / Journals | IEEE Access (Open-Access Journal) |
| :--- | :--- | :--- | :--- |
| **LaTeX Document Class** | `\documentclass[conference]{IEEEtran}` | `\documentclass[journal,twoside]{IEEEtran}` | `\documentclass{ieeeaccess}` |
| **Target Venues** | IEEE conferences & symposia (e.g., AVSS, WACV workshops, CONECCT, INDICON, ICASSP/ICIP tracks) | Archival society journals (e.g., *IEEE T-IFS*, *IEEE TCSVT*, *IEEE TIP*, *IEEE Systems Journal*) | Multidisciplinary open-access journal (*IEEE Access*) |
| **Typical Page Budget** | Strict **4–6 pages** (including references; extra-page penalties apply) | Typically **8–12 pages** (hard caps often ~16 pages) | Flexible length (no strict page limit; APC fee applies) |
| **Author Photos & Bios** | **Not required** | Required **after final acceptance** | **Mandatory at initial submission** (omission causes return-to-author) |
| **Best Fit for Argus Today** | **Best immediate match** for an end-to-end systems + EPFL validation paper | Requires multi-dataset ablations (EPFL full sequences + MTMC benchmarks) | Strong match if adding thorough ablation + systems profiling |

### 1.2 Invariant IEEE Formatting Rules (All Venues)
1. **Layout & Typography**: Strict two-column, single-spaced layout in 10-pt Times Roman (or `IEEEtran` default Computer Modern/Times styling).
2. **Section Hierarchy**: Top-level sections use uppercase Roman numerals (`I. INTRODUCTION`, `II. RELATED WORK`, ...); subsections use `A.`, `B.`, etc.
3. **Citations**: Bracketed numeric citations numbered in order of first appearance (`[1]`, `[2]–[4]`), formatted via `IEEEtran.bst`.
4. **Equations**: Centered with flush-right consecutive numbering `(1)`, `(2)`.
5. **Mandatory AI Disclosure (IEEE PSPB Operations Manual, Section 8.2.1.B.10)**: Any AI-assisted text, code, or figure generation (beyond routine grammar/spell-checking) **must** be disclosed in the **Acknowledgments** section, naming the specific AI tool(s), affected sections, and extent of assistance. Authors retain full accountability for factual accuracy and originality.

---

## 2. Plagiarism, Self-Plagiarism & Literature Positioning Audit

### 2.1 IEEE CrossCheck / iThenticate Rules
- IEEE screens all submissions via the **IEEE CrossCheck** portal (powered by **iThenticate**) against IEEE Xplore, academic repositories, and billions of web pages (IEEE PSPB Operations Manual Section 8.2.1).
- IEEE does **not** publish a single universal similarity percentage cutoff; editors inspect block matches, unattributed method descriptions, and reused wording. Any verbatim lifting of descriptions from documentation or third-party papers risks immediate rejection or multi-year publication bans.

### 2.2 Critical Self-Plagiarism Warning (`Project_report_updated.docx`)
> [!WARNING]
> This repository contains an academic project report ([`Project_report_updated.docx`](file:///e:/MAJOR_PROJECT/Project/Project_report_updated.docx)) prepared for KLS Gogte Institute of Technology / VTU. If that report is archived in an institutional repository or checked by Turnitin/iThenticate, **copy-pasting paragraphs from its Abstract, Introduction, Literature Survey, Methodology, or Conclusion into an IEEE manuscript can trigger a high self-plagiarism match**.

**Mandatory Authoring Rule**:
- Write **100% fresh IEEE academic prose** for your paper rather than lifting sentences from `Project_report_updated.docx`, `README.md`, or `docs/*.md`.
- Note also **three factual discrepancies** identified when auditing `Project_report_updated.docx` against the codebase and published literature—**do not carry these errors into the IEEE paper**:
  1. **YOLO11 Citation Authors**: `Project_report_updated.docx` lists `A. Chaurasia` on YOLO11; the official Ultralytics YOLO11 citation is **Glenn Jocher and Jing Qiu (2024)** (Chaurasia co-authored earlier Ultralytics releases such as YOLOv8).
  2. **FAISS Publication Year & DOI**: `Project_report_updated.docx` cites `2021` without DOI; the exact IEEE record is Johnson, Douze, and Jégou, *"Billion-Scale Similarity Search with GPUs,"* *IEEE Trans. Big Data*, vol. 7, no. 3, pp. 535–547, **2021** (published online Early Access **2019**; DOI: `10.1109/TBDATA.2019.2921572`).
  3. **Online vs. Offline Multi-Part ReID Scoring**: `Project_report_updated.docx` implies that the `0.35 / 0.40 / 0.15 / 0.10` weighted decomposition runs on every live frame. In the actual codebase:
     - **Trusted Anchor Enrollment** (`TargetManager.start_new_investigation` → `IdentityManager.register_new_target` → `PyTorchReIDExtractor.extract_decomposed`) extracts and fuses **Full (0.60) + Upper 55% (0.25) + Lower 45% (0.15)** crops once per manual seed/correction, and stores separate upper/lower/full trusted embeddings.
     - **Offline / Detailed Diagnostic Verification** (`IdentityManager.evaluate_candidate_crop`) evaluates the `0.35 * max(anchor, proto) + 0.40 * upper + 0.15 * best_ref + 0.10 * lower` formula (blended `0.70 / 0.30` with provisional top-2 mean).
     - **Real-Time Multi-Camera Step Loop** (`MultiCameraPipeline._evaluate_active_camera_target` and `_match_candidates_against_gallery`) runs single-crop batched extraction (`extract_batch`) across active/search tracks and matches via `IdentityManager.match_batch_details()` (`np.dot` against trusted and provisional matrices with `auto_sim <= man_sim + 0.05` capping) to preserve real-time FPS.

### 2.3 Related Academic Literature & Novelty Positioning

To avoid novelty overlap and ground your **Section II (Related Work)** properly, contrast Argus against these verified peer-reviewed works:

| Research Area | Verified Reference | Core Method | How Argus Differs / Extends |
| :--- | :--- | :--- | :--- |
| **Camera Network Topology & Transit Modeling** | Javed et al., *CVIU* 2008 [1] | Learns inter-camera space-time & appearance transitions across non-overlapping views | Argus uses operator-editable directed/bidirectional topology graphs (`EdgeType`: `OVERLAP`, `ADJACENT`, `TRAVEL`) with explicit minimum physical transit-time gating prior to ReID execution. |
| **Distributed Active Camera Consensus** | Soto et al., *CVPR* 2009 [2]; Kamal et al., *CVPR* 2013 [3] | Distributed Kalman-consensus & self-configuring camera network tracking | Argus executes selective hop-radius expansion (`R1 -> R2 -> R3`) on a single-node adaptive host, keeping non-searching feeds in lightweight standby decoding. |
| **Global MTMC Spatio-Temporal Graphs** | Cheng et al. (*ReST*), *ICCV* 2023 [4]; Ristani & Tomasi, *CVPR* 2018 [5] | Offline/batch global graph association & appearance-motion clustering across all cameras | Argus is **online, single-target, operator-initiated**, avoiding all-camera AI inference via event-driven ReID cadence and hop-bounded activation. |
| **Operator-in-the-Loop Multi-Camera ReID** | Navaneet et al., *IEEE T-IFS* 2020 [6] | Sequential human-in-the-loop candidate ranking and multi-camera feature fusion | Argus adds automated confident handoffs (`>= 0.65`), rate-limited uncertain prompts (`max 1/search`, `20 s` cooldown), and two-tier Trusted vs. Provisional anti-scoop protection. |
| **Tracking-by-Detection & MOT** | Zhang et al. (*ByteTrack*), *ECCV* 2022 [7]; Aharon et al. (*BoT-SORT*), 2022 [8]; Du et al. (*StrongSORT*), *IEEE TMM* 2023 [9] | Two-stage low/high-conf association, `[xc,yc,w,h]` Kalman + GMC + EMA appearance | Argus adopts BoT-SORT, identifies and fixes Stage-1 cost-threshold inversion and duplicate-frame Kalman drift, and profiles CPU GMC overhead vs. static CCTV deployment. |
| **ReID Backbones & Normalization** | Zhou et al. (*OSNet*), *ICCV* 2019 [10]; Pan et al. (*IBN-Net*), *ECCV* 2018 [11]; Jin et al. (*SNR*), *CVPR* 2020 [12]; Oquab et al. (*DINOv2*), *TMLR* 2024 [13] | Omni-scale CNNs, Instance-Batch Norm, style restitution, self-supervised ViTs | Argus empirically demonstrates severe cross-camera cosine collapse in OSNet on EPFL Campus4, high cost in DINOv2, negative impact of CLAHE/Gray-World, and superior separation with ResNet-50-IBN (`person_reid_youtu`). |
| **EPFL Benchmark & Vector Search** | Fleuret et al., *IEEE TPAMI* 2008 [14]; Johnson et al. (*FAISS*), *IEEE TBD* 2021 [15] | Multi-camera pedestrian dataset (`EPFL campus`) and inner-product vector indexing | Argus evaluates end-to-end online target recovery + forensic evidence logging on EPFL Campus4 with sub-millisecond `IndexIDMap(IndexFlatIP)` matching. |

---

## 3. Architectural & Methodological Contributions (Paper Structure Blueprint)

For a crisp IEEE paper, frame Argus around **four tightly coupled engineering & algorithmic contributions**:

1. **Compute-Bounded Selective Camera Graph Search (`src/multi_camera/`)**:
   - Models camera networks as a directed graph $G = (V, E)$ with typed transitions (`OVERLAP`, `ADJACENT`, `TRAVEL`), directional flags (`BIDIRECTIONAL`, `A_TO_B`, `B_TO_A`), and physical `[min_s, max_s]` transit bounds ([`camera_graph.py`](file:///e:/MAJOR_PROJECT/Project/src/multi_camera/camera_graph.py)).
   - Full detection + tracking + ReID runs **only** on the active camera and topology-activated search cameras (`initial_radius=1`, `radius_increment=1`, `per_radius_timeout_s=5.0`, `max_radius=3`, `total_recovery_timeout_s=30.0`); all other streams remain on lightweight standby decoding ([`search_manager.py`](file:///e:/MAJOR_PROJECT/Project/src/multi_camera/search_manager.py), [`camera_priority.py`](file:///e:/MAJOR_PROJECT/Project/src/multi_camera/camera_priority.py)).
   - Cameras whose shortest-path minimum physical transit time `shortest_path_min_time(origin, cid)` exceeds elapsed time since target loss are held pending or skipped prior to ReID ([`multi_camera_pipeline.py`](file:///e:/MAJOR_PROJECT/Project/src/pipeline/multi_camera_pipeline.py#L1483-L1497)).

2. **Two-Tier Protected Gallery & Anti-Scoop Verification (`src/identity/`, `src/target/`)**:
   - **Trusted vs. Provisional Separation**: Human clicks seed an immutable `TargetIdentityAnchor` with discrete `ViewCluster` centroids (`trusted_gallery`, up to `50` samples); high-confidence automatic sightings (`auto_add_threshold: 0.74`, `1.5 s` rate-limited, diversity-checked `< 0.96`) populate `provisional_gallery` (capped at `max_gallery_size: 100`) tagged with `track_id` for deterministic rollback ([`manager.py`](file:///e:/MAJOR_PROJECT/Project/src/identity/manager.py)).
   - **Trusted-Anchor Capping**: In `match_batch_details()`, provisional similarity is bounded by `auto_sim <= man_sim + 0.05` whenever manual anchors exist so rolling auto-enrolled crops cannot outvote human-verified ground truth.
   - **Layered Anti-Scoop Guards**:
     - `EvidenceEngine`: Multi-frame sliding window (`window_size=5` in pipeline, `confirmation_frames=3` in `SearchManager`), runner-up margin (`min_margin: 0.10`), and `VerifiedIdentityDecision` cryptographic-style authorization tokens ([`evidence.py`](file:///e:/MAJOR_PROJECT/Project/src/identity/evidence.py), [`target/manager.py`](file:///e:/MAJOR_PROJECT/Project/src/target/manager.py)).
     - **Co-Present Bystander Disqualification**: Tracks observed simultaneously with the locked target in the same camera are recorded in `_bystander_history` and disqualified from reacquisition for `60 s`.
     - **Spatial Boundary-Exit Guard**: If a target disappears within `20 px` of a frame border, interior candidates $> 120\text{ px}$ from the exit point are rejected during same-camera reacquisition.
     - **Occlusion Freeze & Post-Occlusion Re-Verification**: When IoU overlap with another track exceeds `0.25`, state transitions to `OCCLUDED`, gallery auto-enrollment freezes, and exit from occlusion forces full all-track ReID re-verification.

3. **Hardware-Adaptive Execution & Event-Driven Inference (`src/inference/`, `src/pipeline/`)**:
   - `detect_hardware_profile()` dynamically classifies hosts into four capability tiers (`cpu`, `gpu_entry` `< 6 GB`, `gpu_mid` `6–10 GB`, `gpu_high` `>= 10 GB`), detecting `sm_75` GTX vs. Tensor-Core RTX hardware (`_gpu_has_tensor_cores`), FP16/TF32 support, and ORT/TensorRT availability to scale detector variant (`yolo11n`/`s`/`m`), batch sizes, ReID interval (`1..4` frames), and VRAM limits ([`device.py`](file:///e:/MAJOR_PROJECT/Project/src/inference/device.py)).
   - **Event-Driven ReID Cadence**: During steady `LOCKED`/`TRACKING`, ReID skips intermediate frames (`reid_interval`) unless occlusion, uncertainty, loss, search, or `score_all_tracks` triggers full batched evaluation.

4. **Operator-Grade Forensics & Chain-of-Custody Persistence (`src/recording/`, `src/forensic/`, `src/audit/`)**:
   - Volatile `FAISS` (`IndexIDMap(IndexFlatIP)`) pairs with `SQLiteVectorStore` (`data/identities.db`), rotating 300-s NVR MP4 segments (`recordings/segments.db`), forensic clip/journey MP4 export, and a SHA-256 hash-chained `AuditLogger` (`cases/audit.db`).

---

## 4. Empirical Findings: What Performed Best & Why

### 4.1 Verified Hardware & Software Baseline
Measured on the development workstation ([`docs/MIGRATION_PERFORMANCE.md`](file:///e:/MAJOR_PROJECT/Project/docs/MIGRATION_PERFORMANCE.md)):
- **GPU**: NVIDIA GeForce GTX 1650 (`4.0 GB` VRAM, Turing `TU117`, compute capability `7.5` (`sm_75`), `tier=gpu_entry`, FP16 enabled, no Tensor Cores)
- **Runtime Stack**: Python `3.12.1`, `numpy 2.5.2`, `torch 2.5.1+cu121`, `ultralytics 8.4.126`, `onnxruntime-gpu 1.19.2`, `opencv-python 5.0.0.93`, `faiss-cpu 1.15.1`

### 4.2 ReID Backbone Evaluation (EPFL Campus4 Ground Truth)
Evaluated across `118` ground-truth crops covering `14` distinct pedestrian identities (`target_person` + `13` bystanders from `cases/epfl_campus4_gt.json`, documented in [`.agents/CONTEXT.md`](file:///e:/MAJOR_PROJECT/Project/.agents/CONTEXT.md)):

| ReID Backbone | Runtime / Dim | ROC-AUC | Rank-1 | Genuine Sim (Mean / $p_5$) | Impostor Sim (Mean / $p_{95}$) | Mean Margin ($\Delta$) | Quality Gate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `osnet_x0_25` (MSMT17) | ONNX CUDA (512-D) | `0.8185` | `79.3%` | `0.972` ($p_5=0.918$) | `0.925` ($p_{95}=0.984$) | `+0.047` | **Failed** ($p_5 < p_{95}$) |
| `osnet_x1_0` (MSMT17) | ONNX CUDA (512-D) | `0.8159` | `75.9%` | `0.998` | `0.995` | `+0.003` | **Failed** (Severe Collapse) |
| **`person_reid_youtu`** | **ONNX CUDA (768-D)** | **`0.9546`** | **`96.6%`** | **`0.806` ($p_5=0.532$)** | **`0.362` ($p_{95}=0.801$)** | **`+0.444`** | **Passed** |

**Key Takeaways**:
- **`person_reid_youtu_2021nov.onnx` (`106.9 MB`, ResNet-50-IBN backbone from Tencent Youtu / OpenCV Zoo)** yielded `+0.136` AUC improvement (`0.8185 -> 0.9546`), `+17.3%` Rank-1 gain (`79.3% -> 96.6%`), and nearly **10x wider mean separation** (`+0.444` vs `+0.047`) compared to `osnet_x0_25`.
- On EPFL cross-camera verification (`seed45` vs. `cam_2`), `person_reid_youtu` scored the true target at `0.693–0.837` (mean `0.797`) while keeping bystanders at `<= 0.196`.
- Paired with `person_reid_youtu`, Argus calibrated active defaults to `match_threshold: 0.60`, `reacquisition_threshold: 0.65`, `auto_add_threshold: 0.74`, `uncertain_band_min: 0.52`, `uncertain_band_max: 0.65`, `min_margin: 0.10`, and `min_sharpness: 12.0` (`configs/default.yaml`).

### 4.3 End-to-End Multi-Camera Pipeline Evaluation (EPFL Campus4)
Executed via `scripts/evaluate_reid.py --frames 360 --seed-cam cam_2 --seed-frame 120` ([`diagnostics/reid_eval_report.json`](file:///e:/MAJOR_PROJECT/Project/diagnostics/reid_eval_report.json)):

| Metric | Measured Result | Interpretation & Notes |
| :--- | :---: | :--- |
| **Total Frames Evaluated** | `360` (`264` target-present) | `27.39 s` total wall time (**`13.1 FPS`** offline harness throughput) |
| **Precision** | **`100.00%`** (`TP=177, FP=0`) | Zero false locks onto bystanders across entire 360-frame multi-camera run |
| **False Positive Rate (FPR)** | **`0.00%`** (`TN=96`) | Anti-scoop + margin + bystander guards completely blocked impostor adoption |
| **ID Switches** | **`0`** | Zero target identity hijacks |
| **Recovery Events** | **`2`** | Successful autonomous reacquisition / cross-camera recovery |
| **Recall / F1 Score** | **`67.05%` / `80.27%`** (`FN=87`) | `UNSELECTED=120` pre-seed frames + `LOST=63` exit/recovery hysteresis windows |
| **Mean Target vs. Bystander Sim** | **`0.9153` vs. `0.1492`** | **`+0.7661` separation gap** under live tracking |

*(Methodological caveat for your IEEE paper: because `evaluate_reid.py` counts GT target frames starting at frame 0 while `--seed-frame 120` leaves the system `UNSELECTED` for the first 120 frames, `FN=87` conflates pre-seed frames with genuine `LOST` frames. Report both raw 360-frame metrics and a post-seed-only breakdown!)*

### 4.4 Measured Component-Level Compute Profile (GTX 1650, 4 x 720p)
Verified benchmarks from [`docs/MIGRATION_PERFORMANCE.md`](file:///e:/MAJOR_PROJECT/Project/docs/MIGRATION_PERFORMANCE.md):

| Pipeline Operation | Measured Latency / Throughput | Hardware / Config Condition |
| :--- | :---: | :--- |
| **4-Camera `MultiCameraPipeline.step()`** | **`39.21 ms` mean (`25.5 FPS`)**, `63.26 ms` p95 | 4 x 720p streams on GTX 1650 (`gpu_entry`) |
| **Cross-Camera `YOLODetector.detect_batch`** | **`46.62 ms / batch`** | 4 x 720p batch tensor (`yolo11n.pt`) |
| **FAISS/NumPy `IdentityManager.match_batch_details`** | **`0.351 ms`** | 25 candidate embeddings (negligible cost; native C/NumPy) |
| **ReID `extract_batch` (12 crops)** | **`69.06 ms` total** (`10.45 ms` CPU preprocess, `15.1%`) | `person_reid_youtu` ONNX CUDA + Python crop preprocess loop |
| **720p Resize + `cv2.imencode('.jpg')`** | **`3.78 ms / cam`** (`15.11 ms` across 4 cams) | Uses `libjpeg-turbo 3.1.2-70` bundled in `opencv-python 5.0.0.93` |
| **BoT-SORT `update()` (25 active tracks)** | **`12.085 ms / cam`** (`gmc=sparseOptFlow`) vs **`3.250 ms / cam`** (`gmc=none`) | Disabling GMC on fixed CCTV saves `~8.84 ms/cam` (`~35.3 ms` at 4 cams) |
| **Cold Startup Overhead** | **`6.349 s` total** (`import torch` `2.086 s`, YOLO `.pt` `1.807 s`, ORT ReID `0.458 s`) | Dual PyTorch + ONNX Runtime initialization |

---

## 5. Why Certain Tools & Approaches Underperformed (Negative Results)

Highlighting **well-measured negative results** significantly strengthens an IEEE systems paper. Every item below was empirically observed and documented in Argus:

1. **OSNet (`osnet_x0_25` & `osnet_x1_0` MSMT17) Cosine-Space Collapse**:
   - Despite strong academic benchmarks on Market-1501 / MSMT17, both OSNet models exhibited severe cross-camera distribution compression on unseen EPFL surveillance crops.
   - `osnet_x0_25` scored arbitrary bystanders at `0.92–0.98` cosine similarity (`p95 impostor = 0.984 > p5 genuine = 0.918`), failing the quality gate (`AUC = 0.8185`). `osnet_x1_0` (`~2.2M` params) collapsed even further (`Genuine = 0.998`, `Impostor = 0.995`, margin `+0.003`), making threshold calibration impossible without false positives.
2. **DINOv2 (`dinov2_vits14`, 384-D) & MobileNetV3-Small (`576-D`)**:
   - **DINOv2** (`224x224` ViT) was initially explored as a zero-shot foundation extractor (`scripts/benchmark_reid_suite.py`), but lacked ReID metric-learning specialization for fine-grained clothing discrimination while incurring higher latency and VRAM pressure on 4 GB GPUs. It was removed from the active `REID_MODEL_REGISTRY`.
   - **MobileNetV3-Small** (ImageNet pretrained) optimizes semantic object categories ("person" vs. "car") rather than inter-instance pedestrian identity discrimination; retained strictly as a lightweight fallback (`src/reid/extractor.py`).
3. **Hand-Crafted Color Normalization (`CLAHE` + `Gray-World`) Degraded Accuracy**:
   - Intuitively added (`src/reid/color_normalizer.py`) to counter cross-camera illumination shifts via Gray-World white balancing and Lab-space CLAHE.
   - **Measured Negative Effect**: Placing `ColorNormalizer` ahead of `person_reid_youtu` **dropped EPFL Rank-1 accuracy from `96.6%` to `93.1%` (`-3.5%`)**. Gray-World shifts distorted true garment hues (violating the achromatic mean scene assumption on cropped pedestrians), while CLAHE amplified compression blocks and shadow noise. Consequently, `ColorNormalizer` was decoupled and marked `REDUNDANT IN DEFAULT PIPELINE`.
4. **Constant Gray Letterbox Padding (`BORDER_CONSTANT [114, 114, 114]`)**:
   - Traditional YOLO-style `[114,114,114]` padding introduced sharp artificial step edges along narrow pedestrian crop borders, distorting CNN feature activations. Replacing it with **`cv2.BORDER_REPLICATE`** (`256x128` 1:2 aspect preservation) eliminated artificial border gradients (commit `f423140`).
5. **Pure-IoU ByteTrack vs. BoT-SORT**:
   - ByteTrack (`src/tracking/byte_tracker.py`) suffered from bounding-box aspect-ratio oscillation during pedestrian turning/bending and lacked camera motion compensation (GMC) or EMA appearance continuity, causing track ID fragmentation during brief overlaps. Upgrading to BoT-SORT (`[xc, yc, w, h, dx, dy, dw, dh]` Kalman state + optical flow GMC + EMA appearance fusion) stabilized single-camera trajectories.
6. **CPU `sparseOptFlow` GMC Exceeded Batched YOLO Cost**:
   - Enabling `gmc_method: sparseOptFlow` globally on **fixed-mount CCTV cameras** consumed **`12.085 ms / cam`** (`48.34 ms` across 4 cams at 25 tracks)—actually **exceeding** the entire 4-frame GPU YOLO11 batch (`46.62 ms`). Setting `gmc_method: none` on static cameras drops tracker time to **`3.250 ms / cam` (`3.7x` faster)** with zero native code changes.
7. **Fallacy of Rust/C++ `libjpeg-turbo` Migration for MJPEG Streaming**:
   - Inspecting `cv2.getBuildInformation()` proved `opencv-python 5.0.0.93` **already bundles `libjpeg-turbo 3.1.2-70`**. Rewriting Phase-2 JPEG encoding (`3.78 ms/cam`) in Rust/C++ over `libjpeg-turbo` yields near-zero gain; only GPU **`nvJPEG`** or H.264/WebRTC streaming removes that CPU overhead.

---

## 6. Newly Discovered Systems & Algorithmic Problems (Case Studies for Paper)

Documenting hard-won runtime problems and how they were systematically diagnosed and solved adds major credibility to the **Methodology / Implementation / Discussion** sections:

| Problem ID | Subsystem & Symptom | Root Cause Discovered | Verified Engineering Solution |
| :--- | :--- | :--- | :--- |
| **P1** | **BoT-SORT ID Fragmentation** | Stage-1 association inverted `match_thresh=0.8` as `1.0 - 0.8 = 0.2` max cost (demanding `IoU >= 0.8`), and YOLO `conf=0.4` starved Stage-2 low-score matching. | Added `tracking.fix_association_cost=True` (ByteTrack max-cost semantics `cost <= 0.8`) and lowered YOLO threshold to `min(conf, 0.2)` (`low_conf_detection_threshold`). |
| **P2** | **Duplicate-Frame Kalman Drift** | Threaded OpenCV captures returned cached frames faster than camera FPS, causing Kalman `predict()` to drift boxes forward on static scenes. | Added monotonic `_frame_seq` freshness tracking in `OpenCVCamera` / `CameraWorker`; `step()` drops unchanged duplicate cameras cleanly. |
| **P3** | **Frozen / Sticky Yellow Box** | `FrameAnnotator` rendered solid gold `(0,215,255)` over `last_known_box` or stale IDs even when target entered `LOST`/`SEARCHING`/`REJECTED`. | Restricted solid yellow box exclusively to live track match in `(LOCKED, TRACKING, CONFIRMED, ACQUIRING_REFERENCE)`; `OCCLUDED` draws magenta brackets; `LOST`/`UNCERTAIN`/`SEARCHING` draw amber corners only; `REJECTED`/`LOST_PERMANENTLY` draw no box. |
| **P4** | **Stale `sim=1.000` & Gallery Poisoning** | `_last_candidate_scores` persisted across non-ReID frames, and immediate auto-enrollment on cross-camera handoffs locked unverified errors into the gallery. | Cleared scores on non-ReID paths, tagged provisional entries with `track_id` for rollback on track switches, and deferred auto-enrollment until post-handoff steady confirmation (`Fix B1–B4`). |
| **P5** | **Border-Clipped Initial Seeding** | Seeding on a partial frame-edge silhouette (EPFL `cam_0` frame 35: `[2.7, 147.5, 39.0, 287.6]`) causes similarity drop once full-body enters view. | Documented as an active limitation; mitigated operationally via multi-angle `+ Angle` trusted enrollment (`TargetIdentityAnchor` `ViewCluster` centroids). |
| **P6** | **Concurrent State Races & Loop-Clock Freeze** | HTTP UI endpoints (`select`, `clear`, `handoff`) raced with `step()`; looping MP4 files jumped timestamps backwards, freezing the `1.5 s` `add_auto` rate limiter. | Enabled `FixesConfig`: `RLock` access serialization (`serialize_pipeline_access`), full state reset on target change, backward-clock reset (`auto_add_handles_time_reset`), per-track handoff counting (`per_track_handoff_confirmation`), and live threshold propagation (`apply_settings_live`). |
| **P7** | **Cross-Camera Prompt Fatigue & Ping-Pong** | Borderline matches across adjacent views spawned repeated UI confirmation modals and immediate bounce-back handoffs. | Added confidence tiering (auto-accept `>= 0.65`, prompt `[0.60, 0.65)`), capped at `max_handoff_prompts=1` per search, `20 s` prompt cooldown, `12 s` modal auto-expiry, `30 s` reject cooldown, and post-handoff source cooldown (`>= 5 s`). |
| **P8** | **Dual-Runtime VRAM & Windows DLL Coupling** | Co-loading PyTorch + ORT CUDA wastes `~3.89 s` cold init (`torch` `2.086 s` + YOLO `1.807 s`) and `~400–800 MB RAM` / `~300–500 MB VRAM`; PyPI `onnxruntime-gpu` depends silently on `torch/lib` DLLs (`setup_cuda_dll_path()`). | Mapped explicit C++ ORT/TensorRT migration path in `docs/MIGRATION_PERFORMANCE.md` requiring standalone CUDA 12.x + cuDNN 9.x (cuDNN 8.x is incompatible with ORT 1.19). |
| **P9** | **TensorRT Dynamic-Axis Failure & `TU117` Limits** | `yolo11n.onnx` (Opset 17, raw `[batch, 84, anchors]` with no NMS) and `person_reid_youtu` have dynamic axes without `trt_profile_min/opt/max_shapes`; GTX 1650 (`TU117`) has Volta NVENC (no HEVC B-frames, 3–8 session limit) and no Tensor Cores. | Added `HardwareProfile` capability detection (`_gpu_has_tensor_cores`, `_gpu_supports_fp16`, `quantize=16` for Ultralytics 8.4+) and documented `h264_nvenc` `bf=0` + CPU fallback requirements. |
| **P10** | **Forensic Ring Buffer RAM Ceiling** | Storing `max_memory_frames=9000` raw 720p BGR frames (`~2.76 MB/frame`) allows up to **`~24.88 GB RAM`** consumption prior to export. | Identified `h264_nvenc` compressed GOP packet ring buffer (`~50–150 MB`, $>99\%$ reduction) as Phase-3 native optimization target. |
| **P11** | **Windows Camera Probe Deadlocks** | Synchronous in-process `cv2.VideoCapture` hardware probing hung DirectShow/COM threads during UI discovery. | Isolated per-index probing into parallel subprocesses (`_probe_single_device`) with strict timeouts, Windows PnP USB-first friendly name ordering, and `CAP_MSMF` fallback (`ui_server.py`, `capture.py`). |

---

## 7. Pre-Submission Verification & Recommended Additional Experiments

Before submitting to an IEEE conference or journal, close the following empirical gaps to harden the manuscript against peer-review critique:

1. **Ablation Study Table (High Impact)**:
   Run `scripts/evaluate_reid.py` under controlled toggles to quantify the exact F1, Precision, Recall, ID-Switch, and FPS contribution of:
   - `person_reid_youtu` vs. `osnet_x0_25` vs. `osnet_x1_0` (full pipeline, not just crop-level).
   - `ColorNormalizer` ON vs. OFF (`93.1%` vs. `96.6%` Rank-1 already measured at crop level; confirm end-to-end).
   - `BORDER_REPLICATE` vs. `BORDER_CONSTANT [114,114,114]`.
   - `FixesConfig` + `EvidenceEngine` + `_bystander_history` ON vs. OFF (quantify bystander scoop rate reduction).
   - `gmc_method: sparseOptFlow` vs. `gmc_method: none` on fixed-camera EPFL sequences (measure FPS gain).
2. **Post-Seed-Only & Multi-Sequence Evaluation**:
   - Report **post-seed-only** Recall/F1 on `campus4` (excluding frames `0..119` before operator selection) alongside full-sequence metrics, and test multiple seed points (`cam_0` full-body entry frame vs. `cam_2` frame 120) as well as additional EPFL sequences (*Terrace*, *Passageway*, *Laboratory*) or DukeMTMC/Wildtrack.
3. **Selective Graph Activation Compute Savings Benchmark**:
   - Measure total GPU VRAM, CPU usage, and sustained FPS for **All-Camera Always-On AI** vs. **Argus Graph-Guided Selective Activation (`R1 -> R2 -> R3`)** across $N \in \{2, 4, 6, 8\}$ streams to empirically validate the core architectural thesis.
4. **Automated Test Suite Baseline Note**:
   - At the time of this reference audit, running `.\.venv\Scripts\python -m pytest tests/unit tests/integration -q` executed **232 tests** (`231 passed`, `1 failed` solely on `tests/unit/test_launcher_portability.py::test_default_camera_graph_is_portable` due to local machine-specific webcam config in uncommitted `configs/camera_graph.json`). Clean/reset `configs/camera_graph.json` before CI or artifact release.

---

## 8. Fact-Checked IEEE BibTeX Reference Bank

All bibliographic entries below were verified against official publication records prior to inclusion:

```bibtex
@article{javed2008modeling,
  author={Javed, Omar and Shafique, Khurram and Rasheed, Zeeshan and Shah, Mubarak},
  title={Modeling inter-camera space--time and appearance relationships for tracking across non-overlapping views},
  journal={Computer Vision and Image Understanding},
  volume={109},
  number={2},
  pages={146--162},
  year={2008}
}

@inproceedings{soto2009distributed,
  author={Soto, Cristian and Song, Bi and Roy-Chowdhury, Amit K.},
  title={Distributed multi-target tracking in a self-configuring camera network},
  booktitle={Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)},
  pages={1486--1493},
  year={2009}
}

@inproceedings{kamal2013information,
  author={Kamal, Ahmed T. and Farrell, Jay A. and Roy-Chowdhury, Amit K.},
  title={Information consensus for distributed multi-target tracking},
  booktitle={Proc. IEEE Conf. Computer Vision and Pattern Recognition (CVPR)},
  pages={2403--2410},
  year={2013}
}

@inproceedings{cheng2023rest,
  author={Cheng, Cheng-Che and Qiu, Min-Xuan and Chiang, Chen-Kuo and Lai, Shang-Hong},
  title={{ReST}: A Reconfigurable Spatial-Temporal Graph Model for Multi-Camera Multi-Object Tracking},
  booktitle={Proc. IEEE/CVF Int. Conf. Computer Vision (ICCV)},
  pages={10051--10060},
  year={2023}
}

@inproceedings{ristani2018features,
  author={Ristani, Ergys and Tomasi, Carlo},
  title={Features for multi-target multi-camera tracking and re-identification},
  booktitle={Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)},
  pages={6036--6046},
  year={2018}
}

@article{navaneet2020operator,
  author={Navaneet, K. L. and Sarvadevabhatla, Ravi Kiran and Shekhar, Shashank and Babu, R. Venkatesh and Chakraborty, Anirban},
  title={Operator-in-the-Loop Deep Sequential Multi-Camera Feature Fusion for Person Re-Identification},
  journal={IEEE Transactions on Information Forensics and Security},
  volume={15},
  pages={2375--2385},
  year={2020}
}

@inproceedings{zhang2022bytetrack,
  author={Zhang, Yifu and Sun, Peize and Jiang, Yi and Yu, Dongdong and Weng, Fucheng and Yuan, Zehuan and Luo, Ping and Liu, Wenyu and Wang, Xinggang},
  title={{ByteTrack}: Multi-Object Tracking by Associating Every Detection Box},
  booktitle={Proc. European Conf. Computer Vision (ECCV)},
  pages={1--21},
  year={2022}
}

@article{aharon2022botsort,
  author={Aharon, Nir and Orfaig, Roy and Bobrovsky, Ben-Zion},
  title={{BoT-SORT}: Robust Associations Multi-Pedestrian Tracking},
  journal={arXiv preprint arXiv:2206.14651},
  year={2022}
}

@article{du2023strongsort,
  author={Du, Yunhao and Zhao, Zhicheng and Song, Yang and Zhao, Yanyun and Su, Fei and Gong, Tao and Meng, Hongying},
  title={{StrongSORT}: Make {DeepSORT} Great Again},
  journal={IEEE Transactions on Multimedia},
  volume={25},
  pages={8725--8737},
  year={2023},
  doi={10.1109/TMM.2023.3240881}
}

@inproceedings{zhou2019omniscale,
  author={Zhou, Kaiyang and Yang, Yongxin and Cavallaro, Andrea and Xiang, Tao},
  title={Omni-Scale Feature Learning for Person Re-Identification},
  booktitle={Proc. IEEE/CVF Int. Conf. Computer Vision (ICCV)},
  pages={3701--3711},
  year={2019},
  doi={10.1109/ICCV.2019.00380}
}

@inproceedings{pan2018two,
  author={Pan, Xingang and Luo, Ping and Shi, Jianping and Tang, Xiaoou},
  title={Two at Once: Enhancing Learning and Generalization Capacities via {IBN-Net}},
  booktitle={Proc. European Conf. Computer Vision (ECCV)},
  pages={464--479},
  year={2018}
}

@inproceedings{jin2020snr,
  author={Jin, Xin and Lan, Cuiling and Zeng, Wenjun and Chen, Zhibo and Zhang, Li},
  title={Style Normalization and Restitution for Generalizable Person Re-Identification},
  booktitle={Proc. IEEE/CVF Conf. Computer Vision and Pattern Recognition (CVPR)},
  pages={3140--3149},
  year={2020}
}

@inproceedings{howard2019mobilenetv3,
  author={Howard, Andrew and Sandler, Mark and Chu, Grace and Chen, Liang-Chieh and Chen, Bo and Tan, Mingxing and Wang, Weijun and Zhu, Yukun and Pang, Ruoming and Vasudevan, Vijay and Le, Quoc V. and Adam, Hartwig},
  title={Searching for {MobileNetV3}},
  booktitle={Proc. IEEE/CVF Int. Conf. Computer Vision (ICCV)},
  pages={1314--1324},
  year={2019},
  doi={10.1109/ICCV.2019.00140}
}

@article{oquab2024dinov2,
  author={Oquab, Maxime and Darcet, Timoth{\'e}e and Moutakanni, Th{\'e}o and Vo, Huy V. and Szafraniec, Marc and Khalidov, Vasil and Fernandez, Pierre and Haziza, Daniel and Massa, Francisco and El-Nouby, Alaaeldin and Assran, Mido and Ballas, Nicolas and Galuba, Wojciech and Howes, Russell and Huang, Po-Yao and Li, Shang-Wen and Misra, Ishan and Rabbat, Michael and Sharma, Vasu and Synnaeve, Gabriel and Xu, Hu and Jegou, Herve and Mairal, Julien and Labatut, Patrick and Joulin, Armand and Bojanowski, Piotr},
  title={{DINOv2}: Learning Robust Visual Features without Supervision},
  journal={Transactions on Machine Learning Research (TMLR)},
  year={2024},
  note={arXiv:2304.07193}
}

@software{jocher2024yolo11,
  author={Jocher, Glenn and Qiu, Jing},
  title={Ultralytics {YOLO11}},
  version={11.0.0},
  year={2024},
  url={https://github.com/ultralytics/ultralytics}
}

@article{fleuret2008multicamera,
  author={Fleuret, Fran{\c{c}}ois and Berclaz, J{\'e}r{\^o}me and Lengagne, Richard and Fua, Pascal},
  title={Multicamera People Tracking with a Probabilistic Occupancy Map},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence},
  volume={30},
  number={2},
  pages={267--282},
  year={2008},
  doi={10.1109/TPAMI.2007.1174}
}

@article{johnson2021billion,
  author={Johnson, Jeff and Douze, Matthijs and J{\'e}gou, Herv{\'e}},
  title={Billion-Scale Similarity Search with {GPUs}},
  journal={IEEE Transactions on Big Data},
  volume={7},
  number={3},
  pages={535--547},
  year={2021},
  doi={10.1109/TBDATA.2019.2921572}
}

@misc{opencvzoo_youtureid,
  author={{OpenCV Zoo} and {Tencent Youtu Lab}},
  title={person\_reid\_youtureid: {ResNet-50-IBN} Person Re-Identification Model ({person\_reid\_youtu\_2021nov.onnx})},
  howpublished={GitHub / Hugging Face OpenCV Model Zoo},
  url={https://github.com/opencv/opencv_zoo/tree/main/models/person_reid_youtureid}
}
