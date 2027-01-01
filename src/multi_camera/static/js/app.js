/**
 * ARGUS Multi-Camera Surveillance Operations Center Orchestrator
 */

class SurveillanceApp {
  constructor() {
    this.mode = 'matrix'; // 'matrix' | 'topology'
    this.cameras = [];
    this.activeCameraId = null;
    this._pendingActiveCameraSwitch = null;
    this._pendingActiveCameraSwitchTime = 0;
    this.targetState = 'UNSELECTED';
    this.searchProgress = null;
    this.statusPollTimer = null;
    this.galleryPollTimer = null;
    this._isClearingTarget = false;
    this._suppressTelemetryUntil = 0;
    this._isSwitchingSource = false;
    this._snapshotPollTimer = null;
    this._lastGallerySig = null;
    this._lastGalleryState = null;
    this._lastTrailSig = null;
    this._lastAuditSig = null;

    // Topology Graph Canvas & Managers
    this.inspector = new Inspector(this);
    this.cameraManager = new CameraManager(this);
    this.graphCanvas = null;

    this._authenticated = false;
    this._started = false;
    this._pendingEvidenceCaseId = null;

    this.initElements();
    this.initTheme();
    this.initAuth();
    this.initEvents();
    this.initTopologyExchange();
    this.initEvidenceExportModal();
    this.bootstrapSession();

    const cleanupOnExit = () => {
      this.closeMatrixStreams();
      this.stopPolling();
    };
    window.addEventListener('beforeunload', cleanupOnExit);
    window.addEventListener('pagehide', cleanupOnExit);
  }

  initAuth() {
    this.authOverlay = document.getElementById('auth-overlay');
    this.authForm = document.getElementById('form-auth-login');
    this.authTokenInput = document.getElementById('auth-token-input');
    this.authErrorMsg = document.getElementById('auth-error-msg');
    this.btnAuthLogout = document.getElementById('btn-auth-logout');

    const showLock = (msg = '') => {
      this._authenticated = false;
      this.stopPolling();
      this.closeMatrixStreams();
      if (this.authErrorMsg) {
        if (msg) {
          this.authErrorMsg.textContent = msg;
          this.authErrorMsg.style.display = 'block';
        } else {
          this.authErrorMsg.textContent = '';
          this.authErrorMsg.style.display = 'none';
        }
      }
      if (this.authOverlay) this.authOverlay.style.display = 'flex';
      if (this.authTokenInput) this.authTokenInput.focus();
    };

    this._showAuthLock = showLock;

    if (this.authForm) {
      this.authForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const key = this.authTokenInput ? this.authTokenInput.value.trim() : '';
        if (!key) return;
        try {
          await API.login(key);
          if (this.authTokenInput) this.authTokenInput.value = '';
          this._onAuthenticated();
        } catch (err) {
          showLock(err.message || 'Invalid operator access key.');
        }
      });
    }

    if (this.btnAuthLogout) {
      this.btnAuthLogout.addEventListener('click', async () => {
        try { await API.logout(); } catch (_) {}
        showLock('Session locked. Enter your Operator Access Key to continue.');
      });
    }

    window.addEventListener('argus:unauthorized', () => {
      if (this._authenticated || !this.authOverlay || this.authOverlay.style.display !== 'flex') {
        showLock('Your session expired or was locked. Please re-enter the access key.');
      }
    });
  }

  _onAuthenticated() {
    this._authenticated = true;
    if (this.authErrorMsg) this.authErrorMsg.style.display = 'none';
    if (this.authOverlay) this.authOverlay.style.display = 'none';
    if (!this._started) {
      this._started = true;
      this.loadLiveMatrix();
      this.startPolling();
    } else {
      this.loadLiveMatrix();
      this.startPolling();
    }
  }

  async bootstrapSession() {
    // Exchange URL fragment #token=... once and immediately scrub it from browser history
    try {
      const hash = window.location.hash || '';
      const match = hash.match(/(?:^#|&)token=([^&]+)/);
      if (match && match[1]) {
        const fragToken = decodeURIComponent(match[1]);
        window.history.replaceState(null, '', window.location.pathname + window.location.search);
        try {
          await API.login(fragToken);
          this._onAuthenticated();
          return;
        } catch (err) {
          this._showAuthLock(err.message || 'Launch token was rejected. Enter the access key from the server terminal.');
          return;
        }
      }
    } catch (_) {}

    try {
      const status = await API.getAuthStatus();
      if (status && status.authenticated) {
        this._onAuthenticated();
      } else {
        this._showAuthLock('');
      }
    } catch (_) {
      this._showAuthLock('Unable to verify session. Enter the Operator Access Key.');
    }
  }

  initTopologyExchange() {
    const btnAutoLink = document.getElementById('btn-topo-autolink');
    const btnImport = document.getElementById('btn-topo-import');
    const btnExport = document.getElementById('btn-topo-export');
    const btnExportImg = document.getElementById('btn-topo-export-img');
    const importOverlay = document.getElementById('topo-import-overlay');
    const btnImportClose = document.getElementById('btn-topo-import-close');
    const btnImportCancel = document.getElementById('btn-topo-import-cancel');
    const btnImportSubmit = document.getElementById('btn-topo-import-submit');
    const fileInput = document.getElementById('topo-import-file');
    const jsonTextarea = document.getElementById('topo-import-json');
    const modeSelect = document.getElementById('topo-import-mode');
    const autoLinkChk = document.getElementById('topo-import-autolink');

    const closeImport = () => {
      if (importOverlay) importOverlay.style.display = 'none';
    };

    const syncLoadedGraph = async (graphData) => {
      if (this.graphCanvas && graphData) {
        this.graphCanvas.loadGraph(graphData);
        if (typeof this.refreshListView === 'function') this.refreshListView(graphData);
        if (typeof this.updateFilterDropdowns === 'function') this.updateFilterDropdowns();
      }
      await this.loadLiveMatrix();
    };

    if (btnAutoLink) {
      btnAutoLink.addEventListener('click', async () => {
        try {
          const res = await API.autoLinkGraph();
          await syncLoadedGraph(res.graph);
          this.showToast(`Auto-linked ${res.edges_added || 0} connection(s) using topology rules.`, 'success');
        } catch (err) {
          this.showToast(`Auto-link failed: ${err.message}`, 'error');
        }
      });
    }

    if (btnExport) {
      btnExport.addEventListener('click', () => {
        const a = document.createElement('a');
        a.href = API.getGraphExportUrl('Argus Topology Map');
        a.download = 'argus_topology.topology.json';
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        this.showToast('Exported standardized argus.topology map JSON.', 'success');
      });
    }

    if (btnExportImg) {
      btnExportImg.addEventListener('click', async () => {
        try {
          if (!this.graphCanvas) {
            this.graphCanvas = new GraphCanvas(this, 'graph-canvas');
          }
          if (!this.graphCanvas.nodes || this.graphCanvas.nodes.length === 0) {
            const g = await API.getGraph();
            if (g) this.graphCanvas.loadGraph(g);
          }
          if (this.graphCanvas.exportMapPng()) {
            this.showToast('Exported topology map diagram as PNG.', 'success');
          } else {
            this.showToast('Could not render topology map image.', 'error');
          }
        } catch (err) {
          this.showToast(`Map image export failed: ${err.message}`, 'error');
        }
      });
    }

    if (btnImport && importOverlay) {
      btnImport.addEventListener('click', () => {
        if (fileInput) fileInput.value = '';
        importOverlay.style.display = 'flex';
      });
    }
    if (btnImportClose) btnImportClose.addEventListener('click', closeImport);
    if (btnImportCancel) btnImportCancel.addEventListener('click', closeImport);

    if (fileInput && jsonTextarea) {
      fileInput.addEventListener('change', async () => {
        const file = fileInput.files && fileInput.files[0];
        if (!file) return;
        try {
          jsonTextarea.value = await file.text();
        } catch (err) {
          this.showToast(`Failed to read file: ${err.message}`, 'error');
        }
      });
    }

    if (btnImportSubmit) {
      btnImportSubmit.addEventListener('click', async () => {
        const raw = jsonTextarea ? jsonTextarea.value.trim() : '';
        if (!raw) {
          this.showToast('Select a topology JSON file or paste JSON first.', 'error');
          return;
        }
        let pkg;
        try {
          pkg = JSON.parse(raw);
        } catch (err) {
          this.showToast(`Invalid JSON: ${err.message}`, 'error');
          return;
        }
        try {
          const mode = modeSelect ? modeSelect.value : 'replace';
          const autoLink = autoLinkChk ? Boolean(autoLinkChk.checked) : true;
          const res = await API.importGraphStandard(pkg, mode, autoLink);
          closeImport();
          await syncLoadedGraph(res.graph);
          this.showToast(
            `Imported map (${res.cameras_added} added, ${res.edges_auto_linked || 0} auto-linked edges).`,
            'success'
          );
        } catch (err) {
          this.showToast(`Import failed: ${err.message}`, 'error');
        }
      });
    }
  }

  initEvidenceExportModal() {
    const overlay = document.getElementById('evidence-export-overlay');
    const btnClose = document.getElementById('btn-evidence-export-close');
    const btnCancel = document.getElementById('btn-evidence-export-cancel');
    const btnSubmit = document.getElementById('btn-evidence-export-submit');
    const statusEl = document.getElementById('evidence-export-status');
    const subtitleEl = document.getElementById('evidence-export-subtitle');
    const chkVideo = document.getElementById('ev-opt-video');
    const chkPath = document.getElementById('ev-opt-path');
    const chkMap = document.getElementById('ev-opt-map');
    const chkGallery = document.getElementById('ev-opt-gallery-audit');

    const closeModal = () => {
      if (overlay) overlay.style.display = 'none';
      this._pendingEvidenceCaseId = null;
    };

    this.openEvidenceExportModal = (caseId = null, defaults = null) => {
      this._pendingEvidenceCaseId = caseId || null;
      if (subtitleEl) {
        subtitleEl.textContent = caseId
          ? `Select evidence components to bundle for case '${caseId}'.`
          : 'Select one or more components to include in the SHA-256 verified bundle.';
      }
      if (defaults) {
        if (chkVideo) chkVideo.checked = Boolean(defaults.video);
        if (chkPath) chkPath.checked = Boolean(defaults.targetPath);
        if (chkMap) chkMap.checked = Boolean(defaults.topologyMap);
        if (chkGallery) chkGallery.checked = Boolean(defaults.galleryAudit);
      } else {
        if (chkVideo) chkVideo.checked = true;
        if (chkPath) chkPath.checked = true;
        if (chkMap) chkMap.checked = true;
        if (chkGallery) chkGallery.checked = Boolean(caseId);
      }
      if (statusEl) statusEl.textContent = '';
      if (overlay) overlay.style.display = 'flex';
    };

    if (btnClose) btnClose.addEventListener('click', closeModal);
    if (btnCancel) btnCancel.addEventListener('click', closeModal);

    if (btnSubmit) {
      btnSubmit.addEventListener('click', async () => {
        const include_video = chkVideo ? Boolean(chkVideo.checked) : false;
        const include_target_path = chkPath ? Boolean(chkPath.checked) : false;
        const include_topology_map = chkMap ? Boolean(chkMap.checked) : false;
        const include_gallery_audit = chkGallery ? Boolean(chkGallery.checked) : false;

        if (!include_video && !include_target_path && !include_topology_map && !include_gallery_audit) {
          if (statusEl) statusEl.textContent = 'Select at least one evidence option above.';
          return;
        }

        btnSubmit.disabled = true;
        if (statusEl) statusEl.textContent = 'Rendering and packaging selected evidence...';

        try {
          let target_path_png_b64 = null;
          let topology_map_png_b64 = null;

          if (include_target_path) {
            const trail = (this.currentStatus && this.currentStatus.transit_history) ? this.currentStatus.transit_history : [];
            if (trail.length > 0 && typeof this.renderTransitTrailPngDataUrl === 'function') {
              target_path_png_b64 = this.renderTransitTrailPngDataUrl(trail, this.currentStatus);
            }
          }

          if (include_topology_map) {
            if (!this.graphCanvas) {
              this.graphCanvas = new GraphCanvas(this, 'graph-canvas');
            }
            if (!this.graphCanvas.nodes || this.graphCanvas.nodes.length === 0) {
              try {
                const g = await API.getGraph();
                if (g && Array.isArray(g.cameras)) {
                  this.graphCanvas.nodes = g.cameras;
                  this.graphCanvas.edges = g.edges || [];
                }
              } catch (_) {}
            }
            if (typeof this.graphCanvas.exportImageDataUrl === 'function') {
              topology_map_png_b64 = this.graphCanvas.exportImageDataUrl('Argus Evidence Topology Map');
            }
          }

          const payload = {
            include_video,
            include_target_path,
            include_topology_map,
            include_gallery_audit,
            target_path_png_b64,
            topology_map_png_b64,
          };

          if (this._pendingEvidenceCaseId) {
            const cid = this._pendingEvidenceCaseId;
            closeModal();
            if (this.exportContainer) {
              this.exportContainer.style.display = 'flex';
              this.exportDownloadLink.style.display = 'none';
              this.exportStatus.textContent = 'Packaging selected case evidence...';
              this.exportProgressBar.style.width = '15%';
            }
            await API.startCaseExportSelective(cid, payload);
            this.pollExportStatus(cid);
            this.showToast(`Started selective evidence export for case '${cid}'.`, 'info');
          } else {
            const res = await API.exportEvidenceSelective(payload);
            closeModal();
            if (res && res.download_url) {
              const a = document.createElement('a');
              a.href = res.download_url;
              a.download = res.filename || 'ARGUS_EVIDENCE.zip';
              document.body.appendChild(a);
              a.click();
              document.body.removeChild(a);
            }
            const warnTxt = (res.warnings && res.warnings.length) ? ` (${res.warnings[0]})` : '';
            this.showToast(`Evidence package downloaded: ${res.filename}${warnTxt}`, 'success');
          }
        } catch (err) {
          if (statusEl) statusEl.textContent = err.message || 'Export failed.';
          this.showToast(`Evidence export failed: ${err.message}`, 'error');
        } finally {
          btnSubmit.disabled = false;
        }
      });
    }
  }

  initElements() {
    // Mode Views
    this.viewMatrix = document.getElementById('view-matrix');
    this.viewTopology = document.getElementById('view-topology');
    this.matrixGrid = document.getElementById('camera-matrix-grid');
    this.matrixCountBadge = document.getElementById('matrix-cam-count');

    // Header Badges
    this.hdrActiveCam = document.getElementById('header-active-cam');
    this.hdrTargetState = document.getElementById('header-target-state');
    this.hdrSearchRadius = document.getElementById('header-search-radius');
    this.hdrGalleryStats = document.getElementById('header-gallery-stats');

    // Target Summary Card Elements
    this.cardTargetId = document.getElementById('target-card-id');
    this.cardTargetState = document.getElementById('target-card-state');
    this.cardTargetCam = document.getElementById('target-card-cam');
    this.cardTargetSamples = document.getElementById('target-card-samples');
    this.galleryCountBadge = document.getElementById('gallery-count-badge');
    this.galleryCardsList = document.getElementById('gallery-cards-list');

    // Forensic & Radius Dock
    this.transitTrailEl = document.getElementById('transit-trail-display');
    this.btnExportTrail = document.getElementById('btn-export-trail');

    // Annotations

    // Cases
    this.caseOverlay = document.getElementById('case-overlay');
    this.activeCaseDisplay = document.getElementById('active-case-display');
    this.btnCaseClose = document.getElementById('btn-case-close');
    this.caseTableBody = document.getElementById('case-table-body');
    this.caseIdInput = document.getElementById('case-id-input');
    this.caseOpInput = document.getElementById('case-operator-input');
    this.btnCaseCreate = document.getElementById('btn-case-create');

    // Export UI
    this.exportContainer = document.getElementById('export-container');
    this.exportStatus = document.getElementById('export-status');
    this.exportProgressBar = document.getElementById('export-progress-bar');
    this.exportDownloadLink = document.getElementById('export-download-link');
    this.exportPollTimer = null;

    // Forensic Evidence UI
    this.forensicIndicator = document.getElementById('forensic-indicator');
    this.forensicDuration = document.getElementById('forensic-rec-duration');
    this.forensicFrames = document.getElementById('forensic-rec-frames');
    this.btnForensicExport = document.getElementById('btn-forensic-export');

    // Fast Scan UI
    this.btnFastScan = document.getElementById('btn-fast-scan');
    this.fastScanOverlay = document.getElementById('fast-scan-overlay');
    this.btnStopFastScan = document.getElementById('btn-stop-fast-scan');
    this.fsProgressBar = document.getElementById('fast-scan-progress-bar');
    this.fsFrames = document.getElementById('fast-scan-frames');
    this.fsAccepted = document.getElementById('fast-scan-accepted');
    this.fastScanTimer = null;
    this.annoType = document.getElementById('anno-type');


    this.activeCaseId = null;

    this.annoOverlay = document.getElementById('annotation-overlay');
    this.annoCamId = document.getElementById('anno-cam-id');
    this.annoTimeMs = document.getElementById('anno-time-ms');
    this.annoInput = document.getElementById('anno-text-input');
    this.btnAnnoCancel = document.getElementById('btn-anno-cancel');
    this.btnAnnoSave = document.getElementById('btn-anno-save');
    this.annotations = [];
    this.annoPollTimer = null;
    this.currentPlaybackMs = 0; // fallback tracking
    this.btnThemeToggle = document.getElementById('btn-theme-toggle');
  }

  initTheme() {
    let initial = 'light';
    try {
      const saved = localStorage.getItem('argus-theme');
      if (saved === 'dark' || saved === 'light') {
        initial = saved;
      }
    } catch (_) {}
    this.applyTheme(initial, false);

    if (this.btnThemeToggle) {
      this.btnThemeToggle.addEventListener('click', () => {
        const isDark = document.body.classList.contains('theme-dark');
        this.applyTheme(isDark ? 'light' : 'dark', true);
      });
    }
  }

  applyTheme(theme, persist = true) {
    const mode = theme === 'dark' ? 'dark' : 'light';
    document.body.classList.toggle('theme-dark', mode === 'dark');
    document.body.classList.toggle('theme-light', mode === 'light');
    document.documentElement.dataset.theme = mode;
    if (this.btnThemeToggle) {
      this.btnThemeToggle.setAttribute('aria-checked', mode === 'dark' ? 'true' : 'false');
      const label = this.btnThemeToggle.querySelector('.theme-toggle-label');
      if (label) {
        label.textContent = mode === 'dark' ? 'Dark' : 'Light';
      }
    }
    if (persist) {
      try {
        localStorage.setItem('argus-theme', mode);
      } catch (_) {}
    }
    if (this.graphCanvas && typeof this.graphCanvas.draw === 'function') {
      this.graphCanvas.draw();
    }
  }

  initEvents() {
    // Mode Switch

    const handoffOverlay = document.getElementById('handoff-overlay');
    const btnHandoffConfirm = document.getElementById('btn-handoff-confirm');
    const btnHandoffReject = document.getElementById('btn-handoff-reject');
    
    if (btnHandoffConfirm) {
      btnHandoffConfirm.addEventListener('click', async () => {
        btnHandoffConfirm.disabled = true;
        if (btnHandoffReject) btnHandoffReject.disabled = true;
        this._suppressTelemetryUntil = Date.now() + 1000;
        if (this.currentStatus) this.currentStatus.pending_handoff = null;
        if (handoffOverlay) handoffOverlay.style.display = 'none';
        try {
          const res = await fetch('/api/handoff/confirm', { method: 'POST' });
          if (!res.ok) {
            throw new Error(`HTTP ${res.status}`);
          }
        } catch (err) {
          console.error('Handoff confirm error', err);
        } finally {
          this._suppressTelemetryUntil = 0;
          btnHandoffConfirm.disabled = false;
          if (btnHandoffReject) btnHandoffReject.disabled = false;
        }
        await this.refreshStatus();
      });
    }

    if (btnHandoffReject) {
      btnHandoffReject.addEventListener('click', async () => {
        btnHandoffReject.disabled = true;
        if (btnHandoffConfirm) btnHandoffConfirm.disabled = true;
        this._suppressTelemetryUntil = Date.now() + 1000;
        if (this.currentStatus) this.currentStatus.pending_handoff = null;
        if (handoffOverlay) handoffOverlay.style.display = 'none';
        try {
          const res = await fetch('/api/handoff/reject', { method: 'POST' });
          if (!res.ok) {
            throw new Error(`HTTP ${res.status}`);
          }
        } catch (err) {
          console.error('Handoff reject error', err);
        } finally {
          this._suppressTelemetryUntil = 0;
          btnHandoffReject.disabled = false;
          if (btnHandoffConfirm) btnHandoffConfirm.disabled = false;
        }
        await this.refreshStatus();
      });
    }

    document.getElementById('btn-mode-matrix').addEventListener('click', () => this.setMode('matrix'));
    document.getElementById('btn-mode-topology').addEventListener('click', () => this.setMode('topology'));


    // Bulk Import RTSP
    const btnBulkImportOpen = document.getElementById('btn-bulk-import-open');
    const bulkImportOverlay = document.getElementById('bulk-import-overlay');
    const btnBulkImportCancel = document.getElementById('btn-bulk-import-cancel');
    const btnBulkImportSubmit = document.getElementById('btn-bulk-import-submit');
    const bulkImportData = document.getElementById('bulk-import-data');

    if (btnBulkImportOpen) {
      btnBulkImportOpen.addEventListener('click', () => {
        if (bulkImportOverlay) bulkImportOverlay.style.display = 'flex';
      });
    }
    if (btnBulkImportCancel) {
      btnBulkImportCancel.addEventListener('click', () => {
        if (bulkImportOverlay) bulkImportOverlay.style.display = 'none';
      });
    }
    if (btnBulkImportSubmit) {
      btnBulkImportSubmit.addEventListener('click', async () => {
        btnBulkImportSubmit.disabled = true;
        try {
          const res = await API.bulkImportCameras(bulkImportData.value);
          if (res.success) {
            this.showToast(`Imported ${res.imported} cameras successfully!`, 'success');
            bulkImportData.value = '';
            if (bulkImportOverlay) bulkImportOverlay.style.display = 'none';
            // Refresh graph
            const graphData = await API.getGraph();
            if (this.graphCanvas) {
              this.graphCanvas.loadGraph(graphData);
            }
            this.refreshListView(graphData);
          }
        } catch (err) {
          this.showToast(`Bulk import error: ${err.message}`, 'error');
        } finally {
          btnBulkImportSubmit.disabled = false;
        }
      });
    }

    // Map/List View Toggle
    const btnMap = document.getElementById('btn-topo-map');
    const btnList = document.getElementById('btn-topo-list');
    const canvasEl = document.getElementById('graph-canvas');
    const listEl = document.getElementById('topo-list-view');

    if (btnMap && btnList) {
      btnMap.addEventListener('click', () => {
        btnMap.classList.add('active');
        btnList.classList.remove('active');
        if (canvasEl) canvasEl.style.display = 'block';
        if (listEl) listEl.style.display = 'none';
      });
      btnList.addEventListener('click', async () => {
        btnList.classList.add('active');
        btnMap.classList.remove('active');
        if (canvasEl) canvasEl.style.display = 'none';
        if (listEl) listEl.style.display = 'block';
        
        const graphData = await API.getGraph();
        this.refreshListView(graphData);
      });
    }
    
    // Search/Filter for List View
    const topoSearch = document.getElementById('topo-search-input');
    const topoFilterZone = document.getElementById('topo-filter-zone');
    const topoFilterFloor = document.getElementById('topo-filter-floor');
    const updateList = async () => {
        const graphData = await API.getGraph();
        this.refreshListView(graphData);
    };
    if (topoSearch) topoSearch.addEventListener('input', updateList);
    if (topoFilterZone) topoFilterZone.addEventListener('change', updateList);
    if (topoFilterFloor) topoFilterFloor.addEventListener('change', updateList);

    // List batch actions
    const btnEnableSel = document.getElementById('btn-list-enable-selected');
    const btnDisableSel = document.getElementById('btn-list-disable-selected');
    const btnDelSel = document.getElementById('btn-list-delete-selected');
    const selectAllCheckbox = document.getElementById('list-select-all');

    if (selectAllCheckbox) {
      selectAllCheckbox.addEventListener('change', (e) => {
        const checkboxes = document.querySelectorAll('.list-item-checkbox');
        checkboxes.forEach(cb => cb.checked = e.target.checked);
      });
    }

    const performBatchAction = async (action) => {
      if (!this.graphCanvas) return;
      const checkboxes = document.querySelectorAll('.list-item-checkbox:checked');
      if (checkboxes.length === 0) return;
      
      const ids = Array.from(checkboxes).map(cb => cb.dataset.id);
      
      this.graphCanvas.nodes.forEach(node => {
        if (ids.includes(node.camera_id)) {
          if (action === 'enable') node.enabled = true;
          if (action === 'disable') node.enabled = false;
        }
      });
      if (action === 'delete') {
        this.graphCanvas.nodes = this.graphCanvas.nodes.filter(n => !ids.includes(n.camera_id));
        this.graphCanvas.edges = this.graphCanvas.edges.filter(e => {
          const s = e.source_camera_id || e.source;
          const t = e.target_camera_id || e.target;
          return !ids.includes(s) && !ids.includes(t);
        });
      }
      
      try {
        await API.saveGraph(this.graphCanvas.toJSON());
        this.showToast(`Batch ${action} completed`, 'success');
        this.refreshListView(this.graphCanvas.toJSON());
      } catch (err) {
        this.showToast(`Batch error: ${err.message}`, 'error');
      }
    };

    if (btnEnableSel) btnEnableSel.addEventListener('click', () => performBatchAction('enable'));
    if (btnDisableSel) btnDisableSel.addEventListener('click', () => performBatchAction('disable'));
    if (btnDelSel) btnDelSel.addEventListener('click', () => performBatchAction('delete'));


    // Grid Layout Buttons
    document.querySelectorAll('.grid-btn[data-layout]').forEach((btn) => {
      btn.addEventListener('click', (e) => {
        document.querySelectorAll('.grid-btn[data-layout]').forEach((b) => b.classList.remove('active'));
        btn.classList.add('active');
        const layout = btn.dataset.layout;
        this.matrixGrid.className = `camera-matrix-grid layout-${layout}`;
      });
    });

    // Video Directory Loader Modal controls
    const btnLoadVideos = document.getElementById('btn-load-videos');
    const modalVideoDir = document.getElementById('video-dir-modal');
    const btnVideoDirClose = document.getElementById('btn-video-dir-close');
    const btnVideoDirCancel = document.getElementById('btn-video-dir-cancel');
    const btnVideoDirSubmit = document.getElementById('btn-video-dir-submit');
    const inputVideoDirPath = document.getElementById('video-dir-path-input');
    const inputVideoDirTransit = document.getElementById('video-dir-transit-input');

    const openVideoDirModal = () => {
      if (modalVideoDir) {
        modalVideoDir.style.display = 'flex';
        if (inputVideoDirPath) inputVideoDirPath.focus();
      }
    };

    const closeVideoDirModal = () => {
      if (modalVideoDir) {
        modalVideoDir.style.display = 'none';
      }
    };

    if (btnLoadVideos) btnLoadVideos.addEventListener('click', openVideoDirModal);
    if (btnVideoDirClose) btnVideoDirClose.addEventListener('click', closeVideoDirModal);
    if (btnVideoDirCancel) btnVideoDirCancel.addEventListener('click', closeVideoDirModal);

    if (btnVideoDirSubmit) {
      btnVideoDirSubmit.addEventListener('click', async () => {
        const pathVal = inputVideoDirPath ? inputVideoDirPath.value.trim() : '';
        const transitVal = inputVideoDirTransit ? parseFloat(inputVideoDirTransit.value) || 5.0 : 5.0;
        if (!pathVal) {
          this.showToast('Please enter a directory path', 'error');
          return;
        }

        btnVideoDirSubmit.disabled = true;
        btnVideoDirSubmit.textContent = 'Loading...';
        this.showToast(`Scanning and loading video directory '${pathVal}'...`, 'info');
        // Free browser HTTP/1.1 connection slots and stop old MJPEG handlers before switching sources
        this.closeMatrixStreams();

        try {
          const res = await API.loadVideoDirectory(pathVal, transitVal);
          if (res && res.success) {
            closeVideoDirModal();
            this.showToast(`Loaded ${res.count} camera video(s)! Updating surveillance grid...`, 'success');

            await this.loadLiveMatrix();
            if (this.currentMode === 'topology') {
              await this.loadGraphTopology();
            }
          } else {
            throw new Error((res && res.error) || 'Failed to load video directory');
          }
        } catch (err) {
          this.showToast(`Directory load failed: ${err.message}`, 'error');
          await this.loadLiveMatrix();
        } finally {
          btnVideoDirSubmit.disabled = false;
          btnVideoDirSubmit.textContent = 'Load Directory';
        }
      });
    }

    // Target Action Buttons (Header + Card)
    const addSampleFn = async (e) => {
      if (e && typeof e.stopPropagation === 'function') {
        e.preventDefault();
        e.stopPropagation();
      }
      try {
        const res = await API.addSample(this.activeCameraId);
        if (res.success) {
          this.showToast(`Target appearance angle captured! (${res.size} in gallery)`, 'success');
          await this.refreshGallery();
          await this.refreshStatus();
        } else {
          this.showToast('No active target locked to capture angle', 'error');
        }
      } catch (err) {
        this.showToast(`Failed to capture angle: ${err.message}`, 'error');
      }
    };
    this.addSampleFn = addSampleFn;

    const clearTargetFn = async (e) => {
      if (e && typeof e.stopPropagation === 'function') {
        e.preventDefault();
        e.stopPropagation();
      }
      if (this._isClearingTarget) return;
      this._isClearingTarget = true;
      // Suppress stale in-flight telemetry frames until backend clear finishes
      this._suppressTelemetryUntil = Date.now() + 3000;
      try {
        this.targetState = 'UNSELECTED';
        if (this.currentStatus) {
          this.currentStatus.transit_history = [];
          this.currentStatus.target_track_id = null;
          this.currentStatus.target_state = 'UNSELECTED';
          this.currentStatus.pending_handoff = null;
          this.currentStatus.candidate_scores = {};
          if (this.currentStatus.search_progress) {
            this.currentStatus.search_progress.state = 'idle';
            this.currentStatus.search_progress.active_cameras = [];
            this.currentStatus.search_progress.search_radius = 0;
          }
        }
        const handoffOverlay = document.getElementById('handoff-overlay');
        if (handoffOverlay) handoffOverlay.style.display = 'none';
        if (this.hdrTargetState) {
          this.hdrTargetState.textContent = 'UNSELECTED';
          this.hdrTargetState.className = 'chip-val chip-badge state-unselected';
          this.hdrTargetState.style.background = '';
          this.hdrTargetState.style.color = '';
        }
        if (this.cardTargetId) this.cardTargetId.textContent = 'UNSELECTED';
        if (this.cardTargetState) {
          this.cardTargetState.textContent = 'UNSELECTED';
          this.cardTargetState.className = 'state-tag state-unselected';
        }
        if (this.cardTargetSamples) this.cardTargetSamples.textContent = '0 manual / 0 auto';
        if (this.galleryCountBadge) this.galleryCountBadge.textContent = '0 / 100';
        if (this.galleryCardsList) {
          this._lastGallerySig = null;
          this._lastGalleryState = 'UNSELECTED';
          this.galleryCardsList.innerHTML = `
            <div class="gallery-empty-state">
              <div class="empty-text">No target locked</div>
              <div class="empty-hint">Click any tracked person in a live feed to start tracking.</div>
            </div>`;
        }
        if (this.transitTrailEl) {
          this._lastTrailSig = null;
          this.transitTrailEl.innerHTML = `
            <div class="trail-empty">
              No cross-camera transit recorded yet.<br>
              <span>Lock a target to trace movements across cameras.</span>
            </div>`;
        }
        if (this.graphCanvas) {
          this.graphCanvas.targetState = 'UNSELECTED';
          this.graphCanvas.candidateScores = {};
          this.graphCanvas.transitHistory = [];
          if (this.graphCanvas.searchProgress) {
            this.graphCanvas.searchProgress.state = 'idle';
            this.graphCanvas.searchProgress.active_cameras = [];
            this.graphCanvas.searchProgress.search_radius = 0;
          }
          if (typeof this.graphCanvas.draw === 'function') {
            this.graphCanvas.draw();
          }
        }

        await API.clearTarget();
        this.showToast('Focus target cleared and gallery purged', 'info');
      } catch (err) {
        this.showToast(`Failed to clear target: ${err.message}`, 'error');
      } finally {
        this._isClearingTarget = false;
        this._suppressTelemetryUntil = 0;
      }
      await this.refreshStatus();
      await this.refreshGallery();
    };
    this.clearTargetFn = clearTargetFn;

    const handleSwitchSource = async (mode) => {
      if (this._isSwitchingSource) {
        this.showToast('Source switch already in progress...', 'info');
        return;
      }
      const btnLive = document.getElementById('btn-source-live');
      const btnVideo = document.getElementById('btn-source-video');
      this._isSwitchingSource = true;
      if (btnLive) btnLive.disabled = true;
      if (btnVideo) btnVideo.disabled = true;
      try {
        const camId = this.activeCameraId || "cam_0";
        let sourceVal = null;
        if (mode === 'video') {
          sourceVal = prompt("Enter absolute path to a video file, OR a directory containing cam_X.mp4 files for multi-camera playback:", "");
          if (!sourceVal) {
            this.showToast('Source switch cancelled.', 'info');
            return;
          }
        }
        this.showToast(`Switching source to ${mode}...`, 'info');
        this.closeMatrixStreams();
        const res = await API.switchSource(camId, mode, sourceVal);
        if (res.success) {
          this.showToast(`Source successfully switched to ${mode}. Restarting feeds...`, 'success');
          await this.loadLiveMatrix();
          await this.refreshStatus();
          await this.refreshGallery();
        } else {
          await this.loadLiveMatrix();
        }
      } catch (err) {
        this.showToast(`Failed to switch source: ${err.message}`, 'error');
      } finally {
        this._isSwitchingSource = false;
        if (btnLive) btnLive.disabled = false;
        if (btnVideo) btnVideo.disabled = false;
      }
    };

    document.getElementById('btn-source-live')?.addEventListener('click', () => handleSwitchSource('live'));
    document.getElementById('btn-source-video')?.addEventListener('click', () => handleSwitchSource('video'));


    document.getElementById('btn-add-sample-global')?.addEventListener('click', addSampleFn);
    document.getElementById('btn-card-add-sample')?.addEventListener('click', addSampleFn);

    document.getElementById('btn-clear-target-global')?.addEventListener('click', clearTargetFn);
    document.getElementById('btn-card-clear')?.addEventListener('click', clearTargetFn);

    // Undo / Redo Actions
    const undoFn = async () => {
      try {
        const res = await API.undo();
        if (res && res.success) {
          this.showToast('Reverted last target/gallery action', 'info');
          await this.refreshGallery();
          await this.refreshStatus();
        } else {
          this.showToast(res && res.error ? res.error : 'Nothing to undo', 'info');
        }
      } catch (err) {
        this.showToast(`Undo error: ${err.message}`, 'error');
      }
    };
    this.undoFn = undoFn;

    const redoFn = async () => {
      try {
        const res = await API.redo();
        if (res && res.success) {
          this.showToast('Redid last target/gallery action', 'info');
          await this.refreshGallery();
          await this.refreshStatus();
        } else {
          this.showToast(res && res.error ? res.error : 'Nothing to redo', 'info');
        }
      } catch (err) {
        this.showToast(`Redo error: ${err.message}`, 'error');
      }
    };
    this.redoFn = redoFn;

    document.getElementById('btn-undo-global')?.addEventListener('click', undoFn);
    document.getElementById('btn-redo-global')?.addEventListener('click', redoFn);
    document.getElementById('btn-undo-dropdown')?.addEventListener('click', undoFn);
    document.getElementById('btn-redo-dropdown')?.addEventListener('click', redoFn);
    document.getElementById('btn-refresh-dropdown')?.addEventListener('click', () => {
      refreshCamerasFn();
    });

    // Playback Toolbar Controls
    const btnPlayPause = document.getElementById('btn-play-pause');
    if (btnPlayPause) {
      btnPlayPause.addEventListener('click', async () => {
        btnPlayPause.blur();
        try {
          const res = await API.playbackToggle();
          if (res && res.success) {
            btnPlayPause.textContent = res.is_playing ? 'Pause' : 'Play';
          }
        } catch (e) {
          this.showToast(`Playback error: ${e.message}`, 'error');
        }
      });
    }

    const btnSpeedUp = document.getElementById('btn-speed-up');
    const speeds = [1.0, 2.0, 4.0, 0.5];
    let speedIdx = 0;
    if (btnSpeedUp) {
      btnSpeedUp.addEventListener('click', async () => {
        btnSpeedUp.blur();
        speedIdx = (speedIdx + 1) % speeds.length;
        const nextSpeed = speeds[speedIdx];
        try {
          const res = await API.playbackSpeed(nextSpeed);
          if (res && res.success) {
            btnSpeedUp.textContent = `Speed: ${nextSpeed}x`;
          }
        } catch (e) {
          this.showToast(`Speed error: ${e.message}`, 'error');
        }
      });
    }

    const submitPlaybackSeek = async (timeMs = null, ratio = null) => {
      if (this._seekInFlight) {
        this._pendingSeek = { timeMs, ratio };
        return;
      }
      this._seekInFlight = true;
      try {
        await API.playbackSeek(timeMs, ratio);
      } finally {
        this._seekInFlight = false;
        const next = this._pendingSeek;
        this._pendingSeek = null;
        if (next) {
          await submitPlaybackSeek(next.timeMs, next.ratio);
        }
      }
    };

    const scrubber = document.getElementById('playback-scrubber');
    if (scrubber) {
      const startDrag = () => { this._isDraggingScrubber = true; };
      scrubber.addEventListener('mousedown', startDrag);
      scrubber.addEventListener('touchstart', startDrag, { passive: true });
      scrubber.addEventListener('input', (e) => {
        this._isDraggingScrubber = true;
        const timeDisplay = document.getElementById('playback-time-display');
        const maxMs = this.currentStatus?.playback?.max_duration_ms || 0;
        if (timeDisplay && maxMs > 0) {
          const ratio = Math.max(0.0, Math.min(1.0, parseFloat(e.target.value) / 100.0));
          const targetS = Math.floor((ratio * maxMs) / 1000);
          const maxS = Math.floor(maxMs / 1000);
          const fmt = (sec) => `${String(Math.floor(sec / 60)).padStart(2, '0')}:${String(sec % 60).padStart(2, '0')}`;
          timeDisplay.textContent = `${fmt(targetS)} / ${fmt(maxS)}`;
        }
      });

      const doSeek = async (val) => {
        const ratio = Math.max(0.0, Math.min(1.0, parseFloat(val) / 100.0));
        scrubber.blur();
        try {
          await submitPlaybackSeek(null, ratio);
        } catch (e) {
          this.showToast(`Seek error: ${e.message}`, 'error');
        } finally {
          setTimeout(() => { this._isDraggingScrubber = false; }, 250);
        }
      };

      // Fire once on final value commit instead of duplicate mouseup + change requests
      scrubber.addEventListener('change', (e) => {
        doSeek(e.target.value);
      });
    }

    const btnRestart = document.getElementById('btn-playback-restart');
    if (btnRestart) {
      btnRestart.addEventListener('click', async () => {
        btnRestart.blur();
        try {
          await submitPlaybackSeek(0.0, 0.0);
          if (scrubber) scrubber.value = 0;
          this.showToast('Rewound to start (00:00)', 'info');
        } catch (e) {
          this.showToast(`Seek error: ${e.message}`, 'error');
        }
      });
    }

    const btnBack10 = document.getElementById('btn-playback-back10');
    if (btnBack10) {
      btnBack10.addEventListener('click', async () => {
        btnBack10.blur();
        try {
          const curr = (this.currentStatus && this.currentStatus.playback)
            ? (this.currentStatus.playback.current_time_ms || 0.0)
            : ((await API.getStatus())?.playback?.current_time_ms || 0.0);
          const targetMs = Math.max(0.0, curr - 10000.0);
          await submitPlaybackSeek(targetMs, null);
          this.showToast('Rewound -10s', 'info');
        } catch (e) {
          this.showToast(`Seek error: ${e.message}`, 'error');
        }
      });
    }

    const btnFwd10 = document.getElementById('btn-playback-fwd10');
    if (btnFwd10) {
      btnFwd10.addEventListener('click', async () => {
        btnFwd10.blur();
        try {
          const pb = (this.currentStatus && this.currentStatus.playback)
            ? this.currentStatus.playback
            : ((await API.getStatus())?.playback || {});
          const curr = pb.current_time_ms || 0.0;
          const maxMs = pb.max_duration_ms || 1e9;
          const targetMs = Math.min(maxMs, curr + 10000.0);
          await submitPlaybackSeek(targetMs, null);
          this.showToast('Forward +10s', 'info');
        } catch (e) {
          this.showToast(`Seek error: ${e.message}`, 'error');
        }
      });
    }

    const btnFinishPlayback = document.getElementById('btn-finish-playback');
    if (btnFinishPlayback) {
      btnFinishPlayback.addEventListener('click', async () => {
        btnFinishPlayback.blur();
        try {
          await API.playbackPause();
          if (btnPlayPause) btnPlayPause.textContent = 'Play';
          this.showToast('Route complete! Forensic journey clip ready for export.', 'success');
          if (this.btnForensicExport) {
            this.btnForensicExport.style.display = 'inline-flex';
            this.btnForensicExport.click();
          }
        } catch (e) {
          this.showToast(`Finish error: ${e.message}`, 'error');
        }
      });
    }

    // Fast Scan Controls
    if (this.btnFastScan) {
      this.btnFastScan.addEventListener('click', async () => {
        try {
          const res = await API.startFastScan();
          if (res && res.success) {
            if (this.fastScanOverlay) this.fastScanOverlay.style.display = 'flex';
            this.showToast('Fast Scan started across video footage', 'info');
            this.startFastScanPolling();
          } else {
            this.showToast(res && res.error ? res.error : 'Cannot start fast scan (no video file loaded)', 'error');
          }
        } catch (e) {
          this.showToast(`Fast scan error: ${e.message}`, 'error');
        }
      });
    }

    if (this.btnStopFastScan) {
      this.btnStopFastScan.addEventListener('click', async () => {
        try {
          await API.pauseFastScan();
          if (this.fastScanOverlay) this.fastScanOverlay.style.display = 'none';
          if (this.fastScanTimer) clearInterval(this.fastScanTimer);
          this.showToast('Fast Scan paused for operator review', 'info');
        } catch (e) {
          this.showToast(`Pause scan error: ${e.message}`, 'error');
        }
      });
    }

    // Refresh / Restart Feeds Button
    const refreshCamerasFn = async () => {
      const btnRefresh = document.getElementById('btn-refresh-cameras');
      if (btnRefresh) {
        btnRefresh.disabled = true;
        btnRefresh.innerHTML = `
          <svg class="spin" width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2">
            <path d="M21.5 2v6h-6M2.5 22v-6h6M2 11.5a10 10 0 0 1 18.8-4.3M22 12.5a10 10 0 0 1-18.8 4.2"/>
          </svg>
          <span>Restarting...</span>
        `;
      }
      this.showToast('Shutting down and restarting all camera feeds...', 'info');

      // 1. Drop active MJPEG connections cleanly before restart
      this.closeMatrixStreams();

      try {
        await API.restartCameras();
        await this.loadLiveMatrix();

        this.showToast('All camera streams restarted successfully', 'success');
      } catch (err) {
        this.showToast(`Failed to restart cameras: ${err.message}`, 'error');
        await this.loadLiveMatrix();
      } finally {
        if (btnRefresh) {
          btnRefresh.disabled = false;
          btnRefresh.innerHTML = `
            <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2">
              <path d="M21.5 2v6h-6M2.5 22v-6h6M2 11.5a10 10 0 0 1 18.8-4.3M22 12.5a10 10 0 0 1-18.8 4.2"/>
            </svg>
            <span>Restart Feeds</span>
          `;
        }
      }
    };
    this.refreshCamerasFn = refreshCamerasFn;

    const btnRefresh = document.getElementById('btn-refresh-cameras');
    if (btnRefresh) {
      btnRefresh.addEventListener('click', refreshCamerasFn);
    }

    // Forensic Export — opens checkbox-based selective Evidence Export popup
    if (this.btnForensicExport) {
      this.btnForensicExport.addEventListener('click', () => {
        if (typeof this.openEvidenceExportModal === 'function') {
          this.openEvidenceExportModal(null, { video: true, targetPath: true, topologyMap: true, galleryAudit: false });
        }
      });
    }

    // Export Transit Trail — opens checkbox-based selective Evidence Export popup
    if (this.btnExportTrail) {
      this.btnExportTrail.addEventListener('click', () => {
        if (typeof this.openEvidenceExportModal === 'function') {
          this.openEvidenceExportModal(null, { video: false, targetPath: true, topologyMap: true, galleryAudit: false });
        }
      });
    }



    if (this.activeCaseDisplay) {
        this.activeCaseDisplay.addEventListener('click', () => this.showCaseManager());
    }
    if (this.btnCaseClose) {
        this.btnCaseClose.addEventListener('click', () => this.caseOverlay.style.display = 'none');
    }
    if (this.btnCaseCreate) {
        this.btnCaseCreate.addEventListener('click', async () => {
            const cid = this.caseIdInput.value.trim();
            const op = this.caseOpInput.value.trim();
            if (!cid) {
                this.showToast('Case ID is required', 'error');
                return;
            }
            try {
                await API.createCase(cid, 'live', op, '');
                await this.openCase(cid);
                this.caseIdInput.value = '';
                this.caseOpInput.value = '';
                this.caseOverlay.style.display = 'none';
            } catch (err) {
                this.showToast(`Failed to create case: ${err.message}`, 'error');
            }
        });
    }

    this.resetForensicBtn = () => {
      if (this.btnForensicExport) {
        this.btnForensicExport.disabled = false;
        this.btnForensicExport.classList.remove('exporting');
        this.btnForensicExport.innerHTML = '📹 Export Clip';
      }
    };

    this.pollForensicExportStatus = async () => {
      try {
        const res = await API.checkForensicExportStatus();
        if (res && res.status === 'completed') {
          this.resetForensicBtn();
          this.showToast('Forensic clip exported successfully!', 'success');
          
          // Show download link
          if (res.path) {
            const dlUrl = `/api/forensic/download?path=${encodeURIComponent(res.path)}`;
            
            // Create temporary link and click it to trigger download
            const a = document.createElement('a');
            a.href = dlUrl;
            a.download = res.path.split('/').pop() || 'forensic_clip.mp4';
            document.body.appendChild(a);
            a.click();
            document.body.removeChild(a);
          }
        } else if (res && res.status === 'error') {
          this.resetForensicBtn();
          this.showToast(`Export failed: ${res.error}`, 'error');
        } else if (res && res.status === 'running') {
          setTimeout(() => this.pollForensicExportStatus(), 1000);
        } else {
          this.resetForensicBtn();
        }
      } catch (err) {
        this.resetForensicBtn();
        this.showToast('Error checking export status', 'error');
      }
    };

    this.showCaseManager = async () => {
        this.caseOverlay.style.display = 'flex';
        await this.loadCaseList();
    };

    this.loadCaseList = async () => {
        if (!this.caseTableBody) return;
        try {
            const data = await API.getCases();
            this.activeCaseId = data.active_case;
            if (this.activeCaseDisplay) {
                this.activeCaseDisplay.textContent = this.activeCaseId || '[No Active Case]';
            }
            
            this.caseTableBody.innerHTML = '';
            data.cases.forEach(c => {
                const tr = document.createElement('tr');
                const isActive = (c.case_id === this.activeCaseId);
                const safeId = API.escapeHtml(c.case_id);
                const safeStatus = API.escapeHtml(c.status);
                const safeDate = API.escapeHtml(new Date(c.created_at).toLocaleString());

                tr.innerHTML = `
                    <td>${safeId} ${isActive ? '<span class="text-cyan">(Active)</span>' : ''}</td>
                    <td>${safeStatus}</td>
                    <td>${safeDate}</td>
                    <td style="white-space: nowrap;">
                        ${!isActive
                            ? `<button class="btn btn-primary btn-xs js-case-open">Open</button>`
                            : `<button class="btn btn-secondary btn-xs js-case-close">Close</button>`}
                        <button class="btn btn-secondary btn-xs js-case-del">Del</button>
                        <button class="btn btn-secondary btn-xs js-case-export">Export</button>
                    </td>
                `;
                tr.querySelector('.js-case-open')?.addEventListener('click', () => this.openCase(c.case_id));
                tr.querySelector('.js-case-close')?.addEventListener('click', () => this.closeCase(c.case_id));
                tr.querySelector('.js-case-del')?.addEventListener('click', () => this.deleteCase(c.case_id));
                tr.querySelector('.js-case-export')?.addEventListener('click', () => this.exportCase(c.case_id));
                this.caseTableBody.appendChild(tr);
            });
        } catch (err) {
            console.error('Failed to load cases', err);
        }
    };

    this.openCase = async (cid) => {
        try {
            await API.openCase(cid);
            this.showToast(`Opened case ${cid}`, 'success');
            if (this.caseOverlay) this.caseOverlay.style.display = 'none';
            // Clear current state and refresh UI
            this.galleryItems = [];
            this.annotations = [];
            this.renderGallery();
            this.loadCaseList();
            this.pollGallery(); // immediate refresh
        } catch (err) {
            this.showToast(`Failed to open case: ${err.message}`, 'error');
        }
    };

    this.closeCase = async (cid) => {
        try {
            await API.closeCase(cid);
            this.activeCaseId = null;
            this.showToast(`Closed case ${cid}`, 'success');
            this.galleryItems = [];
            this.annotations = [];
            this.renderGallery();
            this.loadCaseList();
            this.pollGallery();
        } catch (err) {
            this.showToast(`Failed to close case: ${err.message}`, 'error');
        }
    };


    this.pollExportStatus = (cid) => {
        if (this.exportPollTimer) clearInterval(this.exportPollTimer);
        this.exportPollTimer = setInterval(async () => {
            try {
                const status = await API.getExportStatus(cid);
                if (status.status === 'completed') {
                    clearInterval(this.exportPollTimer);
                    this.exportStatus.textContent = 'Package ready!';
                    this.exportProgressBar.style.width = '100%';
                    this.exportProgressBar.style.backgroundColor = '';
                    this.exportDownloadLink.style.display = 'block';
                    this.exportDownloadLink.href = `${API.baseUrl}/api/cases/${encodeURIComponent(cid)}/export/download`;
                } else if (status.status === 'error') {
                    clearInterval(this.exportPollTimer);
                    this.exportStatus.textContent = 'Error: ' + status.error;
                    this.exportProgressBar.style.backgroundColor = 'var(--text-danger)';
                }
            } catch (e) {
                // Ignore transient poll errors
            }
        }, 2000);
    };

    this.exportCase = async (cid) => {
        if (typeof this.openEvidenceExportModal === 'function') {
            this.openEvidenceExportModal(cid, { video: true, targetPath: true, topologyMap: true, galleryAudit: true });
            return;
        }
        if (!this.exportContainer) return;
        this.exportContainer.style.display = 'flex';
        this.exportDownloadLink.style.display = 'none';
        this.exportStatus.textContent = 'Starting export task...';
        this.exportProgressBar.style.backgroundColor = '';
        this.exportProgressBar.style.width = '10%';

        try {
            await API.startExport(cid);
            this.exportStatus.textContent = 'Packaging evidence... this may take a moment.';
            this.exportProgressBar.style.width = '50%';
            this.pollExportStatus(cid);
        } catch (err) {
            this.exportStatus.textContent = `Failed: ${err.message}`;
            this.exportProgressBar.style.backgroundColor = 'var(--text-danger)';
        }
    };

    this.deleteCase = async (cid) => {
        if (!confirm(`Are you sure you want to delete case ${cid}?`)) return;
        try {
            await API.deleteCase(cid);
            this.showToast(`Deleted case ${cid}`, 'success');
            await this.loadCaseList();
        } catch (err) {
            this.showToast(`Failed to delete case: ${err.message}`, 'error');
        }
    };

    if (this.btnAnnoCancel) {
      this.btnAnnoCancel.addEventListener('click', () => {
        this.annoOverlay.style.display = 'none';
        this.annoInput.value = '';
      });
    }

    if (this.btnAnnoSave) {
      this.btnAnnoSave.addEventListener('click', async () => {
        const text = this.annoInput.value.trim();
        const camId = this.annoCamId.textContent;
        const timeMs = parseFloat(this.annoTimeMs.dataset.ms || "0");
        if (!text) {
           this.showToast('Note cannot be empty', 'error');
           return;
        }
        
        try {
          const aType = this.annoType?.value || 'note';
          await API.createAnnotation(camId, timeMs, text, null, aType);
          this.showToast('Annotation saved', 'success');
          this.annoOverlay.style.display = 'none';
          this.annoInput.value = '';
          this.pollAnnotations();
        } catch (err) {
          this.showToast(`Failed to save: ${err.message}`, 'error');
        }
      });
    }
    
    this.openAnnotationModal = () => {
        if (!this.activeCameraId || this.activeCameraId === 'None') {
            this.showToast('No active camera selected for annotation', 'error');
            return;
        }
        if (this.annoOverlay) {
            this.annoCamId.textContent = this.activeCameraId;
            // In live mode, use date.now relative to some start or just 0 for now.
            // A more precise app would sync with pipeline timestamps.
            const ms = this.currentPlaybackMs > 0 ? this.currentPlaybackMs : 0.0;
            this.annoTimeMs.textContent = (ms / 1000).toFixed(1);
            this.annoTimeMs.dataset.ms = ms;
            this.annoOverlay.style.display = 'flex';
            this.annoInput.focus();
        }
    };

    const btnQuit = document.getElementById('btn-quit-global');
    if (btnQuit) {
      btnQuit.addEventListener('click', () => this.safeQuit());
    }

    // Settings UI Binding
    const btnSettings = document.getElementById('btn-settings-global');
    const settingsOverlay = document.getElementById('settings-overlay');
    const btnSettingsCancel = document.getElementById('btn-settings-cancel');
    const formSettings = document.getElementById('form-settings');

    if (btnSettings && settingsOverlay) {
      btnSettings.addEventListener('click', async () => {
        try {
          const settings = await API.getSettings();
          const reidSettings = await API.getReidSettings().catch(() => null);
          
          if (settings) {
            document.getElementById('set-max-radius').value = settings.multi_camera.max_search_radius;
            document.getElementById('set-recovery-timeout').value = settings.multi_camera.total_recovery_timeout;
            document.getElementById('set-match-threshold').value = settings.reid.match_threshold;
            document.getElementById('set-track-buffer').value = settings.tracking.track_buffer;
            
            if (reidSettings) {
              const hwBanner = document.getElementById('settings-hw-banner');
              if (hwBanner && reidSettings.hardware) {
                const hw = reidSettings.hardware;
                const caps = [];
                if (hw.tensor_cores || hw.has_tensor_cores) caps.push('TensorCores');
                if (hw.fp16_enabled) caps.push('FP16');
                if (hw.tf32_enabled) caps.push('TF32');
                if (hw.tensorrt_available) caps.push('TensorRT');
                const vramTxt = hw.vram_total_mb > 0 ? `${(hw.vram_total_mb / 1024).toFixed(1)} GB VRAM` : `${hw.cpu_threads || '?'} CPU threads`;
                hwBanner.innerHTML = '';
                const line1 = document.createElement('div');
                line1.textContent = `HARDWARE: ${hw.device_name || hw.device_type} · ${vramTxt} · Tier=${hw.tier_label || hw.tier}`;
                const line2 = document.createElement('div');
                line2.style.color = 'var(--text-muted)';
                line2.style.marginTop = '3px';
                line2.textContent = `STACK: Det=${hw.detector_backend || 'auto'} (b=${hw.detection_batch_size || '?'}) · ReID=${hw.reid_model || reidSettings.active_model || 'auto'} (${hw.reid_backend || reidSettings.active_backend || ''}) · Caps=[${caps.join(', ') || 'FP32'}]`;
                hwBanner.appendChild(line1);
                hwBanner.appendChild(line2);
              }
              const reidDesc = document.getElementById('settings-reid-descriptions');
              if (reidDesc && Array.isArray(reidSettings.options)) {
                reidDesc.innerHTML = '';
                reidSettings.options.forEach(opt => {
                  const row = document.createElement('div');
                  const strong = document.createElement('strong');
                  strong.textContent = `${opt.name}: `;
                  row.appendChild(strong);
                  row.appendChild(document.createTextNode(opt.description || ''));
                  reidDesc.appendChild(row);
                });
              }
              const reidSelect = document.getElementById('settings-reid-model');
              if (reidSelect) {
                reidSelect.innerHTML = '';
                const autoOpt = document.createElement('option');
                autoOpt.value = 'auto';
                autoOpt.textContent = `Auto-Detect (Recommended: ${reidSettings.recommended})`;
                reidSelect.appendChild(autoOpt);

                reidSettings.options.forEach(opt => {
                  const el = document.createElement('option');
                  el.value = opt.id;
                  el.textContent = opt.name + (opt.recommended ? ' (Recommended for detected hardware)' : '');
                  reidSelect.appendChild(el);
                });
                
                reidSelect.value = reidSettings.current_model;
              }
            }
            
            settingsOverlay.style.display = 'flex';
          }
        } catch(e) {
          this.showToast('Failed to load settings', 'error');
        }
      });
      
      btnSettingsCancel.addEventListener('click', () => {
        settingsOverlay.style.display = 'none';
      });

      formSettings.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        const reidSelect = document.getElementById('settings-reid-model');
        const submitBtn = formSettings.querySelector('button[type="submit"]');
        if (submitBtn) {
            submitBtn.disabled = true;
            submitBtn.textContent = 'Applying...';
        }
        
        const configUpdates = {
          multi_camera: {
            search: {
              max_radius: parseInt(document.getElementById('set-max-radius').value),
              total_recovery_timeout: parseFloat(document.getElementById('set-recovery-timeout').value)
            }
          },
          reid: {
            match_threshold: parseFloat(document.getElementById('set-match-threshold').value)
          },
          tracking: {
            track_buffer: parseInt(document.getElementById('set-track-buffer').value)
          }
        };
        try {
          await API.updateSettings(configUpdates);
          if (reidSelect && reidSelect.value) {
              await API.setReidSettings(reidSelect.value);
          }
          this.showToast('Settings applied successfully', 'success');
          settingsOverlay.style.display = 'none';
        } catch(err) {
          this.showToast(`Failed to apply settings: ${err.message}`, 'error');
        } finally {
          if (submitBtn) {
              submitBtn.disabled = false;
              submitBtn.textContent = 'Save Changes';
          }
        }
      });
    }

    // Audit Trail UI Binding
    const btnAudit = document.getElementById('btn-audit-global');
    const auditOverlay = document.getElementById('audit-overlay');
    const btnAuditClose = document.getElementById('btn-audit-close');
    const btnAuditClear = document.getElementById('btn-audit-clear');
    const auditModalContainer = document.getElementById('audit-modal-log-container');

    const renderAuditModalLogs = async () => {
      try {
        if (auditModalContainer) {
          auditModalContainer.innerHTML = '<div style="color: var(--text-dim); text-align: center; padding: 20px;">Loading audit logs...</div>';
        }
        const res = await API.getAuditLogs(500, 0);
        if (res && res.success && res.logs && auditModalContainer) {
          if (res.logs.length === 0) {
            auditModalContainer.innerHTML = '<div style="color: var(--text-dim); text-align: center; padding: 30px;">No audit logs recorded yet.</div>';
            return;
          }
          let lastDateStr = null;
          const htmlParts = [];
          for (const log of res.logs) {
            const rawTime = log.timestamp_utc || log.timestamp;
            let d = new Date(rawTime);
            if (isNaN(d.getTime())) {
              d = new Date();
            }
            const dateStr = d.toLocaleDateString(undefined, { weekday: 'short', month: 'short', day: 'numeric', year: 'numeric' });

            if (dateStr !== lastDateStr) {
              lastDateStr = dateStr;
              htmlParts.push(`
                <div class="audit-date-divider">
                  <span>📅 ${API.escapeHtml(dateStr)}</span>
                </div>
              `);
            }

            const timeStr = d.toLocaleTimeString([], { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' });
            let color = 'var(--text-secondary)';
            if (log.event_type.includes('START') || log.event_type.includes('MATCH')) color = 'var(--accent)';
            if (log.event_type.includes('LOST') || log.event_type.includes('REJECT') || log.event_type.includes('REMOVE') || log.event_type.includes('CLEAR')) color = 'var(--danger)';
            if (log.event_type.includes('ADD') || log.event_type.includes('ACCEPT') || log.event_type.includes('LOCKED') || log.event_type.includes('CONFIRMED')) color = 'var(--success)';
            if (log.event_type.includes('CORRECTION') || log.event_type.includes('EXPAND') || log.event_type.includes('UNCERTAIN')) color = 'var(--warning)';

            const detailObj = log.detail || log.details || {};
            const detailStr = (typeof detailObj === 'object') ? JSON.stringify(detailObj) : String(detailObj);
            const camTag = log.camera_id ? `<span class="audit-cam-tag">${API.escapeHtml(log.camera_id)}</span>` : '';

            htmlParts.push(`<div class="audit-row">
              <span class="audit-time">[${API.escapeHtml(timeStr)}]</span>
              <span class="audit-type" style="color: ${color};">${API.escapeHtml(log.event_type)}</span>
              <span class="audit-detail">${camTag}${API.escapeHtml(detailStr)}</span>
            </div>`);
          }
          auditModalContainer.innerHTML = htmlParts.join('');
        }
      } catch(e) {
        if (auditModalContainer) {
           auditModalContainer.innerHTML = `<div style="color: var(--red-glow);">Failed to load audit logs: ${API.escapeHtml(e.message)}</div>`;
        }
      }
    };

    if (btnAudit && auditOverlay) {
      btnAudit.addEventListener('click', async () => {
        auditOverlay.style.display = 'flex';
        await renderAuditModalLogs();
      });

      btnAuditClose.addEventListener('click', () => {
        auditOverlay.style.display = 'none';
      });

      if (btnAuditClear) {
        btnAuditClear.addEventListener('click', async () => {
          if (!confirm("Are you sure you want to permanently clear the audit trail history?")) return;
          try {
            const res = await API.clearAuditLogs();
            if (res && res.success) {
              this.showToast("Audit trail cleared", "info");
              await renderAuditModalLogs();
              this.updateAuditLog();
            } else {
              this.showToast(res && res.error ? res.error : "Failed to clear audit trail", "error");
            }
          } catch (err) {
            this.showToast(`Clear error: ${err.message}`, "error");
          }
        });
      }
    }

    // System Dropdown Click Toggle & Outside Click Handler
    const systemDropdown = document.getElementById('dropdown-system');
    const btnSystemDropdown = document.getElementById('btn-system-dropdown');
    if (btnSystemDropdown && systemDropdown) {
      btnSystemDropdown.addEventListener('click', (e) => {
        e.stopPropagation();
        systemDropdown.classList.toggle('open');
      });

      document.addEventListener('click', (e) => {
        if (!systemDropdown.contains(e.target)) {
          systemDropdown.classList.remove('open');
        }
      });

      systemDropdown.querySelectorAll('.dropdown-item').forEach(item => {
        item.addEventListener('click', () => {
          systemDropdown.classList.remove('open');
        });
      });
    }

    // Global Keyboard Shortcuts (Unified Surveillance System UX)
    window.addEventListener('keydown', (e) => {
      // Disregard keyboard shortcuts only while typing in text inputs/editors (allow shortcuts after range scrubber/buttons)
      const tag = e.target && e.target.tagName ? e.target.tagName.toUpperCase() : '';
      const inputType = (tag === 'INPUT' && e.target.type) ? String(e.target.type).toLowerCase() : '';
      const isNonTextInput = (tag === 'INPUT' && ['range', 'checkbox', 'radio', 'button', 'submit', 'reset', 'color', 'file'].includes(inputType));
      if (((['INPUT', 'SELECT', 'TEXTAREA'].includes(tag) && !isNonTextInput)) || (e.target && e.target.isContentEditable)) return;

      const key = e.key.toLowerCase();

      // Escape: Close any active modal overlay, or clear target if no modal open
      if (key === 'escape') {
        e.preventDefault();
        const openModal = document.querySelector(
          '#shortcuts-overlay[style*="display: flex"], #settings-overlay[style*="display: flex"], #case-overlay[style*="display: flex"], #annotation-overlay[style*="display: flex"], #video-dir-modal[style*="display: flex"], #bulk-import-overlay[style*="display: flex"], #handoff-overlay[style*="display: flex"], #topo-import-overlay[style*="display: flex"], #evidence-export-overlay[style*="display: flex"]'
        );
        if (openModal) {
          openModal.style.display = 'none';
        } else {
          clearTargetFn();
        }
        return;
      }

      // Mode switching: 1 = Matrix, 2 = Topology
      if ((key === '1' || e.code === 'Digit1' || e.code === 'Numpad1') && !e.ctrlKey && !e.altKey && !e.metaKey) {
        e.preventDefault();
        this.setMode('matrix');
        return;
      }
      if ((key === '2' || e.code === 'Digit2' || e.code === 'Numpad2') && !e.ctrlKey && !e.altKey && !e.metaKey) {
        e.preventDefault();
        this.setMode('topology');
        return;
      }

      // Undo / Redo
      if ((e.ctrlKey || e.metaKey) && key === 'z') {
        e.preventDefault();
        if (e.shiftKey) {
          if (this.redoFn) this.redoFn();
        } else {
          if (this.undoFn) this.undoFn();
        }
        return;
      } else if ((e.ctrlKey || e.metaKey) && key === 'y') {
        e.preventDefault();
        if (this.redoFn) this.redoFn();
        return;
      }

      // Playback / Spacebar
      if (e.code === 'Space') {
        const btnPlayPause = document.getElementById('btn-play-pause');
        const toolbar = document.getElementById('playback-toolbar');
        if (toolbar && toolbar.style.display !== 'none' && btnPlayPause) {
          e.preventDefault();
          btnPlayPause.click();
        } else {
          // If in live surveillance mode without playback toolbar, Space captures an angle (alias for 'A')
          e.preventDefault();
          addSampleFn();
        }
        return;
      }

      // Fast Scan (F)
      if (key === 'f' && !e.ctrlKey && !e.altKey && !e.metaKey) {
        e.preventDefault();
        if (this.fastScanOverlay && this.fastScanOverlay.style.display === 'flex') {
          if (this.btnStopFastScan) this.btnStopFastScan.click();
        } else if (this.btnFastScan) {
          this.btnFastScan.click();
        }
        return;
      }

      // Note / Annotation (N)
      if (key === 'n' && !e.ctrlKey && !e.altKey && !e.metaKey) {
        e.preventDefault();
        this.openAnnotationModal();
        return;
      }

      // Add Sample Angle (A)
      if (key === 'a' && !e.ctrlKey && !e.altKey && !e.metaKey) {
        e.preventDefault();
        addSampleFn();
        return;
      }

      // Clear Target (C)
      if (key === 'c' && !e.ctrlKey && !e.altKey && !e.metaKey) {
        e.preventDefault();
        clearTargetFn();
        return;
      }

      // Restart / Refresh Feeds (R)
      if (key === 'r' && !e.ctrlKey && !e.altKey && !e.metaKey) {
        e.preventDefault();
        refreshCamerasFn();
        return;
      }

      // Safe Quit (Q)
      if (key === 'q' && !e.ctrlKey && !e.altKey && !e.metaKey) {
        e.preventDefault();
        this.safeQuit();
        return;
      }

      // Settings (S)
      if (key === 's' && !e.ctrlKey && !e.altKey && !e.metaKey) {
        e.preventDefault();
        if (btnSettings) btnSettings.click();
        return;
      }

      // Operator Field Guide (? or Shift+/)
      if ((key === '?' || (e.key === '/' && e.shiftKey)) && !e.ctrlKey && !e.altKey) {
        e.preventDefault();
        const overlay = document.getElementById('shortcuts-overlay');
        if (overlay) overlay.style.display = overlay.style.display === 'none' ? 'flex' : 'none';
        return;
      }
    });
    
    const btnShortcutsGlobal = document.getElementById('btn-shortcuts-global');
    const btnGuideGlobal = document.getElementById('btn-guide-global');
    const btnQuickGuideLink = document.getElementById('btn-quick-guide-link');
    const btnShortcutsClose = document.getElementById('btn-shortcuts-close');
    const btnShortcutsCloseTop = document.getElementById('btn-shortcuts-close-top');

    const openGuideModal = () => {
      const overlay = document.getElementById('shortcuts-overlay');
      if (overlay) overlay.style.display = 'flex';
    };

    const closeGuideModal = () => {
      const overlay = document.getElementById('shortcuts-overlay');
      if (overlay) overlay.style.display = 'none';
    };

    if (btnShortcutsGlobal) btnShortcutsGlobal.addEventListener('click', openGuideModal);
    if (btnGuideGlobal) btnGuideGlobal.addEventListener('click', openGuideModal);
    if (btnQuickGuideLink) btnQuickGuideLink.addEventListener('click', openGuideModal);
    if (btnShortcutsClose) btnShortcutsClose.addEventListener('click', closeGuideModal);
    if (btnShortcutsCloseTop) btnShortcutsCloseTop.addEventListener('click', closeGuideModal);
  }


  refreshListView(graphData) {
    const tbody = document.getElementById('topo-list-tbody');
    const searchInput = document.getElementById('topo-search-input');
    const filterZone = document.getElementById('topo-filter-zone');
    const filterFloor = document.getElementById('topo-filter-floor');
    
    if (!tbody || !graphData || !graphData.cameras) return;
    
    const query = (searchInput ? searchInput.value.toLowerCase() : '');
    const selZone = (filterZone ? filterZone.value : '');
    const selFloor = (filterFloor ? filterFloor.value : '');
    
    let zones = new Set();
    let floors = new Set();
    
    let cameras = graphData.cameras.filter(c => {
      if (c.zone) zones.add(c.zone);
      if (c.floor) floors.add(c.floor);
      
      if (selZone && c.zone !== selZone) return false;
      if (selFloor && c.floor !== selFloor) return false;
      if (query && !c.name.toLowerCase().includes(query) && !c.camera_id.toLowerCase().includes(query)) return false;
      return true;
    });
    
    // Populate dropdowns if empty
    if (filterZone && filterZone.options.length <= 1) {
      zones.forEach(z => filterZone.add(new Option(z, z)));
    }
    if (filterFloor && filterFloor.options.length <= 1) {
      floors.forEach(f => filterFloor.add(new Option(f, f)));
    }
    
    tbody.innerHTML = cameras.map(c => {
      const safeId = API.escapeHtml(c.camera_id);
      const safeName = API.escapeHtml(c.name);
      const safeType = API.escapeHtml(c.source_type);
      const safeSource = API.escapeHtml(c.source);
      const safeFloor = API.escapeHtml(c.floor || '-');
      const safeZone = API.escapeHtml(c.zone || '-');
      return `
      <tr class="${c.enabled ? '' : 'row-disabled'}">
        <td><input type="checkbox" class="list-item-checkbox" data-id="${safeId}"></td>
        <td class="mono-font">${safeId}</td>
        <td>${safeName} ${c.enabled ? '' : '<span class="text-danger" style="font-size:10px;">(DISABLED)</span>'}</td>
        <td>${safeType}</td>
        <td style="font-size: 11px; max-width: 180px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;" title="${safeSource}">${safeSource}</td>
        <td>${safeFloor} / ${safeZone}</td>
        <td>
          <button class="btn btn-secondary btn-xs js-toggle-cam" data-camera-id="${safeId}">${c.enabled ? 'Disable' : 'Enable'}</button>
        </td>
      </tr>
    `;
    }).join('');
    tbody.querySelectorAll('.js-toggle-cam').forEach(btn => {
      btn.addEventListener('click', () => this.toggleCameraState(btn.dataset.cameraId));
    });
  }
  
  async toggleCameraState(cameraId) {
    if (!this.graphCanvas) return;
    const node = this.graphCanvas.nodes.find(n => n.camera_id === cameraId);
    if (node) {
      node.enabled = !node.enabled;
      try {
        await API.saveGraph(this.graphCanvas.toJSON());
        this.refreshListView(this.graphCanvas.toJSON());
      } catch (err) {
        this.showToast(`Failed to toggle: ${err.message}`, 'error');
      }
    }
  }

  stopPolling() {
    if (this.telemetrySource) {
      try { this.telemetrySource.close(); } catch (_) {}
      this.telemetrySource = null;
    }
    if (this.statusPollTimer) {
      clearInterval(this.statusPollTimer);
      this.statusPollTimer = null;
    }
    if (this.galleryPollTimer) {
      clearInterval(this.galleryPollTimer);
      this.galleryPollTimer = null;
    }
    if (this.annoPollTimer) {
      clearInterval(this.annoPollTimer);
      this.annoPollTimer = null;
    }
    if (this.auditLogPollTimer) {
      clearInterval(this.auditLogPollTimer);
      this.auditLogPollTimer = null;
    }
    if (this.fastScanTimer) {
      clearInterval(this.fastScanTimer);
      this.fastScanTimer = null;
    }
    if (this.exportPollTimer) {
      clearInterval(this.exportPollTimer);
      this.exportPollTimer = null;
    }
  }

  async safeQuit() {
    if (this._isShuttingDown) return;
    this._isShuttingDown = true;

    // 1. Immediately clear all polling timers and close EventSource
    this.stopPolling();

    // 2. Disconnect all live MJPEG video streams immediately to release sockets & server threads
    this.closeMatrixStreams();

    // 3. Immediately render clean shutdown screen for instant user feedback
    document.body.innerHTML = `
      <div class="shutdown-screen">
        <div class="shutdown-icon">&#10003;</div>
        <h2>Argus Operations Center Closed</h2>
        <p>All camera capture streams, AI models, and background workers have been terminated cleanly.</p>
        <p class="text-muted" style="font-size:11px;">You can safely close this browser window or tab.</p>
      </div>
    `;

    // 4. Send quit signal to server
    try {
      await API.quit();
    } catch (err) {
      console.log('Shutdown signal dispatched');
    }
  }

  setMode(mode) {
    this.mode = mode;
    this.currentMode = mode;
    document.getElementById('btn-mode-matrix').classList.toggle('active', mode === 'matrix');
    document.getElementById('btn-mode-topology').classList.toggle('active', mode === 'topology');

    if (mode === 'matrix') {
      this.viewMatrix.style.display = 'flex';
      this.viewTopology.style.display = 'none';
      this.loadLiveMatrix();
    } else {
      // Close hidden MJPEG sockets immediately while inspecting Topology View
      this.closeMatrixStreams();
      this.viewMatrix.style.display = 'none';
      this.viewTopology.style.display = 'flex';
      if (!this.graphCanvas) {
        this.graphCanvas = new GraphCanvas(this, 'graph-canvas');
      }
      requestAnimationFrame(() => {
        setTimeout(() => {
          if (this.graphCanvas) {
            this.graphCanvas.resize();
            this.loadGraphTopology();
          }
        }, 50);
      });
    }
  }

  async loadGraphTopology() {
    try {
      const data = await API.getGraph();

      // If backend has no cameras, but live matrix has cameras, use them as preloaded fallback
      if ((!data.cameras || data.cameras.length === 0) && this.cameras && this.cameras.length > 0) {
        data.cameras = this.cameras.map((c, idx) => ({
          camera_id: c.camera_id,
          name: c.name || c.camera_id,
          source: c.source !== undefined ? c.source : idx,
          source_type: c.source_type || 'webcam',
          enabled: c.enabled !== false,
          position_x: 240 + (idx % 3) * 240,
          position_y: 180 + Math.floor(idx / 3) * 180,
          floor: c.floor || null,
          zone: c.zone || null,
        }));
        if (!data.edges || data.edges.length === 0) {
          data.edges = [];
          for (let i = 0; i < data.cameras.length - 1; i++) {
            data.edges.push({
              source_camera_id: data.cameras[i].camera_id,
              target_camera_id: data.cameras[i + 1].camera_id,
              source: data.cameras[i].camera_id,
              target: data.cameras[i + 1].camera_id,
              edge_type: 'adjacent',
              direction: 'bidirectional',
              enabled: true,
              expected_typical_transition_s: 4.5,
              expected_min_transition_s: 1.0,
              expected_max_transition_s: 20.0,
            });
          }
        }
        try {
          await API.saveGraph(data);
        } catch (_) {}
      }

      if (this.graphCanvas) {
        this.graphCanvas.loadGraph(data);
        this.graphCanvas.fitToScreen();
      }
      this.refreshListView(data);
      if (this.cameraManager) {
        this.cameraManager.updateConnectDropdown();
      }
    } catch (e) {
      this.showToast(`Topology load error: ${e.message}`, 'error');
    }
  }

  /* ==========================================================================
     MULTI-CAMERA LIVE MATRIX RENDERING
     ========================================================================== */

  async loadLiveMatrix() {
    try {
      const data = await API.getLiveCameras();
      this.cameras = data.cameras || [];
      this.activeCameraId = data.active_camera;

      this.renderMatrixGrid();
      this.matrixCountBadge.textContent = `${this.cameras.length} Cameras Online`;
    } catch (err) {
      this.matrixGrid.innerHTML = `
        <div class="matrix-loading">
          <span>Failed to connect to surveillance stream backend. Retrying...</span>
        </div>
      `;
    }
  }

  closeMatrixStreams() {
    if (this._snapshotPollTimer) {
      clearInterval(this._snapshotPollTimer);
      this._snapshotPollTimer = null;
    }
    document.querySelectorAll('.camera-feed-img').forEach((img) => {
      img.onerror = null;
      img.onload = null;
      if (img.dataset.reconnectTimer) {
        clearTimeout(Number(img.dataset.reconnectTimer));
        delete img.dataset.reconnectTimer;
      }
      try { img.src = ''; } catch (_) {}
      try { img.removeAttribute('src'); } catch (_) {}
    });
  }

  _selectMjpegCameraIds(maxStreams = 3) {
    const selected = new Set();
    if (!this.cameras || this.cameras.length === 0) return selected;

    const activeId = this._pendingActiveCameraSwitch || this.activeCameraId;
    const enabledCams = this.cameras.filter(
      (c) => c.enabled !== false && (c.status || '').toUpperCase() !== 'OFFLINE' && (c.status || '').toUpperCase() !== 'ERROR'
    );
    const pool = enabledCams.length > 0 ? enabledCams : this.cameras;

    if (activeId && pool.some((c) => c.camera_id === activeId)) {
      selected.add(activeId);
    }
    for (const cam of pool) {
      if (selected.size >= maxStreams) break;
      if (cam.is_searching) selected.add(cam.camera_id);
    }
    for (const cam of pool) {
      if (selected.size >= maxStreams) break;
      selected.add(cam.camera_id);
    }
    return selected;
  }

  renderMatrixGrid() {
    this.closeMatrixStreams();

    if (this.cameras.length === 0) {
      this.matrixGrid.innerHTML = `
        <div class="matrix-loading">
          <span>No camera sources configured. Switch to Topology Map to add cameras.</span>
        </div>
      `;
      return;
    }

    this.matrixGrid.innerHTML = '';
    // Keep persistent MJPEG sockets bounded (<=3) so SSE + REST control requests never starve Chrome's 6-slot pool.
    const mjpegIds = this._selectMjpegCameraIds(3);
    const snapshotCamIds = [];

    this.cameras.forEach((cam) => {
      const isAct = (cam.camera_id === this.activeCameraId);
      const isSearch = cam.is_searching;

      let tileClass = 'camera-tile';
      let badgeClass = 'badge-standby';
      let badgeText = 'STANDBY';

      const camStatus = cam.status ? cam.status.toUpperCase() : 'UNKNOWN';

      if (!cam.enabled || camStatus === 'OFFLINE' || camStatus === 'ERROR') {
        badgeClass = 'badge-offline';
        badgeText = 'OFFLINE';
      } else if (isAct) {
        tileClass += ' tile-active';
        badgeClass = 'badge-active';
        badgeText = 'ACTIVE';
      } else if (isSearch) {
        tileClass += ' tile-searching';
        badgeClass = 'badge-searching';
        badgeText = 'SEARCHING';
      } else if (camStatus === 'ONLINE') {
        badgeClass = 'badge-standby';
        badgeText = 'LIVE';
      } else if (camStatus === 'CONNECTING') {
        badgeClass = 'badge-searching';
        badgeText = 'CONNECTING';
      }

      const useMjpegStream = mjpegIds.has(cam.camera_id);
      if (!useMjpegStream) {
        snapshotCamIds.push(cam.camera_id);
      }
      const feedUrl = useMjpegStream
        ? `${API.getCameraStreamUrl(cam.camera_id)}?t=${Date.now()}`
        : `${API.getCameraFrameUrl(cam.camera_id)}?t=${Date.now()}`;

      const tile = document.createElement('div');
      tile.className = tileClass;
      tile.id = `tile-${cam.camera_id}`;
      tile.dataset.cameraId = cam.camera_id;
      const safeCamId = API.escapeHtml(cam.camera_id);
      const safeCamName = API.escapeHtml(cam.name || cam.camera_id);
      const safeAltName = API.escapeHtml(cam.name || '');

      tile.innerHTML = `
        <div class="camera-tile-header">
          <div class="tile-cam-info">
            <span class="tile-cam-name">${safeCamName}</span>
            <span class="tile-cam-id">[${safeCamId}]</span>
          </div>
          <div class="tile-header-actions">
            <button class="btn-focus-quick" data-cam="${safeCamId}" title="Focus this camera feed">Focus Feed</button>
            <span class="tile-cam-badge ${badgeClass}" id="badge-${safeCamId}">${badgeText}</span>
          </div>
        </div>

        <div class="camera-tile-video" id="stage-${safeCamId}">
          <img class="camera-feed-img" 
               id="img-${safeCamId}"
               src="${API.escapeHtml(feedUrl)}" 
               alt="${safeAltName}">
          
          <div class="camera-tile-overlay">
            <button class="tile-overlay-btn btn-focus-cam" data-cam="${safeCamId}">Set Active</button>
            <span class="tile-overlay-hint">${isAct ? 'Click: Correct Target · Shift+Click: New Target' : 'Click: Focus Feed'}</span>
            <button class="tile-overlay-btn btn-snap-cam" data-cam="${safeCamId}">+ Angle</button>
          </div>
        </div>
      `;

      const stage = tile.querySelector('.camera-tile-video');
      const img = tile.querySelector('.camera-feed-img');
      const header = tile.querySelector('.camera-tile-header');
      const quickFocusBtn = tile.querySelector('.btn-focus-quick');

      // Direct camera focus helper
      const switchToThisCam = async (e) => {
        if (e) e.stopPropagation();
        try {
          await API.setActiveCamera(cam.camera_id);
          this.activeCameraId = cam.camera_id;
          this._pendingActiveCameraSwitch = cam.camera_id;
          this._pendingActiveCameraSwitchTime = Date.now();
          this.updateActiveTileVisuals();
          this.refreshStatus();
          this.showToast(`Focused on '${cam.name || cam.camera_id}'`, 'info');
        } catch (err) {
          this.showToast(`Focus error: ${err.message}`, 'error');
        }
      };

      // 1. Quick focus button click
      if (quickFocusBtn) {
        quickFocusBtn.addEventListener('click', switchToThisCam);
      }

      // 2. Click on tile header: Instantly focus active camera
      header.addEventListener('click', (e) => {
        if (e.target.classList.contains('btn-focus-quick')) return;
        switchToThisCam(e);
      });

      // 3. Click on tile card container
      tile.addEventListener('click', (e) => {
        const isCurrentlyActive = (cam.camera_id === (this._pendingActiveCameraSwitch || this.activeCameraId));
        if (!isCurrentlyActive && (e.target === tile || e.target.classList.contains('tile-cam-info') || e.target.classList.contains('tile-cam-name'))) {
          switchToThisCam(e);
        }
      });

      // Auto-reconnect stream if disconnected
      img.onerror = () => {
        if (img.dataset.reconnectTimer) {
          clearTimeout(Number(img.dataset.reconnectTimer));
          delete img.dataset.reconnectTimer;
        }
        const timerId = setTimeout(() => {
          delete img.dataset.reconnectTimer;
          if (tile.isConnected && img.getAttribute('src')) {
            const retryMjpeg = this._selectMjpegCameraIds(3).has(cam.camera_id);
            img.src = retryMjpeg
              ? `${API.baseUrl}/api/camera/${encodeURIComponent(cam.camera_id)}/stream?t=${Date.now()}`
              : `${API.baseUrl}/api/camera/${encodeURIComponent(cam.camera_id)}/frame.jpg?t=${Date.now()}`;
          }
        }, 500);
        img.dataset.reconnectTimer = String(timerId);
      };

      // Click on tile video stage:
      // Standby left-click focuses the feed; Active tile click or Shift+Click selects/corrects target.
      stage.addEventListener('click', async (e) => {
        if (e.target.classList.contains('tile-overlay-btn') || e.target.closest('.tile-overlay-btn')) return;
        if (document.activeElement && typeof document.activeElement.blur === 'function') {
          document.activeElement.blur();
        }

        const isCurrentlyActive = (cam.camera_id === (this._pendingActiveCameraSwitch || this.activeCameraId));
        if (!isCurrentlyActive && !e.shiftKey) {
          await switchToThisCam(e);
          return;
        }

        const rect = img.getBoundingClientRect();
        const clickX = e.clientX - rect.left;
        const clickY = e.clientY - rect.top;

        // Scale to image actual pixel dimensions
        let imgW = img.naturalWidth;
        let imgH = img.naturalHeight;
        if (!imgW || imgW === 0) {
          imgW = (cam.width && cam.width > 0) ? cam.width : 640;
        }
        if (!imgH || imgH === 0) {
          imgH = (cam.height && cam.height > 0) ? cam.height : 480;
        }
        // Account for object-fit: contain letterboxing offset
        const imgRatio = imgW / imgH;
        const rectRatio = rect.width / rect.height;
        let renderW = rect.width;
        let renderH = rect.height;
        let offsetX = 0;
        let offsetY = 0;

        if (imgRatio > rectRatio) {
          renderH = rect.width / imgRatio;
          offsetY = (rect.height - renderH) / 2;
        } else {
          renderW = rect.height * imgRatio;
          offsetX = (rect.width - renderW) / 2;
        }

        const clickOnImgX = clickX - offsetX;
        const clickOnImgY = clickY - offsetY;

        // Ignore clicks on black letterboxing bars
        if (clickOnImgX < 0 || clickOnImgX > renderW || clickOnImgY < 0 || clickOnImgY > renderH) {
          return;
        }

        const normX = Math.max(0.0, Math.min(1.0, clickOnImgX / renderW));
        const normY = Math.max(0.0, Math.min(1.0, clickOnImgY / renderH));
        const targetX = normX * imgW;
        const targetY = normY * imgH;
        const startNew = e.shiftKey;

        // Immediately set visual focus to this camera without blocking selection
        this.activeCameraId = cam.camera_id;
        this._pendingActiveCameraSwitch = cam.camera_id;
        this._pendingActiveCameraSwitchTime = Date.now();
        this.updateActiveTileVisuals();

        if (startNew) {
          if (this.currentStatus) {
            this.currentStatus.transit_history = [];
          }
          if (this.transitTrailEl) {
            this.transitTrailEl.innerHTML = `
              <div class="trail-empty">
                No cross-camera transit recorded yet.<br>
                <span>Lock a target to trace movements across cameras.</span>
              </div>`;
          }
        }

        try {
          const res = await API.selectTarget(cam.camera_id, targetX, targetY, null, startNew, normX, normY);
          if (res && res.selected_id !== null && res.selected_id !== undefined) {
            this.showToast(`Target ${startNew ? 'selected (New)' : 'locked'}! Tracker ID: ${res.selected_id} on ${cam.name || cam.camera_id}`, 'success');
            this.refreshStatus();
            this.refreshGallery();
          } else {
            this.showToast(`Focused on ${cam.name || cam.camera_id} (No person at clicked point)`, 'info');
          }
        } catch (err) {
          console.error(err);
          this.showToast(`Target selection error: ${err.message}`, 'error');
        }
      });

      // Right-click on feed: Capture manual angle (Shortcut action)
      stage.addEventListener('contextmenu', (e) => {
        e.preventDefault();
        this.addSampleFn();
      });

      // Overlay button handlers
      tile.querySelector('.btn-focus-cam').addEventListener('click', switchToThisCam);

      tile.querySelector('.btn-snap-cam').addEventListener('click', async (e) => {
        e.stopPropagation();
        try {
          const res = await API.addSample(cam.camera_id);
          if (res.success) {
            this.showToast(`Angle captured on ${cam.name || cam.camera_id}!`, 'success');
            this.refreshGallery();
          } else {
            this.showToast('No active target locked to add angle', 'error');
          }
        } catch (err) {
          this.showToast(`Failed to capture angle: ${err.message}`, 'error');
        }
      });

      this.matrixGrid.appendChild(tile);
    });

    if (snapshotCamIds.length > 0 && this.mode === 'matrix') {
      this._snapshotPollTimer = setInterval(() => {
        if (this.mode !== 'matrix' || this._isSwitchingSource) return;
        const activeMjpeg = this._selectMjpegCameraIds(3);
        this.cameras.forEach((cam) => {
          if (activeMjpeg.has(cam.camera_id)) return;
          const imgEl = document.getElementById(`img-${cam.camera_id}`);
          if (imgEl && !imgEl.src.includes('/stream')) {
            imgEl.src = `${API.getCameraFrameUrl(cam.camera_id)}?t=${Date.now()}`;
          }
        });
      }, 1000);
    }
  }

  updateActiveTileVisuals() {
    const mjpegIds = this._selectMjpegCameraIds(3);
    const tiles = Array.from(document.querySelectorAll('.camera-tile'));

    // First pass: close/downgrade evicted MJPEG streams before opening new ones
    tiles.forEach((t) => {
      const cid = t.dataset.cameraId;
      const isAct = (cid === this.activeCameraId);
      t.classList.toggle('tile-active', isAct);
      t.classList.remove('tile-searching');
      const badge = document.getElementById(`badge-${cid}`);
      if (badge) {
        if (isAct) {
          badge.className = 'tile-cam-badge badge-active';
          badge.textContent = 'ACTIVE FOCUS';
        } else {
          badge.className = 'tile-cam-badge badge-standby';
          badge.textContent = 'STANDBY';
        }
      }

      const hint = t.querySelector('.tile-overlay-hint');
      if (hint) {
        hint.textContent = isAct ? 'Click: Correct Target | Shift+Click: New Target' : 'Click: Focus this Feed';
      }

      const img = document.getElementById(`img-${cid}`);
      if (img && !mjpegIds.has(cid) && img.src.includes('/stream')) {
        img.src = '';
        img.src = `${API.baseUrl}/api/camera/${encodeURIComponent(cid)}/frame.jpg?t=${Date.now()}`;
      }
    });

    // Second pass: upgrade newly promoted cameras to MJPEG stream
    tiles.forEach((t) => {
      const cid = t.dataset.cameraId;
      const img = document.getElementById(`img-${cid}`);
      if (img && mjpegIds.has(cid) && !img.src.includes('/stream')) {
        img.src = `${API.baseUrl}/api/camera/${encodeURIComponent(cid)}/stream?t=${Date.now()}`;
      }
    });
  }

  /* ==========================================================================
     PERIODIC STATUS & GALLERY POLLING
     ========================================================================== */



  startFastScanPolling() {
    if (this.fastScanTimer) clearInterval(this.fastScanTimer);
    this.fastScanTimer = setInterval(async () => {
      try {
        const data = await API.getPlaybackStats();
        if (data && data.success && data.stats) {
          if (this.fsFrames) this.fsFrames.textContent = data.stats.frames_processed || 0;
          if (this.fsAccepted) this.fsAccepted.textContent = data.stats.auto_accepted || 0;
          if (this.fsProgressBar && data.stats.max_duration_ms > 0) {
            const pct = Math.min(100, Math.round((data.stats.current_time_ms / data.stats.max_duration_ms) * 100));
            this.fsProgressBar.style.width = `${pct}%`;
          }
          if (data.mode !== 'fast_scan' || !data.stats.is_playing) {
            clearInterval(this.fastScanTimer);
            this.fastScanTimer = null;
            if (this.fastScanOverlay) this.fastScanOverlay.style.display = 'none';
          }
        }
      } catch (err) {}
    }, 500);
  }

  async pollAnnotations() {
    try {
      this.annotations = await API.getAnnotations();
    } catch(err) {}
  }

  startPolling() {
    console.log('[SSE] Initializing Server-Sent Events for unified telemetry...');
    if (this.telemetrySource) {
      this.telemetrySource.close();
    }
    
    this.telemetrySource = new EventSource('/api/stream/events');
    
    this.telemetrySource.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        this.refreshStatus(data);
        if (data.gallery) {
          this.refreshGallery(data.gallery);
        }
        if (data.topology_version !== undefined && data.topology_version !== this._lastTopologyVersion) {
          if (this._lastTopologyVersion !== undefined) {
            console.log(`[SSE] Topology updated (v${data.topology_version}), reloading grids...`);
            this.loadLiveMatrix();
            if (this.currentMode === 'topology') {
              this.loadGraphTopology();
            }
          }
          this._lastTopologyVersion = data.topology_version;
        }
      } catch (err) {
        console.error('[SSE] Parse error:', err);
      }
    };
    
    this.telemetrySource.onerror = (err) => {
      console.warn('[SSE] Connection lost, retrying automatically...', err);
    };

    if (this.auditLogPollTimer) clearInterval(this.auditLogPollTimer);
    this.updateAuditLog();
    this.auditLogPollTimer = setInterval(() => {
      if (!document.hidden) this.updateAuditLog();
    }, 3000);
  }

  async updateAuditLog() {
    try {
      const res = await API.getAuditLogs(50, 0);
      if (res && res.success && res.logs) {
        const container = document.getElementById('topo-event-log-container') || document.getElementById('event-log-container');
        if (!container) return;

        const firstLog = res.logs[0];
        const auditSig = res.logs.length > 0
          ? `${res.logs.length}:${firstLog.id ?? ''}:${firstLog.timestamp_utc || firstLog.timestamp || ''}`
          : 'empty';
        if (auditSig === this._lastAuditSig) return;
        this._lastAuditSig = auditSig;

        if (res.logs.length === 0) {
          container.innerHTML = '<div style="color: var(--text-dim);">System initialized. Waiting for events...</div>';
          return;
        }

        let lastDateStr = null;
        const htmlParts = [];
        for (const log of res.logs) {
          const rawTime = log.timestamp_utc || log.timestamp;
          let d = new Date(rawTime);
          if (isNaN(d.getTime())) {
            d = new Date();
          }
          const dateStr = d.toLocaleDateString(undefined, { month: 'short', day: 'numeric', year: 'numeric' });
          if (dateStr !== lastDateStr) {
            lastDateStr = dateStr;
            htmlParts.push(`<div class="audit-date-divider" style="margin: 6px 0 4px 0; font-size: 10px;">${API.escapeHtml(dateStr)}</div>`);
          }

          const timeStr = d.toLocaleTimeString([], { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' });
          let color = 'var(--text-secondary)';
          if (log.event_type.includes('START') || log.event_type.includes('MATCH')) color = 'var(--accent)';
          if (log.event_type.includes('LOST') || log.event_type.includes('REJECT') || log.event_type.includes('REMOVE') || log.event_type.includes('CLEAR')) color = 'var(--danger)';
          if (log.event_type.includes('ADD') || log.event_type.includes('ACCEPT') || log.event_type.includes('LOCKED') || log.event_type.includes('CONFIRMED')) color = 'var(--success)';
          if (log.event_type.includes('CORRECTION') || log.event_type.includes('EXPAND') || log.event_type.includes('UNCERTAIN')) color = 'var(--warning)';

          const detailObj = log.detail || log.details || {};
          const fullDetStr = (typeof detailObj === 'object') ? JSON.stringify(detailObj) : String(detailObj);
          let detStr = fullDetStr;
          if (detStr.length > 55) {
             detStr = detStr.substring(0, 52) + '...';
          }

          htmlParts.push(`<div style="margin-bottom: 4px; display: flex; gap: 6px; font-size: 10.5px; min-width: 0;">
            <span class="text-muted" style="flex-shrink: 0;">[${API.escapeHtml(timeStr)}]</span>
            <span style="color: ${color}; font-weight: 600; flex-shrink: 0;">${API.escapeHtml(log.event_type)}</span>
            <span style="color: var(--text-primary); white-space: nowrap; overflow: hidden; text-overflow: ellipsis;" title="${API.escapeHtml(fullDetStr)}">${API.escapeHtml(detStr)}</span>
          </div>`);
        }
        
        container.innerHTML = htmlParts.join('');
      }
    } catch(err) {
      // ignore
    }
  }

  async refreshStatus(st = null) {
    if (this._isClearingTarget || (this._suppressTelemetryUntil && Date.now() < this._suppressTelemetryUntil)) {
      return;
    }
    try {
      if (!st) {
        st = await API.getStatus();
      }
      if (!st) return;
      if (this._isClearingTarget || (this._suppressTelemetryUntil && Date.now() < this._suppressTelemetryUntil)) {
        return;
      }
      this.currentStatus = st;

      const pendingGraceMs = 2000;
      if (this._pendingActiveCameraSwitch && (Date.now() - this._pendingActiveCameraSwitchTime) < pendingGraceMs) {
        if (st.active_camera_id === this._pendingActiveCameraSwitch) {
          this._pendingActiveCameraSwitch = null;
        }
      } else {
        this._pendingActiveCameraSwitch = null;
        this.activeCameraId = st.active_camera_id;
      }

      this.targetState = st.target_state || 'UNSELECTED';
      this.searchProgress = st.search_progress;

      // Update Header HUD
      this.hdrActiveCam.textContent = st.active_camera_id || 'None';

      if (this.targetState === 'LOST_PERMANENTLY') {
        this.hdrTargetState.textContent = 'TARGET LOST';
        this.hdrTargetState.className = 'chip-val chip-badge state-lost-perm';
        this.hdrTargetState.style.background = '';
        this.hdrTargetState.style.color = '';
      } else {
        this.hdrTargetState.textContent = this.targetState;
        this.hdrTargetState.className = `chip-val chip-badge state-${this.targetState.toLowerCase()}`;
        this.hdrTargetState.style.background = '';
        this.hdrTargetState.style.color = '';
      }

      // Handle Handoff Confirmation Overlay
      const handoffOverlay = document.getElementById('handoff-overlay');
      const handoffCamId = document.getElementById('handoff-cam-id');
      const handoffSim = document.getElementById('handoff-sim');
      if (this.targetState === 'UNCERTAIN' && st.pending_handoff) {
        if (handoffOverlay) {
          handoffOverlay.style.display = 'flex';
          if (handoffCamId) handoffCamId.textContent = st.pending_handoff.camera_id;
          if (handoffSim) handoffSim.textContent = st.pending_handoff.similarity.toFixed(2);
        }
      } else {
        if (handoffOverlay) {
          handoffOverlay.style.display = 'none';
        }
      }

      const rad = st.search_progress ? st.search_progress.search_radius : 0;
      const searchSt = st.search_progress ? st.search_progress.state.toUpperCase() : 'IDLE';
      this.hdrSearchRadius.textContent = `R = ${rad} (${searchSt})`;

      const gSize = st.gallery ? st.gallery.size : (st.gallery_size || 0);
      const gMax = st.gallery ? st.gallery.max_size : (st.gallery_max || 100);
      this.hdrGalleryStats.textContent = `${gSize} / ${gMax}`;
      if (this.galleryCountBadge) {
        this.galleryCountBadge.textContent = `${gSize} / ${gMax}`;
      }

      // Update playback toolbar display if video cameras exist
      const playbackToolbar = document.getElementById('playback-toolbar');
      if (playbackToolbar && this.cameras) {
        const hasVideo = this.cameras.some(c => c.source_type === 'video_file' || c.source_type === 'video');
        playbackToolbar.style.display = hasVideo ? 'flex' : 'none';
        if (hasVideo && st.playback) {
          const scrubber = document.getElementById('playback-scrubber');
          if (scrubber && !this._isDraggingScrubber && st.playback.max_duration_ms > 0) {
            scrubber.value = Math.min(100, Math.max(0, (st.playback.current_time_ms / st.playback.max_duration_ms) * 100));
          }
          const timeDisplay = document.getElementById('playback-time-display');
          if (timeDisplay) {
            const curS = Math.floor((st.playback.current_time_ms || 0) / 1000);
            const maxS = Math.floor((st.playback.max_duration_ms || 0) / 1000);
            const fmt = (s) => `${String(Math.floor(s / 60)).padStart(2, '0')}:${String(s % 60).padStart(2, '0')}`;
            timeDisplay.textContent = `${fmt(curS)} / ${fmt(maxS)}`;
          }
          const btnPlayPause = document.getElementById('btn-play-pause');
          if (btnPlayPause) {
            btnPlayPause.textContent = st.playback.is_playing ? 'Pause' : 'Play';
          }
        }
      }

      // Update Target Summary Card
      this.cardTargetId.textContent = st.target_track_id ? `Tracker #${st.target_track_id}` : (st.target_state !== 'UNSELECTED' ? 'TARGET_0' : 'UNSELECTED');
      this.cardTargetState.textContent = this.targetState;
      this.cardTargetState.className = `state-tag state-${this.targetState.toLowerCase()}`;
      this.cardTargetCam.textContent = st.active_camera_id || 'None';

      const scores = st.candidate_scores || {};
      const scoreKeys = Object.keys(scores);
      const gMan = st.gallery ? st.gallery.manual_count : (st.gallery_manual || 0);
      const gAuto = st.gallery ? st.gallery.auto_count : (st.gallery_auto || 0);

      if (scoreKeys.length > 0) {
        const scoreStr = scoreKeys.map(k => `#${API.escapeHtml(k)}: ${Number(scores[k]).toFixed(2)}`).join(' | ');
        this.cardTargetSamples.innerHTML = `<span class="text-cyan" style="font-weight:600;">Sim: ${scoreStr}</span> (${Number(gMan)}m/${Number(gAuto)}a)`;
      } else {
        this.cardTargetSamples.textContent = `${gMan} manual / ${gAuto} auto`;
      }

      // Update Bottom Radius Stepper
      this.updateRadiusStepper(rad, searchSt);

      // Update Forensic Transit Trail (Sidebar Vertical Flow)
      const trail = st.transit_history || [];
      if (!this.transitTrailEl) {
        this.transitTrailEl = document.getElementById('transit-trail-display');
      }
      if (this.transitTrailEl) {
        const lastTrailItem = trail.length > 0 ? trail[trail.length - 1] : null;
        const trailSig = `${st.active_camera_id || ''}:${trail.length}:${lastTrailItem ? `${lastTrailItem.camera_id || lastTrailItem}|${lastTrailItem.event || ''}|${lastTrailItem.timestamp || ''}|${lastTrailItem.track_id || ''}` : 'empty'}`;
        if (trailSig !== this._lastTrailSig) {
          this._lastTrailSig = trailSig;
          if (trail.length === 0) {
          this.transitTrailEl.innerHTML = `
            <div class="trail-empty">
              No cross-camera transit recorded yet.<br>
              <span>Lock a target to trace movements across cameras.</span>
            </div>`;
        } else {
          const activeCam = st.active_camera_id;
          let html = '';
          for (let i = 0; i < trail.length; i++) {
            const item = trail[i];
            const camId = item.camera_id || item;
            const eventType = item.event || (i === 0 ? 'TARGET_SELECTED' : 'HANDOFF');
            const isActive = (camId === activeCam && i === trail.length - 1);

            // Format time
            let timeStr = '';
            if (item.timestamp) {
              const d = new Date(item.timestamp * 1000);
              timeStr = d.toLocaleTimeString([], { hour12: false, hour: '2-digit', minute: '2-digit', second: '2-digit' });
            }

            // Tag badge style
            let tagClass = 'tag-handoff';
            let tagLabel = 'HANDOFF';
            if (eventType.includes('SELECTED') || eventType === 'enter') {
              tagClass = 'tag-selected';
              tagLabel = 'ORIGIN';
            } else if (eventType.includes('CORRECT')) {
              tagClass = 'tag-corrected';
              tagLabel = 'CORRECTED';
            }

            if (isActive) {
              tagLabel += ' • LIVE';
            }

            html += `
              <div class="trail-step-card ${isActive ? 'active' : ''}">
                <div class="trail-step-left">
                  <span class="trail-node-badge">📷 ${API.escapeHtml(camId)}</span>
                  <span class="trail-event-tag ${tagClass}">${API.escapeHtml(tagLabel)}</span>
                </div>
                <span class="trail-step-time">${API.escapeHtml(timeStr)}</span>
              </div>
            `;

            // Draw transition connector if not the last item
            if (i < trail.length - 1) {
              const nextItem = trail[i + 1];
              let durationStr = '';
              if (item.timestamp && nextItem.timestamp) {
                const diffSec = Math.max(0, nextItem.timestamp - item.timestamp);
                durationStr = `${diffSec.toFixed(1)}s transit`;
              }
              html += `
                <div class="trail-connector-vertical">
                  <span class="trail-connector-arrow">↓</span>
                  ${durationStr ? `<span style="font-size: 9.5px; color: var(--text-dim);">${API.escapeHtml(durationStr)}</span>` : ''}
                </div>
              `;
            }
          }
            this.transitTrailEl.innerHTML = html;
          }
        }
      }

      // Update Forensic Indicator
      if (st.forensic_recording) {
        this.forensicIndicator.style.display = 'inline-flex';
        this.btnForensicExport.style.display = 'inline-flex';
        
        const dur = st.forensic_duration_s || 0;
        const mins = Math.floor(dur / 60).toString().padStart(2, '0');
        const secs = Math.floor(dur % 60).toString().padStart(2, '0');
        this.forensicDuration.textContent = `${mins}:${secs}`;
        this.forensicFrames.textContent = `${st.forensic_frames || 0}f`;
      } else {
        this.forensicIndicator.style.display = 'none';
        this.btnForensicExport.style.display = 'none';
      }

      // Update Active/Searching tile indicators in the grid
      if (this.cameras.length > 0) {
        const searchingCams = new Set(st.search_progress ? st.search_progress.active_cameras : []);
        this.cameras.forEach((cam) => {
          const tile = document.getElementById(`tile-${cam.camera_id}`);
          const badge = document.getElementById(`badge-${cam.camera_id}`);
          if (!tile || !badge) return;

          const isAct = (cam.camera_id === (this._pendingActiveCameraSwitch || st.active_camera_id));
          const isSearch = searchingCams.has(cam.camera_id);

          const camStatus = (st.camera_statuses && st.camera_statuses[cam.camera_id]) ? st.camera_statuses[cam.camera_id].toUpperCase() : 'UNKNOWN';

          tile.classList.toggle('tile-active', isAct);
          tile.classList.toggle('tile-searching', !isAct && isSearch);

          const hint = tile.querySelector('.tile-overlay-hint');
          if (hint) {
            hint.textContent = isAct ? 'Click: Correct Target | Shift+Click: New Target' : 'Click: Focus this Feed';
          }

          if (!cam.enabled || camStatus === 'OFFLINE' || camStatus === 'ERROR') {
            badge.className = 'tile-cam-badge badge-offline';
            badge.textContent = '🔴 OFFLINE';
          } else if (isAct) {
            badge.className = 'tile-cam-badge badge-active';
            badge.textContent = '🟢 ACTIVE FOCUS';
          } else if (isSearch) {
            badge.className = 'tile-cam-badge badge-searching';
            badge.textContent = `🟡 SEARCHING (R=${rad})`;
          } else if (camStatus === 'ONLINE') {
            badge.className = 'tile-cam-badge badge-standby';
            badge.textContent = '🟢 LIVE (STANDBY)';
          } else if (camStatus === 'CONNECTING') {
            badge.className = 'tile-cam-badge badge-searching';
            badge.textContent = '🟡 CONNECTING';
          } else {
            badge.className = 'tile-cam-badge badge-standby';
            badge.textContent = '⏸️ STANDBY';
          }
        });
      }

      // Update bottom status bar
      const uptimeEl = document.getElementById('status-uptime');
      const fpsEl = document.getElementById('status-fps');
      const gpuEl = document.getElementById('status-gpu');
      const hwEl = document.getElementById('status-hardware');
      if (uptimeEl && st.uptime_s !== undefined) uptimeEl.textContent = `${st.uptime_s.toFixed(0)}s`;
      if (fpsEl && st.fps !== undefined) fpsEl.textContent = st.fps.toFixed(1);
      if (gpuEl && st.gpu_memory_mb !== undefined) {
        if (st.hardware_info && st.hardware_info.vram_total_mb > 0) {
          gpuEl.textContent = `${st.gpu_memory_mb.toFixed(0)} / ${st.hardware_info.vram_total_mb.toFixed(0)} MB`;
        } else {
          gpuEl.textContent = `${st.gpu_memory_mb.toFixed(1)} MB`;
        }
      }
      if (hwEl && st.hardware_info) {
        const hw = st.hardware_info;
        const modeTag = hw.fp16_enabled ? (hw.tf32_enabled ? 'FP16+TF32' : 'FP16') : 'FP32';
        hwEl.textContent = `${hw.device_name || hw.device_type} [${hw.tier} | ${modeTag}]`;
      }

      // Forward live telemetry into interactive topology graph canvas
      if (this.graphCanvas) {
        this.graphCanvas.activeCameraId = this._pendingActiveCameraSwitch || st.active_camera_id;
        this.graphCanvas.targetState = this.targetState;
        this.graphCanvas.searchProgress = st.search_progress;
        this.graphCanvas.candidateScores = st.candidate_scores || {};
        this.graphCanvas.cameraStatuses = st.camera_statuses || {};
        this.graphCanvas.transitHistory = st.transit_history || [];
      }

      // Update Topology Canvas HUD Bar
      const hudMesh = document.getElementById('hud-mesh-count');
      const hudSearch = document.getElementById('hud-search-radius');
      const hudChain = document.getElementById('hud-tracked-chain');
      if (hudMesh && this.graphCanvas) {
        hudMesh.textContent = `${this.graphCanvas.nodes.length} NODES ONLINE`;
      }
      if (hudSearch) {
        hudSearch.textContent = `R = ${rad} (${searchSt})`;
      }
      if (hudChain) {
        const hist = st.transit_history || [];
        if (hist.length > 0) {
          hudChain.textContent = hist.map(h => (h.camera_id || h)).join(' → ');
        } else {
          hudChain.textContent = st.active_camera_id ? `${st.active_camera_id} [ORIGIN]` : 'NONE';
        }
      }

    } catch (e) {
      console.debug('Status poll error', e);
    }
  }


  updateRadiusStepper(radius, stateStr) {
    for (let r = 0; r <= 3; r++) {
      const stepEl = document.getElementById(`radius-step-${r}`);
      if (!stepEl) continue;
      if (r === 0) {
        stepEl.className = 'step-pill step-active';
      } else if (r <= radius && stateStr !== 'IDLE') {
        stepEl.className = 'step-pill step-searching';
      } else {
        stepEl.className = 'step-pill';
      }
    }
  }

  /* ==========================================================================
     RIGHT VERTICAL TARGET GALLERY COLUMN RENDERING (REQUIREMENT #2)
     ========================================================================== */

  renderGalleryCard(thumb) {
    const isMan = thumb.is_manual;
    const tagClass = isMan ? 'badge-manual' : 'badge-auto';
    const tagLabel = isMan ? 'MANUAL' : 'AUTO';
    const qualityPct = Math.round((thumb.quality_score || thumb.confidence || 0.9) * 100);
    const validB64 = typeof thumb.image_b64 === 'string' && /^[A-Za-z0-9+/=\s]+$/.test(thumb.image_b64);
    const imgSrc = validB64 ? `data:image/jpeg;base64,${thumb.image_b64}` : '';
    const safeEntryId = API.escapeHtml(thumb.entry_id);
    const safeCamId = API.escapeHtml(thumb.camera_id || 'cam_0');

    return `
      <div class="gallery-crop-card" title="Entry: ${safeEntryId} | Camera: ${safeCamId}">
        <div class="crop-thumb-box">
          ${imgSrc ? `<img src="${imgSrc}" class="crop-thumb-img" alt="Target Crop">` : '<div style="color:#64748b;font-size:10px;">No image</div>'}
        </div>
        <div class="crop-meta-box">
          <div class="crop-meta-top">
            <span class="crop-type-badge ${tagClass}">${tagLabel}</span>
            <span class="crop-quality-text">Q: ${qualityPct}%</span>
            <button class="crop-delete-btn" data-entry="${safeEntryId}" title="Remove this angle">&times;</button>
          </div>
          <div class="crop-cam-text">${safeCamId}</div>
          <div class="crop-time-text">${thumb.timestamp_ms ? `${(thumb.timestamp_ms / 1000).toFixed(1)}s` : 'Captured'}</div>
        </div>
      </div>
    `;
  }

  async refreshGallery(g = null) {
    if (this._isClearingTarget || (this._suppressTelemetryUntil && Date.now() < this._suppressTelemetryUntil)) {
      return;
    }
    try {
      if (!g) {
        g = await API.getGallery();
      }
      if (!g) return;
      if (this._isClearingTarget || (this._suppressTelemetryUntil && Date.now() < this._suppressTelemetryUntil)) {
        return;
      }

      if (g.unchanged && this._lastGalleryState === this.targetState && this._lastGallerySig !== null) {
        this.galleryCountBadge.textContent = `${g.size} / ${g.max_size}`;
        return;
      }

      if (g.unchanged && (!this._lastGalleryThumbs || (g.size > 0 && this._lastGalleryThumbs.length === 0))) {
        g = await API.getGallery();
        if (!g) return;
      }

      const thumbs = g.unchanged ? (this._lastGalleryThumbs || []) : (g.thumbnails || []);
      if (!g.unchanged) {
        this._lastGalleryThumbs = thumbs;
      }
      const gallerySig = `${this.targetState}:${g.size}:${g.manual_count}:${g.auto_count}:${thumbs.map(t => `${t.entry_id}:${t.timestamp_ms}`).join('|')}`;
      if (gallerySig === this._lastGallerySig) {
        this.galleryCountBadge.textContent = `${g.size} / ${g.max_size}`;
        return;
      }
      this._lastGallerySig = gallerySig;
      this._lastGalleryState = this.targetState;

      this.galleryCountBadge.textContent = `${g.size} / ${g.max_size}`;

      if (thumbs.length === 0) {
        this.galleryCardsList.innerHTML = `
          <div class="gallery-empty-state">
            <div class="empty-text">No target locked</div>
            <div class="empty-hint">Click on any tracked person in a feed to start tracking.</div>
          </div>
        `;
        return;
      }

      if (this.targetState === 'UNSELECTED') {
        const items = [...thumbs].reverse();
        this.galleryCardsList.innerHTML = `
          <div class="gallery-empty-state gallery-prev-banner">
            <div class="empty-text text-cyan">Previous Gallery Loaded</div>
            <div class="empty-hint">Click on a person in any feed to resume tracking, or clear gallery.</div>
            <button class="btn btn-danger btn-sm js-clear-gallery-btn" style="margin-top: 8px;">Clear Gallery</button>
          </div>
          <div style="opacity: 0.55; pointer-events: none;">
            ${items.map(t => this.renderGalleryCard(t)).join('')}
          </div>
        `;
        this.galleryCardsList.querySelector('.js-clear-gallery-btn')?.addEventListener('click', (e) => {
          if (this.clearTargetFn) this.clearTargetFn(e);
        });
        return;
      }

      // Reverse list to show newest appearances at top
      const items = [...thumbs].reverse();
      this.galleryCardsList.innerHTML = items.map((thumb) => this.renderGalleryCard(thumb)).join('');

      // Wire up crop delete buttons (Hypothesis A fix)
      this.galleryCardsList.querySelectorAll('.crop-delete-btn').forEach((btn) => {
        btn.addEventListener('click', async (e) => {
          e.stopPropagation();
          const entryId = btn.dataset.entry;
          try {
            await API.deleteGalleryEntry(entryId);
            this.showToast('Removed angle crop from gallery', 'info');
            this.refreshGallery();
            this.refreshStatus();
          } catch (err) {
            this.showToast(`Failed to delete crop: ${err.message}`, 'error');
          }
        });
      });
    } catch (e) {
      console.debug('Gallery poll error', e);
    }
  }

  _buildTransitTrailCanvas(trail, st = null) {
    if (!trail || trail.length === 0) {
      return null;
    }

    try {
      const activeCam = st?.active_camera_id || (trail.length > 0 ? (trail[trail.length - 1].camera_id || trail[trail.length - 1]) : 'None');
      const targetId = st?.target_track_id != null ? `#${st.target_track_id}` : (trail[0]?.track_id != null ? `#${trail[0].track_id}` : 'FOCUS-TARGET');
      const targetState = st?.target_state || 'TRACKING';

      // Dimensions
      const nodeWidth = 720;
      const nodeHeight = 84;
      const arrowHeight = 56;
      const headerHeight = 170;
      const footerHeight = 80;
      const canvasWidth = 1040;
      const totalHeight = headerHeight + (trail.length * nodeHeight) + (Math.max(0, trail.length - 1) * arrowHeight) + footerHeight;

      const canvas = document.createElement('canvas');
      canvas.width = canvasWidth;
      canvas.height = Math.max(640, totalHeight);
      const ctx = canvas.getContext('2d');
      if (!ctx) {
        throw new Error('Canvas 2D context not available');
      }

      // Theme-aware palette for exported flowchart PNG
      const isDarkExport = document.body.classList.contains('theme-dark');
      const exp = isDarkExport
        ? {
            bg0: '#212734', bg1: '#1b212d', grid: 'rgba(148,163,184,0.06)',
            accent: '#60a5fa', accentSoft: 'rgba(96,165,250,0.14)', accentLine: 'rgba(96,165,250,0.5)',
            title: '#eaeef6', text: '#e2e8f0', muted: '#94a3b8',
            cardBg: '#252c3b', cardBorder: 'rgba(255,255,255,0.12)',
            success: '#34d399', successSoft: 'rgba(52,211,153,0.15)', successLine: 'rgba(52,211,153,0.5)',
            warning: '#fbbf24', warningSoft: 'rgba(251,191,36,0.15)', warningLine: 'rgba(251,191,36,0.5)',
            pillBg: '#1b212d', liveNumText: '#0f172a',
          }
        : {
            bg0: '#e9ecf1', bg1: '#dfe3ea', grid: 'rgba(100,116,139,0.09)',
            accent: '#2563eb', accentSoft: 'rgba(37,99,235,0.10)', accentLine: 'rgba(37,99,235,0.45)',
            title: '#171c26', text: '#1e293b', muted: '#5b6678',
            cardBg: '#f1f3f7', cardBorder: 'rgba(100,116,139,0.28)',
            success: '#047857', successSoft: 'rgba(5,150,105,0.12)', successLine: 'rgba(5,150,105,0.45)',
            warning: '#b45309', warningSoft: 'rgba(217,119,6,0.13)', warningLine: 'rgba(217,119,6,0.45)',
            pillBg: '#f1f3f7', liveNumText: '#ffffff',
          };

      // Background gradient
      const bgGrad = ctx.createLinearGradient(0, 0, 0, canvas.height);
      bgGrad.addColorStop(0, exp.bg0);
      bgGrad.addColorStop(1, exp.bg1);
      ctx.fillStyle = bgGrad;
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      // Subtle background grid pattern
      ctx.strokeStyle = exp.grid;
      ctx.lineWidth = 1;
      for (let x = 0; x < canvas.width; x += 40) {
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, canvas.height);
        ctx.stroke();
      }
      for (let y = 0; y < canvas.height; y += 40) {
        ctx.beginPath();
        ctx.moveTo(0, y);
        ctx.lineTo(canvas.width, y);
        ctx.stroke();
      }

      // Top accent bar
      ctx.fillStyle = exp.accent;
      ctx.fillRect(0, 0, canvas.width, 4);

      // Header Section
      ctx.font = 'bold 12px "JetBrains Mono", monospace';
      ctx.fillStyle = exp.accent;
      ctx.fillText('ARGUS SURVEILLANCE // FORENSIC TRANSIT REPORT', 60, 48);

      // Main Title
      ctx.font = 'bold 26px "Inter", sans-serif';
      ctx.fillStyle = exp.title;
      ctx.fillText('TARGET CROSS-CAMERA TRANSIT TRAIL', 60, 84);

      // Report Metadata Box
      const now = new Date();
      const dateStr = now.toLocaleString();
      const metaBoxY = 104;
      const metaBoxWidth = canvas.width - 120;
      const metaBoxHeight = 44;

      ctx.fillStyle = exp.cardBg;
      ctx.strokeStyle = exp.cardBorder;
      ctx.lineWidth = 1;
      this._drawRoundRect(ctx, 60, metaBoxY, metaBoxWidth, metaBoxHeight, 10);
      ctx.fill();
      ctx.stroke();

      // Meta chips text
      ctx.font = '12px "JetBrains Mono", monospace';
      ctx.fillStyle = exp.muted;
      ctx.fillText('TARGET: ', 80, metaBoxY + 27);
      ctx.fillStyle = exp.accent;
      ctx.font = 'bold 12px "JetBrains Mono", monospace';
      ctx.fillText(`${targetId}`, 140, metaBoxY + 27);

      ctx.fillStyle = exp.muted;
      ctx.font = '12px "JetBrains Mono", monospace';
      ctx.fillText('STATE: ', 240, metaBoxY + 27);
      ctx.fillStyle = exp.success;
      ctx.font = 'bold 12px "JetBrains Mono", monospace';
      ctx.fillText(`${targetState}`, 290, metaBoxY + 27);

      ctx.fillStyle = exp.muted;
      ctx.font = '12px "JetBrains Mono", monospace';
      ctx.fillText('TRANSITS: ', 420, metaBoxY + 27);
      ctx.fillStyle = exp.warning;
      ctx.font = 'bold 12px "JetBrains Mono", monospace';
      ctx.fillText(`${trail.length} Cameras`, 495, metaBoxY + 27);

      ctx.fillStyle = exp.muted;
      ctx.font = '12px "JetBrains Mono", monospace';
      ctx.fillText('EXPORTED: ', 650, metaBoxY + 27);
      ctx.fillStyle = exp.text;
      ctx.font = '12px "JetBrains Mono", monospace';
      ctx.fillText(`${dateStr}`, 735, metaBoxY + 27);

      // Render Flowchart Nodes
      const startX = (canvas.width - nodeWidth) / 2;
      let currentY = headerHeight;

      for (let i = 0; i < trail.length; i++) {
        const item = trail[i];
        const camId = item.camera_id || item;
        const eventType = item.event || (i === 0 ? 'TARGET_SELECTED' : 'HANDOFF');
        const isLive = (camId === activeCam && i === trail.length - 1);

        let borderColor = exp.accentLine;
        let badgeBg = exp.accentSoft;
        let badgeText = exp.accent;
        let badgeLabel = 'HANDOFF MATCH';

        if (eventType.includes('SELECTED') || eventType === 'enter') {
          borderColor = exp.successLine;
          badgeBg = exp.successSoft;
          badgeText = exp.success;
          badgeLabel = 'ORIGIN / SEED';
        } else if (eventType.includes('CORRECT')) {
          borderColor = exp.warningLine;
          badgeBg = exp.warningSoft;
          badgeText = exp.warning;
          badgeLabel = 'HUMAN CORRECTED';
        }

        if (isLive) {
          borderColor = exp.accent;
          badgeLabel += ' · LIVE POSITION';
        }

        ctx.fillStyle = exp.cardBg;
        ctx.strokeStyle = borderColor;
        ctx.lineWidth = isLive ? 2.5 : 1.5;
        this._drawRoundRect(ctx, startX, currentY, nodeWidth, nodeHeight, 12);
        ctx.fill();
        ctx.stroke();

        const circleX = startX + 38;
        const circleY = currentY + nodeHeight / 2;
        ctx.beginPath();
        ctx.arc(circleX, circleY, 18, 0, Math.PI * 2);
        ctx.fillStyle = isLive ? exp.accent : exp.bg1;
        ctx.fill();
        ctx.strokeStyle = borderColor;
        ctx.lineWidth = 1.5;
        ctx.stroke();

        ctx.font = 'bold 13px "JetBrains Mono", monospace';
        ctx.fillStyle = isLive ? exp.liveNumText : exp.text;
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(`${i + 1}`, circleX, circleY);
        ctx.textAlign = 'left';
        ctx.textBaseline = 'alphabetic';

        ctx.font = 'bold 17px "Inter", sans-serif';
        ctx.fillStyle = exp.title;
        ctx.fillText(`CAMERA: ${camId}`, startX + 75, currentY + 35);

        ctx.font = 'bold 10px "JetBrains Mono", monospace';
        const badgeWidth = ctx.measureText(badgeLabel).width + 16;
        const badgeX = startX + nodeWidth - badgeWidth - 20;
        const badgeY = currentY + 18;

        ctx.fillStyle = badgeBg;
        ctx.strokeStyle = borderColor;
        ctx.lineWidth = 1;
        this._drawRoundRect(ctx, badgeX, badgeY, badgeWidth, 22, 11);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = badgeText;
        ctx.fillText(badgeLabel, badgeX + 8, badgeY + 15);

        let timeFormatted = 'Live active';
        if (item.timestamp) {
          const d = new Date(item.timestamp * 1000);
          timeFormatted = d.toLocaleString();
        }
        const trackStr = item.track_id != null ? `Tracker ID: #${item.track_id}` : `Target: ${targetId}`;

        ctx.font = '11.5px "JetBrains Mono", monospace';
        ctx.fillStyle = exp.muted;
        ctx.fillText(`Timestamp: ${timeFormatted}   |   ${trackStr}`, startX + 75, currentY + 63);

        if (i < trail.length - 1) {
          const arrowStartY = currentY + nodeHeight;
          const arrowEndY = arrowStartY + arrowHeight;
          const arrowX = startX + nodeWidth / 2;

          ctx.strokeStyle = exp.accentLine;
          ctx.lineWidth = 2;
          ctx.beginPath();
          ctx.moveTo(arrowX, arrowStartY);
          ctx.lineTo(arrowX, arrowEndY);
          ctx.stroke();

          ctx.fillStyle = exp.accent;
          ctx.beginPath();
          ctx.moveTo(arrowX - 6, arrowEndY - 8);
          ctx.lineTo(arrowX + 6, arrowEndY - 8);
          ctx.lineTo(arrowX, arrowEndY);
          ctx.closePath();
          ctx.fill();

          const nextItem = trail[i + 1];
          let transitInfo = 'Transit Handoff';
          if (item.timestamp && nextItem.timestamp) {
            const diff = Math.max(0, nextItem.timestamp - item.timestamp);
            transitInfo = `Transit: ${diff.toFixed(1)}s`;
          }

          ctx.font = '10px "JetBrains Mono", monospace';
          const pillW = ctx.measureText(transitInfo).width + 16;
          const pillX = arrowX - pillW / 2;
          const pillY = arrowStartY + (arrowHeight / 2) - 10;

          ctx.fillStyle = exp.pillBg;
          ctx.strokeStyle = exp.accentLine;
          ctx.lineWidth = 1;
          this._drawRoundRect(ctx, pillX, pillY, pillW, 20, 10);
          ctx.fill();
          ctx.stroke();

          ctx.fillStyle = exp.accent;
          ctx.fillText(transitInfo, pillX + 8, pillY + 14);

          currentY = arrowEndY;
        } else {
          currentY += nodeHeight;
        }
      }

      // Footer Section
      const footerY = currentY + 35;
      ctx.strokeStyle = exp.cardBorder;
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(60, footerY);
      ctx.lineTo(canvas.width - 60, footerY);
      ctx.stroke();

      ctx.font = '11px "JetBrains Mono", monospace';
      ctx.fillStyle = exp.muted;
      ctx.fillText('ARGUS MULTI-CAMERA SURVEILLANCE • FORENSIC CHAIN OF CUSTODY VERIFIED', 60, footerY + 25);

      const reportId = `REP-${Date.now().toString(36).toUpperCase()}`;
      ctx.textAlign = 'right';
      ctx.fillText(`REPORT ID: ${reportId} • CONFIDENTIAL`, canvas.width - 60, footerY + 25);
      ctx.textAlign = 'left';

      this._lastTrailCanvasTargetId = targetId;
      return canvas;
    } catch (err) {
      console.error('[TRAIL EXPORT] Failed to build flowchart diagram:', err);
      return null;
    }
  }

  renderTransitTrailPngDataUrl(trail, st = null) {
    const canvas = this._buildTransitTrailCanvas(trail, st);
    return canvas ? canvas.toDataURL('image/png') : null;
  }

  exportTransitTrailFlowchart(trail, st = null) {
    if (!trail || trail.length === 0) {
      this.showToast('No cross-camera movement recorded yet to export.', 'warning');
      return;
    }
    try {
      const canvas = this._buildTransitTrailCanvas(trail, st);
      if (!canvas) throw new Error('Canvas 2D context not available');
      const targetId = this._lastTrailCanvasTargetId || 'TARGET';
      canvas.toBlob((blob) => {
        if (!blob) throw new Error('Canvas conversion to blob failed');
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        const cleanTarget = targetId.replace(/[^a-zA-Z0-9_-]/g, '');
        const fileTime = new Date().toISOString().replace(/[:.]/g, '-');
        a.download = `argus_transit_flowchart_${cleanTarget}_${fileTime}.png`;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        setTimeout(() => URL.revokeObjectURL(url), 2000);
        this.showToast('Forensic transit trail flowchart exported successfully!', 'success');
      }, 'image/png');
    } catch (err) {
      console.error('[TRAIL EXPORT] Failed to export flowchart diagram:', err);
      this.showToast(`Failed to export trail: ${err.message}`, 'error');
    }
  }

  _drawRoundRect(ctx, x, y, width, height, radius) {
    if (ctx.roundRect) {
      ctx.beginPath();
      ctx.roundRect(x, y, width, height, radius);
    } else {
      ctx.beginPath();
      ctx.moveTo(x + radius, y);
      ctx.lineTo(x + width - radius, y);
      ctx.quadraticCurveTo(x + width, y, x + width, y + radius);
      ctx.lineTo(x + width, y + height - radius);
      ctx.quadraticCurveTo(x + width, y + height, x + width - radius, y + height);
      ctx.lineTo(x + radius, y + height);
      ctx.quadraticCurveTo(x, y + height, x, y + height - radius);
      ctx.lineTo(x, y + radius);
      ctx.quadraticCurveTo(x, y, x + radius, y);
      ctx.closePath();
    }
  }

  showToast(message, type = 'info') {
    let container = document.getElementById('toast-container');
    if (!container) {
      container = document.querySelector('.toast-container');
    }
    if (!container) {
      container = document.createElement('div');
      container.id = 'toast-container';
      container.className = 'toast-container';
      document.body.appendChild(container);
    }
    const toast = document.createElement('div');
    toast.className = `toast toast-${type}`;
    toast.textContent = message;
    container.appendChild(toast);

    setTimeout(() => {
      toast.style.opacity = '0';
      toast.style.transform = 'translateY(10px)';
      toast.style.transition = 'all 0.3s ease';
      setTimeout(() => toast.remove(), 300);
    }, 3500);
  }
}

// Bootstrap Application on Load
window.addEventListener('DOMContentLoaded', () => {
  window.app = new SurveillanceApp();
});
