// ==========================================================================
// VERIFAI - SCAN HISTORY MODULE
// ==========================================================================

const HistoryModule = {
  currentFilter: 'ALL',
  searchQuery: '',
  historyRecords: [],

  init() {
    this.setupFilters();
    this.setupSearch();
    this.setupActions();
    this.loadHistory();
  },

  setupFilters() {
    document.querySelectorAll('[data-history-filter]').forEach(btn => {
      btn.addEventListener('click', () => {
        document.querySelectorAll('[data-history-filter]').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        this.currentFilter = btn.getAttribute('data-history-filter');
        this.renderHistoryTable();
      });
    });
  },

  setupSearch() {
    const searchInput = document.getElementById('historySearchInput');
    if (searchInput) {
      searchInput.addEventListener('input', (e) => {
        this.searchQuery = e.target.value.toLowerCase().trim();
        this.renderHistoryTable();
      });
    }
  },

  setupActions() {
    const clearBtn = document.getElementById('btnClearHistory');
    if (clearBtn) {
      clearBtn.addEventListener('click', () => {
        if (confirm('Are you sure you want to permanently clear all scan records from SQLite?')) {
          this.clearAllHistory();
        }
      });
    }

    const exportBtn = document.getElementById('btnExportHistoryJson');
    if (exportBtn) {
      exportBtn.addEventListener('click', () => {
        this.exportHistoryJson();
      });
    }
  },

  async loadHistory() {
    try {
      const res = await apiFetch(apiUrl('/api/history?limit=100'));
      if (res.ok) {
        const data = await res.json();
        this.historyRecords = data.scans || [];
        this.renderHistoryTable();
      }
    } catch (e) {
      console.error('Failed to load history:', e);
    }
  },

  renderHistoryTable() {
    const tbody = document.getElementById('historyTableBody');
    const emptyState = document.getElementById('historyEmptyState');
    if (!tbody) return;

    let filtered = this.historyRecords;

    if (this.currentFilter !== 'ALL') {
      filtered = filtered.filter(r => r.prediction === this.currentFilter);
    }

    if (this.searchQuery) {
      filtered = filtered.filter(r => 
        (r.filename && r.filename.toLowerCase().includes(this.searchQuery)) ||
        (r.analysis_id && r.analysis_id.toLowerCase().includes(this.searchQuery))
      );
    }

    if (filtered.length === 0) {
      tbody.innerHTML = '';
      if (emptyState) emptyState.style.display = 'block';
      return;
    }

    if (emptyState) emptyState.style.display = 'none';

    tbody.innerHTML = filtered.map(r => {
      const thumbSrc = App.escapeHtml(App.getPreviewThumbnail(r));
      const safeName = App.escapeHtml(r.filename);
      const safeId = App.escapeHtml(r.analysis_id);
      const safeDims = App.escapeHtml(r.dimensions);
      const isUnvalidatedDemoEstimate = Boolean(r.forensic_data?.model_result?.unvalidated_demo_estimate);
      const badgeClass = r.prediction === 'REAL' ? 'badge-real' : r.prediction === 'FAKE' ? 'badge-fake' : 'badge-champagne';
      return `
      <tr>
        <td>
          <img src="${thumbSrc}" style="width: 48px; height: 48px; border-radius: 6px; object-fit: cover; border: 1px solid var(--color-border-green);" />
        </td>
        <td>
          <div style="font-weight: 600; font-size: 0.92rem;">${safeName}</div>
          <div style="font-size: 0.75rem; color: var(--color-mint);">${safeId}</div>
        </td>
        <td>
          <span class="badge ${badgeClass}">
            ${App.escapeHtml(r.prediction)}${isUnvalidatedDemoEstimate ? ` · signal ${App.escapeHtml(r.forensic_data.model_result.unvalidated_demo_estimate.prediction)} (${Number(r.forensic_data.model_result.unvalidated_demo_estimate.confidence).toFixed(1)}% unvalidated)` : ''}
          </span>
        </td>
        <td>
          ${isUnvalidatedDemoEstimate
            ? `<div style="font-weight: 700;">No verdict</div><div style="font-size: 0.72rem; color: var(--color-muted-text);">Model signal: ${App.escapeHtml(r.forensic_data.model_result.unvalidated_demo_estimate.prediction)} (${Number(r.forensic_data.model_result.unvalidated_demo_estimate.confidence).toFixed(1)}%, unvalidated)</div>`
            : `<div style="font-weight: 700;">${r.confidence}%</div><div style="font-size: 0.72rem; color: var(--color-muted-text);">Real: ${r.real_score}% | Fake: ${r.fake_score}%</div>`}
        </td>
        <td>
          <div>${safeDims}</div>
          <div style="font-size: 0.72rem; color: var(--color-muted-text);">${(r.file_size / 1024).toFixed(1)} KB</div>
        </td>
        <td>${r.processing_time_ms} ms</td>
        <td style="font-size: 0.8rem; color: var(--color-muted-text);">
          ${new Date(r.created_at).toLocaleString()}
        </td>
        <td>
          <div style="display: flex; gap: 0.5rem;">
            <button class="btn btn-outline btn-sm" onclick="HistoryModule.openDetailModal('${safeId}')">
              Dossier
            </button>
            <button class="btn btn-primary btn-sm" onclick="AdvancedForensicsModule.openRecord('${safeId}')">Investigate</button>
            <button class="btn btn-danger btn-sm" onclick="HistoryModule.deleteRecord('${safeId}')">
              ✕
            </button>
          </div>
        </td>
      </tr>
    `;
    }).join('');
  },

  async openDetailModal(analysisId) {
    let record = this.historyRecords.find(r => r.analysis_id === analysisId);
    if (!record) {
      try {
        const res = await apiFetch(apiUrl(`/api/history/${encodeURIComponent(analysisId)}`));
        if (res.ok) record = await res.json();
      } catch (_) {}
    }
    if (!record) return;
    App.activeScanData = record;

    const modal = document.getElementById('historyDetailModal');
    const modalContent = document.getElementById('historyDetailModalContent');
    if (!modal || !modalContent) return;

    const mediaType = App.getMediaType(record);
    const isUnvalidatedDemoEstimate = Boolean(record.forensic_data?.model_result?.unvalidated_demo_estimate);
    const badgeClass = record.prediction === 'REAL' ? 'badge-real' : record.prediction === 'FAKE' ? 'badge-fake' : 'badge-champagne';
    const originalViewer = mediaType === 'video'
      ? `<video controls playsinline src="${App.escapeHtml(record.file_path)}" style="width: 100%; border-radius: 10px; border: 1px solid var(--color-border-green); max-height: 280px; background: #0a1813;"></video>`
      : mediaType === 'audio'
      ? `<div style="padding: 1.5rem 1rem; border-radius: 10px; border: 1px solid var(--color-border-green); background: #0a1813;"><audio controls src="${App.escapeHtml(record.file_path)}" style="width: 100%;"></audio></div>`
      : `<img src="${App.escapeHtml(record.file_path)}" style="width: 100%; border-radius: 10px; border: 1px solid var(--color-border-green); max-height: 280px; object-fit: contain; background: #0a1813;" />`;

    const imgOrEmpty = (src, alt) => src
      ? `<img src="${App.escapeHtml(src)}" alt="${alt}" style="width: 100%; border-radius: 10px; border: 1px solid var(--color-border-green); max-height: 240px; object-fit: contain; background: #0a1813;" />`
      : `<div style="padding: 2rem; text-align: center; border-radius: 10px; border: 1px dashed var(--color-border-green); color: var(--color-muted-text); font-size: 0.82rem;">Not generated for this scan</div>`;

    const findings = record.forensic_data?.evidence_fusion?.findings || (record.forensic_data?.analysis_note ? [record.forensic_data.analysis_note] : []);

    modalContent.innerHTML = `
      <div style="display: flex; align-items: center; justify-content: space-between; border-bottom: 1px solid var(--color-border-green); padding-bottom: 1rem; margin-bottom: 1.5rem;">
        <div>
          <div style="font-size: 0.75rem; color: var(--color-champagne); text-transform: uppercase;">FORENSIC AUDIT DOSSIER</div>
          <h2 style="font-size: 1.5rem; margin-top: 0.25rem;">${App.escapeHtml(record.filename)}</h2>
          <div style="font-size: 0.8rem; color: var(--color-mint);">${App.escapeHtml(record.analysis_id)}</div>
        </div>
        <span class="badge ${badgeClass}" style="font-size: 1rem; padding: 0.5rem 1rem;">
          ${App.escapeHtml(record.prediction)}${isUnvalidatedDemoEstimate ? ` · model signal ${App.escapeHtml(record.forensic_data.model_result.unvalidated_demo_estimate.prediction)} (${Number(record.forensic_data.model_result.unvalidated_demo_estimate.confidence).toFixed(1)}%, unvalidated)` : ` (${record.confidence}%)`}
        </span>
      </div>

      <div class="grid-2" style="margin-bottom: 1.5rem;">
        <div>
          <h4 style="margin-bottom: 0.75rem; font-size: 0.95rem; color: var(--color-champagne);">Original Inspected Media</h4>
          ${originalViewer}
        </div>
        <div>
          <h4 style="margin-bottom: 0.75rem; font-size: 0.95rem; color: var(--color-champagne);">${mediaType === 'audio' ? 'Waveform & Anomaly Map' : mediaType === 'video' ? 'Keyframe ROI Evidence Map' : 'Classifier Evidence Map'}</h4>
          ${imgOrEmpty(record.gradcam_path, 'Evidence Map')}
        </div>
      </div>

      <div class="grid-2" style="margin-bottom: 1.5rem;">
        <div>
          <h4 style="margin-bottom: 0.75rem; font-size: 0.95rem; color: var(--color-champagne);">${mediaType === 'audio' ? 'STFT Log-Magnitude Spectrogram' : '2D FFT Magnitude Spectrogram'}</h4>
          ${imgOrEmpty(record.fft_path, 'Spectrogram')}
        </div>
        <div>
          <h4 style="margin-bottom: 0.75rem; font-size: 0.95rem; color: var(--color-champagne);">${mediaType === 'audio' ? 'Spectral Flux Residual Map' : mediaType === 'video' ? 'ELA & Temporal Residual' : 'Error Level Analysis (ELA)'}</h4>
          ${imgOrEmpty(record.ela_path, 'Residual Map')}
        </div>
      </div>

      <div style="background: var(--color-deep-forest); border: 1px solid var(--color-border-green); border-radius: 10px; padding: 1.25rem; margin-bottom: 1.5rem;">
        <h4 style="color: var(--color-soft-mint); margin-bottom: 0.5rem; font-size: 0.92rem;">Forensic Evidence Findings</h4>
        <ul style="padding-left: 1.25rem; font-size: 0.88rem; color: var(--color-ivory);">
          ${findings.map(f => `<li>${App.escapeHtml(f)}</li>`).join('')}
        </ul>
      </div>

      <div style="display: flex; justify-content: flex-end; gap: 1rem;">
        <button class="btn btn-outline" onclick="HistoryModule.closeModal()">Close</button>
        <button class="btn btn-outline" onclick="HistoryModule.openInForensics('${App.escapeHtml(record.analysis_id)}')">Open in Forensics Lab</button>
        <button class="btn btn-primary" onclick="ReportModule.printReport('${App.escapeHtml(record.analysis_id)}')">Print / Export PDF</button>
      </div>
    `;

    modal.classList.add('active');
  },

  closeModal() {
    const modal = document.getElementById('historyDetailModal');
    if (modal) modal.classList.remove('active');
  },

  async openInForensics(analysisId) {
    let record = this.historyRecords.find(r => r.analysis_id === analysisId);
    if (!record) {
      try {
        const response = await apiFetch(apiUrl(`/api/history/${encodeURIComponent(analysisId)}`));
        if (response.ok) record = await response.json();
      } catch (_) {}
    }
    if (!record) {
      App.showToast('Could not load this scan for the Forensics Lab.', 'error');
      return;
    }
    App.activeScanData = record;
    this.closeModal();
    App.switchView('forensics');
  },

  async deleteRecord(analysisId) {
    if (!confirm(`Delete scan record ${analysisId}?`)) return;
    try {
      const res = await apiFetch(apiUrl(`/api/history/${encodeURIComponent(analysisId)}`), { method: 'DELETE' });
      if (res.ok) {
        App.showToast(`Deleted record ${analysisId}`, 'info');
        this.historyRecords = this.historyRecords.filter(r => r.analysis_id !== analysisId);
        this.renderHistoryTable();
        App.loadDashboardStats();
      }
    } catch (e) {
      console.error('Error deleting scan:', e);
    }
  },

  async clearAllHistory() {
    try {
      const res = await apiFetch(apiUrl('/api/history'), { method: 'DELETE' });
      if (res.ok) {
        App.showToast('All scan records cleared', 'info');
        this.historyRecords = [];
        this.renderHistoryTable();
        App.loadDashboardStats();
      }
    } catch (e) {
      console.error('Error clearing history:', e);
    }
  },

  exportHistoryJson() {
    const blob = new Blob([JSON.stringify(this.historyRecords, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `verifai_forensic_history_${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
    App.showToast('Exported scan history as JSON', 'success');
  }
};

window.HistoryModule = HistoryModule;

document.addEventListener('DOMContentLoaded', () => {
  HistoryModule.init();
});
