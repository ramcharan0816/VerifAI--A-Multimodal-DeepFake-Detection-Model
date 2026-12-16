// ==========================================================================
// VERIFAI - DIGITAL FORENSICS MODULE
// ==========================================================================

const ForensicsModule = {
  currentRecord: null,
  activeSubTab: 'visual',

  init() {
    this.setupSlider();
    this.setupSubTabs();
    this.setupSampleSwitchers();
    this.ensureLoaded();
  },

  setupSlider() {
    const slider = document.getElementById('gradCamOpacitySlider');
    const heatmapLayer = document.getElementById('forensicsGradCamLayer');
    const opacityValText = document.getElementById('gradCamOpacityValue');
    if (!slider || !heatmapLayer) return;

    slider.addEventListener('input', event => {
      const value = Number(event.target.value);
      heatmapLayer.style.opacity = String(value / 100);
      if (opacityValText) opacityValText.textContent = `${value}%`;
    });
  },

  setupSubTabs() {
    document.querySelectorAll('[data-forensic-tab]').forEach(button => {
      button.addEventListener('click', () => {
        document.querySelectorAll('[data-forensic-tab]').forEach(tab => tab.classList.remove('active'));
        button.classList.add('active');
        this.switchSubTab(button.getAttribute('data-forensic-tab'));
      });
    });
  },

  switchSubTab(tabName) {
    this.activeSubTab = tabName;
    const panels = {
      visual: document.getElementById('forensicsVisualPanel'),
      audio: document.getElementById('forensicsAudioPanel'),
      temporal: document.getElementById('forensicsTemporalPanel')
    };
    Object.entries(panels).forEach(([name, panel]) => {
      if (panel) panel.style.display = name === tabName ? 'block' : 'none';
    });
  },

  setupSampleSwitchers() {
    document.querySelectorAll('[data-forensic-sample]').forEach(button => {
      button.addEventListener('click', async () => {
        await this.loadSample(button.getAttribute('data-forensic-sample'));
      });
    });
  },

  async loadSample(sampleName) {
    App.showToast(`Loading forensic scan for ${sampleName}...`, 'info');
    try {
      const response = await apiFetch(apiUrl(`/api/analyze/sample/${encodeURIComponent(sampleName)}`), { method: 'POST' });
      const record = await apiJson(response);
      if (!response.ok) throw new Error(record.detail || 'Could not analyze the sample.');
      App.activeScanData = record;
      this.populateForensicsView(record);
      App.showToast(`Loaded ${record.filename} into Forensics Lab`, 'success');
    } catch (error) {
      console.error('Error loading sample in forensics:', error);
      App.showToast(error.message, 'error');
    }
  },

  async ensureLoaded() {
    if (this.currentRecord) return;
    if (!authToken()) return;

    if (App.activeScanData) {
      this.populateForensicsView(App.activeScanData);
      return;
    }

    try {
      const response = await apiFetch(apiUrl('/api/history?limit=1'));
      const data = await apiJson(response);
      if (!response.ok) throw new Error(data.detail || 'Could not load the latest scan.');
      if (data.scans && data.scans.length > 0) this.populateForensicsView(data.scans[0]);
    } catch (error) {
      console.warn('History lookup error:', error);
    }
  },

  getMediaType(data) {
    const savedType = data.forensic_data?.media_type;
    if (data.media_type === 'audio' || savedType === 'audio') return 'audio';
    if (data.media_type === 'video' || savedType === 'video') return 'video';
    return 'image';
  },

  escape(value) {
    return String(value ?? '—').replace(/[&<>"']/g, character => ({
      '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'
    })[character]);
  },

  formatSeconds(value) {
    const seconds = Number(value);
    if (!Number.isFinite(seconds)) return '—';
    const minutes = Math.floor(seconds / 60);
    return `${minutes}:${String(Math.floor(seconds % 60)).padStart(2, '0')}`;
  },

  renderAudio(data) {
    const details = document.getElementById('forensicsAudioDetails');
    const badge = document.getElementById('forensicsAudioBadge');
    const player = document.getElementById('forensicsAudioPlayer');
    if (!details) return;

    const forensic = data.forensic_data || {};
    const segments = data.segment_results || forensic.segment_results || [];
    const signals = data.signals || forensic.signals || [];
    const model = data.model || forensic.model || 'AASIST';
    const verdict = data.verdict || data.prediction || '—';
    if (badge) {
      badge.className = `badge ${verdict === 'FAKE' ? 'badge-fake' : 'badge-real'}`;
      badge.textContent = `${verdict} · ${data.confidence ?? '—'}%`;
    }

    const source = data.file_path ? mediaUrl(data.file_path) : '';
    if (player) {
      player.hidden = !source;
      if (source) player.src = source;
      else {
        player.pause();
        player.removeAttribute('src');
        player.load();
      }
    }

    const segmentRows = segments.map(segment => `
      <tr>
        <td>${this.formatSeconds(segment.start_seconds)}–${this.formatSeconds(segment.end_seconds)}</td>
        <td>${this.escape(segment.real_score)}%</td>
        <td>${this.escape(segment.fake_score)}%</td>
      </tr>
    `).join('');
    details.innerHTML = `
      <p><strong>Model:</strong> ${this.escape(model)} · <strong>Duration:</strong> ${this.escape(data.duration_seconds ?? forensic.duration_seconds)} s · <strong>Segments scored:</strong> ${this.escape(data.segments_analyzed ?? forensic.segments_analyzed ?? segments.length)}</p>
      <div class="data-table-container"><table class="data-table">
        <thead><tr><th>Audio interval</th><th>Authentic score</th><th>Synthetic score</th></tr></thead>
        <tbody>${segmentRows || '<tr><td colspan="3">Per-segment results were not saved for this scan.</td></tr>'}</tbody>
      </table></div>
      <ul>${signals.map(signal => `<li>${this.escape(signal)}</li>`).join('')}</ul>
      <p class="text-muted">${this.escape(data.note || forensic.note || 'AASIST scores are screening estimates and may generalize poorly outside the model training domain.')}</p>
    `;
  },

  renderVideo(data) {
    const details = document.getElementById('forensicsVideoDetails');
    const badge = document.getElementById('forensicsVideoBadge');
    const player = document.getElementById('forensicsVideoPlayer');
    if (!details) return;

    const forensic = data.forensic_data || {};
    const frames = data.frame_results || forensic.frame_results || [];
    const signals = data.signals || forensic.signals || [];
    const model = data.model || forensic.model || 'MobileNetV3-Small sampled-frame screening';
    const verdict = data.verdict || data.prediction || '—';
    if (badge) {
      badge.className = `badge ${verdict === 'FAKE' ? 'badge-fake' : 'badge-real'}`;
      badge.textContent = `${verdict} · ${data.confidence ?? '—'}%`;
    }

    const source = data.file_path ? mediaUrl(data.file_path) : '';
    if (player) {
      player.hidden = !source;
      if (source) player.src = source;
      else {
        player.pause();
        player.removeAttribute('src');
        player.load();
      }
    }

    const frameRows = frames.map(frame => `
      <tr>
        <td>${this.escape(frame.time_seconds)} s</td>
        <td>${this.escape(frame.real_score)}%</td>
        <td>${this.escape(frame.fake_score)}%</td>
      </tr>
    `).join('');
    details.innerHTML = `
      <p><strong>Model:</strong> ${this.escape(model)} · <strong>Duration:</strong> ${this.escape(data.duration_seconds ?? forensic.duration_seconds)} s · <strong>Frames scored:</strong> ${this.escape(data.frames_analyzed ?? forensic.frames_analyzed ?? frames.length)}</p>
      <div class="data-table-container"><table class="data-table">
        <thead><tr><th>Sample timestamp</th><th>Authentic score</th><th>Synthetic score</th></tr></thead>
        <tbody>${frameRows || '<tr><td colspan="3">Per-frame results were not saved for this scan.</td></tr>'}</tbody>
      </table></div>
      <ul>${signals.map(signal => `<li>${this.escape(signal)}</li>`).join('')}</ul>
      <p class="text-muted">${this.escape(data.note || forensic.note || 'This screening classifies sampled visual frames only; it does not assess audio or temporal consistency.')}</p>
    `;
  },

  populateForensicsView(data) {
    if (!data) return;
    this.currentRecord = data;
    const mediaType = this.getMediaType(data);
    const forensic = data.forensic_data || {};
    const modelResult = forensic.model_result || {};
    const verdict = data.verdict || data.prediction || 'INCONCLUSIVE';
    const confidence = data.confidence ?? '—';

    const title = document.getElementById('forensicsMediaTitle');
    const caseId = document.getElementById('forensicsCaseId');
    const verdictBadge = document.getElementById('forensicsVerdictBadge');
    if (title) title.textContent = data.filename || 'Inspected media';
    if (caseId) caseId.textContent = data.analysis_id || '—';
    if (verdictBadge) {
      verdictBadge.className = `badge ${verdict === 'REAL' ? 'badge-real' : verdict === 'FAKE' ? 'badge-fake' : 'badge-champagne'}`;
      verdictBadge.textContent = `${verdict} (${confidence}%)`;
    }

    const tab = mediaType === 'audio' ? 'audio' : mediaType === 'video' ? 'temporal' : 'visual';
    document.querySelectorAll('[data-forensic-tab]').forEach(button => {
      button.classList.toggle('active', button.getAttribute('data-forensic-tab') === tab);
    });
    this.switchSubTab(tab);

    if (mediaType !== 'image') {
      if (mediaType === 'audio') this.renderAudio(data);
      else this.renderVideo(data);
      return;
    }

    const original = document.getElementById('forensicsOriginalLayer');
    const heatmap = document.getElementById('forensicsGradCamLayer');
    const fftImage = document.getElementById('forensicsFftImage');
    const elaImage = document.getElementById('forensicsElaImage');
    const setImage = (image, path) => {
      if (!image) return;
      if (path) {
        image.src = mediaUrl(path);
        image.style.display = 'block';
      } else {
        image.removeAttribute('src');
        image.style.display = 'none';
      }
    };
    setImage(original, data.file_path);
    setImage(heatmap, data.gradcam_path);
    setImage(fftImage, data.fft_path);
    setImage(elaImage, data.ela_path);

    const slider = document.getElementById('gradCamOpacitySlider');
    const opacityText = document.getElementById('gradCamOpacityValue');
    if (slider) slider.value = 50;
    if (heatmap) heatmap.style.opacity = '0.5';
    if (opacityText) opacityText.textContent = '50%';

    const regions = modelResult.suspicious_regions || [];
    const regionsContainer = document.getElementById('forensicsSuspiciousRegions');
    if (regionsContainer) {
      regionsContainer.innerHTML = regions.length
        ? regions.map(region => `<span class="badge badge-fake" style="font-size: 0.8rem; padding: 0.35rem 0.75rem;">⚠ ${this.escape(region)}</span>`).join('')
        : '<span class="badge badge-champagne">No localized regions reported</span>';
    }

    const frequency = forensic.frequency_analysis || {};
    const compression = forensic.compression_analysis || {};
    const frequencyText = document.getElementById('forensicsFreqRatioText');
    const elaText = document.getElementById('forensicsElaScoreText');
    if (frequencyText) frequencyText.textContent = `${frequency.high_freq_ratio ?? '—'}% High-Frequency Energy`;
    if (elaText) elaText.textContent = `Mean Error Level: ${compression.ela_score ?? '—'}`;

    const meta = forensic.metadata || {};
    const metadataBody = document.getElementById('forensicsMetadataBody');
    if (metadataBody) {
      const size = meta.file_size_formatted || (Number(data.file_size) ? `${(Number(data.file_size) / 1024).toFixed(1)} KB` : '—');
      metadataBody.innerHTML = `
        <tr><td><strong>Image Resolution</strong></td><td>${this.escape(meta.dimensions || data.dimensions)}</td></tr>
        <tr><td><strong>Aspect Ratio</strong></td><td>${this.escape(meta.aspect_ratio || '—')}</td></tr>
        <tr><td><strong>Container Format</strong></td><td>${this.escape(meta.format || data.format)}</td></tr>
        <tr><td><strong>File Size</strong></td><td>${this.escape(size)}</td></tr>
        <tr><td><strong>Color Encoding</strong></td><td>${this.escape(meta.color_mode || '—')}</td></tr>
        <tr><td><strong>Compression Factor</strong></td><td>${this.escape(meta.compression_ratio || '—')}</td></tr>
        <tr><td><strong>Camera EXIF</strong></td><td>${meta.has_exif ? 'Camera metadata present' : 'No camera metadata found'}</td></tr>
        <tr><td><strong>SHA-256</strong></td><td><code>${this.escape(data.sha256)}</code></td></tr>
      `;
    }

    const findings = forensic.evidence_fusion?.findings || [];
    const findingsList = document.getElementById('forensicsFindingsList');
    if (findingsList) {
      findingsList.innerHTML = findings.length
        ? findings.map(finding => `<li style="margin-bottom: 0.65rem; color: var(--color-ivory);">${this.escape(finding)}</li>`).join('')
        : '<li>No additional forensic findings were returned.</li>';
    }
  }
};

window.ForensicsModule = ForensicsModule;

document.addEventListener('DOMContentLoaded', () => {
  ForensicsModule.init();
});
