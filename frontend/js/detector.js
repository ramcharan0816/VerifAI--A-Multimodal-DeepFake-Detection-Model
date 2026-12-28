// ==========================================================================
// VERIFAI - DETECTOR WORKSPACE MODULE
// ==========================================================================

const DetectorModule = {
  selectedFile: null,
  selectedSampleName: null,
  selectedKind: 'image',
  isProcessing: false,
  lastResult: null,
  previewObjectUrl: null,

  init() {
    this.setupDropzone();
    this.setupSampleChips();
    this.setupSampleLibrary();
    this.setupActionButtons();
  },

  setupDropzone() {
    const dropzone = document.getElementById('uploadDropzone');
    const fileInput = document.getElementById('imageFileInput');
    if (!dropzone || !fileInput) return;

    document.querySelectorAll('[data-upload-button]').forEach(button => {
      button.addEventListener('click', (event) => {
        event.stopPropagation();
        document.getElementById(button.dataset.uploadButton)?.click();
      });
    });
    [
      ['imageOnlyInput', 'image'],
      ['audioOnlyInput', 'audio'],
      ['videoOnlyInput', 'video']
    ].forEach(([inputId, kind]) => {
      const input = document.getElementById(inputId);
      input?.addEventListener('change', event => {
        if (event.target.files?.[0]) this.handleFileSelected(event.target.files[0], kind);
      });
    });

    dropzone.addEventListener('click', () => {
      fileInput.click();
    });

    fileInput.addEventListener('change', (e) => {
      if (e.target.files && e.target.files[0]) {
        this.handleFileSelected(e.target.files[0]);
      }
    });

    ['dragenter', 'dragover'].forEach(eventName => {
      dropzone.addEventListener(eventName, (e) => {
        e.preventDefault();
        dropzone.classList.add('dragover');
      });
    });

    ['dragleave', 'drop'].forEach(eventName => {
      dropzone.addEventListener(eventName, (e) => {
        e.preventDefault();
        dropzone.classList.remove('dragover');
      });
    });

    dropzone.addEventListener('drop', (e) => {
      if (e.dataTransfer.files && e.dataTransfer.files[0]) {
        this.handleFileSelected(e.dataTransfer.files[0]);
      }
    });
  },

  setupSampleChips() {
    document.querySelectorAll('[data-sample-name]').forEach(chip => {
      chip.addEventListener('click', () => {
        const sampleName = chip.getAttribute('data-sample-name');
        this.loadSample(sampleName);
      });
    });
  },

  async setupSampleLibrary() {
    const select = document.getElementById('sampleLibrarySelect');
    if (!select) return;
    try {
      const response = await apiFetch(apiUrl('/api/samples'));
      if (!response.ok) throw new Error('Could not load demo images');
      const data = await response.json();
      select.replaceChildren(new Option('Choose a demo image…', ''));
      data.samples.forEach(sample => {
        const label = sample.label ? ` · ${sample.label}` : '';
        select.add(new Option(`${sample.filename}${label}`, sample.filename));
      });
      select.addEventListener('change', () => {
        if (select.value) this.loadSample(select.value);
      });
    } catch (error) {
      select.replaceChildren(new Option('Demo library unavailable', ''));
      console.error('Error loading sample library:', error);
    }
  },

  setupActionButtons() {
    const analyzeBtn = document.getElementById('btnStartAnalysis');
    if (analyzeBtn) {
      analyzeBtn.addEventListener('click', () => {
        this.runAnalysis();
      });
    }

    const resetBtn = document.getElementById('btnResetWorkspace');
    if (resetBtn) {
      resetBtn.addEventListener('click', () => {
        this.resetWorkspace();
      });
    }
  },

  handleFileSelected(file, expectedKind = null) {
    const ext = (file.name.match(/\.([^.]+)$/)?.[1] || '').toLowerCase();
    const groups = {
      image: { extensions: ['jpg', 'jpeg', 'png', 'webp'], limit: 15 * 1024 * 1024 },
      audio: { extensions: ['mp3', 'wav', 'm4a', 'aac', 'ogg', 'flac'], limit: 10 * 1024 * 1024 },
      video: { extensions: ['mp4', 'mov', 'mkv', 'webm', 'avi'], limit: 25 * 1024 * 1024 }
    };
    const kind = Object.keys(groups).find(key => groups[key].extensions.includes(ext));
    if (expectedKind && kind !== expectedKind) {
      App.showToast(`Choose a supported ${expectedKind} file for this section.`, 'error');
      return;
    }
    if (!kind) {
      App.showToast('Supported: JPG, PNG, WEBP, MP3, WAV, M4A, AAC, OGG, FLAC, MP4, MOV, MKV, WEBM, AVI.', 'error');
      return;
    }
    if (file.size > groups[kind].limit) {
      App.showToast(`File exceeds the ${kind === 'audio' ? '10' : kind === 'video' ? '25' : '15'} MB ${kind} limit.`, 'error');
      return;
    }

    this.selectedFile = file;
    this.selectedKind = kind;
    this.selectedSampleName = null;

    if (this.previewObjectUrl) URL.revokeObjectURL(this.previewObjectUrl);
    this.previewObjectUrl = URL.createObjectURL(file);
    this.displayPreview(this.previewObjectUrl, file.name, `${(file.size / 1024).toFixed(1)} KB`, kind);
  },

  loadSample(sampleName) {
    if (this.previewObjectUrl) URL.revokeObjectURL(this.previewObjectUrl);
    this.previewObjectUrl = null;
    this.selectedSampleName = sampleName;
    this.selectedFile = null;
    this.selectedKind = 'image';
    const url = `/assets/samples/${sampleName}`;
    this.displayPreview(url, sampleName, 'Sample Test Image', 'image');
    App.showToast(`Loaded sample: ${sampleName}`, 'info');
  },

  displayPreview(src, filename, sizeStr, kind = 'image') {
    const previewContainer = document.getElementById('previewStage');
    const dropzone = document.getElementById('uploadDropzone');
    const previewImg = document.getElementById('previewImageElement');
    const previewVideo = document.getElementById('previewVideoElement');
    const previewAudio = document.getElementById('previewAudioElement');
    const nameEl = document.getElementById('previewFilename');
    const sizeEl = document.getElementById('previewFilesize');
    const resultBox = document.getElementById('analysisResultContainer');

    if (previewImg) { previewImg.style.display = kind === 'image' ? 'block' : 'none'; previewImg.src = kind === 'image' ? src : ''; }
    if (previewVideo) { previewVideo.style.display = kind === 'video' ? 'block' : 'none'; previewVideo.src = kind === 'video' ? src : ''; }
    if (previewAudio) { previewAudio.style.display = kind === 'audio' ? 'block' : 'none'; previewAudio.src = kind === 'audio' ? src : ''; }
    if (nameEl) nameEl.textContent = filename;
    if (sizeEl) sizeEl.textContent = sizeStr;

    if (dropzone) dropzone.style.display = 'none';
    if (previewContainer) previewContainer.style.display = 'grid';
    if (resultBox) resultBox.style.display = 'none';

    const analyzeBtn = document.getElementById('btnStartAnalysis');
    if (analyzeBtn) {
      analyzeBtn.disabled = false;
      const label = kind === 'audio' ? 'Run Audio Analysis' : kind === 'video' ? 'Run Video Analysis' : 'Run Image Analysis';
      analyzeBtn.querySelector('span').textContent = label;
    }
  },

  resetWorkspace() {
    if (this.previewObjectUrl) URL.revokeObjectURL(this.previewObjectUrl);
    this.previewObjectUrl = null;
    this.selectedFile = null;
    this.selectedSampleName = null;
    this.selectedKind = 'image';
    this.lastResult = null;

    const dropzone = document.getElementById('uploadDropzone');
    const previewContainer = document.getElementById('previewStage');
    const resultBox = document.getElementById('analysisResultContainer');
    const fileInput = document.getElementById('imageFileInput');
    ['previewVideoElement', 'previewAudioElement'].forEach(id => { const el = document.getElementById(id); if (el) { el.pause?.(); el.removeAttribute('src'); el.load?.(); el.style.display = 'none'; } });
    const img = document.getElementById('previewImageElement');
    if (img) { img.removeAttribute('src'); img.style.display = 'none'; }

    if (dropzone) dropzone.style.display = 'block';
    if (previewContainer) previewContainer.style.display = 'none';
    if (resultBox) resultBox.style.display = 'none';
    if (fileInput) fileInput.value = '';
    ['imageOnlyInput', 'audioOnlyInput', 'videoOnlyInput'].forEach(id => { const input = document.getElementById(id); if (input) input.value = ''; });
    const analyzeBtn = document.getElementById('btnStartAnalysis');
    if (analyzeBtn) analyzeBtn.querySelector('span').textContent = 'Run Image Analysis';

    const laser = document.getElementById('scanLaserOverlay');
    if (laser) laser.classList.remove('scanning');
  },

  async runAnalysis() {
    if (this.isProcessing) return;
    if (!this.selectedFile && !this.selectedSampleName) {
      App.showToast('Please select or upload media first.', 'error');
      return;
    }

    this.isProcessing = true;
    const analyzeBtn = document.getElementById('btnStartAnalysis');
    if (analyzeBtn) {
      analyzeBtn.disabled = true;
      analyzeBtn.innerHTML = `<span class="pulse-dot"></span> Analyzing Neural Tensors...`;
    }

    const laser = document.getElementById('scanLaserOverlay');
    if (laser) laser.classList.add('scanning');

    const progressEl = document.getElementById('scanProgressSteps');
    if (progressEl) {
      progressEl.innerHTML = `
        <div style="font-size: 0.85rem; color: var(--color-mint); margin-top: 0.75rem; display: flex; align-items: center; gap: 0.5rem;">
          <div class="pulse-dot"></div> <span>Checking the uploaded media and available detector…</span>
        </div>
      `;
    }

    try {
      let response;
      if (this.selectedFile) {
        const formData = new FormData();
        formData.append('file', this.selectedFile);
        const endpoint = this.selectedKind === 'image' ? '/api/analyze/image' : '/api/analyze/media';
        response = await apiFetch(apiUrl(endpoint), {
          method: 'POST',
          body: formData
        });
      } else {
        response = await apiFetch(apiUrl(`/api/analyze/sample/${encodeURIComponent(this.selectedSampleName)}`), {
          method: 'POST'
        });
      }

      if (!response.ok) {
        let errDetail = response.statusText || 'Analysis failed on backend';
        try {
          const err = await response.json();
          errDetail = err.detail || errDetail;
        } catch (_) {
          if (!window.verifaiApiConfigured) errDetail = 'The deployed frontend has no FastAPI URL configured. Set verifai-api-origin in frontend/index.html to your Render service URL, then redeploy Vercel.';
          else errDetail = `Analysis endpoint returned HTTP ${response.status}. Check the FastAPI service logs.`;
        }
        throw new Error(errDetail);
      }

      const result = await response.json();
      this.lastResult = result;
      App.activeScanData = result;

      // Render results
      this.renderResults(result);
      App.showToast(
        result.prediction === 'INCONCLUSIVE'
          ? 'Media received; result inconclusive.'
          : `Analysis complete: ${result.prediction} (${result.confidence}%)`,
        result.prediction === 'FAKE' ? 'error' : 'success'
      );

      // Refresh overview stats
      App.loadDashboardStats();

    } catch (err) {
      console.error('Analysis error:', err);
      App.showToast(`Error: ${err.message}`, 'error');
    } finally {
      this.isProcessing = false;
      if (laser) laser.classList.remove('scanning');
      if (analyzeBtn) {
        analyzeBtn.disabled = false;
        analyzeBtn.innerHTML = `<span>Re-Analyze Media</span>`;
      }
      if (progressEl) progressEl.innerHTML = '';
    }
  },

  renderResults(data) {
    const resultBox = document.getElementById('analysisResultContainer');
    if (!resultBox) return;
    resultBox.style.display = 'block';

    const isInconclusive = data.prediction === 'INCONCLUSIVE';
    const isReal = data.prediction === 'REAL';
    const demoEstimate = data.forensic_data?.model_result?.unvalidated_demo_estimate;
    const isUnvalidatedDemoEstimate = Boolean(demoEstimate);
    const investigateButton = document.getElementById('investigateFurtherButton');
    if (investigateButton) investigateButton.style.display = data.prediction === 'FAKE' ? 'inline-flex' : 'none';
    const verdictBanner = document.getElementById('resultVerdictBanner');
    if (verdictBanner) {
      verdictBanner.className = `verdict-banner ${isInconclusive ? '' : isReal ? 'real' : 'fake'}`;
      verdictBanner.innerHTML = `
        <div>
          <div style="font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.1em; color: var(--color-champagne); margin-bottom: 0.25rem;">
            ${isInconclusive ? isUnvalidatedDemoEstimate ? 'UNCERTAIN · DEMO MODEL NOT VALIDATED FOR PHOTOS' : 'NO RELIABLE VERDICT' : isUnvalidatedDemoEstimate ? 'UNVALIDATED DEMO ESTIMATE' : 'AUTHENTICITY VERDICT'}
          </div>
          <div class="verdict-title">
            <span>${isInconclusive ? isUnvalidatedDemoEstimate ? `MODEL SIGNAL: ${App.escapeHtml(demoEstimate.prediction)} (${Number(demoEstimate.confidence).toFixed(1)}% unvalidated)` : 'ℹ INCONCLUSIVE' : isUnvalidatedDemoEstimate ? `MODEL ESTIMATE: ${isReal ? 'REAL' : 'FAKE'}` : isReal ? '🛡️ REAL MEDIA' : '⚠ MANIPULATED / FAKE'}</span>
          </div>
          <div style="font-size: 0.85rem; color: var(--color-ivory); margin-top: 0.35rem; max-width: 500px;">
            ${App.escapeHtml(data.forensic_data?.evidence_fusion?.summary || data.forensic_data?.analysis_note || 'Analysis complete.')}
          </div>
        </div>
        <div class="confidence-gauge-container">
          ${isInconclusive ? '' : `<div style="position: relative; width: 85px; height: 85px; display: flex; align-items: center; justify-content: center;">
            <svg class="gauge-svg" viewBox="0 0 100 100">
              <circle class="gauge-bg" cx="50" cy="50" r="40" />
              <circle class="gauge-meter" cx="50" cy="50" r="40" 
                      stroke="${isReal ? '#22A879' : '#D94B55'}"
                      stroke-dasharray="251.2"
                      stroke-dashoffset="${251.2 - (251.2 * data.confidence) / 100}" />
            </svg>
            <div style="position: absolute; text-align: center;">
              <span style="font-size: 1.15rem; font-weight: 800; color: #fff;">${data.confidence}%</span>
            </div>
          </div>`}
        </div>
      `;
    }

    // Probability split bar
    const realScore = data.real_score ?? 50;
    const fakeScore = data.fake_score ?? 50;
    const probabilityPanel = document.querySelector('.probability-bar-wrapper');
    if (probabilityPanel) probabilityPanel.style.display = isInconclusive ? 'none' : '';
    const barFillReal = document.getElementById('probFillReal');
    const barFillFake = document.getElementById('probFillFake');
    const labelReal = document.getElementById('probLabelReal');
    const labelFake = document.getElementById('probLabelFake');

    if (barFillReal) barFillReal.style.width = `${realScore}%`;
    if (barFillFake) barFillFake.style.width = `${fakeScore}%`;
    if (labelReal) labelReal.textContent = `Authentic Score: ${realScore}%`;
    if (labelFake) labelFake.textContent = `Manipulated Score: ${fakeScore}%`;

    // Metadata items
    const elId = document.getElementById('resultAnalysisId');
    const elDuration = document.getElementById('resultDuration');
    const elModel = document.getElementById('resultModelArch');
    const elHash = document.getElementById('resultSha256');

    if (elId) elId.textContent = data.analysis_id;
    if (elDuration) elDuration.textContent = `${data.processing_time_ms} ms`;
    if (elModel) elModel.textContent = data.forensic_data?.model_result?.architecture || (isInconclusive ? 'No detector configured' : 'HOG + linear SVM (demo classifier)');
    if (elHash) elHash.textContent = (data.sha256 || '').substring(0, 24) + '...';

    // Populate Forensics panel with this scan
    if (window.ForensicsModule) {
      window.ForensicsModule.populateForensicsView(data);
    }
  }
};

window.DetectorModule = DetectorModule;

document.addEventListener('DOMContentLoaded', () => {
  DetectorModule.init();
});
