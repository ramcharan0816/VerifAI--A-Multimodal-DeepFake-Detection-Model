// ==========================================================================
// VERIFAI - DIGITAL FORENSICS MODULE (IMAGE, AUDIO & VIDEO)
// ==========================================================================

const ForensicsModule = {
  currentRecord: null,

  init() {
    this.setupSlider();
  },

  setupSlider() {
    const slider = document.getElementById('gradCamOpacitySlider');
    const heatmapLayer = document.getElementById('forensicsGradCamLayer');
    const opacityValText = document.getElementById('gradCamOpacityValue');

    if (slider && heatmapLayer) {
      slider.addEventListener('input', (e) => {
        const val = e.target.value;
        heatmapLayer.style.opacity = (val / 100).toString();
        if (opacityValText) opacityValText.textContent = `${val}%`;
      });
    }
  },

  populateForensicsView(data) {
    if (!data) return;
    this.currentRecord = data;
    const mediaType = App.getMediaType(data);

    // Update section labels for the active modality
    const mapTitle = document.getElementById('forensicsMapTitle');
    const mapBadge = document.getElementById('forensicsMapBadge');
    const fftTitle = document.getElementById('forensicsFftTitle');
    const elaTitle = document.getElementById('forensicsElaTitle');
    const regionsTitle = document.getElementById('forensicsRegionsTitle');
    const originalCaption = document.getElementById('forensicsOriginalCaption');
    const overlayCaption = document.getElementById('forensicsOverlayCaption');
    const description = document.getElementById('forensicsDescription');
    const architecture = data.forensic_data?.model_result?.architecture || 'the configured modality classifier';

    if (mediaType === 'audio') {
      if (mapTitle) mapTitle.textContent = 'Waveform & Acoustic Anomaly Map';
      if (mapBadge) mapBadge.textContent = 'Audio classifier';
      if (description) description.textContent = `This scan used ${architecture}. The classifier analyzed the uploaded audio; its training scope limits how broadly the result should be generalized.`;
      if (originalCaption) originalCaption.textContent = 'Uploaded audio waveform';
      if (overlayCaption) overlayCaption.textContent = 'Acoustic anomaly visualization';
      if (fftTitle) fftTitle.textContent = 'STFT Log-Magnitude Spectrogram';
      if (elaTitle) elaTitle.textContent = 'Spectral Flux & Residual Map';
      if (regionsTitle) regionsTitle.textContent = 'Acoustic Anomalies Localized';
    } else if (mediaType === 'video') {
      if (mapTitle) mapTitle.textContent = 'Keyframe ROI & Evidence Overlay';
      if (mapBadge) mapBadge.textContent = 'Video classifier';
      if (description) description.textContent = `This scan used ${architecture}. The classifier analyzed frames from the uploaded video; highlighted regions are approximate model attention, not confirmed manipulation masks.`;
      if (originalCaption) originalCaption.textContent = 'Representative frame from uploaded video';
      if (overlayCaption) overlayCaption.textContent = 'Frame evidence overlay';
      if (fftTitle) fftTitle.textContent = '2D FFT Frame Magnitude Spectrum';
      if (elaTitle) elaTitle.textContent = 'ELA & Temporal Frame Residual';
      if (regionsTitle) regionsTitle.textContent = 'Spatio-Temporal Regions Localized';
    } else {
      if (mapTitle) mapTitle.textContent = 'Uploaded Image & Evidence Overlay';
      if (mapBadge) mapBadge.textContent = 'Image classifier';
      if (description) description.textContent = `The model analyzed your uploaded image and produced a provisional estimate, but it was trained only on generated illustrations. Uploaded images therefore receive INCONCLUSIVE until a representative real-photo dataset validates the detector. The highlighted area is approximate attention, not a confirmed manipulation mask.`;
      if (originalCaption) originalCaption.textContent = 'Original uploaded image';
      if (overlayCaption) overlayCaption.textContent = 'Model evidence overlay (same image)';
      if (fftTitle) fftTitle.textContent = '2D FFT Magnitude Spectrum';
      if (elaTitle) elaTitle.textContent = 'Error Level Analysis (ELA)';
      if (regionsTitle) regionsTitle.textContent = 'Suspicious Image Regions Localized';
    }

    // Keep the uploaded source as the base; the generated overlay uses that same
    // image underneath its evidence map, so both layers remain pixel-aligned.
    const origLayer = document.getElementById('forensicsOriginalLayer');
    const heatmapLayer = document.getElementById('forensicsGradCamLayer');
    const fftImg = document.getElementById('forensicsFftImage');
    const elaImg = document.getElementById('forensicsElaImage');

    const baseImageUrl =
      mediaType === 'video'
        ? (data.forensic_data?.representative_frame_path || data.gradcam_path || '/assets/logo.svg')
        : mediaType === 'audio'
        ? (data.gradcam_path || '/assets/logo.svg')
        : (data.file_path || '/assets/logo.svg');

    if (origLayer) origLayer.src = baseImageUrl;
    if (heatmapLayer) {
      if (data.gradcam_path) {
        heatmapLayer.src = data.gradcam_path;
        heatmapLayer.style.display = 'block';
      } else {
        heatmapLayer.removeAttribute('src');
        heatmapLayer.style.display = 'none';
      }
    }
    if (fftImg) {
      if (data.fft_path) {
        fftImg.src = data.fft_path;
        fftImg.style.display = 'block';
      } else {
        fftImg.removeAttribute('src');
        fftImg.style.display = 'none';
      }
    }
    if (elaImg) {
      if (data.ela_path) {
        elaImg.src = data.ela_path;
        elaImg.style.display = 'block';
      } else {
        elaImg.removeAttribute('src');
        elaImg.style.display = 'none';
      }
    }

    // Reset slider
    const slider = document.getElementById('gradCamOpacitySlider');
    const opacityValText = document.getElementById('gradCamOpacityValue');
    if (slider) slider.value = 100;
    if (heatmapLayer) heatmapLayer.style.opacity = '1';
    if (opacityValText) opacityValText.textContent = '100%';

    // Suspicious regions tags
    const regionsContainer = document.getElementById('forensicsSuspiciousRegions');
    const regions = data.forensic_data?.model_result?.suspicious_regions || [];
    if (regionsContainer) {
      if (regions.length === 0) {
        regionsContainer.innerHTML = `<span class="badge badge-emerald">Uniform ${mediaType === 'audio' ? 'Acoustic' : mediaType === 'video' ? 'Temporal' : 'Spatial'} Integrity</span>`;
      } else {
        regionsContainer.innerHTML = regions.map(r => `
          <span class="badge badge-fake" style="font-size: 0.8rem; padding: 0.35rem 0.75rem;">⚠ ${App.escapeHtml(r)}</span>
        `).join('');
      }
    }

    // Frequency / spectral ratio
    const highFreqRatio = data.forensic_data?.frequency_analysis?.high_freq_ratio ?? 0;
    const freqEl = document.getElementById('forensicsFreqRatioText');
    if (freqEl) {
      freqEl.textContent = mediaType === 'audio'
        ? `${highFreqRatio}% High-Band Energy (>4 kHz)`
        : `${highFreqRatio}% High-Frequency Spectral Energy`;
    }

    // ELA / residual score
    const elaScore = data.forensic_data?.compression_analysis?.ela_score ?? 0;
    const elaEl = document.getElementById('forensicsElaScoreText');
    if (elaEl) {
      elaEl.textContent = mediaType === 'audio'
        ? `Spectral Flux Residual: ${elaScore}`
        : mediaType === 'video'
        ? `ELA + Temporal Residual: ${elaScore}`
        : `Mean Error Level: ${elaScore} (Compression Variance)`;
    }

    // Metadata items table tailored per modality
    const metaTable = document.getElementById('forensicsMetadataBody');
    const meta = data.forensic_data?.metadata || {};
    if (metaTable) {
      let rowsHtml = '';
      if (mediaType === 'audio') {
        const ac = data.forensic_data?.acoustic_analysis || {};
        rowsHtml = `
          <tr><td><strong>Audio Stream</strong></td><td>${App.escapeHtml(meta.dimensions || data.dimensions)}</td></tr>
          <tr><td><strong>Format &amp; Decoder</strong></td><td>${App.escapeHtml(meta.format || data.format)} (${App.escapeHtml(meta.decoder || 'soundfile')})</td></tr>
          <tr><td><strong>File Size</strong></td><td>${App.escapeHtml(meta.file_size_formatted || (data.file_size / 1024).toFixed(1) + ' KB')}</td></tr>
          <tr><td><strong>Spectral Centroid</strong></td><td>${ac.spectral_centroid_hz ?? '—'} Hz (Flatness: ${ac.spectral_flatness ?? '—'})</td></tr>
          <tr><td><strong>Pitch Micro-Jitter</strong></td><td>${ac.pitch_jitter_pct ?? '—'}% · Silence Floor: ${ac.silence_floor_ratio ?? '—'}%</td></tr>
          <tr><td><strong>HF Vocoder Ratio</strong></td><td>${ac.hf_cutoff_ratio ?? '—'}</td></tr>
          <tr><td><strong>SHA-256 Checksum</strong></td><td><code style="font-size: 0.75rem; color: var(--color-mint);">${App.escapeHtml(data.sha256)}</code></td></tr>
        `;
      } else if (mediaType === 'video') {
        const tm = data.forensic_data?.temporal_analysis || {};
        rowsHtml = `
          <tr><td><strong>Video Resolution</strong></td><td>${App.escapeHtml(meta.dimensions || data.dimensions)}</td></tr>
          <tr><td><strong>Format &amp; Codec</strong></td><td>${App.escapeHtml(meta.format || data.format)} (${App.escapeHtml(meta.codec || 'N/A')})</td></tr>
          <tr><td><strong>Frame Rate &amp; Sampled</strong></td><td>${meta.fps ?? '—'} FPS · ${tm.frames_sampled ?? meta.frames_analyzed ?? '—'} keyframes (${tm.faces_detected_frames ?? 0} with faces)</td></tr>
          <tr><td><strong>Temporal Flicker</strong></td><td>${tm.temporal_flicker ?? '—'} · Seam Ratio: ${tm.boundary_seam_ratio ?? '—'}</td></tr>
          <tr><td><strong>Color Drift</strong></td><td>${tm.temporal_color_drift ?? '—'} · Score Std: ${tm.frame_score_std ?? '—'}%</td></tr>
          <tr><td><strong>File Size</strong></td><td>${App.escapeHtml(meta.file_size_formatted || (data.file_size / 1024).toFixed(1) + ' KB')}</td></tr>
          <tr><td><strong>SHA-256 Checksum</strong></td><td><code style="font-size: 0.75rem; color: var(--color-mint);">${App.escapeHtml(data.sha256)}</code></td></tr>
        `;
      } else {
        rowsHtml = `
          <tr><td><strong>Image Dimensions</strong></td><td>${App.escapeHtml(meta.dimensions || data.dimensions)}</td></tr>
          <tr><td><strong>Aspect Ratio</strong></td><td>${App.escapeHtml(meta.aspect_ratio || '1:1')}</td></tr>
          <tr><td><strong>File Format</strong></td><td>${App.escapeHtml(meta.format || data.format)}</td></tr>
          <tr><td><strong>File Size</strong></td><td>${App.escapeHtml(meta.file_size_formatted || (data.file_size / 1024).toFixed(1) + ' KB')}</td></tr>
          <tr><td><strong>Color Mode</strong></td><td>${App.escapeHtml(meta.color_mode || 'RGB')}</td></tr>
          <tr><td><strong>Compression Factor</strong></td><td>${App.escapeHtml(meta.compression_ratio || '—')}</td></tr>
          <tr><td><strong>Hardware EXIF</strong></td><td>${meta.has_exif ? 'Camera Metadata Present' : 'No EXIF (Synthesized or Stripped)'}</td></tr>
          <tr><td><strong>SHA-256 Checksum</strong></td><td><code style="font-size: 0.75rem; color: var(--color-mint);">${App.escapeHtml(data.sha256)}</code></td></tr>
        `;
      }
      metaTable.innerHTML = rowsHtml;
    }

    // Evidence Fusion Breakdown
    const fusionList = document.getElementById('forensicsFindingsList');
    const findings = data.forensic_data?.evidence_fusion?.findings || [];
    if (fusionList) {
      if (findings.length === 0 && data.forensic_data?.analysis_note) {
        fusionList.innerHTML = `
          <li style="margin-bottom: 0.65rem; color: var(--color-ivory); font-size: 0.88rem; display: flex; align-items: flex-start; gap: 0.5rem;">
            <span style="color: var(--color-mint);">▶</span>
            <span>${App.escapeHtml(data.forensic_data.analysis_note)}</span>
          </li>
        `;
      } else {
        fusionList.innerHTML = findings.map(f => `
          <li style="margin-bottom: 0.65rem; color: var(--color-ivory); font-size: 0.88rem; display: flex; align-items: flex-start; gap: 0.5rem;">
            <span style="color: var(--color-mint);">▶</span>
            <span>${App.escapeHtml(f)}</span>
          </li>
        `).join('');
      }
    }
  }
};

window.ForensicsModule = ForensicsModule;

document.addEventListener('DOMContentLoaded', () => {
  ForensicsModule.init();
});
