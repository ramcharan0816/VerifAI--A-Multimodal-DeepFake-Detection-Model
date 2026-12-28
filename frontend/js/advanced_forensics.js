const AdvancedForensicsModule = {
  record: null,
  init() {
    document.getElementById('advancedRunButton')?.addEventListener('click', () => this.run());
    document.getElementById('advancedReportButton')?.addEventListener('click', () => this.downloadReport());
    document.getElementById('advancedZoom')?.addEventListener('input', e => { document.getElementById('advancedOriginal').style.width = `${e.target.value}%`; });
    document.getElementById('advancedOpacity')?.addEventListener('input', e => { document.getElementById('advancedHeatmap').style.opacity = String(Number(e.target.value) / 100); });
    document.getElementById('investigateFurtherButton')?.addEventListener('click', () => { this.record = App.activeScanData; this.renderRecord(this.record); App.switchView('advanced-forensics'); });
  },
  async loadRouteRecord() {
    if (this.record) return this.renderRecord(this.record);
    const candidate = App.activeScanData;
    if (candidate) { this.record = candidate; return this.renderRecord(candidate); }
  },
  async openRecord(id) {
    try {
      const response = await apiFetch(apiUrl(`/api/history/${encodeURIComponent(id)}`));
      const data = await apiJson(response);
      if (!response.ok) throw new Error(data.detail || 'Could not load investigation.');
      this.record = data;
      App.switchView('advanced-forensics');
    } catch (error) { App.showToast(error.message, 'error'); }
  },
  renderRecord(record) {
    if (!record) return;
    document.getElementById('advancedEmpty').hidden = true;
    document.getElementById('advancedDashboard').hidden = false;
    document.getElementById('advancedCaseId').textContent = record.analysis_id;
    const fd = record.forensic_data || {};
    const result = fd.advanced_forensics;
    const demoEstimate = fd.model_result?.unvalidated_demo_estimate;
    const resultLabel = demoEstimate
      ? `UNCERTAIN · demo signal ${demoEstimate.prediction} (${Number(demoEstimate.confidence).toFixed(1)}%, unvalidated)`
      : `${record.prediction} · ${record.confidence}%`;
    const media = mediaUrl(record.file_path);
    document.getElementById('advancedOriginal').src = media || '';
    document.getElementById('advancedOriginal').style.width = '100%';
    document.getElementById('advancedHeatmap').src = mediaUrl(record.gradcam_path) || '';
    document.getElementById('advancedFft').src = mediaUrl(record.fft_path) || '';
    document.getElementById('advancedModels').textContent = `${resultLabel} · ${fd.model_result?.architecture || 'VerifAI screening model'}`;
    document.getElementById('advancedModelNote').textContent = result?.model_availability?.reason || 'Run further analysis to record available evidence and model availability.';
    document.getElementById('advancedFrequency').textContent = fd.frequency_analysis ? `High-frequency energy: ${fd.frequency_analysis.high_freq_ratio ?? '—'} · ELA: ${fd.compression_analysis?.ela_score ?? '—'}` : 'No stored frequency analysis.';
    const evidence = result?.evidence || {};
    document.getElementById('advancedFaces').textContent = evidence.face_localization ? `${evidence.face_localization.faces_detected} face(s) localized using ${evidence.face_localization.method}` : 'Run further analysis to localize faces.';
    document.getElementById('advancedRegions').textContent = fd.model_result?.suspicious_regions?.join(' · ') || 'No additional region model installed.';
    document.getElementById('advancedMetadata').textContent = `File: ${record.filename}\nSHA-256: ${record.sha256}\nFormat: ${record.format} · ${record.dimensions}\n${resultLabel}`;
    const temporal = evidence.temporal_analysis || fd.temporal_analysis;
    document.getElementById('advancedFrames').textContent = temporal ? JSON.stringify(temporal, null, 2) : 'No stored temporal frame analysis for this investigation.';
    document.getElementById('advancedSummary').textContent = result?.summary || fd.evidence_fusion?.summary || 'Second-stage analysis has not run. This case remains linked to its original detection record.';
  },
  async run() {
    if (!this.record) return App.showToast('Load an investigation first.', 'error');
    const button = document.getElementById('advancedRunButton'); button.disabled = true; button.textContent = 'Analyzing…';
    try {
      const response = await apiFetch(apiUrl(`/api/forensics/${encodeURIComponent(this.record.analysis_id)}/analyze`), { method: 'POST' });
      const data = await apiJson(response);
      if (!response.ok) throw new Error(data.detail || 'Advanced analysis failed.');
      this.record = data;
      if (App.activeScanData?.analysis_id === data.analysis_id) App.activeScanData = data;
      this.renderRecord(data); App.showToast('Further evidence saved to the original investigation.', 'success');
    } catch (error) { App.showToast(error.message, 'error'); }
    finally { button.disabled = false; button.textContent = 'Run further analysis'; }
  },
  downloadReport() {
    if (!this.record) return;
    const blob = new Blob([JSON.stringify({ investigation_id: this.record.analysis_id, filename: this.record.filename, original_prediction: this.record.prediction, confidence: this.record.confidence, sha256: this.record.sha256, advanced_forensics: this.record.forensic_data?.advanced_forensics || null }, null, 2)], { type: 'application/json' });
    const link = document.createElement('a'); link.href = URL.createObjectURL(blob); link.download = `verifai-forensic-${this.record.analysis_id}.json`; link.click(); URL.revokeObjectURL(link.href);
  }
};
window.AdvancedForensicsModule = AdvancedForensicsModule;
document.addEventListener('DOMContentLoaded', () => AdvancedForensicsModule.init());
