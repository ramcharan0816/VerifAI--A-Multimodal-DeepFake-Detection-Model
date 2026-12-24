// ==========================================================================
// VERIFAI - MODEL INTELLIGENCE DASHBOARD MODULE
// ==========================================================================

const ModelInfoModule = {
  modelData: null,

  init() {
    this.loadModelInfo();
  },

  async loadModelInfo() {
    try {
      const res = await apiFetch(apiUrl('/api/model/info'));
      if (res.ok) {
        this.modelData = await res.json();
        this.renderMetrics();
        this.renderConfusionMatrix();
        this.renderTrainingCharts();
        this.renderDatasetDistribution();
        this.renderLayerTable();
      }
    } catch (e) {
      console.error('Error fetching model info:', e);
    }
  },

  renderMetrics() {
    if (!this.modelData) return;
    const m = this.modelData.metrics || {};

    const accEl = document.getElementById('modelMetricAccuracy');
    const precEl = document.getElementById('modelMetricPrecision');
    const recEl = document.getElementById('modelMetricRecall');
    const f1El = document.getElementById('modelMetricF1');
    const aucEl = document.getElementById('modelMetricAuc');
    const latEl = document.getElementById('modelMetricLatency');

    if (accEl) accEl.textContent = m.accuracy == null ? '—' : `${(m.accuracy * 100).toFixed(2)}%`;
    if (precEl) precEl.textContent = m.precision == null ? '—' : `${(m.precision * 100).toFixed(2)}%`;
    if (recEl) recEl.textContent = m.recall == null ? '—' : `${(m.recall * 100).toFixed(2)}%`;
    if (f1El) f1El.textContent = m.f1_score == null ? '—' : `${(m.f1_score * 100).toFixed(2)}%`;
    if (aucEl) aucEl.textContent = m.auc_roc == null ? '—' : m.auc_roc.toFixed(4);
    if (latEl) latEl.textContent = m.inference_latency_ms == null ? '—' : `${m.inference_latency_ms} ms`;
    const scope = document.getElementById('modelEvaluationScope');
    if (scope) scope.textContent = `${m.evaluation_scope || 'No evaluation data'} · ${m.evaluation_samples || 0} held-out samples`;
    const count = document.getElementById('modelConfusionCount');
    if (count && this.modelData.confusion_matrix) count.textContent = `Held-out confusion matrix (N = ${this.modelData.confusion_matrix.total_samples})`;
  },

  renderConfusionMatrix() {
    const cm = this.modelData?.confusion_matrix;
    const container = document.getElementById('modelConfusionMatrixContainer');
    if (!cm || !container) return;

    container.innerHTML = `
      <div style="font-weight: 700; color: var(--color-champagne); font-size: 0.75rem; text-transform: uppercase;">Actual \\ Predicted</div>
      <div style="font-weight: 700; color: var(--color-mint); font-size: 0.8rem;">PREDICTED REAL</div>
      <div style="font-weight: 700; color: var(--color-fake); font-size: 0.8rem;">PREDICTED FAKE</div>

      <div style="font-weight: 700; color: var(--color-mint); font-size: 0.8rem; display: flex; align-items: center; justify-content: center;">
        ACTUAL REAL
      </div>
      <div class="cm-cell hit">
        <span class="cm-val" style="color: #38e2a6;">${cm.true_real?.toLocaleString()}</span>
        <span class="cm-label">True Real</span>
      </div>
      <div class="cm-cell miss">
        <span class="cm-val" style="color: #ff8088;">${cm.false_fake?.toLocaleString()}</span>
        <span class="cm-label">False Fake</span>
      </div>

      <div style="font-weight: 700; color: var(--color-fake); font-size: 0.8rem; display: flex; align-items: center; justify-content: center;">
        ACTUAL FAKE
      </div>
      <div class="cm-cell miss">
        <span class="cm-val" style="color: #ff8088;">${cm.false_real?.toLocaleString()}</span>
        <span class="cm-label">False Real</span>
      </div>
      <div class="cm-cell hit">
        <span class="cm-val" style="color: #38e2a6;">${cm.true_fake?.toLocaleString()}</span>
        <span class="cm-label">True Fake</span>
      </div>
    `;
  },

  renderTrainingCharts() {
    const history = this.modelData?.training_history || [];
    const container = document.getElementById('modelTrainingChartsContainer');
    if (!container) return;
    if (history.length === 0) {
      const mods = this.modelData?.modalities;
      if (!mods) return;
      const cards = ['image', 'audio', 'video'].map(key => {
        const mod = mods[key];
        if (!mod) return '';
        const m = mod.metrics || {};
        const acc = m.accuracy == null ? '—' : `${(m.accuracy * 100).toFixed(1)}%`;
        const auc = m.auc_roc == null ? '—' : m.auc_roc.toFixed(4);
        const f1 = m.f1_score == null ? '—' : `${(m.f1_score * 100).toFixed(1)}%`;
        const lat = m.inference_latency_ms == null ? '—' : `${m.inference_latency_ms} ms`;
        return `
          <div class="card">
            <div class="card-header" style="margin-bottom: 0.75rem;">
              <h4 class="card-title" style="font-size: 0.95rem; color: var(--color-champagne); text-transform: uppercase;">${key} Engine</h4>
              <span class="badge ${mod.loaded ? 'badge-real' : 'badge-champagne'}">${mod.loaded ? 'Active' : 'Fallback'}</span>
            </div>
            <div style="font-size: 0.84rem; font-weight: 600; color: var(--color-ivory); margin-bottom: 0.5rem;">${App.escapeHtml(mod.architecture)}</div>
            <div style="font-size: 0.78rem; color: var(--color-muted-text); display: grid; grid-template-columns: 1fr 1fr; gap: 0.35rem;">
              <span>Accuracy: <strong class="text-mint">${acc}</strong></span>
              <span>F1-Score: <strong class="text-mint">${f1}</strong></span>
              <span>ROC-AUC: <strong class="text-champagne">${auc}</strong></span>
              <span>Latency: <strong class="text-ivory">${lat}</strong></span>
            </div>
          </div>
        `;
      }).join('');
      container.innerHTML = `<div class="grid-3">${cards}</div>`;
      return;
    }

    // Build SVG Loss and Accuracy curves
    const width = 500;
    const height = 220;
    const pad = 40;

    const maxLoss = 0.7;
    const epochs = history.map(h => h.epoch);
    const maxEp = Math.max(...epochs);

    const getX = (ep) => pad + ((ep - 1) / (maxEp - 1)) * (width - pad * 2);
    const getYLoss = (l) => height - pad - (l / maxLoss) * (height - pad * 2);
    const getYAcc = (a) => height - pad - (a / 1.0) * (height - pad * 2);

    let trainLossPts = history.map(h => `${getX(h.epoch)},${getYLoss(h.train_loss)}`).join(' ');
    let valLossPts = history.map(h => `${getX(h.epoch)},${getYLoss(h.val_loss)}`).join(' ');

    let trainAccPts = history.map(h => `${getX(h.epoch)},${getYAcc(h.train_acc)}`).join(' ');
    let valAccPts = history.map(h => `${getX(h.epoch)},${getYAcc(h.val_acc)}`).join(' ');

    container.innerHTML = `
      <div class="grid-2">
        <div class="card">
          <div class="card-header">
            <h4 class="card-title" style="font-size: 0.95rem; color: var(--color-champagne);">Training & Validation Loss</h4>
            <div style="display: flex; gap: 0.85rem; font-size: 0.75rem;">
              <span style="color: var(--color-mint);">● Train</span>
              <span style="color: var(--color-champagne);">● Val</span>
            </div>
          </div>
          <svg viewBox="0 0 ${width} ${height}" style="width: 100%; height: auto; overflow: visible;">
            <!-- Grid lines -->
            <line x1="${pad}" y1="${height - pad}" x2="${width - pad}" y2="${height - pad}" stroke="#315344" stroke-width="1" />
            <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${height - pad}" stroke="#315344" stroke-width="1" />
            <line x1="${pad}" y1="${getYLoss(0.35)}" x2="${width - pad}" y2="${getYLoss(0.35)}" stroke="rgba(49, 83, 68, 0.4)" stroke-dasharray="4" />
            
            <!-- Curves -->
            <polyline fill="none" stroke="#65C9A5" stroke-width="2.5" points="${trainLossPts}" />
            <polyline fill="none" stroke="#D8C39A" stroke-width="2" stroke-dasharray="5 3" points="${valLossPts}" />
            
            <text x="${width/2}" y="${height - 10}" fill="#A8BDB1" font-size="11" text-anchor="middle">Epoch (1 to 25)</text>
            <text x="${pad - 10}" y="${height - pad}" fill="#A8BDB1" font-size="10" text-anchor="end">0.0</text>
            <text x="${pad - 10}" y="${pad}" fill="#A8BDB1" font-size="10" text-anchor="end">${maxLoss}</text>
          </svg>
        </div>

        <div class="card">
          <div class="card-header">
            <h4 class="card-title" style="font-size: 0.95rem; color: var(--color-champagne);">Accuracy Trajectory</h4>
            <div style="display: flex; gap: 0.85rem; font-size: 0.75rem;">
              <span style="color: var(--color-mint);">● Train Acc</span>
              <span style="color: var(--color-real);">● Val Acc</span>
            </div>
          </div>
          <svg viewBox="0 0 ${width} ${height}" style="width: 100%; height: auto; overflow: visible;">
            <!-- Grid lines -->
            <line x1="${pad}" y1="${height - pad}" x2="${width - pad}" y2="${height - pad}" stroke="#315344" stroke-width="1" />
            <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${height - pad}" stroke="#315344" stroke-width="1" />
            <line x1="${pad}" y1="${getYAcc(0.8)}" x2="${width - pad}" y2="${getYAcc(0.8)}" stroke="rgba(49, 83, 68, 0.4)" stroke-dasharray="4" />

            <!-- Curves -->
            <polyline fill="none" stroke="#65C9A5" stroke-width="2.5" points="${trainAccPts}" />
            <polyline fill="none" stroke="#22A879" stroke-width="2" points="${valAccPts}" />

            <text x="${width/2}" y="${height - 10}" fill="#A8BDB1" font-size="11" text-anchor="middle">Epoch (1 to 25)</text>
            <text x="${pad - 10}" y="${height - pad}" fill="#A8BDB1" font-size="10" text-anchor="end">0%</text>
            <text x="${pad - 10}" y="${pad}" fill="#A8BDB1" font-size="10" text-anchor="end">100%</text>
          </svg>
        </div>
      </div>
    `;
  },

  renderDatasetDistribution() {
    const dist = this.modelData?.dataset_distribution || [];
    const container = document.getElementById('modelDatasetContainer');
    if (!container) return;

    container.innerHTML = dist.map(d => `
      <div class="card" style="padding: 1.15rem;">
        <div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.5rem;">
          <h4 style="font-size: 0.92rem; color: var(--color-ivory);">${d.name}</h4>
          <span class="badge badge-emerald">${d.percentage}%</span>
        </div>
        <div style="font-size: 0.78rem; color: var(--color-muted-text); margin-bottom: 0.5rem;">
          ${d.samples.toLocaleString()} demo images
        </div>
        <div style="font-size: 0.75rem; color: var(--color-champagne);">
          ${d.types}
        </div>
      </div>
    `).join('');
  },

  renderLayerTable() {
    const layers = this.modelData?.layer_summary || [];
    const tbody = document.getElementById('modelLayerTableBody');
    if (!tbody) return;

    tbody.innerHTML = layers.map(l => `
      <tr>
        <td style="font-family: var(--font-mono); color: var(--color-mint); font-size: 0.82rem;">${l.layer}</td>
        <td>${l.type}</td>
        <td style="font-family: var(--font-mono); font-size: 0.82rem; color: var(--color-soft-mint);">${l.output_shape}</td>
      </tr>
    `).join('');
  }
};

window.ModelInfoModule = ModelInfoModule;

document.addEventListener('DOMContentLoaded', () => {
  ModelInfoModule.init();
});
