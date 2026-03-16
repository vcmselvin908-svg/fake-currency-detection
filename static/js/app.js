/* ═══════════════════════════════════════════════════════════════════════════
   app.js — Fake Currency Detector Frontend
   Handles: Tab switching · Upload · Drag-drop · Camera Snapshot · Live Webcam
   ═══════════════════════════════════════════════════════════════════════════ */

'use strict';

// ── Tab switching ─────────────────────────────────────────────────────────────
document.querySelectorAll('.tab-btn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
    document.querySelectorAll('.tab-content').forEach(c => {
      c.classList.remove('active');
      c.classList.add('hidden');
    });
    btn.classList.add('active');
    const tab = document.getElementById('tab-' + btn.dataset.tab);
    tab.classList.remove('hidden');
    tab.classList.add('active');
  });
});


/* ═══════════════════════════════════════════════════════════════════════════
   TAB 1 — Upload & Analyse
   ═══════════════════════════════════════════════════════════════════════════ */

const dropZone   = document.getElementById('dropZone');
const fileInput  = document.getElementById('fileInput');
const previewImg = document.getElementById('previewImg');
const analyseBtn = document.getElementById('analyseBtn');
const resultCard = document.getElementById('resultCard');
const resultBox  = document.getElementById('resultBox');
const breakdownCard = document.getElementById('breakdownCard');
const breakdownGrid = document.getElementById('breakdownGrid');

let selectedFile = null;

// Click to open file picker
dropZone.addEventListener('click', () => fileInput.click());

// File picker change
fileInput.addEventListener('change', () => {
  if (fileInput.files[0]) setFile(fileInput.files[0]);
});

// Drag events
dropZone.addEventListener('dragover', e => {
  e.preventDefault();
  dropZone.classList.add('dragover');
});
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
dropZone.addEventListener('drop', e => {
  e.preventDefault();
  dropZone.classList.remove('dragover');
  if (e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]);
});

function setFile(file) {
  selectedFile = file;
  const url = URL.createObjectURL(file);
  previewImg.src = url;
  previewImg.classList.remove('hidden');
  analyseBtn.disabled = false;
  resultBox.innerHTML = `
    <div class="placeholder-icon">🧠</div>
    <p>Click <strong>Analyse Note</strong></p>`;
  breakdownCard.style.display = 'none';
}

analyseBtn.addEventListener('click', async () => {
  if (!selectedFile) return;
  showSpinner(resultBox);
  analyseBtn.disabled = true;

  const form = new FormData();
  form.append('image', selectedFile);

  try {
    const res  = await fetch('/predict', { method: 'POST', body: form });
    const data = await res.json();
    if (data.success) {
      renderResult(resultBox, data);
      renderBreakdown(selectedFile);
    } else {
      showError(resultBox, data.error);
    }
  } catch (err) {
    showError(resultBox, 'Network error: ' + err.message);
  } finally {
    analyseBtn.disabled = false;
  }
});


/* ═══════════════════════════════════════════════════════════════════════════
   TAB 2 — Camera Snapshot
   ═══════════════════════════════════════════════════════════════════════════ */

const snapVideo   = document.getElementById('snapVideo');
const snapCanvas  = document.getElementById('snapCanvas');
const snapPreview = document.getElementById('snapPreview');
const startSnapBtn = document.getElementById('startSnapCam');
const captureBtn  = document.getElementById('captureBtn');
const snapResultBox = document.getElementById('snapResultBox');

let snapStream = null;

startSnapBtn.addEventListener('click', async () => {
  try {
    snapStream = await navigator.mediaDevices.getUserMedia({ video: true });
    snapVideo.srcObject = snapStream;
    captureBtn.disabled = false;
    startSnapBtn.textContent = '✅ Camera On';
  } catch (err) {
    alert('Camera access denied: ' + err.message);
  }
});

captureBtn.addEventListener('click', async () => {
  if (!snapStream) return;

  // Draw frame to canvas
  snapCanvas.width  = snapVideo.videoWidth;
  snapCanvas.height = snapVideo.videoHeight;
  snapCanvas.getContext('2d').drawImage(snapVideo, 0, 0);

  const dataUrl = snapCanvas.toDataURL('image/jpeg', 0.9);
  snapPreview.src = dataUrl;
  snapPreview.classList.remove('hidden');

  showSpinner(snapResultBox);
  captureBtn.disabled = true;

  try {
    const res  = await fetch('/predict-camera', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ image: dataUrl })
    });
    const data = await res.json();
    if (data.success) {
      renderResult(snapResultBox, data);
    } else {
      showError(snapResultBox, data.error);
    }
  } catch (err) {
    showError(snapResultBox, 'Network error: ' + err.message);
  } finally {
    captureBtn.disabled = false;
  }
});


/* ═══════════════════════════════════════════════════════════════════════════
   TAB 3 — Live Webcam (OpenCV MJPEG stream)
   ═══════════════════════════════════════════════════════════════════════════ */

const startLiveBtn    = document.getElementById('startLiveBtn');
const stopLiveBtn     = document.getElementById('stopLiveBtn');
const camIndexSelect  = document.getElementById('camIndexSelect');
const livePlaceholder = document.getElementById('livePlaceholder');
const liveImg         = document.getElementById('liveImg');
const liveBadge       = document.getElementById('liveBadge');
const liveStatus      = document.getElementById('liveStatus');
const liveResultBox   = document.getElementById('liveResultBox');

let livePolling = null;

startLiveBtn.addEventListener('click', async () => {
  const camIndex = camIndexSelect.value;

  try {
    const res = await fetch('/start-camera', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ cam_index: parseInt(camIndex) })
    });
    const data = await res.json();

    if (data.status === 'started' || data.status === 'already_running') {
      // Show feed
      livePlaceholder.classList.add('hidden');
      liveImg.src = '/video-feed?' + Date.now();
      liveImg.classList.remove('hidden');
      liveBadge.classList.remove('hidden');

      startLiveBtn.disabled = true;
      stopLiveBtn.disabled  = false;
      liveStatus.textContent = '📷 Camera running · CNN analyses every 1.5s';

      // Poll for results
      livePolling = setInterval(pollLiveResult, 1500);
    }
  } catch (err) {
    alert('Could not start camera: ' + err.message);
  }
});

stopLiveBtn.addEventListener('click', async () => {
  clearInterval(livePolling);
  livePolling = null;

  await fetch('/stop-camera', { method: 'POST' });

  liveImg.classList.add('hidden');
  liveImg.src = '';
  livePlaceholder.classList.remove('hidden');
  liveBadge.classList.add('hidden');
  liveStatus.textContent = '⏹️ Camera stopped.';

  startLiveBtn.disabled = false;
  stopLiveBtn.disabled  = true;

  liveResultBox.innerHTML = `
    <div class="placeholder-icon">🎥</div>
    <p>Start camera to see live results</p>`;
});

async function pollLiveResult() {
  try {
    const res  = await fetch('/camera-result');
    const data = await res.json();
    if (data.success) renderResult(liveResultBox, data);
  } catch (err) { /* silent */ }
}


/* ═══════════════════════════════════════════════════════════════════════════
   Shared helpers
   ═══════════════════════════════════════════════════════════════════════════ */

function renderResult(container, data) {
  const isReal  = data.label === 'REAL';
  const cls     = isReal ? 'result-real' : 'result-fake';
  const icon    = isReal ? '✅' : '❌';
  const name    = isReal ? 'GENUINE NOTE' : 'COUNTERFEIT NOTE';
  const barClr  = isReal ? '#22c55e' : '#ef4444';
  const conf    = data.confidence;

  container.innerHTML = `
    <div class="${cls}">
      <div class="result-label">${icon} ${name}</div>
      <div class="result-conf">Confidence: <strong>${conf.toFixed(1)}%</strong></div>
    </div>

    <div class="conf-bar-wrap">
      <div class="conf-bar" style="width:${conf}%;background:${barClr};">
        ${conf.toFixed(1)}%
      </div>
    </div>

    <hr class="divider" />

    <div class="metrics-grid">
      <div class="metric">
        <div class="metric-val">${data.watermark_score}%</div>
        <div class="metric-name">💧 Watermark</div>
      </div>
      <div class="metric">
        <div class="metric-val">${data.edge_density}%</div>
        <div class="metric-name">📐 Edge Density</div>
      </div>
      <div class="metric">
        <div class="metric-val">${data.raw_score}</div>
        <div class="metric-name">🎯 Raw Score</div>
      </div>
      <div class="metric">
        <div class="metric-val">${data.avg_color.R}</div>
        <div class="metric-name">🔴 Avg Red</div>
      </div>
      <div class="metric">
        <div class="metric-val">${data.avg_color.G}</div>
        <div class="metric-name">🟢 Avg Green</div>
      </div>
      <div class="metric">
        <div class="metric-val">${data.avg_color.B}</div>
        <div class="metric-name">🔵 Avg Blue</div>
      </div>
    </div>
  `;
}

function renderBreakdown(file) {
  const url = URL.createObjectURL(file);
  breakdownGrid.innerHTML = '';
  const panels = ['Original', 'Grayscale', 'Edge Map', 'Watermark Zone'];
  panels.forEach((label, i) => {
    const div = document.createElement('div');
    div.className = 'breakdown-item';
    if (i === 0) {
      div.innerHTML = `<img src="${url}" alt="${label}" /><p>${label}</p>`;
    } else {
      // For processed views, apply CSS filter as visual approximation
      const filters = ['', 'grayscale(1)', 'contrast(10) grayscale(1)', 'brightness(1.4) contrast(2) grayscale(1)'];
      div.innerHTML = `
        <img src="${url}" alt="${label}" style="filter:${filters[i]}" />
        <p>${label}</p>`;
    }
    breakdownGrid.appendChild(div);
  });
  breakdownCard.style.display = 'block';
}

function showSpinner(container) {
  container.innerHTML = '<div class="spinner"></div><p style="text-align:center;color:var(--text-muted);">Analysing with CNN...</p>';
}

function showError(container, msg) {
  container.innerHTML = `
    <div style="text-align:center;color:var(--red);padding:1.5rem;">
      <div style="font-size:2.5rem;">⚠️</div>
      <p style="margin-top:0.5rem;font-weight:600;">Error</p>
      <p style="font-size:0.85rem;opacity:0.8;margin-top:0.3rem;">${msg}</p>
      <p style="font-size:0.8rem;margin-top:0.5rem;color:var(--text-muted);">
        Make sure the model is trained:<br><code>python -m src.train_model</code>
      </p>
    </div>`;
}
