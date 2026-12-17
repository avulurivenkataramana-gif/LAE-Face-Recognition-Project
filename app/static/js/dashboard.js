let dashTrendChart = null;
let dashStream = null;

async function loadDashboard() {
  try {
    const data = await apiFetch('/api/dashboard');
    document.getElementById('kpi-total-students').textContent = data.total_students;
    document.getElementById('kpi-face-samples').textContent = `${data.total_face_images} face samples indexed`;
    document.getElementById('kpi-present-today').textContent = data.present_today;
    document.getElementById('kpi-today-date').textContent = `Date: ${data.today}`;
    document.getElementById('kpi-absent-today').textContent = data.absent_today;
    document.getElementById('kpi-overall-pct').textContent = `${data.overall_percentage}%`;

    // Recent logs
    const tbody = document.getElementById('dash-recent-logs');
    if (!data.recent_logs || data.recent_logs.length === 0) {
      tbody.innerHTML = '<tr><td colspan="5" class="text-muted">No attendance records yet.</td></tr>';
    } else {
      tbody.innerHTML = data.recent_logs.map((r) => `
        <tr>
          <td><code>${r.student_id}</code></td>
          <td>${r.student_name}</td>
          <td>${r.date} <span class="text-muted">${r.time}</span></td>
          <td><span class="badge ${r.status === 'Present' ? 'badge-green' : 'badge-red'}">${r.status}</span></td>
          <td>${r.confidence_score ? r.confidence_score + '%' : 'Manual'}</td>
        </tr>
      `).join('');
    }

    // System status
    const sys = data.system_status || {};
    document.getElementById('dash-system-status').innerHTML = `
      <div style="display:flex; justify-content:space-between;">
        <span class="text-muted">Database Engine</span>
        <span>${sys.database || 'SQLite'}</span>
      </div>
      <div style="display:flex; justify-content:space-between;">
        <span class="text-muted">Computer Vision</span>
        <span>${sys.cv_engine || 'OpenCV'}</span>
      </div>
      <div style="display:flex; justify-content:space-between;">
        <span class="text-muted">Mathematical Engine</span>
        <span>${sys.math_engine || 'NumPy/SciPy'}</span>
      </div>
      <div style="display:flex; justify-content:space-between;">
        <span class="text-muted">Eigenfaces Model</span>
        <span class="badge ${sys.model_ready ? 'badge-green' : 'badge-red'}">${sys.model_ready ? `Ready (${sys.eigenfaces_count} components)` : 'Not Trained'}</span>
      </div>
    `;

    // 7-day trend chart
    const labels = data.weekly_trend.map((d) => d.date.slice(5));
    const presentVals = data.weekly_trend.map((d) => d.present);
    const absentVals = data.weekly_trend.map((d) => d.absent);

    const ctx = document.getElementById('dash-trend-chart');
    if (dashTrendChart) dashTrendChart.destroy();
    dashTrendChart = new Chart(ctx, {
      type: 'line',
      data: {
        labels,
        datasets: [
          {
            label: 'Present',
            data: presentVals,
            borderColor: '#10b981',
            backgroundColor: 'rgba(16, 185, 129, 0.15)',
            fill: true,
            tension: 0.35,
          },
          {
            label: 'Absent',
            data: absentVals,
            borderColor: '#ef4444',
            backgroundColor: 'rgba(239, 68, 68, 0.08)',
            fill: true,
            tension: 0.35,
          },
        ],
      },
      options: {
        responsive: true,
        plugins: { legend: { labels: { color: '#f8fafc' } } },
        scales: {
          x: { ticks: { color: '#94a3b8' }, grid: { color: 'rgba(148,163,184,0.08)' } },
          y: { beginAtZero: true, ticks: { color: '#94a3b8', precision: 0 }, grid: { color: 'rgba(148,163,184,0.08)' } },
        },
      },
    });
  } catch (err) {
    showToast(err.message, 'error');
  }
}

document.addEventListener('DOMContentLoaded', () => {
  loadDashboard();

  const video = document.getElementById('dash-video');
  const placeholder = document.getElementById('dash-cam-placeholder');
  const toggleBtn = document.getElementById('dash-cam-toggle');
  const scanBtn = document.getElementById('dash-scan-btn');

  toggleBtn.addEventListener('click', async () => {
    if (dashStream) {
      stopWebcam(video);
      dashStream = null;
      video.style.display = 'none';
      placeholder.style.display = 'block';
      toggleBtn.textContent = 'Start Camera';
    } else {
      try {
        dashStream = await startWebcam(video);
        video.style.display = 'block';
        placeholder.style.display = 'none';
        toggleBtn.textContent = 'Stop Camera';
      } catch (err) {
        showToast(err.message, 'error');
      }
    }
  });

  scanBtn.addEventListener('click', async () => {
    if (!dashStream) {
      showToast('Start the camera first to scan a face.', 'error');
      return;
    }
    const statusEl = document.getElementById('dash-rec-status');
    const scoreEl = document.getElementById('dash-rec-score');
    statusEl.textContent = 'Processing PCA/SVD projection...';
    try {
      const frame = captureVideoFrame(video);
      const res = await apiFetch('/api/recognize', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: frame, auto_mark: true }),
      });
      if (res.recognized) {
        statusEl.innerHTML = `<span class="text-green">Recognized: ${res.student_name} (${res.student_id})</span>`;
        scoreEl.textContent = `Cosine: ${res.cosine_similarity}`;
        showToast(`Attendance marked for ${res.student_name}`, 'success');
        loadDashboard();
      } else {
        statusEl.innerHTML = `<span class="text-red">${res.student_name} — ${res.message || res.reason}</span>`;
        scoreEl.textContent = res.cosine_similarity !== undefined ? `Cosine: ${res.cosine_similarity}` : 'No Face';
      }
    } catch (err) {
      statusEl.textContent = 'Error during recognition';
      showToast(err.message, 'error');
    }
  });
});
