let recStream = null;

function renderRecognitionResult(res) {
  const badge = document.getElementById('rec-status-badge');
  if (res.annotated_b64) document.getElementById('res-annotated').src = res.annotated_b64;
  if (res.normalized_b64) document.getElementById('res-normalized').src = res.normalized_b64;
  if (res.reconstructed_b64) document.getElementById('res-reconstructed').src = res.reconstructed_b64;

  if (!res.face_detected) {
    badge.className = 'badge badge-red';
    badge.textContent = 'No Face Detected';
    document.getElementById('res-name').textContent = 'No Face';
    document.getElementById('res-id').textContent = '--';
    document.getElementById('res-attendance').textContent = res.message || 'Please retry.';
    showToast(res.message || 'No face detected.', 'error');
    return;
  }

  if (res.recognized) {
    badge.className = 'badge badge-green';
    badge.textContent = 'RECOGNIZED';
    document.getElementById('res-name').innerHTML = `<span class="text-green">${res.student_name}</span>`;
    document.getElementById('res-id').textContent = res.student_id;
  } else {
    badge.className = 'badge badge-red';
    badge.textContent = 'UNKNOWN';
    document.getElementById('res-name').innerHTML = `<span class="text-red">Unknown Person</span>`;
    document.getElementById('res-id').textContent = '--';
  }

  document.getElementById('res-cosine').textContent = res.cosine_similarity ?? '--';
  document.getElementById('res-euclidean').textContent = res.euclidean_distance ?? '--';
  document.getElementById('res-confidence').textContent = res.confidence !== undefined ? `${res.confidence}%` : '--';
  document.getElementById('res-recon-err').textContent = res.reconstruction_error ?? '--';

  if (res.attendance) {
    document.getElementById('res-attendance').innerHTML = res.attendance.recorded
      ? `<span class="text-green">${res.attendance.message}</span>`
      : `<span class="text-amber">${res.attendance.message}</span>`;
  } else {
    document.getElementById('res-attendance').textContent = res.recognized ? 'Auto-mark disabled' : 'Not recorded (Unknown)';
  }

  const tbody = document.getElementById('rec-candidates-body');
  if (res.top_matches && res.top_matches.length > 0) {
    tbody.innerHTML = res.top_matches.map((c, idx) => `
      <tr>
        <td>#${idx + 1}</td>
        <td><code>${c.student_id}</code></td>
        <td>${c.student_name}</td>
        <td>${c.cosine_similarity.toFixed(4)}</td>
        <td>${c.euclidean_distance.toFixed(4)}</td>
      </tr>
    `).join('');
  }
}

document.addEventListener('DOMContentLoaded', () => {
  const video = document.getElementById('rec-video');
  const placeholder = document.getElementById('rec-cam-placeholder');
  const toggleBtn = document.getElementById('rec-cam-toggle');
  const scanBtn = document.getElementById('rec-scan-btn');
  const uploadBtn = document.getElementById('rec-upload-btn');

  toggleBtn.addEventListener('click', async () => {
    if (recStream) {
      stopWebcam(video);
      recStream = null;
      video.style.display = 'none';
      placeholder.style.display = 'block';
      toggleBtn.textContent = 'Start Camera';
    } else {
      try {
        recStream = await startWebcam(video);
        video.style.display = 'block';
        placeholder.style.display = 'none';
        toggleBtn.textContent = 'Stop Camera';
      } catch (err) {
        showToast(err.message, 'error');
      }
    }
  });

  scanBtn.addEventListener('click', async () => {
    if (!recStream) {
      showToast('Please start the camera first.', 'error');
      return;
    }
    const badge = document.getElementById('rec-status-badge');
    badge.className = 'badge badge-cyan';
    badge.textContent = 'Processing...';
    try {
      const frame = captureVideoFrame(video);
      const autoMark = document.getElementById('rec-auto-mark').checked;
      const res = await apiFetch('/api/recognize', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image: frame, auto_mark: autoMark }),
      });
      renderRecognitionResult(res);
    } catch (err) {
      showToast(err.message, 'error');
    }
  });

  uploadBtn.addEventListener('click', async () => {
    const fileInput = document.getElementById('rec-file-input');
    if (!fileInput.files || fileInput.files.length === 0) {
      showToast('Please select an image file first.', 'error');
      return;
    }
    const badge = document.getElementById('rec-status-badge');
    badge.className = 'badge badge-cyan';
    badge.textContent = 'Processing...';
    try {
      const formData = new FormData();
      formData.append('image', fileInput.files[0]);
      formData.append('auto_mark', document.getElementById('rec-auto-mark').checked ? 'true' : 'false');
      const res = await apiFetch('/api/recognize', {
        method: 'POST',
        body: formData,
      });
      renderRecognitionResult(res);
    } catch (err) {
      showToast(err.message, 'error');
    }
  });
});
