async function loadSettings() {
  try {
    const res = await apiFetch('/api/settings');
    const s = res.settings || {};
    document.getElementById('set-cosine').value = s.cosine_threshold?.value ?? '0.72';
    document.getElementById('set-euclidean').value = s.euclidean_threshold?.value ?? '45.0';
    document.getElementById('set-k').value = s.n_components?.value ?? '15';
    document.getElementById('set-img-size').value = s.image_size?.value ?? '64';
    document.getElementById('set-auto-mark').checked = (s.auto_mark_attendance?.value ?? 'true') === 'true';
  } catch (err) {
    showToast(err.message, 'error');
  }
}

document.addEventListener('DOMContentLoaded', () => {
  loadSettings();

  document.getElementById('settings-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const res = await apiFetch('/api/settings', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          cosine_threshold: document.getElementById('set-cosine').value,
          euclidean_threshold: document.getElementById('set-euclidean').value,
          n_components: document.getElementById('set-k').value,
          image_size: document.getElementById('set-img-size').value,
          auto_mark_attendance: document.getElementById('set-auto-mark').checked ? 'true' : 'false',
        }),
      });
      showToast(res.message, 'success');
    } catch (err) {
      showToast(err.message, 'error');
    }
  });

  document.getElementById('set-rebuild-btn').addEventListener('click', async () => {
    try {
      const res = await apiFetch('/api/model/rebuild', { method: 'POST' });
      showToast(`Model rebuilt: ${res.trained_faces} faces, ${res.n_components} components.`, 'success');
    } catch (err) {
      showToast(err.message, 'error');
    }
  });

  document.getElementById('run-eval-btn').addEventListener('click', async () => {
    const summaryEl = document.getElementById('eval-summary');
    summaryEl.textContent = 'Running evaluation on held-out test set...';
    try {
      const res = await apiFetch('/api/evaluation');
      if (res.error) {
        summaryEl.textContent = res.error;
        return;
      }
      document.getElementById('eval-acc').textContent = `${res.accuracy}%`;
      document.getElementById('eval-f1').textContent = `${res.f1_score}%`;
      document.getElementById('eval-pr').textContent = `${res.precision}% / ${res.recall}%`;
      document.getElementById('eval-far-frr').textContent = `${res.far}% / ${res.frr}%`;
      summaryEl.textContent =
        `Evaluated Samples: ${res.total_evaluated} (Registered Test: ${res.registered_test_samples}, Unknown: ${res.unknown_test_samples})\n` +
        `Confusion Matrix: TP=${res.confusion.TP}, FP=${res.confusion.FP}, TN=${res.confusion.TN}, FN=${res.confusion.FN}\n` +
        `Mean Reconstruction Error: ${res.mean_reconstruction_error}`;
      showToast('Model evaluation completed.', 'success');
    } catch (err) {
      showToast(err.message, 'error');
    }
  });
});
