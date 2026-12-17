/* Shared UI helpers, API wrapper, Toast notifications, Webcam & Admin Auth */

function showToast(message, type = 'info') {
  const container = document.getElementById('toast-container');
  if (!container) return;
  const el = document.createElement('div');
  el.className = `toast ${type}`;
  el.textContent = message;
  container.appendChild(el);
  setTimeout(() => {
    el.style.opacity = '0';
    setTimeout(() => el.remove(), 300);
  }, 4000);
}

async function apiFetch(url, options = {}) {
  let resp;
  try {
    resp = await fetch(url, options);
  } catch (networkErr) {
    throw new Error('Cannot connect to server (http://127.0.0.1:5000). Check that "python run.py" is running in your terminal.');
  }
  const contentType = resp.headers.get('content-type') || '';
  let data = null;
  if (contentType.includes('application/json')) {
    data = await resp.json();
  } else {
    data = await resp.text();
  }
  if (!resp.ok) {
    const errMsg = (data && data.error) ? data.error : `Request failed (${resp.status})`;
    if (resp.status === 401) {
      openAuthModal();
    }
    throw new Error(errMsg);
  }
  return data;
}

async function startWebcam(videoEl) {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    throw new Error('Webcam API (getUserMedia) is unavailable in this browser context.');
  }
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
    audio: false,
  });
  videoEl.srcObject = stream;
  await videoEl.play();
  return stream;
}

function stopWebcam(videoEl) {
  if (videoEl && videoEl.srcObject) {
    videoEl.srcObject.getTracks().forEach((t) => t.stop());
    videoEl.srcObject = null;
  }
}

function captureVideoFrame(videoEl) {
  const canvas = document.createElement('canvas');
  canvas.width = videoEl.videoWidth || 640;
  canvas.height = videoEl.videoHeight || 480;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(videoEl, 0, 0, canvas.width, canvas.height);
  return canvas.toDataURL('image/jpeg', 0.92);
}

/* Admin Authentication Modal */
function openAuthModal() {
  const m = document.getElementById('auth-modal');
  if (m) m.classList.add('open');
}

function closeAuthModal() {
  const m = document.getElementById('auth-modal');
  if (m) m.classList.remove('open');
}

async function refreshAuthBadge() {
  try {
    const res = await apiFetch('/api/auth/status');
    const btn = document.getElementById('auth-status-btn');
    if (!btn) return;
    if (res.authenticated && res.user) {
      btn.textContent = `Admin: ${res.user.username} (Logout)`;
      btn.dataset.loggedIn = 'true';
    } else {
      btn.textContent = 'Admin Login';
      btn.dataset.loggedIn = 'false';
    }
  } catch (e) {
    // ignore
  }
}

document.addEventListener('DOMContentLoaded', () => {
  refreshAuthBadge();

  const authBtn = document.getElementById('auth-status-btn');
  if (authBtn) {
    authBtn.addEventListener('click', async () => {
      if (authBtn.dataset.loggedIn === 'true') {
        await apiFetch('/api/auth/logout', { method: 'POST' });
        showToast('Logged out of administrator session.', 'info');
        refreshAuthBadge();
      } else {
        openAuthModal();
      }
    });
  }

  const authForm = document.getElementById('admin-login-form');
  if (authForm) {
    authForm.addEventListener('submit', async (e) => {
      e.preventDefault();
      const username = document.getElementById('auth-username').value.trim();
      const password = document.getElementById('auth-password').value;
      try {
        await apiFetch('/api/auth/login', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ username, password }),
        });
        showToast('Administrator authenticated.', 'success');
        closeAuthModal();
        refreshAuthBadge();
      } catch (err) {
        showToast(err.message, 'error');
      }
    });
  }

  const menuBtn = document.getElementById('mobile-menu-btn');
  const sidebar = document.getElementById('sidebar');
  if (menuBtn && sidebar) {
    menuBtn.addEventListener('click', () => sidebar.classList.toggle('open'));
  }
});
