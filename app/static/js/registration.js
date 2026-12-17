let capturedBase64Images = [];
let regStream = null;

function renderPreviews() {
  const container = document.getElementById('reg-previews');
  container.innerHTML = '';
  capturedBase64Images.forEach((src, idx) => {
    const div = document.createElement('div');
    div.className = 'thumb-item';
    div.innerHTML = `<img src="${src}" alt="Sample ${idx + 1}" />`;
    container.appendChild(div);
  });
}

async function loadStudentsTable() {
  try {
    const data = await apiFetch('/api/students');
    const students = data.students || [];
    document.getElementById('reg-count-badge').textContent = `${students.length} Students`;
    const tbody = document.getElementById('reg-students-table');
    if (students.length === 0) {
      tbody.innerHTML = '<tr><td colspan="8" class="text-muted">No students registered yet.</td></tr>';
      return;
    }
    tbody.innerHTML = students.map((s) => `
      <tr>
        <td>
          ${s.preview_path ? `<img src="${s.preview_path}" style="width:40px;height:40px;border-radius:8px;object-fit:cover;border:1px solid #00e5ff;" />` : '--'}
        </td>
        <td><code>${s.student_id}</code></td>
        <td>${s.name}</td>
        <td>${s.department}</td>
        <td>Year ${s.year_of_study}</td>
        <td>${s.email}</td>
        <td><span class="badge badge-cyan">${s.face_count}</span></td>
        <td style="display:flex; gap:6px;">
          <button class="btn btn-secondary btn-sm" onclick='openEditModal(${JSON.stringify(s)})'>Edit</button>
          <button class="btn btn-danger btn-sm" onclick="deleteStudent('${s.student_id}')">Delete</button>
        </td>
      </tr>
    `).join('');
  } catch (err) {
    showToast(err.message, 'error');
  }
}

function openEditModal(student) {
  document.getElementById('edit-id').value = student.student_id;
  document.getElementById('edit-name').value = student.name;
  document.getElementById('edit-dept').value = student.department;
  document.getElementById('edit-year').value = student.year_of_study;
  document.getElementById('edit-email').value = student.email;
  document.getElementById('edit-student-modal').classList.add('open');
}

function closeEditModal() {
  document.getElementById('edit-student-modal').classList.remove('open');
}

async function deleteStudent(studentId) {
  if (!confirm(`Delete student ${studentId} and all face/attendance records?`)) return;
  try {
    const res = await apiFetch(`/api/students/${encodeURIComponent(studentId)}`, { method: 'DELETE' });
    showToast(res.message, 'success');
    loadStudentsTable();
  } catch (err) {
    showToast(err.message, 'error');
  }
}

document.addEventListener('DOMContentLoaded', () => {
  loadStudentsTable();

  const fileInput = document.getElementById('reg-files');
  fileInput.addEventListener('change', () => {
    Array.from(fileInput.files).forEach((file) => {
      const reader = new FileReader();
      reader.onload = (e) => {
        capturedBase64Images.push(e.target.result);
        renderPreviews();
      };
      reader.readAsDataURL(file);
    });
  });

  const video = document.getElementById('reg-video');
  const placeholder = document.getElementById('reg-cam-placeholder');
  const camToggle = document.getElementById('reg-cam-toggle');
  const captureBtn = document.getElementById('reg-capture-btn');

  camToggle.addEventListener('click', async () => {
    if (regStream) {
      stopWebcam(video);
      regStream = null;
      video.style.display = 'none';
      placeholder.style.display = 'block';
      camToggle.textContent = 'Start Camera';
    } else {
      try {
        regStream = await startWebcam(video);
        video.style.display = 'block';
        placeholder.style.display = 'none';
        camToggle.textContent = 'Stop Camera';
      } catch (err) {
        showToast(err.message, 'error');
      }
    }
  });

  captureBtn.addEventListener('click', () => {
    if (!regStream) {
      showToast('Start webcam before capturing.', 'error');
      return;
    }
    capturedBase64Images.push(captureVideoFrame(video));
    renderPreviews();
    showToast(`Captured face sample #${capturedBase64Images.length}`, 'success');
  });

  document.getElementById('reg-clear-btn').addEventListener('click', () => {
    capturedBase64Images = [];
    fileInput.value = '';
    renderPreviews();
  });

  document.getElementById('register-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    const btn = document.getElementById('reg-submit-btn');
    btn.disabled = true;
    btn.innerHTML = '<span class="spinner"></span> Processing...';
    try {
      const payload = {
        student_id: document.getElementById('reg-id').value.trim(),
        name: document.getElementById('reg-name').value.trim(),
        department: document.getElementById('reg-dept').value,
        year_of_study: parseInt(document.getElementById('reg-year').value, 10),
        email: document.getElementById('reg-email').value.trim(),
        consent_given: document.getElementById('reg-consent').checked,
        images: capturedBase64Images,
      };
      const res = await apiFetch('/api/students', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      showToast(res.message, 'success');
      document.getElementById('register-form').reset();
      capturedBase64Images = [];
      renderPreviews();
      loadStudentsTable();
    } catch (err) {
      showToast(err.message, 'error');
    } finally {
      btn.disabled = false;
      btn.textContent = 'Save & Train Eigenfaces';
    }
  });

  document.getElementById('edit-student-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    const id = document.getElementById('edit-id').value;
    try {
      const res = await apiFetch(`/api/students/${encodeURIComponent(id)}`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          name: document.getElementById('edit-name').value.trim(),
          department: document.getElementById('edit-dept').value.trim(),
          year_of_study: parseInt(document.getElementById('edit-year').value, 10),
          email: document.getElementById('edit-email').value.trim(),
        }),
      });
      showToast(res.message, 'success');
      closeEditModal();
      loadStudentsTable();
    } catch (err) {
      showToast(err.message, 'error');
    }
  });
});
