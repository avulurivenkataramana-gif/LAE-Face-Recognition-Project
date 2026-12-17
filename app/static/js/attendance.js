async function loadAttendanceRecords() {
  const params = new URLSearchParams({
    date: document.getElementById('flt-date').value,
    student_id: document.getElementById('flt-id').value.trim(),
    student_name: document.getElementById('flt-name').value.trim(),
    department: document.getElementById('flt-dept').value,
    status: document.getElementById('flt-status').value,
  });

  try {
    const data = await apiFetch(`/api/attendance?${params.toString()}`);
    const records = data.records || [];
    document.getElementById('att-count-badge').textContent = `${records.length} Records`;
    const tbody = document.getElementById('att-table-body');
    if (records.length === 0) {
      tbody.innerHTML = '<tr><td colspan="9" class="text-muted">No matching attendance records found.</td></tr>';
      return;
    }
    tbody.innerHTML = records.map((r) => `
      <tr>
        <td><code>${r.student_id}</code></td>
        <td>${r.student_name}</td>
        <td>${r.department}</td>
        <td>${r.date}</td>
        <td>${r.time}</td>
        <td><span class="badge ${r.status === 'Present' ? 'badge-green' : 'badge-red'}">${r.status}</span></td>
        <td>${r.confidence_score ? r.confidence_score + '%' : '--'}</td>
        <td>${r.method}</td>
        <td>${r.modified_by}</td>
      </tr>
    `).join('');
  } catch (err) {
    showToast(err.message, 'error');
  }
}

async function loadStudentDropdown() {
  try {
    const data = await apiFetch('/api/students');
    const sel = document.getElementById('man-student-id');
    sel.innerHTML = (data.students || []).map(
      (s) => `<option value="${s.student_id}">${s.student_id} — ${s.name}</option>`
    ).join('');
  } catch (err) {
    // ignore
  }
}

document.addEventListener('DOMContentLoaded', () => {
  document.getElementById('man-date').value = new Date().toISOString().slice(0, 10);
  loadAttendanceRecords();
  loadStudentDropdown();

  document.getElementById('att-filter-btn').addEventListener('click', loadAttendanceRecords);
  document.getElementById('att-reset-btn').addEventListener('click', () => {
    document.getElementById('flt-date').value = '';
    document.getElementById('flt-id').value = '';
    document.getElementById('flt-name').value = '';
    document.getElementById('flt-dept').value = '';
    document.getElementById('flt-status').value = '';
    loadAttendanceRecords();
  });

  document.getElementById('manual-att-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    try {
      const res = await apiFetch('/api/attendance/manual', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          student_id: document.getElementById('man-student-id').value,
          date: document.getElementById('man-date').value,
          status: document.getElementById('man-status').value,
        }),
      });
      showToast(`Updated ${res.student_name} (${res.date}) -> ${res.status}`, 'success');
      loadAttendanceRecords();
    } catch (err) {
      showToast(err.message, 'error');
    }
  });
});
