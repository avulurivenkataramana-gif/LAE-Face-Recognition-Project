let anaChart = null;

async function loadStudentAnalytics(studentId) {
  if (!studentId) return;
  try {
    const data = await apiFetch(`/api/analytics/${encodeURIComponent(studentId)}`);
    const s = data.student;
    document.getElementById('ana-id-badge').textContent = s.student_id;
    document.getElementById('ana-name').textContent = s.name;
    document.getElementById('ana-dept').textContent = s.department;
    document.getElementById('ana-year').textContent = `Year ${s.year_of_study}`;
    document.getElementById('ana-email').textContent = s.email;
    if (data.face_preview) {
      document.getElementById('ana-face-img').src = data.face_preview;
    }

    document.getElementById('ana-working').textContent = data.total_working_days;
    document.getElementById('ana-present').textContent = data.days_present;
    document.getElementById('ana-absent').textContent = data.days_absent;
    document.getElementById('ana-pct').textContent = `${data.attendance_percentage}%`;
    document.getElementById('ana-formula').textContent = `Attendance Percentage = ${data.formula_used}`;

    const tbody = document.getElementById('ana-history-body');
    if (data.history.length === 0) {
      tbody.innerHTML = '<tr><td colspan="6" class="text-muted">No attendance records for this student yet.</td></tr>';
    } else {
      tbody.innerHTML = data.history.map((h) => `
        <tr>
          <td>${h.date}</td>
          <td>${h.time}</td>
          <td><span class="badge ${h.status === 'Present' ? 'badge-green' : 'badge-red'}">${h.status}</span></td>
          <td>${h.confidence_score ? h.confidence_score + '%' : '--'}</td>
          <td>${h.method}</td>
          <td>${h.modified_by}</td>
        </tr>
      `).join('');
    }

    if (anaChart) anaChart.destroy();
    anaChart = new Chart(document.getElementById('ana-monthly-chart'), {
      type: 'bar',
      data: {
        labels: data.monthly_graph.map((m) => m.month),
        datasets: [{
          label: 'Days Present',
          data: data.monthly_graph.map((m) => m.present_days),
          backgroundColor: '#10b981',
          borderRadius: 6,
        }],
      },
      options: {
        plugins: { legend: { labels: { color: '#f8fafc' } } },
        scales: {
          x: { ticks: { color: '#94a3b8' } },
          y: { beginAtZero: true, ticks: { color: '#94a3b8', precision: 0 } },
        },
      },
    });
  } catch (err) {
    showToast(err.message, 'error');
  }
}

document.addEventListener('DOMContentLoaded', async () => {
  try {
    const res = await apiFetch('/api/students');
    const sel = document.getElementById('ana-student-select');
    const students = res.students || [];
    sel.innerHTML = students.map(
      (s) => `<option value="${s.student_id}">${s.student_id} — ${s.name}</option>`
    ).join('');
    if (students.length > 0) {
      loadStudentAnalytics(students[0].student_id);
    }
    document.getElementById('ana-load-btn').addEventListener('click', () => {
      loadStudentAnalytics(sel.value);
    });
    sel.addEventListener('change', () => loadStudentAnalytics(sel.value));
  } catch (err) {
    showToast(err.message, 'error');
  }
});
