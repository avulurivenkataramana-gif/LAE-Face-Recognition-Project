let pieChart = null;
let barChart = null;
let lineChart = null;

async function loadReports(period = 'daily') {
  try {
    const data = await apiFetch(`/api/reports?period=${period}`);
    document.getElementById('rep-working-days').textContent = data.working_days;
    document.getElementById('rep-total-present').textContent = data.total_present;
    document.getElementById('rep-total-absent').textContent = data.total_absent;
    document.getElementById('rep-total-students').textContent = data.total_students;

    // Pie chart
    if (pieChart) pieChart.destroy();
    pieChart = new Chart(document.getElementById('rep-pie-chart'), {
      type: 'pie',
      data: {
        labels: ['Present', 'Absent'],
        datasets: [{
          data: [data.total_present, data.total_absent],
          backgroundColor: ['#10b981', '#ef4444'],
          borderColor: '#060d1f',
        }],
      },
      options: { plugins: { legend: { labels: { color: '#f8fafc' } } } },
    });

    // Bar chart (Department)
    if (barChart) barChart.destroy();
    barChart = new Chart(document.getElementById('rep-bar-chart'), {
      type: 'bar',
      data: {
        labels: data.department_stats.map((d) => d.department),
        datasets: [{
          label: 'Attendance %',
          data: data.department_stats.map((d) => d.attendance_percentage),
          backgroundColor: '#00e5ff',
          borderRadius: 6,
        }],
      },
      options: {
        plugins: { legend: { labels: { color: '#f8fafc' } } },
        scales: {
          x: { ticks: { color: '#94a3b8' } },
          y: { beginAtZero: true, max: 100, ticks: { color: '#94a3b8' } },
        },
      },
    });

    // Line chart (Trend)
    if (lineChart) lineChart.destroy();
    lineChart = new Chart(document.getElementById('rep-line-chart'), {
      type: 'line',
      data: {
        labels: data.trend.map((t) => t.date.slice(5)),
        datasets: [{
          label: 'Present',
          data: data.trend.map((t) => t.present),
          borderColor: '#38bdf8',
          backgroundColor: 'rgba(56, 189, 248, 0.15)',
          fill: true,
          tension: 0.3,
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

    // Table
    const tbody = document.getElementById('rep-individual-body');
    if (data.individual_stats.length === 0) {
      tbody.innerHTML = '<tr><td colspan="7" class="text-muted">No students registered.</td></tr>';
    } else {
      tbody.innerHTML = data.individual_stats.map((s) => `
        <tr>
          <td><code>${s.student_id}</code></td>
          <td>${s.name}</td>
          <td>${s.department}</td>
          <td class="text-green">${s.days_present}</td>
          <td class="text-red">${s.days_absent}</td>
          <td>${s.working_days}</td>
          <td><strong>${s.attendance_percentage}%</strong></td>
        </tr>
      `).join('');
    }
  } catch (err) {
    showToast(err.message, 'error');
  }
}

document.addEventListener('DOMContentLoaded', () => {
  loadReports('daily');
  document.querySelectorAll('.period-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.period-btn').forEach((b) => {
        b.className = 'btn btn-secondary btn-sm period-btn';
      });
      btn.className = 'btn btn-primary btn-sm period-btn';
      loadReports(btn.dataset.period);
    });
  });
});
