let eigenChart = null;
let pcaChart = null;
let svdChart = null;

async function loadLabAnalysis() {
  const sampleIdx = document.getElementById('lab-sample-select').value || 0;
  const k = document.getElementById('lab-k-slider').value || 15;
  try {
    const data = await apiFetch(`/api/lab/analysis?sample_idx=${sampleIdx}&k=${k}`);
    if (!data.ready) {
      showToast(data.message, 'info');
      return;
    }

    // Populate sample dropdown once
    const sel = document.getElementById('lab-sample-select');
    if (sel.options.length !== data.samples.length) {
      sel.innerHTML = data.samples.map(
        (s) => `<option value="${s.index}">[${s.index}] ${s.student_id} — ${s.name}</option>`
      ).join('');
      sel.value = data.selected_sample.index;
    }

    const slider = document.getElementById('lab-k-slider');
    slider.max = data.max_k;
    slider.value = data.k;
    document.getElementById('lab-k-label').textContent = data.k;

    // Section A
    const a = data.section_a;
    document.getElementById('lab-a-dims').textContent = `${a.matrix_shape[0]}×${a.matrix_shape[1]} → ℝ^${a.vector_dimension}`;
    document.getElementById('lab-a-img').src = a.original_b64;
    document.getElementById('lab-a-mat-shape').textContent = `${a.matrix_shape[0]} × ${a.matrix_shape[1]}`;
    document.getElementById('lab-a-vec-dim').textContent = a.vector_dimension;
    document.getElementById('lab-a-range').textContent = `[${a.min_val}, ${a.max_val}] (mean=${a.mean_val})`;
    document.getElementById('lab-a-vector').textContent = `[ ${a.vector_preview.join(', ')}, ... ]`;
    document.getElementById('lab-a-submatrix').textContent = a.submatrix_8x8
      .map((row) => row.map((v) => String(v).padStart(5, ' ')).join(' '))
      .join('\n');

    // Section B
    const b = data.section_b;
    document.getElementById('lab-b-info').textContent =
      `Ambient Vector Space: ℝ^${b.ambient_dimension}\n` +
      `Registered Face Vectors (N): ${b.num_vectors}\n` +
      `Training Data Matrix X Shape: ${b.data_matrix_shape[0]} × ${b.data_matrix_shape[1]}\n` +
      `Sample L2 Norms ||x_i||₂: [${b.vector_l2_norms.slice(0, 8).join(', ')}${b.vector_l2_norms.length > 8 ? ', ...' : ''}]`;

    // Section C
    const c = data.section_c;
    document.getElementById('lab-c-info').textContent =
      `Centered Matrix X_c Shape: ${c.shape[0]} × ${c.shape[1]}\n` +
      `Numerical Rank (Independent Directions): ${c.rank}\n` +
      `Max Possible Rank min(N, D): ${c.max_possible_rank}\n` +
      `Linearly Dependent Directions: ${c.dependent_directions}\n` +
      `Full Row Rank: ${c.is_full_row_rank ? 'Yes' : 'No (mean-centering removes 1 degree of freedom)'}`;

    // Section D
    const d = data.section_d;
    document.getElementById('lab-d-orig').src = d.original_b64;
    document.getElementById('lab-d-mean').src = d.mean_face_b64;
    document.getElementById('lab-d-centered').src = d.centered_b64;

    // Section E
    const e = data.section_e;
    if (e.gram_duality && e.gram_duality.max_eigenvalue_discrepancy !== undefined) {
      document.getElementById('lab-e-duality').textContent =
        `Gram vs SVD Max Diff: ${e.gram_duality.max_eigenvalue_discrepancy.toExponential(2)}`;
      document.getElementById('lab-e-gram').textContent =
        `Gram Matrix G = (1/(N-1)) X_c X_c^T Shape: ${e.gram_duality.gram_shape.join('×')}\n` +
        `Top 5 Eigenvalues (λ): [${e.eigenvalues.slice(0, 5).join(', ')}]`;
    }
    document.getElementById('lab-eigenfaces-grid').innerHTML = e.eigenfaces.map((ef) => `
      <div style="text-align:center;">
        <img src="${ef.image_b64}" style="width:68px;height:68px;border-radius:8px;border:1px solid #38bdf8;" />
        <div style="font-size:11px; color:#94a3b8; margin-top:3px;">EF#${ef.index} (${ef.explained_ratio_pct}%)</div>
      </div>
    `).join('');

    if (eigenChart) eigenChart.destroy();
    eigenChart = new Chart(document.getElementById('lab-eigen-chart'), {
      type: 'bar',
      data: {
        labels: e.eigenvalues.map((_, i) => `λ${i + 1}`),
        datasets: [{
          label: 'Eigenvalue (λ_i)',
          data: e.eigenvalues,
          backgroundColor: '#00e5ff',
          borderRadius: 4,
        }],
      },
      options: {
        plugins: { legend: { labels: { color: '#f8fafc' } } },
        scales: { x: { ticks: { color: '#94a3b8' } }, y: { ticks: { color: '#94a3b8' } } },
      },
    });

    // Section F
    const f = data.section_f;
    document.getElementById('lab-f-variance').textContent = `Retained Variance: ${f.retained_variance_pct}%`;
    document.getElementById('lab-f-info').textContent =
      `Original Feature Dimension: ${f.original_dim}\n` +
      `Reduced PCA Dimension (k): ${f.reduced_dim}\n` +
      `Dimensionality Compression Ratio: ${f.compression_ratio} : 1\n` +
      `Cumulative Variance at k=${f.reduced_dim}: ${f.retained_variance_pct}%\n` +
      `Explained Variance Ratio (%): [${f.explained_variance_pct.slice(0, 8).join(', ')}...]`;

    if (pcaChart) pcaChart.destroy();
    pcaChart = new Chart(document.getElementById('lab-pca-chart'), {
      type: 'line',
      data: {
        labels: f.cumulative_variance_pct.map((_, i) => `k=${i + 1}`),
        datasets: [{
          label: 'Cumulative Explained Variance (%)',
          data: f.cumulative_variance_pct,
          borderColor: '#10b981',
          backgroundColor: 'rgba(16, 185, 129, 0.15)',
          fill: true,
          tension: 0.3,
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

    // Section G
    const g = data.section_g;
    document.getElementById('lab-g-info').textContent =
      `SVD Factorization: X_c = U Σ V^T\n` +
      `U Shape: ${g.U_shape.join(' × ')}\n` +
      `Σ (Singular Values): ${g.Sigma_shape[0]} values\n` +
      `V^T Shape: ${g.Vt_shape.join(' × ')}\n` +
      `Reconstruction Frobenius Error ||X_c - UΣV^T||_F: ${g.frobenius_error.toExponential(3)}\n` +
      `Reduced Projection z (k=${data.k}): [${g.reduced_representation.slice(0, 8).join(', ')}...]`;

    if (svdChart) svdChart.destroy();
    svdChart = new Chart(document.getElementById('lab-svd-chart'), {
      type: 'line',
      data: {
        labels: g.singular_values.map((_, i) => `σ${i + 1}`),
        datasets: [{
          label: 'Singular Values (σ_i)',
          data: g.singular_values,
          borderColor: '#38bdf8',
          backgroundColor: 'rgba(56, 189, 248, 0.15)',
          fill: true,
        }],
      },
      options: {
        plugins: { legend: { labels: { color: '#f8fafc' } } },
        scales: { x: { ticks: { color: '#94a3b8' } }, y: { ticks: { color: '#94a3b8' } } },
      },
    });

    // Section H
    const h = data.section_h;
    document.getElementById('lab-h-err').textContent = `L2 Error: ${h.l2_error} (${h.relative_error_pct}%)`;
    document.getElementById('lab-h-orig').src = a.original_b64;
    document.getElementById('lab-h-recon').src = h.reconstructed_b64;
    document.getElementById('lab-h-diff').src = h.error_map_b64;
    document.getElementById('lab-h-info').textContent =
      `Linear System B c ≈ (x - μ), B Shape: ${h.system_shape}\n` +
      `Solved Least-Squares Coefficients c: [${h.coefficients.slice(0, 8).join(', ')}...]\n` +
      `Normal Equation Residual ||B^T B c - B^T b||₂: ${h.normal_equation_residual.toExponential(3)}\n` +
      `Original x[:6]:      [${h.original_preview.slice(0, 6).join(', ')}]\n` +
      `Reconstructed x̂[:6]: [${h.reconstructed_preview.slice(0, 6).join(', ')}]`;
  } catch (err) {
    showToast(err.message, 'error');
  }
}

document.addEventListener('DOMContentLoaded', () => {
  loadLabAnalysis();
  document.getElementById('lab-refresh-btn').addEventListener('click', loadLabAnalysis);
  document.getElementById('lab-sample-select').addEventListener('change', loadLabAnalysis);
  document.getElementById('lab-k-slider').addEventListener('input', (e) => {
    document.getElementById('lab-k-label').textContent = e.target.value;
  });
  document.getElementById('lab-k-slider').addEventListener('change', loadLabAnalysis);
});
