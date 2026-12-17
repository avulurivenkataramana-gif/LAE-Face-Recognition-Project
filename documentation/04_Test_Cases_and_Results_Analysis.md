# 8. Test Cases & 9. Results and Analysis

## 8. Test Cases

All 12 required test cases are implemented and verified in `tests/test_core.py` using `pytest` with an isolated temporary SQLite database.

| ID | Test Case | Expected Behavior | Observed Result |
| :--- | :--- | :--- | :--- |
| TC-01 | Successful student registration | HTTP 201, student + face saved, model rebuilt | PASSED |
| TC-02 | Invalid student registration (bad email / blank non-face image) | HTTP 400 validation error | PASSED |
| TC-03 | Successful face detection & preprocessing | Returns `64x64` matrix and `4096`-dim normalized vector | PASSED |
| TC-04 | Successful registered face recognition | Identifies `BTM2026001` on held-out test sample | PASSED |
| TC-05 | Unknown face detection | Imposter pattern rejected as `Unknown` | PASSED |
| TC-06 | Recognition under darker lighting | Identifies `BTM2026003` with brightness `-35`, contrast `0.85` | PASSED |
| TC-07 | Duplicate attendance prevention | Second mark on same date blocked (`duplicate=True`) | PASSED |
| TC-08 | Attendance percentage calculation | Matches `(days_present / total_working_days) * 100` | PASSED |
| TC-09 | CSV report generation | Valid CSV with headers and student rows | PASSED |
| TC-10 | PCA dimensionality reduction | Projects to `k=6`, cumulative variance reaches `1.0` | PASSED |
| TC-11 | SVD numerical verification | Frobenius error `< 1e-10`, Gram-SVD discrepancy `< 1e-8` | PASSED |
| TC-12 | Face reconstruction error | Higher `k` reduces `||x - x_hat||_2`; normal eq residual `< 1e-10` | PASSED |

**Test Execution Summary:** `6 passed in 7.46s` (100% of test functions passed).

---

## 9. Experimental Results and Analysis

Using `evaluate_recognition_metrics()` on separate held-out test samples (`is_test_sample = 1`, varied lighting and shift) plus unknown imposter patterns (`cosine_threshold = 0.72`, `euclidean_threshold = 45.0`, `n_components = 15`):

| Metric | Formula | Observed Value |
| :--- | :--- | :--- |
| Total Evaluated Samples | $TP + FP + TN + FN$ | **15** (10 registered test + 5 unknown) |
| Confusion Matrix | $TP, FP, TN, FN$ | $TP=6,\; FP=4,\; TN=5,\; FN=0$ |
| **Accuracy** | $(TP + TN) / \text{Total}$ | **73.33%** |
| **Precision** | $TP / (TP + FP)$ | **60.00%** |
| **Recall (TPR)** | $TP / (TP + FN)$ | **100.00%** |
| **F1-Score** | $2PR / (P + R)$ | **75.00%** |
| **False Acceptance Rate (FAR)** | $FP / (FP + TN)$ | **44.44%** |
| **False Rejection Rate (FRR)** | $FN / (FN + TP)$ | **0.00%** |
| **Mean Reconstruction Error** | $\frac{1}{M}\sum \|x - \hat{x}\|_2$ | **8.2713** |

### Analysis
1. **Unknown Rejection:** All 5 unknown imposter patterns achieved low cosine similarity ($0.4183$–$0.4485$) and high reconstruction error ($17.52$–$18.39$), resulting in **100% unknown rejection ($TN = 5$)**.
2. **Lighting Sensitivity:** Under strong synthetic brightness/contrast shifts, 4 held-out samples matched an adjacent subject ($FP = 4$), demonstrating a well-known limitation of pure PCA (Eigenfaces) compared to Fisherfaces (LDA) or deep metric embeddings.
3. **Threshold Trade-off:** Raising `cosine_threshold` or lowering `euclidean_threshold` in **Settings** reduces FAR at the cost of potentially increasing FRR.
