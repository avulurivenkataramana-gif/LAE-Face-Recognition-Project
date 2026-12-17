# 1. Project Proposal & 2. Literature Survey

## 1. Project Proposal

### 1.1 Title
**Smart Attendance System Using Face Recognition and Linear Algebra (EigenAttend)**

### 1.2 Problem Statement
Traditional classroom attendance methods (manual roll-call, paper sign-in sheets) are time-consuming, error-prone, and susceptible to proxy attendance. While commercial cloud face-recognition APIs exist, they operate as black boxes and do not expose the underlying linear algebra or allow students to inspect the mathematics of dimensionality reduction.

### 1.3 Objectives
1. Design and implement an end-to-end automated attendance management system using OpenCV, Flask, SQLite, and NumPy/SciPy.
2. Implement the **Eigenfaces** face recognition algorithm explicitly from first principles using **Mean Centering**, **Singular Value Decomposition (SVD)**, **Principal Component Analysis (PCA)**, **Eigenvalue/Eigenvector duality**, and **Least-Squares Reconstruction**.
3. Build an interactive **Linear Algebra Laboratory** inside the web application that visualizes real matrices, singular values, eigenfaces, explained variance ratios, and reconstruction errors.
4. Provide complete attendance management, duplicate prevention, manual administrator override, student-wise analytics, CSV reporting, and empirical validation metrics.

### 1.4 Scope & Ethical Considerations
- Uses consent-based face enrollment and synthetic academic test samples.
- Classifies unregistered faces as **Unknown** rather than forcing a false match.
- Explicitly notes that basic 2D Haar Cascade face detection is not proof of liveness; manual attendance correction is provided as an administrator fallback.

---

## 2. Literature Survey

| Year | Authors / Work | Key Mathematical Contribution | Relevance to This Project |
| :--- | :--- | :--- | :--- |
| 1987 | Sirovich & Kirby | Karhunen–Loève (PCA) expansion for human face representation | Established that faces lie near a low-dimensional linear subspace |
| 1991 | Turk & Pentland | **Eigenfaces** for recognition via Gram matrix trick | Core mathematical foundation implemented in `app/math_engine/eigenfaces.py` |
| 1997 | Belhumeur et al. | Fisherfaces (LDA vs PCA) | Highlights sensitivity of PCA to lighting, motivating our histogram equalization preprocessing |
| 2001 | Viola & Jones | Haar-like features + AdaBoost cascade | Used via OpenCV `haarcascade_frontalface_default.xml` for real-time face localization |
| 2011 | Golub & Van Loan | Numerical Linear Algebra & SVD | Provides stable computation of $X_c = U \Sigma V^T$ without forming $D \times D$ covariance explicitly |
