# EigenAttend — Smart Attendance System Using Face Recognition and Linear Algebra

A full-stack B.Tech Mathematics academic project demonstrating **Eigenfaces**, **PCA**, **Singular Value Decomposition (SVD)**, **Eigenvalues/Eigenvectors**, **Vector Spaces**, and **Least-Squares Linear Systems** in a biometric attendance management web application.

## Features
- **9 Interactive Pages:** Dashboard, Student Registration, Face Recognition, Attendance Management, Attendance Reports, Student Analytics, Linear Algebra Laboratory, Algorithm Explanation, and Settings.
- **Explicit Linear Algebra Engine (`app/math_engine/eigenfaces.py`):** Implements mean centering, $X_c = U\Sigma V^T$ SVD, Gram-matrix eigenvalue duality, PCA explained variance ratio, cosine similarity & Euclidean distance matching, and least-squares face reconstruction using **NumPy** and **SciPy** (no black-box cloud APIs).
- **Computer Vision (`app/cv/face_detector.py`):** OpenCV Haar Cascade face detection, grayscale conversion, ROI cropping, resizing ($64 \times 64$), histogram equalization, and normalization.
- **SQLite Persistence (`app/database/db.py`):** 6 relational tables (`Students`, `Face_Images`, `Face_Features`, `Attendance`, `Admin`, `System_Settings`) with duplicate attendance prevention and hashed admin authentication (`admin` / `admin123`).
- **Interactive Linear Algebra Laboratory (`/lab`):** Live matrix/vector inspection, rank & linear independence, Eigenfaces visualization, interactive PCA component slider ($k$), SVD singular value spectrum, and least-squares reconstruction error maps.

## Project Structure
```text
LAE-PROJECT/
├── app/
│   ├── cv/                 # OpenCV face detection & preprocessing
│   ├── database/           # SQLite schema & auth helpers
│   ├── math_engine/        # Explicit PCA/SVD & Eigenfaces math
│   ├── routes/             # Flask pages & REST API blueprints
│   ├── services/           # Attendance, analytics, recognition & evaluation
│   ├── static/             # CSS, Chart.js frontend JS, uploads, samples
│   └── templates/          # 9 Jinja2 HTML5 templates
├── documentation/          # Complete B.Tech academic documentation
├── tests/                  # Sample generator & 12-case pytest suite
├── requirements.txt
└── run.py
```

## Setup & Execution (Windows PowerShell)

1. **Activate virtual environment & install dependencies:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

2. **Seed the consent-based synthetic academic dataset (optional, recommended for immediate demo):**
   ```powershell
   $env:PYTHONPATH="."; .\.venv\Scripts\python.exe tests\generate_samples.py
   ```

3. **Run the automated test suite:**
   ```powershell
   $env:PYTHONPATH="."; .\.venv\Scripts\python.exe -m pytest tests\test_core.py -v
   ```

4. **Launch the Flask web application:**
   ```powershell
   .\.venv\Scripts\python.exe run.py
   ```
   Open `http://127.0.0.1:5000` in your browser.
