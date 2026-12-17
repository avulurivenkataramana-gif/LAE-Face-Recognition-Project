# 5. System Architecture, 6. Data Flow Diagram & 7. Algorithm Flowcharts

## 5. System Architecture

```mermaid
flowchart TB
    UI["Frontend UI (HTML5 / CSS3 / JS / Chart.js)"] --> API["Flask REST API (app/routes/api.py)"]
    API --> CV["Computer Vision Module (OpenCV Haar Cascade)"]
    API --> MATH["Linear Algebra Engine (NumPy / SciPy PCA + SVD)"]
    API --> SVC["Services Layer (Recognition & Attendance)"]
    SVC --> DB[("SQLite Database: Students, Face_Images, Face_Features, Attendance, Admin, System_Settings")]
```

## 6. Data Flow Diagram (DFD Level 1)

```mermaid
flowchart LR
    User(["Student / Admin"]) -->|Webcam / Upload| P1["1. Face Detection & Normalization"]
    P1 -->|64x64 Matrix -> R^4096 Vector| P2["2. Mean Centering & PCA/SVD Projection"]
    DB1[("Face_Images & Face_Features")] --> P2
    P2 -->|k-dim Vector z_q| P3["3. Cosine & Euclidean Matching"]
    P3 -->|Recognized Student| P4["4. Attendance Recorder (Duplicate Check)"]
    P3 -->|Below Threshold| Unknown["Unknown Person Output"]
    P4 --> DB2[("Attendance Table")]
    DB2 --> P5["5. Analytics, Reports & CSV Export"]
```

## 7. Eigenfaces Recognition Algorithm Flowchart

```mermaid
flowchart TD
    Start(["Start: Capture/Upload Image"]) --> Gray["Convert BGR to Grayscale"]
    Gray --> Detect{"Haar Cascade Face Detected?"}
    Detect -- No --> NoFace["Return NO_FACE Status"]
    Detect -- Yes --> Resize["Crop ROI, Resize 64x64, EqualizeHist"]
    Resize --> Flatten["Flatten to Vector x in R^4096"]
    Flatten --> Center["Mean Center: x_c = x - mu"]
    Center --> Proj["Project: z_q = V_k^T x_c"]
    Proj --> Match["Compute Cosine Sim & Euclidean Dist vs Stored z_i"]
    Match --> Thresh{"cos >= T_cos AND d_2 <= T_euc?"}
    Thresh -- No --> Unk["Classify as UNKNOWN"]
    Thresh -- Yes --> Mark["Mark Attendance in SQLite (Prevent Duplicate)"]
    Mark --> End(["Display Result & Confidence"])
```
