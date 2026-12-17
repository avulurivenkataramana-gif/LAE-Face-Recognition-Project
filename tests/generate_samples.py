"""
Generate consent-based synthetic academic face images for testing & demo.
Each synthetic subject has distinct facial geometry (eye spacing, brow thickness,
nose length, mouth width, jaw contour) so OpenCV Haar Cascade detects them and
PCA/SVD Eigenfaces can distinguish identities across lighting variations.
"""

from __future__ import annotations

import os
from datetime import datetime, date, timedelta
import cv2
import numpy as np

from app.cv.face_detector import detect_and_preprocess_face
from app.database.db import get_db_connection, init_db
from app.services.recognition_service import rebuild_eigenface_model


SUBJECT_PROFILES = [
    {
        "student_id": "BTM2026001",
        "name": "Aarav Sharma",
        "department": "Mathematics & Computing",
        "year_of_study": 3,
        "email": "aarav.sharma@university.edu",
        "eye_sep": 28,
        "eye_y": 98,
        "brow_h": 5,
        "nose_w": 10,
        "mouth_w": 30,
        "face_rx": 62,
        "face_ry": 80,
        "base_tone": 195,
    },
    {
        "student_id": "BTM2026002",
        "name": "Diya Nair",
        "department": "Computer Science",
        "year_of_study": 2,
        "email": "diya.nair@university.edu",
        "eye_sep": 24,
        "eye_y": 92,
        "brow_h": 3,
        "nose_w": 8,
        "mouth_w": 24,
        "face_rx": 56,
        "face_ry": 74,
        "base_tone": 210,
    },
    {
        "student_id": "BTM2026003",
        "name": "Rohan Verma",
        "department": "Data Science",
        "year_of_study": 4,
        "email": "rohan.verma@university.edu",
        "eye_sep": 32,
        "eye_y": 102,
        "brow_h": 7,
        "nose_w": 13,
        "mouth_w": 34,
        "face_rx": 66,
        "face_ry": 84,
        "base_tone": 175,
    },
    {
        "student_id": "BTM2026004",
        "name": "Meera Iyer",
        "department": "Mathematics & Computing",
        "year_of_study": 3,
        "email": "meera.iyer@university.edu",
        "eye_sep": 26,
        "eye_y": 95,
        "brow_h": 4,
        "nose_w": 9,
        "mouth_w": 27,
        "face_rx": 58,
        "face_ry": 78,
        "base_tone": 202,
    },
    {
        "student_id": "BTM2026005",
        "name": "Kabir Patel",
        "department": "Electronics",
        "year_of_study": 2,
        "email": "kabir.patel@university.edu",
        "eye_sep": 30,
        "eye_y": 100,
        "brow_h": 6,
        "nose_w": 11,
        "mouth_w": 32,
        "face_rx": 64,
        "face_ry": 76,
        "base_tone": 185,
    },
]


def synthesize_face_image(
    profile: dict,
    brightness_shift: float = 0.0,
    contrast_scale: float = 1.0,
    shift_x: int = 0,
    shift_y: int = 0,
    noise_std: float = 2.5,
    seed: int = 0,
) -> np.ndarray:
    """Create a 220x220 BGR synthetic face image detectable by Haar Cascade."""
    rng = np.random.default_rng(seed)
    img = np.full((220, 220, 3), 235, dtype=np.uint8)
    cx, cy = 110 + shift_x, 112 + shift_y
    tone = int(profile["base_tone"])

    # Head oval + subtle shading
    cv2.ellipse(img, (cx, cy), (profile["face_rx"], profile["face_ry"]), 0, 0, 360, (tone - 25, tone - 15, tone), -1)
    cv2.ellipse(img, (cx, cy - 6), (profile["face_rx"] - 8, profile["face_ry"] - 10), 0, 0, 360, (tone - 10, tone, tone + 8), -1)

    # Hair cap
    cv2.ellipse(img, (cx, cy - 42), (profile["face_rx"] + 2, 42), 0, 180, 360, (35, 32, 30), -1)

    # Eye sockets (shading helps Haar cascade)
    ey = profile["eye_y"] + shift_y
    es = profile["eye_sep"]
    cv2.ellipse(img, (cx - es, ey), (15, 9), 0, 0, 360, (tone - 48, tone - 42, tone - 35), -1)
    cv2.ellipse(img, (cx + es, ey), (15, 9), 0, 0, 360, (tone - 48, tone - 42, tone - 35), -1)

    # Eyes (sclera + iris + pupil)
    for ex in (cx - es, cx + es):
        cv2.ellipse(img, (ex, ey), (11, 6), 0, 0, 360, (245, 245, 245), -1)
        cv2.circle(img, (ex, ey), 5, (45, 38, 32), -1)
        cv2.circle(img, (ex, ey), 2, (12, 12, 12), -1)

    # Eyebrows
    bh = profile["brow_h"]
    cv2.rectangle(img, (cx - es - 14, ey - 16 - bh), (cx - es + 13, ey - 13), (32, 28, 26), -1)
    cv2.rectangle(img, (cx + es - 13, ey - 16 - bh), (cx + es + 14, ey - 13), (32, 28, 26), -1)

    # Nose bridge & nostrils
    nw = profile["nose_w"]
    cv2.line(img, (cx, ey + 4), (cx, ey + 34), (tone - 45, tone - 38, tone - 30), 3)
    cv2.ellipse(img, (cx, ey + 36), (nw, 5), 0, 0, 180, (tone - 55, tone - 48, tone - 40), -1)

    # Mouth
    mw = profile["mouth_w"]
    my = ey + 56
    cv2.ellipse(img, (cx, my), (mw // 2, 6), 0, 0, 180, (95, 75, 85), -1)
    cv2.line(img, (cx - mw // 2, my), (cx + mw // 2, my), (65, 45, 50), 2)

    # Apply lighting / contrast / noise variations
    arr = img.astype(np.float64) * contrast_scale + brightness_shift
    if noise_std > 0:
        arr += rng.normal(0.0, noise_std, size=arr.shape)
    return np.clip(arr, 0, 255).astype(np.uint8)


def seed_sample_dataset(reset_existing: bool = False) -> dict:
    """Populate SQLite with 5 synthetic students, train/test face images, and sample attendance."""
    init_db()
    conn = get_db_connection()
    if reset_existing:
        conn.execute("DELETE FROM Attendance")
        conn.execute("DELETE FROM Face_Features")
        conn.execute("DELETE FROM Face_Images")
        conn.execute("DELETE FROM Students")
        conn.commit()

    existing_count = conn.execute("SELECT COUNT(*) FROM Students").fetchone()[0]
    if existing_count > 0 and not reset_existing:
        conn.close()
        return {"seeded": False, "message": "Database already contains students."}

    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    samples_dir = os.path.join(root, "app", "static", "samples")
    os.makedirs(samples_dir, exist_ok=True)
    now = datetime.now().isoformat(timespec="seconds")

    train_variants = [
        {"brightness_shift": 0.0, "contrast_scale": 1.0, "shift_x": 0, "shift_y": 0, "seed": 1},
        {"brightness_shift": 12.0, "contrast_scale": 1.05, "shift_x": 2, "shift_y": -1, "seed": 2},
        {"brightness_shift": -12.0, "contrast_scale": 0.95, "shift_x": -2, "shift_y": 1, "seed": 3},
    ]
    test_variants = [
        {"brightness_shift": 25.0, "contrast_scale": 1.12, "shift_x": 1, "shift_y": 2, "seed": 11},
        {"brightness_shift": -28.0, "contrast_scale": 0.88, "shift_x": -1, "shift_y": -2, "seed": 12},
    ]

    for p in SUBJECT_PROFILES:
        sid = p["student_id"]
        sub_dir = os.path.join(samples_dir, sid)
        os.makedirs(sub_dir, exist_ok=True)

        conn.execute(
            """
            INSERT INTO Students (student_id, name, department, year_of_study, email, consent_given, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, 1, ?, ?)
            """,
            (sid, p["name"], p["department"], p["year_of_study"], p["email"], now, now),
        )

        for idx, var in enumerate(train_variants):
            bgr = synthesize_face_image(p, **var)
            prep = detect_and_preprocess_face(bgr, target_size=64, allow_center_fallback=True)
            orig_name = f"train_{idx}.png"
            proc_name = f"train_proc_{idx}.png"
            cv2.imwrite(os.path.join(sub_dir, orig_name), bgr)
            cv2.imwrite(os.path.join(sub_dir, proc_name), prep["equalized_matrix"])
            conn.execute(
                """
                INSERT INTO Face_Images (student_id, image_path, processed_path, is_test_sample, created_at)
                VALUES (?, ?, ?, 0, ?)
                """,
                (sid, f"/static/samples/{sid}/{orig_name}", f"/static/samples/{sid}/{proc_name}", now),
            )

        for idx, var in enumerate(test_variants):
            bgr = synthesize_face_image(p, **var)
            prep = detect_and_preprocess_face(bgr, target_size=64, allow_center_fallback=True)
            orig_name = f"test_{idx}.png"
            proc_name = f"test_proc_{idx}.png"
            cv2.imwrite(os.path.join(sub_dir, orig_name), bgr)
            cv2.imwrite(os.path.join(sub_dir, proc_name), prep["equalized_matrix"])
            conn.execute(
                """
                INSERT INTO Face_Images (student_id, image_path, processed_path, is_test_sample, created_at)
                VALUES (?, ?, ?, 1, ?)
                """,
                (sid, f"/static/samples/{sid}/{orig_name}", f"/static/samples/{sid}/{proc_name}", now),
            )

    # Seed realistic attendance history for the past 4 days
    for day_offset in range(4, 0, -1):
        d_str = (date.today() - timedelta(days=day_offset)).strftime("%Y-%m-%d")
        for idx, p in enumerate(SUBJECT_PROFILES):
            status = "Absent" if (day_offset + idx) % 5 == 0 else "Present"
            conn.execute(
                """
                INSERT OR IGNORE INTO Attendance
                    (student_id, student_name, date, time, status, confidence_score, method, modified_by, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    p["student_id"],
                    p["name"],
                    d_str,
                    "09:15:00",
                    status,
                    91.5 if status == "Present" else 0.0,
                    "Face Recognition" if status == "Present" else "System",
                    "System",
                    now,
                ),
            )

    conn.commit()
    conn.close()
    model = rebuild_eigenface_model()
    return {
        "seeded": True,
        "students": len(SUBJECT_PROFILES),
        "trained_faces": int(model.X_raw.shape[0]) if model.is_fitted and model.X_raw is not None else 0,
    }


if __name__ == "__main__":
    result = seed_sample_dataset(reset_existing=True)
    print("Seed result:", result)
