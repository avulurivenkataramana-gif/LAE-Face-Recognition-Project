"""
Comprehensive Test Suite for Smart Attendance System (EigenAttend).
Covers all 12 required academic and functional test cases.
"""

from __future__ import annotations

import os
import tempfile
import cv2
import numpy as np
import pytest

from app import create_app
from app.cv.face_detector import detect_and_preprocess_face, encode_image_base64
from app.database.db import init_db
from app.math_engine.eigenfaces import (
    EigenfaceModel,
    verify_svd_reconstruction,
    compute_matrix_rank_and_independence,
)
from app.services.attendance_service import (
    mark_attendance,
    get_student_analytics,
    export_attendance_csv,
)
from app.services.recognition_service import evaluate_recognition_metrics
from tests.generate_samples import SUBJECT_PROFILES, synthesize_face_image, seed_sample_dataset


@pytest.fixture()
def test_client():
    """Provide an isolated Flask test client with a temporary SQLite database."""
    fd, db_path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    os.environ["LAE_DB_PATH"] = db_path
    init_db()
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client
    if os.path.exists(db_path):
        os.remove(db_path)


def test_01_and_02_student_registration_valid_and_invalid(test_client):
    """Test Cases 1 & 2: Successful and invalid student registration."""
    # Invalid: missing consent / bad email / no images
    bad_resp = test_client.post(
        "/api/students",
        json={
            "student_id": "BT01",
            "name": "Test Student",
            "department": "Mathematics",
            "year_of_study": 3,
            "email": "invalid-email",
            "consent_given": True,
            "images": [],
        },
    )
    assert bad_resp.status_code == 400

    # Invalid: blank image with no detectable face
    blank = np.full((120, 120, 3), 200, dtype=np.uint8)
    no_face_resp = test_client.post(
        "/api/students",
        json={
            "student_id": "BTM2026999",
            "name": "Blank Face",
            "department": "Mathematics & Computing",
            "year_of_study": 3,
            "email": "blank@university.edu",
            "consent_given": True,
            "images": [encode_image_base64(blank)],
        },
    )
    assert no_face_resp.status_code == 400

    # Valid registration with synthetic face
    face_bgr = synthesize_face_image(SUBJECT_PROFILES[0], seed=1)
    ok_resp = test_client.post(
        "/api/students",
        json={
            "student_id": "BTM2026101",
            "name": "Aarav Test",
            "department": "Mathematics & Computing",
            "year_of_study": 3,
            "email": "aarav.test@university.edu",
            "consent_given": True,
            "allow_fallback": True,
            "images": [encode_image_base64(face_bgr)],
        },
    )
    assert ok_resp.status_code == 201
    assert ok_resp.get_json()["success"] is True


def test_03_face_detection():
    """Test Case 3: Successful face detection and preprocessing."""
    face_bgr = synthesize_face_image(SUBJECT_PROFILES[1], seed=5)
    prep = detect_and_preprocess_face(face_bgr, target_size=64, allow_center_fallback=True)
    assert prep["matrix_shape"] == [64, 64]
    assert prep["vector_length"] == 4096
    assert prep["vector"].shape == (4096,)
    assert 0.0 <= float(np.min(prep["vector"])) <= float(np.max(prep["vector"])) <= 1.0


def test_04_05_06_recognition_unknown_and_lighting(test_client):
    """Test Cases 4, 5, 6: Registered recognition, unknown rejection, lighting invariance."""
    seed_sample_dataset(reset_existing=True)

    # Test Case 4: Held-out registered face
    test_face = synthesize_face_image(SUBJECT_PROFILES[0], brightness_shift=15.0, seed=42)
    resp = test_client.post(
        "/api/recognize",
        json={"image": encode_image_base64(test_face), "allow_fallback": True, "auto_mark": True},
    )
    data = resp.get_json()
    assert data["face_detected"] is True
    assert data["recognized"] is True
    assert data["student_id"] == "BTM2026001"

    # Test Case 6: Darker lighting condition for another student
    dark_face = synthesize_face_image(SUBJECT_PROFILES[2], brightness_shift=-35.0, contrast_scale=0.85, seed=77)
    resp_dark = test_client.post(
        "/api/recognize",
        json={"image": encode_image_base64(dark_face), "allow_fallback": True, "auto_mark": False},
    )
    data_dark = resp_dark.get_json()
    assert data_dark["recognized"] is True
    assert data_dark["student_id"] == "BTM2026003"

    # Test Case 5: Unknown imposter pattern must be rejected
    yy, xx = np.mgrid[0:220, 0:220]
    imposter = (127 + 90 * np.sin(0.18 * xx) * np.cos(0.15 * yy)).astype(np.uint8)
    imposter_bgr = cv2.cvtColor(imposter, cv2.COLOR_GRAY2BGR)
    resp_unk = test_client.post(
        "/api/recognize",
        json={"image": encode_image_base64(imposter_bgr), "allow_fallback": True, "auto_mark": False},
    )
    data_unk = resp_unk.get_json()
    assert data_unk["recognized"] is False
    assert data_unk["student_name"] == "Unknown"


def test_07_08_09_attendance_duplicate_pct_csv(test_client):
    """Test Cases 7, 8, 9: Duplicate prevention, attendance %, and CSV report."""
    seed_sample_dataset(reset_existing=True)

    # First mark today -> recorded
    r1 = mark_attendance("BTM2026001", "Aarav Sharma", confidence_score=95.0, target_date="2026-12-17")
    assert r1["recorded"] is True
    assert r1["duplicate"] is False

    # Second mark same date -> prevented
    r2 = mark_attendance("BTM2026001", "Aarav Sharma", confidence_score=95.0, target_date="2026-12-17")
    assert r2["recorded"] is False
    assert r2["duplicate"] is True

    # Attendance percentage calculation
    analytics = get_student_analytics("BTM2026001")
    assert analytics is not None
    expected_pct = round((analytics["days_present"] / analytics["total_working_days"]) * 100.0, 2)
    assert analytics["attendance_percentage"] == expected_pct

    # CSV export
    csv_text = export_attendance_csv()
    assert "student_id,student_name,department" in csv_text
    assert "BTM2026001" in csv_text


def test_10_11_12_pca_svd_and_reconstruction():
    """Test Cases 10, 11, 12: PCA reduction, SVD verification, least-squares reconstruction."""
    vectors = []
    labels = []
    for idx, prof in enumerate(SUBJECT_PROFILES):
        for s in (1, 2):
            bgr = synthesize_face_image(prof, brightness_shift=s * 5.0, seed=idx * 10 + s)
            prep = detect_and_preprocess_face(bgr, target_size=64, allow_center_fallback=True)
            vectors.append(prep["vector"])
            labels.append(prof["student_id"])

    X = np.vstack(vectors)
    model = EigenfaceModel(n_components=6, image_shape=(64, 64))
    model.fit(X, labels=labels)

    # 10. PCA dimensionality reduction
    proj = model.project(X[0])
    assert proj.shape == (6,)
    assert model.cumulative_variance_ratio[-1] == pytest.approx(1.0, abs=1e-6)

    # 11. SVD numerical verification & Gram duality
    svd_check = verify_svd_reconstruction(model.X_centered)
    assert svd_check["frobenius_error"] < 1e-10
    duality = model.verify_gram_eigen_duality()
    assert duality["max_eigenvalue_discrepancy"] < 1e-8

    rank_info = compute_matrix_rank_and_independence(model.X_centered)
    assert rank_info["rank"] <= X.shape[0] - 1

    # 12. Least-squares reconstruction error decreases as k increases
    recon_low_k = model.reconstruct(X[0], k=2)
    recon_high_k = model.reconstruct(X[0], k=8)
    assert recon_high_k["l2_error"] <= recon_low_k["l2_error"]
    assert recon_high_k["normal_equation_residual"] < 1e-10


def test_evaluation_metrics(test_client):
    """Verify full evaluation pipeline returns real classification metrics."""
    seed_sample_dataset(reset_existing=True)
    metrics = evaluate_recognition_metrics()
    assert metrics["total_evaluated"] > 0
    assert 0.0 <= metrics["accuracy"] <= 100.0
    assert 0.0 <= metrics["f1_score"] <= 100.0
    assert metrics["accuracy"] >= 70.0
