"""
REST API Blueprint for the Smart Attendance System.
"""

from __future__ import annotations

import os
import re
from datetime import datetime
import cv2
import numpy as np
from flask import Blueprint, jsonify, request, session, Response

from app.cv.face_detector import (
    array_to_display_image,
    decode_base64_image,
    decode_file_bytes,
    detect_and_preprocess_face,
    encode_image_base64,
)
from app.database.db import (
    get_all_settings,
    get_db_connection,
    get_setting,
    set_setting,
    verify_admin,
)
from app.math_engine.eigenfaces import (
    compute_matrix_rank_and_independence,
    verify_svd_reconstruction,
)
from app.services.attendance_service import (
    export_attendance_csv,
    get_attendance_records,
    get_dashboard_stats,
    get_reports_data,
    get_student_analytics,
    update_attendance_manual,
)
from app.services.recognition_service import (
    evaluate_recognition_metrics,
    get_model,
    rebuild_eigenface_model,
    recognize_face_image,
)

api_bp = Blueprint("api", __name__, url_prefix="/api")

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def _uploads_root() -> str:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, "static", "uploads")
    os.makedirs(path, exist_ok=True)
    return path


def _extract_image_from_request() -> tuple[np.ndarray, bool]:
    """
    Extract a BGR image from either multipart file upload or JSON base64 payload.
    Returns (bgr_image, allow_center_fallback).
    """
    if request.files and "image" in request.files:
        file_obj = request.files["image"]
        raw = file_obj.read()
        if not raw:
            raise ValueError("Uploaded file is empty.")
        allow_fallback = request.form.get("allow_fallback", "false").lower() == "true"
        return decode_file_bytes(raw), allow_fallback

    data = request.get_json(silent=True) or {}
    if "image" in data and data["image"]:
        allow_fallback = bool(data.get("allow_fallback", False))
        return decode_base64_image(data["image"]), allow_fallback

    raise ValueError("No image provided in request.")


@api_bp.route("/health", methods=["GET"])
def health():
    model = get_model()
    return jsonify(
        {
            "status": "online",
            "model_fitted": model.is_fitted,
            "trained_faces": int(model.X_raw.shape[0]) if model.is_fitted and model.X_raw is not None else 0,
            "n_components": int(model.components.shape[0]) if model.is_fitted and model.components is not None else 0,
            "feature_dimension": model.feature_dim,
            "admin_authenticated": bool(session.get("admin_user")),
        }
    )


@api_bp.route("/auth/status", methods=["GET"])
def auth_status():
    user = session.get("admin_user")
    return jsonify({"authenticated": bool(user), "user": user})


@api_bp.route("/auth/login", methods=["POST"])
def auth_login():
    data = request.get_json(silent=True) or {}
    username = (data.get("username") or "").strip()
    password = data.get("password") or ""
    user = verify_admin(username, password)
    if not user:
        return jsonify({"error": "Invalid administrator credentials."}), 401
    session["admin_user"] = user
    return jsonify({"success": True, "user": user})


@api_bp.route("/auth/logout", methods=["POST"])
def auth_logout():
    session.pop("admin_user", None)
    return jsonify({"success": True})


@api_bp.route("/dashboard", methods=["GET"])
def dashboard_data():
    stats = get_dashboard_stats()
    model = get_model()
    stats["system_status"] = {
        "database": "Connected (SQLite)",
        "cv_engine": "OpenCV Haar Cascade",
        "math_engine": "NumPy/SciPy PCA+SVD",
        "model_ready": model.is_fitted,
        "eigenfaces_count": int(model.components.shape[0]) if model.is_fitted and model.components is not None else 0,
        "liveness_notice": "Basic face detection is active; it is not proof of liveness.",
    }
    return jsonify(stats)


@api_bp.route("/students", methods=["GET"])
def list_students():
    conn = get_db_connection()
    rows = conn.execute(
        """
        SELECT s.*,
               (SELECT COUNT(*) FROM Face_Images fi WHERE fi.student_id = s.student_id AND fi.is_test_sample = 0) AS face_count,
               (SELECT fi.image_path FROM Face_Images fi WHERE fi.student_id = s.student_id AND fi.is_test_sample = 0 ORDER BY fi.id ASC LIMIT 1) AS preview_path
        FROM Students s
        ORDER BY s.created_at DESC
        """
    ).fetchall()
    conn.close()
    return jsonify({"students": [dict(r) for r in rows]})


@api_bp.route("/students", methods=["POST"])
def register_student():
    """
    Register a new student with consent, metadata validation, and 1+ face images.
    Supports both JSON (base64 images) and multipart/form-data (file uploads).
    """
    if request.content_type and "multipart/form-data" in request.content_type:
        student_id = (request.form.get("student_id") or "").strip().upper()
        name = (request.form.get("name") or "").strip()
        department = (request.form.get("department") or "").strip()
        year_raw = request.form.get("year_of_study", "")
        email = (request.form.get("email") or "").strip().lower()
        consent = request.form.get("consent_given", "true").lower() in ("true", "1", "yes", "on")
        allow_fallback = request.form.get("allow_fallback", "false").lower() == "true"
        raw_images = []
        for f in request.files.getlist("images"):
            data_bytes = f.read()
            if data_bytes:
                raw_images.append(decode_file_bytes(data_bytes))
        # Also allow base64 webcam frames passed in form field
        for b64 in request.form.getlist("webcam_images"):
            if b64:
                raw_images.append(decode_base64_image(b64))
    else:
        payload = request.get_json(silent=True) or {}
        student_id = (payload.get("student_id") or "").strip().upper()
        name = (payload.get("name") or "").strip()
        department = (payload.get("department") or "").strip()
        year_raw = payload.get("year_of_study", "")
        email = (payload.get("email") or "").strip().lower()
        consent = bool(payload.get("consent_given", True))
        allow_fallback = bool(payload.get("allow_fallback", False))
        raw_images = [decode_base64_image(img) for img in payload.get("images", []) if img]

    # Validation
    if not student_id or len(student_id) < 3:
        return jsonify({"error": "Student ID is required (minimum 3 characters)."}), 400
    if not name or len(name) < 2:
        return jsonify({"error": "Student full name is required."}), 400
    if not department:
        return jsonify({"error": "Department is required."}), 400
    try:
        year_of_study = int(year_raw)
        if not (1 <= year_of_study <= 6):
            raise ValueError()
    except (TypeError, ValueError):
        return jsonify({"error": "Year of study must be an integer between 1 and 6."}), 400
    if not EMAIL_RE.match(email):
        return jsonify({"error": "Please provide a valid email address."}), 400
    if not consent:
        return jsonify({"error": "Consent is required for biometric face registration."}), 400
    if not raw_images:
        return jsonify({"error": "At least one face image (webcam or upload) is required."}), 400

    image_size = int(get_setting("image_size", "64"))
    processed_faces = []
    for idx, bgr in enumerate(raw_images):
        prep = detect_and_preprocess_face(
            bgr, target_size=image_size, allow_center_fallback=allow_fallback
        )
        if not prep.get("face_detected") and not prep.get("used_fallback"):
            return (
                jsonify(
                    {
                        "error": f"Image #{idx + 1}: {prep.get('error', 'No face detected.')}",
                    }
                ),
                400,
            )
        processed_faces.append((bgr, prep))

    conn = get_db_connection()
    dup = conn.execute(
        "SELECT student_id, email FROM Students WHERE student_id = ? OR email = ?",
        (student_id, email),
    ).fetchone()
    if dup:
        conn.close()
        return jsonify({"error": "A student with this Student ID or Email already exists."}), 409

    now = datetime.now().isoformat(timespec="seconds")
    student_dir = os.path.join(_uploads_root(), student_id)
    os.makedirs(student_dir, exist_ok=True)

    try:
        conn.execute(
            """
            INSERT INTO Students (student_id, name, department, year_of_study, email, consent_given, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (student_id, name, department, year_of_study, email, 1, now, now),
        )

        for idx, (bgr, prep) in enumerate(processed_faces):
            ts = datetime.now().strftime("%Y%m%d%H%M%S%f")
            orig_name = f"orig_{idx}_{ts}.png"
            proc_name = f"proc_{idx}_{ts}.png"
            orig_abs = os.path.join(student_dir, orig_name)
            proc_abs = os.path.join(student_dir, proc_name)

            cv2.imwrite(orig_abs, bgr)
            cv2.imwrite(proc_abs, prep["equalized_matrix"])

            orig_rel = f"/static/uploads/{student_id}/{orig_name}"
            proc_rel = f"/static/uploads/{student_id}/{proc_name}"

            conn.execute(
                """
                INSERT INTO Face_Images (student_id, image_path, processed_path, is_test_sample, created_at)
                VALUES (?, ?, ?, 0, ?)
                """,
                (student_id, orig_rel, proc_rel, now),
            )

        conn.commit()
    except Exception as exc:
        conn.rollback()
        conn.close()
        return jsonify({"error": f"Database error during registration: {exc}"}), 500
    conn.close()

    model = rebuild_eigenface_model()
    return (
        jsonify(
            {
                "success": True,
                "message": f"Student {name} ({student_id}) registered with {len(processed_faces)} face sample(s).",
                "student_id": student_id,
                "model_trained_faces": int(model.X_raw.shape[0]) if model.is_fitted and model.X_raw is not None else 0,
            }
        ),
        201,
    )


@api_bp.route("/students/<student_id>", methods=["PUT"])
def update_student(student_id: str):
    payload = request.get_json(silent=True) or {}
    name = (payload.get("name") or "").strip()
    department = (payload.get("department") or "").strip()
    email = (payload.get("email") or "").strip().lower()
    year_raw = payload.get("year_of_study")

    if not name or not department or not EMAIL_RE.match(email):
        return jsonify({"error": "Valid name, department, and email are required."}), 400
    try:
        year_of_study = int(year_raw)
        if not (1 <= year_of_study <= 6):
            raise ValueError()
    except (TypeError, ValueError):
        return jsonify({"error": "Year of study must be between 1 and 6."}), 400

    conn = get_db_connection()
    existing = conn.execute(
        "SELECT id FROM Students WHERE student_id = ?", (student_id,)
    ).fetchone()
    if not existing:
        conn.close()
        return jsonify({"error": "Student not found."}), 404

    now = datetime.now().isoformat(timespec="seconds")
    conn.execute(
        """
        UPDATE Students
        SET name = ?, department = ?, year_of_study = ?, email = ?, updated_at = ?
        WHERE student_id = ?
        """,
        (name, department, year_of_study, email, now, student_id),
    )
    conn.execute(
        "UPDATE Attendance SET student_name = ? WHERE student_id = ?",
        (name, student_id),
    )
    conn.commit()
    conn.close()
    rebuild_eigenface_model()
    return jsonify({"success": True, "message": f"Updated student {student_id}."})


@api_bp.route("/students/<student_id>", methods=["DELETE"])
def delete_student(student_id: str):
    conn = get_db_connection()
    existing = conn.execute(
        "SELECT id FROM Students WHERE student_id = ?", (student_id,)
    ).fetchone()
    if not existing:
        conn.close()
        return jsonify({"error": "Student not found."}), 404

    conn.execute("DELETE FROM Students WHERE student_id = ?", (student_id,))
    conn.commit()
    conn.close()
    rebuild_eigenface_model()
    return jsonify({"success": True, "message": f"Deleted student {student_id} and associated records."})


@api_bp.route("/recognize", methods=["POST"])
def recognize():
    try:
        bgr, allow_fallback = _extract_image_from_request()
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    auto_mark = True
    if request.is_json:
        auto_mark = bool((request.get_json(silent=True) or {}).get("auto_mark", True))
    elif request.form:
        auto_mark = request.form.get("auto_mark", "true").lower() == "true"

    result = recognize_face_image(
        bgr, auto_mark=auto_mark, allow_center_fallback=allow_fallback
    )
    return jsonify(result)


@api_bp.route("/attendance", methods=["GET"])
def list_attendance():
    records = get_attendance_records(
        date_filter=request.args.get("date", "").strip(),
        student_id=request.args.get("student_id", "").strip(),
        student_name=request.args.get("student_name", "").strip(),
        department=request.args.get("department", "").strip(),
        status=request.args.get("status", "").strip(),
    )
    return jsonify({"records": records})


@api_bp.route("/attendance/manual", methods=["POST"])
def manual_attendance():
    admin = session.get("admin_user")
    if not admin:
        return jsonify({"error": "Administrator authentication required for manual attendance correction."}), 401

    payload = request.get_json(silent=True) or {}
    student_id = (payload.get("student_id") or "").strip()
    target_date = (payload.get("date") or "").strip()
    status = (payload.get("status") or "").strip()

    if not student_id or not target_date or not status:
        return jsonify({"error": "student_id, date, and status are required."}), 400

    try:
        res = update_attendance_manual(student_id, target_date, status, admin["username"])
        return jsonify(res)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@api_bp.route("/reports", methods=["GET"])
def reports():
    period = request.args.get("period", "daily").lower()
    if period not in ("daily", "weekly", "monthly"):
        period = "daily"
    return jsonify(get_reports_data(period=period))


@api_bp.route("/reports/export", methods=["GET"])
def export_reports():
    csv_text = export_attendance_csv(
        date_filter=request.args.get("date", "").strip(),
        department=request.args.get("department", "").strip(),
        status=request.args.get("status", "").strip(),
    )
    return Response(
        csv_text,
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=attendance_report.csv"},
    )


@api_bp.route("/analytics/<student_id>", methods=["GET"])
def student_analytics(student_id: str):
    data = get_student_analytics(student_id)
    if not data:
        return jsonify({"error": "Student not found."}), 404
    return jsonify(data)


@api_bp.route("/lab/analysis", methods=["GET"])
def lab_analysis():
    """
    Comprehensive Linear Algebra Laboratory endpoint returning real numerical
    computations for Sections A through H on the active database face dataset.
    """
    k_param = request.args.get("k", type=int)
    sample_idx = request.args.get("sample_idx", default=0, type=int)

    model = get_model()
    if not model.is_fitted or model.X_raw is None or model.X_centered is None:
        return jsonify({"ready": False, "message": "Register at least 1 student face to run the Linear Algebra Laboratory."})

    n_samples, n_features = model.X_raw.shape
    max_k = model.Vt.shape[0]
    k = max(1, min(k_param if k_param is not None else model.n_components_requested, max_k))
    idx = max(0, min(sample_idx, n_samples - 1))

    h, w = model.image_shape
    sample_vec = model.X_raw[idx]
    sample_mat = sample_vec.reshape(h, w)
    centered_vec = model.X_centered[idx]

    # A. Vectors and Matrices
    submatrix_8x8 = np.round(sample_mat[:8, :8] * 255.0, 1).tolist()
    vector_preview = [round(float(v), 4) for v in sample_vec[:24]]

    # B. Vector Spaces
    vector_norms = [round(float(np.linalg.norm(model.X_raw[i])), 4) for i in range(n_samples)]

    # C. Linear Independence & Rank
    rank_info = compute_matrix_rank_and_independence(model.X_centered)

    # D. Matrix Transformations (original vs centered vs equalized)
    original_b64 = array_to_display_image(sample_mat)
    mean_face_b64 = array_to_display_image(model.mean_face, size=(h, w))
    centered_b64 = array_to_display_image(centered_vec, size=(h, w))

    # E. Eigenvalues & Eigenvectors
    gram_duality = model.verify_gram_eigen_duality()
    eigenfaces_b64 = []
    for i in range(min(8, model.Vt.shape[0])):
        eigenfaces_b64.append(
            {
                "index": i + 1,
                "eigenvalue": round(float(model.eigenvalues[i]), 6),
                "explained_ratio_pct": round(float(model.explained_variance_ratio[i] * 100.0), 2),
                "image_b64": array_to_display_image(model.Vt[i], size=(h, w)),
            }
        )

    # F. PCA
    evr = [round(float(v * 100.0), 3) for v in model.explained_variance_ratio]
    cev = [round(float(v * 100.0), 3) for v in model.cumulative_variance_ratio]

    # G. SVD: X_c = U Sigma V^T
    svd_check = verify_svd_reconstruction(model.X_centered)
    reduced_proj = model.project(sample_vec, k=k)

    # H. Systems of Linear Equations (Least-Squares Reconstruction)
    recon = model.reconstruct(sample_vec, k=k)
    recon_b64 = array_to_display_image(recon["reconstructed_vector"], size=(h, w))
    error_map_b64 = array_to_display_image(
        np.abs(sample_vec - recon["reconstructed_vector"]), size=(h, w)
    )

    return jsonify(
        {
            "ready": True,
            "samples": [
                {"index": i, "student_id": model.labels[i], "name": model.names[i]}
                for i in range(n_samples)
            ],
            "selected_sample": {
                "index": idx,
                "student_id": model.labels[idx],
                "name": model.names[idx],
            },
            "k": k,
            "max_k": max_k,
            "section_a": {
                "matrix_shape": [h, w],
                "vector_dimension": n_features,
                "submatrix_8x8": submatrix_8x8,
                "vector_preview": vector_preview,
                "min_val": round(float(np.min(sample_vec)), 4),
                "max_val": round(float(np.max(sample_vec)), 4),
                "mean_val": round(float(np.mean(sample_vec)), 4),
                "original_b64": original_b64,
            },
            "section_b": {
                "ambient_dimension": n_features,
                "num_vectors": n_samples,
                "data_matrix_shape": [n_samples, n_features],
                "vector_l2_norms": vector_norms,
            },
            "section_c": rank_info,
            "section_d": {
                "original_b64": original_b64,
                "mean_face_b64": mean_face_b64,
                "centered_b64": centered_b64,
            },
            "section_e": {
                "eigenvalues": [round(float(v), 6) for v in model.eigenvalues],
                "eigenfaces": eigenfaces_b64,
                "gram_duality": gram_duality,
            },
            "section_f": {
                "original_dim": n_features,
                "reduced_dim": k,
                "compression_ratio": round(n_features / k, 2),
                "explained_variance_pct": evr,
                "cumulative_variance_pct": cev,
                "retained_variance_pct": cev[k - 1] if k - 1 < len(cev) else 100.0,
            },
            "section_g": {
                "U_shape": svd_check["U_shape"],
                "Sigma_shape": svd_check["Sigma_shape"],
                "Vt_shape": svd_check["Vt_shape"],
                "singular_values": [round(float(s), 4) for s in model.singular_values],
                "frobenius_error": svd_check["frobenius_error"],
                "relative_frobenius_error": svd_check["relative_frobenius_error"],
                "reduced_representation": [round(float(v), 4) for v in reduced_proj],
            },
            "section_h": {
                "system_shape": f"{n_features} x {k}",
                "coefficients": [round(float(c), 4) for c in recon["coefficients"]],
                "original_preview": [round(float(v), 4) for v in sample_vec[:12]],
                "reconstructed_preview": [round(float(v), 4) for v in recon["reconstructed_vector"][:12]],
                "l2_error": round(recon["l2_error"], 5),
                "relative_error_pct": round(recon["relative_error"] * 100.0, 2),
                "normal_equation_residual": recon["normal_equation_residual"],
                "reconstructed_b64": recon_b64,
                "error_map_b64": error_map_b64,
            },
        }
    )


@api_bp.route("/lab/transform", methods=["POST"])
def lab_transform():
    """Apply and inspect grayscale, resize, and equalization transformations on an uploaded image."""
    try:
        bgr, allow_fallback = _extract_image_from_request()
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400

    image_size = int(get_setting("image_size", "64"))
    prep = detect_and_preprocess_face(bgr, target_size=image_size, allow_center_fallback=True)
    return jsonify(
        {
            "original_shape": prep["original_shape"],
            "matrix_shape": prep["matrix_shape"],
            "vector_length": prep["vector_length"],
            "annotated_b64": prep["annotated_b64"],
            "grayscale_b64": prep["grayscale_b64"],
            "cropped_b64": prep["cropped_b64"],
            "normalized_b64": prep["normalized_b64"],
            "submatrix_8x8": np.round(prep["normalized_matrix"][:8, :8] * 255.0, 1).tolist(),
        }
    )


@api_bp.route("/settings", methods=["GET"])
def get_settings_api():
    return jsonify({"settings": get_all_settings()})


@api_bp.route("/settings", methods=["POST"])
def update_settings_api():
    payload = request.get_json(silent=True) or {}
    allowed_keys = {
        "cosine_threshold",
        "euclidean_threshold",
        "n_components",
        "image_size",
        "auto_mark_attendance",
    }
    for key, val in payload.items():
        if key in allowed_keys:
            set_setting(key, str(val))

    model = rebuild_eigenface_model()
    return jsonify(
        {
            "success": True,
            "message": "System settings updated and Eigenface model rebuilt.",
            "n_components": int(model.components.shape[0]) if model.is_fitted and model.components is not None else 0,
        }
    )


@api_bp.route("/model/rebuild", methods=["POST"])
def rebuild_model_api():
    model = rebuild_eigenface_model()
    return jsonify(
        {
            "success": True,
            "model_fitted": model.is_fitted,
            "trained_faces": int(model.X_raw.shape[0]) if model.is_fitted and model.X_raw is not None else 0,
            "n_components": int(model.components.shape[0]) if model.is_fitted and model.components is not None else 0,
        }
    )


@api_bp.route("/evaluation", methods=["GET"])
def evaluation_api():
    return jsonify(evaluate_recognition_metrics())
