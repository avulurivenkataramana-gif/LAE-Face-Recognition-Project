"""
Face Recognition & Model Training Service.
Connects OpenCV preprocessing, Eigenfaces PCA/SVD engine, and SQLite persistence.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
import cv2
import numpy as np

from app.cv.face_detector import detect_and_preprocess_face, array_to_display_image
from app.database.db import get_db_connection, get_setting
from app.math_engine.eigenfaces import EigenfaceModel
from app.services.attendance_service import mark_attendance

_MODEL_CACHE: EigenfaceModel | None = None


def _resolve_disk_path(web_or_rel_path: str) -> str:
    """Resolve a stored relative/static path to an absolute filesystem path."""
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    cleaned = web_or_rel_path.lstrip("/").replace("/", os.sep)
    if cleaned.startswith("static" + os.sep):
        cleaned = os.path.join("app", cleaned)
    return os.path.join(root, cleaned)


def rebuild_eigenface_model(n_components: int | None = None) -> EigenfaceModel:
    """
    Load all registered training face images from SQLite,
    compute PCA/SVD Eigenfaces, and persist reduced projections to Face_Features.
    """
    global _MODEL_CACHE

    image_size = int(get_setting("image_size", "64"))
    req_k = n_components if n_components is not None else int(get_setting("n_components", "15"))

    conn = get_db_connection()
    rows = conn.execute(
        """
        SELECT fi.id AS image_id, fi.student_id, fi.processed_path, fi.image_path, s.name
        FROM Face_Images fi
        JOIN Students s ON fi.student_id = s.student_id
        WHERE fi.is_test_sample = 0
        ORDER BY fi.id ASC
        """
    ).fetchall()

    model = EigenfaceModel(n_components=req_k, image_shape=(image_size, image_size))

    if not rows:
        conn.execute("DELETE FROM Face_Features")
        conn.commit()
        conn.close()
        _MODEL_CACHE = model
        return model

    vectors = []
    labels = []
    names = []
    image_ids = []

    for row in rows:
        proc_abs = _resolve_disk_path(row["processed_path"])
        if not os.path.exists(proc_abs):
            continue
        img = cv2.imread(proc_abs, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        if img.shape != (image_size, image_size):
            img = cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_AREA)
        vec = (img.astype(np.float64) / 255.0).flatten()
        vectors.append(vec)
        labels.append(row["student_id"])
        names.append(row["name"])
        image_ids.append(row["image_id"])

    if not vectors:
        conn.close()
        _MODEL_CACHE = model
        return model

    X = np.vstack(vectors)
    model.fit(X, labels=labels, names=names, image_ids=image_ids, n_components=req_k)

    # Persist updated Face_Features in SQLite
    now = datetime.now().isoformat(timespec="seconds")
    conn.execute("DELETE FROM Face_Features")
    k_used = model.components.shape[0]
    for idx, img_id in enumerate(image_ids):
        conn.execute(
            """
            INSERT INTO Face_Features (student_id, image_id, feature_vector, reduced_vector, n_components, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                labels[idx],
                img_id,
                json.dumps([round(float(v), 5) for v in X[idx][:64]]),  # compact preview slice
                json.dumps([round(float(v), 6) for v in model.projections[idx]]),
                k_used,
                now,
            ),
        )

    conn.commit()
    conn.close()
    _MODEL_CACHE = model
    return model


def get_model(force_rebuild: bool = False) -> EigenfaceModel:
    """Return cached EigenfaceModel or build it from SQLite."""
    global _MODEL_CACHE
    if force_rebuild or _MODEL_CACHE is None:
        return rebuild_eigenface_model()
    return _MODEL_CACHE


def recognize_face_image(
    bgr_image: np.ndarray,
    auto_mark: bool = True,
    allow_center_fallback: bool = False,
) -> dict:
    """
    Full end-to-end recognition pipeline on a BGR image.
    """
    image_size = int(get_setting("image_size", "64"))
    cosine_threshold = float(get_setting("cosine_threshold", "0.72"))
    euclidean_threshold = float(get_setting("euclidean_threshold", "45.0"))
    auto_mark_setting = get_setting("auto_mark_attendance", "true").lower() == "true"

    prep = detect_and_preprocess_face(
        bgr_image, target_size=image_size, allow_center_fallback=allow_center_fallback
    )
    if not prep.get("face_detected") and not prep.get("used_fallback"):
        return {
            "face_detected": False,
            "recognized": False,
            "student_id": None,
            "student_name": "No Face Detected",
            "status": "NO_FACE",
            "message": prep.get("error", "No face detected."),
            "annotated_b64": prep.get("annotated_b64"),
            "grayscale_b64": prep.get("grayscale_b64"),
        }

    model = get_model()
    if not model.is_fitted:
        return {
            "face_detected": True,
            "recognized": False,
            "student_id": None,
            "student_name": "Unknown",
            "status": "MODEL_NOT_TRAINED",
            "message": "No registered student faces in database yet.",
            "annotated_b64": prep.get("annotated_b64"),
            "cropped_b64": prep.get("cropped_b64"),
            "normalized_b64": prep.get("normalized_b64"),
        }

    rec = model.recognize(
        prep["vector"],
        cosine_threshold=cosine_threshold,
        euclidean_threshold=euclidean_threshold,
    )

    # Reconstruct face for visual feedback
    recon = model.reconstruct(prep["vector"])
    recon_b64 = array_to_display_image(recon["reconstructed_vector"], size=(image_size, image_size))

    attendance_result = None
    if rec["recognized"] and auto_mark and auto_mark_setting:
        attendance_result = mark_attendance(
            student_id=rec["student_id"],
            student_name=rec["student_name"],
            confidence_score=rec["confidence"],
            method="Face Recognition",
        )

    return {
        "face_detected": True,
        "recognized": rec["recognized"],
        "student_id": rec["student_id"],
        "student_name": rec["student_name"],
        "status": "RECOGNIZED" if rec["recognized"] else "UNKNOWN",
        "cosine_similarity": rec["cosine_similarity"],
        "euclidean_distance": rec["euclidean_distance"],
        "confidence": rec["confidence"],
        "reconstruction_error": round(recon["l2_error"], 4),
        "thresholds": {
            "cosine": cosine_threshold,
            "euclidean": euclidean_threshold,
        },
        "attendance": attendance_result,
        "annotated_b64": prep.get("annotated_b64"),
        "cropped_b64": prep.get("cropped_b64"),
        "normalized_b64": prep.get("normalized_b64"),
        "reconstructed_b64": recon_b64,
        "top_matches": rec.get("top_matches", []),
        "reason": rec.get("reason", "Matched in Eigenface subspace."),
    }


def evaluate_recognition_metrics() -> dict:
    """
    Evaluate the Eigenface model on separate held-out test images (is_test_sample = 1)
    plus synthetic unknown/imposter patterns, computing real Accuracy, Precision,
    Recall, F1-Score, FAR, FRR, and Mean Reconstruction Error.
    """
    image_size = int(get_setting("image_size", "64"))
    cosine_threshold = float(get_setting("cosine_threshold", "0.72"))
    euclidean_threshold = float(get_setting("euclidean_threshold", "45.0"))

    model = get_model(force_rebuild=True)
    if not model.is_fitted:
        return {"error": "Model is not fitted; register students first."}

    conn = get_db_connection()
    test_rows = conn.execute(
        """
        SELECT fi.student_id, fi.processed_path, s.name
        FROM Face_Images fi
        JOIN Students s ON fi.student_id = s.student_id
        WHERE fi.is_test_sample = 1
        """
    ).fetchall()
    conn.close()

    tp = fp = tn = fn = 0
    recon_errors = []
    details = []

    for row in test_rows:
        abs_path = _resolve_disk_path(row["processed_path"])
        if not os.path.exists(abs_path):
            continue
        img = cv2.imread(abs_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        if img.shape != (image_size, image_size):
            img = cv2.resize(img, (image_size, image_size), interpolation=cv2.INTER_AREA)
        vec = (img.astype(np.float64) / 255.0).flatten()

        res = model.recognize(vec, cosine_threshold=cosine_threshold, euclidean_threshold=euclidean_threshold)
        recon = model.reconstruct(vec)
        recon_errors.append(recon["l2_error"])

        expected_id = row["student_id"]
        predicted_id = res["student_id"]

        if res["recognized"] and predicted_id == expected_id:
            tp += 1
            outcome = "TP"
        elif res["recognized"] and predicted_id != expected_id:
            fp += 1
            outcome = "FP"
        else:
            fn += 1
            outcome = "FN"

        details.append(
            {
                "expected": expected_id,
                "predicted": predicted_id or "Unknown",
                "cosine_similarity": res["cosine_similarity"],
                "euclidean_distance": res["euclidean_distance"],
                "reconstruction_error": round(recon["l2_error"], 4),
                "outcome": outcome,
            }
        )

    # Evaluate genuine unknown/imposter faces (orthogonal/random structured patterns)
    rng = np.random.default_rng(42)
    n_unknowns = max(len(test_rows) // 2, 4)
    for i in range(n_unknowns):
        # Generate structured non-registered pattern
        yy, xx = np.mgrid[0:image_size, 0:image_size]
        imposter = 0.5 + 0.35 * np.sin(0.25 * (i + 1) * xx) * np.cos(0.2 * (i + 2) * yy)
        imposter += rng.normal(0.0, 0.08, size=(image_size, image_size))
        imposter = np.clip(imposter, 0.0, 1.0).flatten()
        res = model.recognize(imposter, cosine_threshold=cosine_threshold, euclidean_threshold=euclidean_threshold)
        if res["recognized"]:
            fp += 1
            outcome = "FP (Imposter Accepted)"
        else:
            tn += 1
            outcome = "TN (Unknown Rejected)"
        details.append(
            {
                "expected": "Unknown",
                "predicted": res["student_id"] or "Unknown",
                "cosine_similarity": res["cosine_similarity"],
                "euclidean_distance": res["euclidean_distance"],
                "reconstruction_error": round(model.reconstruct(imposter)["l2_error"], 4),
                "outcome": outcome,
            }
        )

    total = tp + fp + tn + fn
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    far = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    frr = fn / (fn + tp) if (fn + tp) > 0 else 0.0
    mean_recon_err = float(np.mean(recon_errors)) if recon_errors else 0.0

    return {
        "total_evaluated": total,
        "registered_test_samples": len(test_rows),
        "unknown_test_samples": n_unknowns,
        "confusion": {"TP": tp, "FP": fp, "TN": tn, "FN": fn},
        "accuracy": round(accuracy * 100.0, 2),
        "precision": round(precision * 100.0, 2),
        "recall": round(recall * 100.0, 2),
        "f1_score": round(f1 * 100.0, 2),
        "far": round(far * 100.0, 2),
        "frr": round(frr * 100.0, 2),
        "mean_reconstruction_error": round(mean_recon_err, 4),
        "details": details,
    }
