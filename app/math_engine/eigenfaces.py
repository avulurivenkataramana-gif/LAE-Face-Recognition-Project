"""
Linear Algebra & Eigenfaces Engine using NumPy and SciPy.

Implements:
- Vectorization of 2D grayscale image matrices
- Mean centering and training data matrix construction
- Singular Value Decomposition (X_c = U Sigma V^T)
- Eigenvalues and Eigenvectors of the covariance matrix via Gram/SVD duality
- Principal Component Analysis (PCA) with configurable component count
- Least-squares face reconstruction (solving B c = x - mu)
- Cosine similarity and Euclidean distance matching
- Numerical rank and linear independence diagnostics
"""

from __future__ import annotations

import numpy as np
from scipy import linalg as scipy_linalg


def cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute cosine similarity between two 1D vectors."""
    a = np.asarray(vec_a, dtype=np.float64).ravel()
    b = np.asarray(vec_b, dtype=np.float64).ravel()
    norm_a = float(np.linalg.norm(a))
    norm_b = float(np.linalg.norm(b))
    if norm_a < 1e-12 or norm_b < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (norm_a * norm_b))


def euclidean_distance(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
    """Compute Euclidean (L2) distance between two 1D vectors."""
    a = np.asarray(vec_a, dtype=np.float64).ravel()
    b = np.asarray(vec_b, dtype=np.float64).ravel()
    return float(np.linalg.norm(a - b))


def compute_matrix_rank_and_independence(matrix: np.ndarray) -> dict:
    """
    Analyze rank and linear independence of a data matrix X (N x D).
    Uses SVD singular values to determine numerical rank.
    """
    X = np.asarray(matrix, dtype=np.float64)
    if X.ndim != 2 or X.size == 0:
        return {
            "shape": list(X.shape),
            "rank": 0,
            "max_possible_rank": 0,
            "dependent_directions": 0,
            "singular_values": [],
            "tolerance": 0.0,
            "is_full_row_rank": False,
        }

    n_rows, n_cols = X.shape
    singular_values = np.linalg.svd(X, compute_uv=False)
    eps = np.finfo(np.float64).eps
    tol = float(max(n_rows, n_cols) * eps * (singular_values[0] if singular_values.size > 0 else 0.0))
    rank = int(np.sum(singular_values > tol))
    max_rank = min(n_rows, n_cols)

    return {
        "shape": [int(n_rows), int(n_cols)],
        "rank": rank,
        "max_possible_rank": int(max_rank),
        "dependent_directions": int(max_rank - rank),
        "singular_values": [float(s) for s in singular_values],
        "tolerance": tol,
        "is_full_row_rank": bool(rank == n_rows),
    }


def verify_svd_reconstruction(matrix: np.ndarray) -> dict:
    """
    Verify X = U Sigma V^T numerically and return Frobenius norm error.
    """
    X = np.asarray(matrix, dtype=np.float64)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    X_reconstructed = (U * S) @ Vt
    frob_error = float(np.linalg.norm(X - X_reconstructed, ord="fro"))
    frob_norm = float(np.linalg.norm(X, ord="fro"))
    rel_error = frob_error / frob_norm if frob_norm > 1e-12 else 0.0
    return {
        "U_shape": list(U.shape),
        "Sigma_shape": [int(S.shape[0])],
        "Vt_shape": list(Vt.shape),
        "frobenius_error": frob_error,
        "relative_frobenius_error": rel_error,
    }


def least_squares_reconstruct(
    basis_matrix: np.ndarray, mean_vector: np.ndarray, target_vector: np.ndarray
) -> dict:
    """
    Solve the overdetermined system B * c = (x - mu) in the least-squares sense
    using scipy.linalg.lstsq / np.linalg.lstsq, where B has shape (D, k).
    """
    B = np.asarray(basis_matrix, dtype=np.float64)
    mu = np.asarray(mean_vector, dtype=np.float64).ravel()
    x = np.asarray(target_vector, dtype=np.float64).ravel()

    b = x - mu
    if B.size == 0 or B.shape[1] == 0:
        return {
            "coefficients": [],
            "reconstructed_vector": mu,
            "l2_error": float(np.linalg.norm(b)),
            "relative_error": 1.0,
            "residual_norm": float(np.linalg.norm(b)),
        }

    coeffs, residuals, _, _ = np.linalg.lstsq(B, b, rcond=None)
    reconstructed = mu + B @ coeffs
    diff = x - reconstructed
    l2_error = float(np.linalg.norm(diff))
    x_norm = float(np.linalg.norm(x))
    rel_error = l2_error / x_norm if x_norm > 1e-12 else 0.0

    # Also verify normal equations B^T B c = B^T b
    gram_system_residual = float(np.linalg.norm((B.T @ B) @ coeffs - (B.T @ b)))

    return {
        "coefficients": [float(c) for c in coeffs],
        "reconstructed_vector": reconstructed,
        "l2_error": l2_error,
        "relative_error": rel_error,
        "normal_equation_residual": gram_system_residual,
    }


class EigenfaceModel:
    """
    Explicit PCA/SVD Eigenfaces model for face recognition and mathematical analysis.
    """

    def __init__(self, n_components: int = 15, image_shape: tuple[int, int] = (64, 64)):
        self.n_components_requested = int(n_components)
        self.image_shape = image_shape
        self.feature_dim = image_shape[0] * image_shape[1]

        self.is_fitted = False
        self.mean_face: np.ndarray | None = None  # shape (D,)
        self.X_raw: np.ndarray | None = None      # shape (N, D)
        self.X_centered: np.ndarray | None = None # shape (N, D)
        self.U: np.ndarray | None = None          # shape (N, r)
        self.singular_values: np.ndarray | None = None  # shape (r,)
        self.Vt: np.ndarray | None = None         # shape (r, D)
        self.eigenvalues: np.ndarray | None = None      # shape (r,)
        self.explained_variance_ratio: np.ndarray | None = None
        self.cumulative_variance_ratio: np.ndarray | None = None
        self.components: np.ndarray | None = None       # shape (k, D)
        self.projections: np.ndarray | None = None      # shape (N, k)
        self.labels: list[str] = []
        self.names: list[str] = []
        self.image_ids: list[int] = []

    def fit(
        self,
        face_vectors: np.ndarray,
        labels: list[str],
        names: list[str] | None = None,
        image_ids: list[int] | None = None,
        n_components: int | None = None,
    ) -> "EigenfaceModel":
        """
        Fit PCA/SVD model on N flattened face vectors of dimension D.
        """
        X = np.asarray(face_vectors, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] == 0:
            raise ValueError("face_vectors must be a non-empty 2D array of shape (N, D)")

        n_samples, n_features = X.shape
        self.feature_dim = n_features
        self.X_raw = X
        self.labels = list(labels)
        self.names = list(names) if names is not None else list(labels)
        self.image_ids = list(image_ids) if image_ids is not None else list(range(n_samples))

        # Step 1: Mean face vector mu = (1/N) * sum(x_i)
        self.mean_face = np.mean(X, axis=0)

        # Step 2: Mean centering X_c = X - 1 * mu^T
        self.X_centered = X - self.mean_face

        # Step 3: Singular Value Decomposition: X_c = U * Sigma * V^T
        U, S, Vt = np.linalg.svd(self.X_centered, full_matrices=False)
        self.U = U
        self.singular_values = S
        self.Vt = Vt

        # Step 4: Eigenvalues of covariance matrix C = (1 / (N - 1)) * X_c^T X_c
        denom = max(n_samples - 1, 1)
        self.eigenvalues = (S ** 2) / float(denom)

        total_var = float(np.sum(self.eigenvalues))
        if total_var > 1e-12:
            self.explained_variance_ratio = self.eigenvalues / total_var
        else:
            self.explained_variance_ratio = np.zeros_like(self.eigenvalues)
        self.cumulative_variance_ratio = np.cumsum(self.explained_variance_ratio)

        # Step 5: Select top k principal components (Eigenfaces)
        req_k = n_components if n_components is not None else self.n_components_requested
        k = max(1, min(int(req_k), Vt.shape[0]))
        self.n_components_requested = k
        self.components = Vt[:k, :]  # shape (k, D)

        # Step 6: Project training faces into k-dimensional eigenspace: Z = X_c * V_k
        self.projections = self.X_centered @ self.components.T  # shape (N, k)
        self.is_fitted = True
        return self

    def project(self, face_vector: np.ndarray, k: int | None = None) -> np.ndarray:
        """Project a single flattened face vector into the reduced k-dimensional space."""
        if not self.is_fitted or self.mean_face is None or self.Vt is None:
            raise RuntimeError("EigenfaceModel is not fitted yet.")
        x = np.asarray(face_vector, dtype=np.float64).ravel()
        centered = x - self.mean_face
        use_k = min(k if k is not None else self.components.shape[0], self.Vt.shape[0])
        basis = self.Vt[:use_k, :]
        return basis @ centered

    def reconstruct(self, face_vector: np.ndarray, k: int | None = None) -> dict:
        """Reconstruct a face vector using top k eigenfaces via least-squares."""
        if not self.is_fitted or self.mean_face is None or self.Vt is None:
            raise RuntimeError("EigenfaceModel is not fitted yet.")
        use_k = max(1, min(k if k is not None else self.components.shape[0], self.Vt.shape[0]))
        B = self.Vt[:use_k, :].T  # shape (D, k)
        return least_squares_reconstruct(B, self.mean_face, face_vector)

    def recognize(
        self,
        face_vector: np.ndarray,
        cosine_threshold: float = 0.72,
        euclidean_threshold: float = 45.0,
    ) -> dict:
        """
        Compare a query face vector against all registered projections
        using Cosine Similarity and Euclidean Distance.
        """
        if not self.is_fitted or self.projections is None or len(self.labels) == 0:
            return {
                "recognized": False,
                "student_id": None,
                "student_name": "Unknown",
                "cosine_similarity": 0.0,
                "euclidean_distance": float("inf"),
                "confidence": 0.0,
                "reason": "No registered face model available.",
            }

        query_proj = self.project(face_vector)

        # Evaluate against every stored training projection and aggregate per student
        best_idx = -1
        best_cos = -1.0
        best_euc = float("inf")
        candidate_scores = []

        for idx in range(self.projections.shape[0]):
            ref_proj = self.projections[idx]
            cos_sim = cosine_similarity(query_proj, ref_proj)
            euc_dist = euclidean_distance(query_proj, ref_proj)
            candidate_scores.append(
                {
                    "student_id": self.labels[idx],
                    "student_name": self.names[idx],
                    "cosine_similarity": cos_sim,
                    "euclidean_distance": euc_dist,
                }
            )
            if cos_sim > best_cos:
                best_cos = cos_sim
                best_euc = euc_dist
                best_idx = idx

        # Also check nearest Euclidean match
        min_euc_idx = int(np.argmin([c["euclidean_distance"] for c in candidate_scores]))
        min_euc_dist = candidate_scores[min_euc_idx]["euclidean_distance"]

        # Positive match requires passing cosine similarity threshold AND Euclidean bound
        recognized = bool(
            best_idx >= 0
            and best_cos >= cosine_threshold
            and best_euc <= euclidean_threshold
        )

        # Normalized confidence percentage (0 to 100)
        cos_part = max(0.0, min(1.0, (best_cos + 1.0) / 2.0))
        euc_part = max(0.0, min(1.0, 1.0 - (best_euc / max(euclidean_threshold * 1.5, 1e-6))))
        confidence = round(float((0.7 * cos_part + 0.3 * euc_part) * 100.0), 2)

        if recognized:
            return {
                "recognized": True,
                "student_id": self.labels[best_idx],
                "student_name": self.names[best_idx],
                "cosine_similarity": round(float(best_cos), 4),
                "euclidean_distance": round(float(best_euc), 4),
                "confidence": confidence,
                "query_projection": [float(v) for v in query_proj],
                "top_matches": sorted(
                    candidate_scores, key=lambda c: c["cosine_similarity"], reverse=True
                )[:5],
            }

        return {
            "recognized": False,
            "student_id": None,
            "student_name": "Unknown",
            "closest_candidate": self.labels[best_idx] if best_idx >= 0 else None,
            "cosine_similarity": round(float(best_cos), 4),
            "euclidean_distance": round(float(best_euc), 4),
            "min_euclidean_distance": round(float(min_euc_dist), 4),
            "confidence": confidence,
            "query_projection": [float(v) for v in query_proj],
            "reason": (
                f"Similarity {best_cos:.3f} < {cosine_threshold:.2f} or "
                f"Distance {best_euc:.2f} > {euclidean_threshold:.2f}"
            ),
            "top_matches": sorted(
                candidate_scores, key=lambda c: c["cosine_similarity"], reverse=True
            )[:5],
        }

    def verify_gram_eigen_duality(self) -> dict:
        """
        Explicitly compute eigenvalues/eigenvectors of the N x N Gram matrix
        G = (1 / (N - 1)) * X_c X_c^T using scipy.linalg.eigh and compare
        with eigenvalues derived from SVD singular values.
        """
        if not self.is_fitted or self.X_centered is None or self.eigenvalues is None:
            return {}
        n_samples = self.X_centered.shape[0]
        denom = max(n_samples - 1, 1)
        gram = (self.X_centered @ self.X_centered.T) / float(denom)
        gram_evals, _ = scipy_linalg.eigh(gram)
        gram_evals_desc = np.sort(np.maximum(gram_evals, 0.0))[::-1]
        max_diff = float(np.max(np.abs(gram_evals_desc[: len(self.eigenvalues)] - self.eigenvalues)))
        return {
            "gram_shape": list(gram.shape),
            "gram_eigenvalues": [float(v) for v in gram_evals_desc],
            "svd_eigenvalues": [float(v) for v in self.eigenvalues],
            "max_eigenvalue_discrepancy": max_diff,
        }
