# 10. Project Report Summary & 11. Viva Questions and Answers

## 10. Project Report Summary

**EigenAttend** is a full-stack Smart Attendance Management System built for a B.Tech Mathematics project on **Linear Algebra**. It bridges theoretical linear algebra and practical software engineering by:
- Representing $64 \times 64$ grayscale facial images as vectors in $\mathbb{R}^{4096}$.
- Computing the mean face $\mu$ and mean-centered data matrix $X_c \in \mathbb{R}^{N \times 4096}$.
- Factorizing $X_c = U \Sigma V^T$ via Singular Value Decomposition to extract orthogonal Eigenfaces without forming a $4096 \times 4096$ covariance matrix.
- Projecting faces into a $k$-dimensional eigenspace and classifying via Cosine Similarity and Euclidean Distance.
- Solving overdetermined least-squares systems $B c \approx x - \mu$ to reconstruct faces and measure residual error.
- Exposing all intermediate matrices, singular values, eigenvalues, and reconstructions interactively in the **Linear Algebra Laboratory**.

---

## 11. Viva Questions and Answers

**Q1. Why do we flatten a 2D image into a 1D vector?**
Flattening a $64 \times 64$ grayscale matrix into a $4096$-dimensional vector allows us to treat every face as a point in the Euclidean vector space $\mathbb{R}^{4096}$, enabling vector addition, mean subtraction, dot products, norms, and matrix factorizations.

**Q2. Why do we use SVD on $X_c$ instead of directly computing the covariance matrix $C = \frac{1}{N-1} X_c^T X_c$?**
$C$ has size $4096 \times 4096$ ($\approx 16.7$ million entries), which is slow and memory-intensive to eigendecompose. Thin SVD $X_c = U \Sigma V^T$ directly yields the top $r \le N$ eigenvectors (rows of $V^T$) and singular values $\sigma_i$ in $O(N^2 D)$ time, where $\lambda_i = \sigma_i^2 / (N-1)$.

**Q3. What is the maximum numerical rank of the mean-centered matrix $X_c$?**
At most $\min(N - 1, D)$, because mean-centering introduces the linear constraint $\sum_{i=1}^N (x_i - \mu) = 0$, removing at least one degree of freedom.

**Q4. What is an Eigenface?**
An Eigenface is a principal eigenvector of the face covariance matrix reshaped back into a $64 \times 64$ image. Together, the top $k$ Eigenfaces form an orthonormal basis spanning the "face space."

**Q5. How are Cosine Similarity and Euclidean Distance different in Eigenface space?**
Euclidean distance measures the straight-line $L_2$ magnitude $\|z_q - z_i\|_2$, which is sensitive to overall vector scaling/lighting. Cosine similarity measures the angle $\cos(\theta)$ between vectors, making it invariant to uniform scaling. Combining both improves robustness.

**Q6. How does least-squares reconstruction relate to systems of linear equations?**
Reconstructing a centered face $b = x - \mu$ from $k$ Eigenfaces $B = V_k \in \mathbb{R}^{D \times k}$ is an overdetermined linear system $B c = b$ ($4096$ equations, $k$ unknowns). Solving $\min_c \|Bc - b\|_2$ gives the projection coefficients $c$, and $\hat{x} = \mu + Bc$ gives the closest approximation in the subspace.

**Q7. Why can basic face detection not prove liveness?**
A 2D Haar Cascade detector only checks for planar intensity patterns (eyes, nose bridge, mouth) and cannot distinguish a live person from a printed photo or phone screen without depth, blink, or motion-challenge liveness checks.
