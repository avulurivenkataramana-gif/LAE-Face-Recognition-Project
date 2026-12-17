# 3. Mathematical Modelling & 4. Mathematical Formulas

## 3. Mathematical Modelling

### 3.1 Digital Image as a Matrix and Vector
A grayscale face image normalized to $H \times W$ pixels (here $64 \times 64$) is a 2D matrix:
$$I \in \mathbb{R}^{64 \times 64}$$
Flattening $I$ row-by-row produces a column vector in a $D = 4096$-dimensional Euclidean vector space:
$$x_i = \text{vec}(I_i) \in \mathbb{R}^{4096}$$

### 3.2 Training Data Matrix & Vector Space
Given $N$ registered face vectors $\{x_1, x_2, \dots, x_N\}$, we stack them as rows to form the training data matrix:
$$X \in \mathbb{R}^{N \times D}$$

### 3.3 Mean Centering
The mean face vector $\mu \in \mathbb{R}^D$ and centered data matrix $X_c \in \mathbb{R}^{N \times D}$ are:
$$\mu = \frac{1}{N} \sum_{i=1}^{N} x_i, \qquad X_c = X - \mathbf{1}_N \mu^T$$

### 3.4 Singular Value Decomposition (SVD) & Covariance Eigenvalues
Applying thin SVD to $X_c$:
$$X_c = U \Sigma V^T$$
where:
- $U \in \mathbb{R}^{N \times r}$ has orthonormal left singular vectors ($U^T U = I_r$),
- $\Sigma = \text{diag}(\sigma_1, \sigma_2, \dots, \sigma_r)$ contains singular values $\sigma_1 \ge \sigma_2 \ge \dots \ge \sigma_r \ge 0$,
- $V^T \in \mathbb{R}^{r \times D}$ has orthonormal rows representing the **Eigenfaces**.

The sample covariance matrix is $C = \frac{1}{N-1} X_c^T X_c \in \mathbb{R}^{D \times D}$. Substituting $X_c = U \Sigma V^T$:
$$C = \frac{1}{N-1} V \Sigma^2 V^T$$
Thus, the eigenvalues of $C$ are $\lambda_i = \frac{\sigma_i^2}{N-1}$ and the eigenvectors are the columns of $V$.

### 3.5 Gram Matrix Duality
Instead of diagonalizing the $4096 \times 4096$ matrix $C$, we can diagonalize the $N \times N$ Gram matrix:
$$G = \frac{1}{N-1} X_c X_c^T$$
which shares the exact same non-zero eigenvalues $\lambda_i$.

### 3.6 Linear Independence & Rank
The numerical rank $r = \text{rank}(X_c)$ is the count of singular values $\sigma_i > \max(N, D) \cdot \epsilon \cdot \sigma_1$. Because mean-centering imposes $\sum_{i=1}^N (x_i - \mu) = 0$, at most $N - 1$ centered face vectors are linearly independent.

---

## 4. Core Mathematical Formulas

1. **Explained Variance Ratio (EVR):**
   $$\text{EVR}_i = \frac{\lambda_i}{\sum_{j=1}^r \lambda_j}, \qquad \text{CEV}_k = \sum_{i=1}^k \text{EVR}_i$$

2. **PCA Subspace Projection ($k \ll D$):**
   $$z = V_k^T (x - \mu) \in \mathbb{R}^k$$

3. **Cosine Similarity:**
   $$\cos(\theta) = \frac{z_q \cdot z_i}{\|z_q\|_2 \|z_i\|_2}$$

4. **Euclidean ($L_2$) Distance:**
   $$d_2(z_q, z_i) = \|z_q - z_i\|_2 = \sqrt{\sum_{j=1}^k (z_{q,j} - z_{i,j})^2}$$

5. **Least-Squares Reconstruction (System of Linear Equations):**
   Solving $B c \approx (x - \mu)$ where $B = V_k \in \mathbb{R}^{D \times k}$:
   $$\hat{c} = \arg\min_{c \in \mathbb{R}^k} \|B c - (x - \mu)\|_2, \qquad \hat{x} = \mu + B \hat{c}$$
   Reconstruction error: $E_{\text{recon}} = \|x - \hat{x}\|_2$.

6. **Attendance Percentage:**
   $$\text{Attendance \%} = \frac{\text{Days Present}}{\text{Total Working Days}} \times 100$$

### Numerical Example (From Our Dataset)
With $N = 15$ registered faces at $64 \times 64$ resolution ($D = 4096$) and $k = 15$ components:
- Compression ratio: $4096 / 15 \approx 273.07 : 1$
- SVD Frobenius reconstruction error $\|X_c - U \Sigma V^T\|_F < 10^{-10}$
- Gram vs SVD maximum eigenvalue discrepancy $< 10^{-8}$
