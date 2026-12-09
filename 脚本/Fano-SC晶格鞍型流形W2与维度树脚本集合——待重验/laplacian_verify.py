"""
Verification of Laplacian eigenvalues on W^2 under PSL(2,7)
"""
import numpy as np

# === §1 Define W^2 Geometry ===
# 7 Vertices
vertices = [
    np.array([1, 0, 0]),
    np.array([0, 1, 0]),
    np.array([1, 1, 0]),
    np.array([0, 0, 1]),
    np.array([1, 0, 1]),
    np.array([0, 1, 1]),
    np.array([1, 1, 1])
]

# 21 Edges
edges = []
for i in range(7):
    for j in range(i+1, 7):
        edges.append((i, j))

# 7 Faces (Fano lines)
faces = [
    (0, 1, 2),
    (0, 3, 4),
    (1, 3, 5),
    (2, 3, 6),
    (0, 5, 6),
    (1, 4, 6),
    (2, 4, 5)
]

# === §2 Construct Boundary Operators ===
d1 = np.zeros((7, 21))
for col_idx, (i, j) in enumerate(edges):
    d1[i, col_idx] = -1
    d1[j, col_idx] = 1

d2 = np.zeros((21, 7))
edge_to_idx = {e: idx for idx, e in enumerate(edges)}

for col_idx, (i, j, k) in enumerate(faces):
    e_jk = edge_to_idx[(j, k)]
    e_ik = edge_to_idx[(i, k)]
    e_ij = edge_to_idx[(i, j)]
    
    d2[e_jk, col_idx] = 1
    d2[e_ik, col_idx] = -1
    d2[e_ij, col_idx] = 1

# === §3 Hodge Projections ===
P_im_d1_star = d1.T @ np.linalg.pinv(d1 @ d1.T) @ d1
P_im_d2 = d2 @ np.linalg.inv(d2.T @ d2) @ d2.T
P_H1 = np.eye(21) - P_im_d1_star - P_im_d2

# === §4 1-Laplacian ===
Delta = d1.T @ d1 + d2 @ d2.T

# === §5 Eigenvalue decomposition ===
print("="*60)
print("Discrete Laplacian Delta = d1* d1 + d2 d2* Verification")
print("="*60)

# Compute eigenvalues and eigenvectors of Delta
eigenvalues, eigenvectors = np.linalg.eigh(Delta)

# Round eigenvalues for clean viewing (since they should be integers/rationals)
print("\nRaw eigenvalues of Delta on C1:")
for val in sorted(eigenvalues):
    print(f"  {val:.6f}")

# Check action on each Hodge subspace
print("\nVerifying Schur's Lemma on Hodge subspaces:")

# 1. Gradient space (rho_6, dimension 6)
# Delta should act as lambda_6 * I on im(d1*)
# We can check the matrix product Delta @ P_im_d1_star
Delta_P_im_d1_star = Delta @ P_im_d1_star
# Since P_im_d1_star projects onto the 6D space, Delta_P_im_d1_star should be lambda_6 * P_im_d1_star
# We can find lambda_6 by taking the trace of Delta @ P_im_d1_star divided by trace of P_im_d1_star (which is 6)
lambda_6 = np.trace(Delta_P_im_d1_star) / 6.0
err_6 = np.linalg.norm(Delta_P_im_d1_star - lambda_6 * P_im_d1_star)
print(f"  Gradient subspace (rho_6):")
print(f"    Expected scalar eigenvalue lambda_6 = {lambda_6:.4f}")
print(f"    Schur scalar mapping error norm: {err_6:.2e}")

# 2. Potential / Boundary space (rho_7, dimension 7)
Delta_P_im_d2 = Delta @ P_im_d2
lambda_7 = np.trace(Delta_P_im_d2) / 7.0
err_7 = np.linalg.norm(Delta_P_im_d2 - lambda_7 * P_im_d2)
print(f"  Boundary subspace (rho_7):")
print(f"    Expected scalar eigenvalue lambda_7 = {lambda_7:.4f}")
print(f"    Schur scalar mapping error norm: {err_7:.2e}")

# 3. Harmonic space (rho_8, dimension 8)
Delta_P_H1 = Delta @ P_H1
lambda_8 = np.trace(Delta_P_H1) / 8.0
err_8 = np.linalg.norm(Delta_P_H1)
print(f"  Harmonic subspace (rho_8):")
print(f"    Expected scalar eigenvalue lambda_8 = {lambda_8:.4f}")
print(f"    Schur scalar mapping error norm: {err_8:.2e}")

print("\n" + "="*60)
print("Detail matrices verification:")
print(f"  Trace(d1^T * d1) = {np.trace(d1.T @ d1):.1f}")
print(f"  Trace(d2 * d2^T) = {np.trace(d2 @ d2.T):.1f}")
print(f"  Total Trace(Delta) = {np.trace(Delta):.1f}")
print("="*60)
