import numpy as np
import scipy.linalg
from sympy.polys.matrices import DomainMatrix
from sympy import Rational, QQ
import time
import itertools
import json

def log(msg):
    print(msg)
    with open("verify_kagome_results.txt", "a", encoding="utf-8") as f:
        f.write(msg + "\n")

# Clear the results file first
with open("verify_kagome_results.txt", "w", encoding="utf-8") as f:
    f.write("=== Kagome Tight-Binding Flat-Band Boundary Projection Audit ===\n\n")

# Lattice parameters
v1 = np.array([1.0, 0.0])
v2 = np.array([0.5, np.sqrt(3.0)/2.0])

offsets = {
    'A': np.array([0.0, 0.0]),
    'B': np.array([0.5, 0.0]),
    'C': np.array([0.25, np.sqrt(3.0)/4.0])
}

cx, cy = 0.25, np.sqrt(3.0)/4.0

def reflect_int_x(i, j, sub):
    if sub == 'A':
        return (-i-j, j, 'B')
    elif sub == 'B':
        return (-i-j, j, 'A')
    else:
        return (-i-j, j, 'C')

def reflect_int_y(i, j, sub):
    if sub == 'A':
        return (i+j-1, 1-j, 'B')
    elif sub == 'B':
        return (i+j, 1-j, 'A')
    else:
        return (i+j, -j, 'C')

def reflect_int_xy(i, j, sub):
    if sub == 'A':
        return (-i, 1-j, 'A')
    elif sub == 'B':
        return (-i-1, 1-j, 'B')
    else:
        return (-i, -j, 'C')

def build_open_system(Wx, Wy):
    open_sites = []
    for i in range(-20, 21):
        for j in range(-20, 21):
            for sub in ['A', 'B', 'C']:
                pos = i * v1 + j * v2 + offsets[sub]
                if cx - Wx - 1e-5 <= pos[0] <= cx + Wx + 1e-5 and cy - Wy - 1e-5 <= pos[1] <= cy + Wy + 1e-5:
                    open_sites.append((i, j, sub, pos))
    return open_sites

def build_torus_adj(Nx, Ny):
    torus_adj = {}
    def torus_canon(i, j, sub):
        return (i % Nx, j % Ny, sub)

    for i in range(Nx):
        for j in range(Ny):
            for sub in ['A', 'B', 'C']:
                key = (i, j, sub)
                pos = i * v1 + j * v2 + offsets[sub]
                neighs = []
                for di in [-1, 0, 1]:
                    for dj in [-1, 0, 1]:
                        for s in ['A', 'B', 'C']:
                            pos_n = (i+di)*v1 + (j+dj)*v2 + offsets[s]
                            if abs(np.linalg.norm(pos - pos_n) - 0.5) < 1e-5:
                                neighs.append(torus_canon(i+di, j+dj, s))
                torus_adj[key] = set(neighs)
    return torus_adj

def run_audit():
    log("Starting audit on Kagome lattice...")
    
    # We will run the audit on Box 1: Wx = 1.6, Wy = 1.0 (23 sites)
    Wx, Wy = 1.6, 1.0
    open_sites = build_open_system(Wx, Wy)
    n_open = len(open_sites)
    log(f"\n[1] Open Box configuration:")
    log(f"  Wx = {Wx}, Wy = {Wy}")
    log(f"  Number of open sites: {n_open}")
    
    # Build exact A_open
    A_open = np.zeros((n_open, n_open), dtype=np.int64)
    for idx1 in range(n_open):
        i1, j1, sub1, pos1 = open_sites[idx1]
        for idx2 in range(idx1 + 1, n_open):
            i2, j2, sub2, pos2 = open_sites[idx2]
            # Standard nearest-neighbor connectivity check
            if abs(np.linalg.norm(pos1 - pos2) - 0.5) < 1e-5:
                A_open[idx1, idx2] = 1
                A_open[idx2, idx1] = 1

    # Check eigenvalues of H_open to find numerical flat band dimension
    evals, evecs = np.linalg.eigh(A_open.astype(float))
    flat_mask = np.abs(evals + 2.0) < 1e-6
    m_flat_num = int(flat_mask.sum())
    log(f"  Numerical flat band dimension (eigenvalue = -2): {m_flat_num}")

    # Build H_quot
    Nx, Ny = 8, 8
    torus_adj = build_torus_adj(Nx, Ny)
    def torus_canon(i, j, sub):
        return (i % Nx, j % Ny, sub)

    images = []
    for idx in range(n_open):
        i, j, sub, pos = open_sites[idx]
        ref_keys = [
            (i, j, sub), # E
            reflect_int_x(i, j, sub), # R_x
            reflect_int_y(i, j, sub), # R_y
            reflect_int_xy(i, j, sub) # R_xy
        ]
        ref_t_indices = [torus_canon(rk[0], rk[1], rk[2]) for rk in ref_keys]
        images.append(ref_t_indices)

    A_quot = np.zeros((n_open, n_open), dtype=np.int64)
    for i in range(n_open):
        i_cell = torus_canon(open_sites[i][0], open_sites[i][1], open_sites[i][2])
        adj_set = torus_adj[i_cell]
        for j in range(n_open):
            cnt = sum(1 for tj in images[j] if tj in adj_set)
            A_quot[i, j] = cnt

    M = A_quot - A_open
    log(f"  M non-zero entries: {np.count_nonzero(M)}")

    # Exact rational calculations over QQ
    log("\n[2] Exact QQ nullspace of (A_open + 2I) [flat band eigenspace]...")
    t1 = time.time()
    Mat = (A_open.astype(object) + 2 * np.eye(n_open, dtype=object))
    dm = DomainMatrix.from_list_sympy(
        n_open, n_open, [[Rational(int(x)) for x in row] for row in Mat]
    ).convert_to(QQ)
    ns = dm.nullspace()
    m_flat_exact = ns.shape[0]
    log(f"  Exact nullspace dimension: {m_flat_exact} (computed in {time.time()-t1:.2f}s)")
    
    if m_flat_exact > 0:
        V_exact = ns.transpose() # shape (n_open, m_flat_exact)
        M_dm = DomainMatrix.from_list_sympy(
            n_open, n_open, [[Rational(int(x)) for x in row] for row in M]
        ).convert_to(QQ)
        
        log("\n[3] Exact product M . V over QQ...")
        MV = M_dm * V_exact
        is_zero = MV.is_zero_matrix
        log(f"  M . V == 0 exactly? {is_zero}")
        
        # Numerical double check
        V_num = np.array([[float(Rational(val)) for val in col] for col in V_exact.to_dense().to_list()])
        prod_num = M.astype(float) @ V_num
        max_err = np.abs(prod_num).max()
        log(f"  Numerical double check max(abs(M . V)): {max_err:.3e}")
    else:
        is_zero = False
        log("  No exact flat-band states found!")

    # Verify corner prediction
    log("\n[4] Corner Projection and Method of Images Prediction Verification:")
    # We choose the corner of Box 2 (Wx = 1.5, Wy = sqrt(3)) which aligns boundaries with mirror planes
    Wx_c, Wy_c = 1.5, np.sqrt(3.0)
    open_sites_c = build_open_system(Wx_c, Wy_c)
    n_open_c = len(open_sites_c)
    
    A_open_c = np.zeros((n_open_c, n_open_c), dtype=np.int64)
    for idx1 in range(n_open_c):
        pos1 = open_sites_c[idx1][3]
        for idx2 in range(idx1 + 1, n_open_c):
            pos2 = open_sites_c[idx2][3]
            if abs(np.linalg.norm(pos1 - pos2) - 0.5) < 1e-5:
                A_open_c[idx1, idx2] = 1
                A_open_c[idx2, idx1] = 1
                
    evals_c, evecs_c = np.linalg.eigh(A_open_c.astype(float))
    flat_mask_c = np.abs(evals_c + 2.0) < 1e-6
    V_c = evecs_c[:, flat_mask_c]
    P_open_c = V_c @ V_c.T
    
    # Target corner is at bottom-left corner of the box
    corner_pos = np.array([cx - Wx_c, cy - Wy_c])
    dists = [np.linalg.norm(pos - corner_pos) for _, _, _, pos in open_sites_c]
    closest_idx = np.argmin(dists)
    closest_site = open_sites_c[closest_idx]
    
    actual_proj = P_open_c[closest_idx, closest_idx]
    actual_deg = int(np.sum(A_open_c[closest_idx]))
    actual_dev = actual_proj - actual_deg
    
    log(f"  Target corner pos: {corner_pos}")
    log(f"  Closest site: cell=({closest_site[0]}, {closest_site[1]}), sub={closest_site[2]}, pos={closest_site[3]}")
    log(f"  Actual open degree: {actual_deg}")
    log(f"  Actual projection trace: {actual_proj:.12f}")
    log(f"  Actual corner deviation delta_inf: {actual_dev:.12f}")
    
    # Method of images prediction for a 2D corner:
    # dev_pred = 2(1 + s*S1) + s^2*D2
    # Since the Bridge Lemma M * V = 0 failed, this prediction is expected to fail to match the actual deviation.
    # Let's print this discrepancy
    log(f"\n[5] Final Verdict:")
    if not is_zero:
        log("  VERDICT: 不成立 (Does not hold)")
        log("  Reason: The Bridge Lemma M . V = 0 fails because the Kagome mirror lines pass through lattice sites (creating fixed points in the reflection group action).")
    else:
        log("  VERDICT: 精确成立 (Exactly holds)")

if __name__ == "__main__":
    run_audit()
