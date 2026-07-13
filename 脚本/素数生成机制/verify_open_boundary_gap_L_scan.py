# -*- coding: utf-8 -*-
"""
verify_open_boundary_gap_L_scan.py
"""
import sys
import io
import itertools
import time
from collections import defaultdict
from math import gcd
import numpy as np
import scipy.linalg as la
import mpmath
import sympy
from sympy import Rational, factorint, primefactors
from sympy.polys.matrices import DomainMatrix
from sympy.polys.domains import QQ

# Force UTF-8 output
if hasattr(sys.stdout, 'buffer') and getattr(sys.stdout, 'encoding', '').lower() != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

def build_bcc_lattice(L):
    body_centers = []
    cube_corners = {}
    for i, j, k in itertools.product(range(L), repeat=3):
        bc = (i + 0.5, j + 0.5, k + 0.5)
        body_centers.append(bc)
        corners = []
        for dx, dy, dz in itertools.product((0, 1), repeat=3):
            corners.append((i + dx, j + dy, k + dz))
        cube_corners[bc] = tuple(corners)
    return body_centers, cube_corners

def build_simplices(body_centers, cube_corners):
    simplices = []
    for bc_idx, bc in enumerate(body_centers):
        corners = cube_corners[bc]
        even_tet = [c for c in corners if (c[0] + c[1] + c[2]) % 2 == 0]
        odd_tet = [c for c in corners if (c[0] + c[1] + c[2]) % 2 == 1]
        bc_f = (float(bc[0]), float(bc[1]), float(bc[2]))
        for tet in (even_tet, odd_tet):
            tet_f = [(float(c[0]), float(c[1]), float(c[2])) for c in tet]
            simplex = frozenset([bc_f] + tet_f)
            simplices.append(simplex)
    return simplices

def build_faces(simplices):
    faces_in_order = []
    for s_idx, simplex in enumerate(simplices):
        verts = sorted(simplex)
        for combo in itertools.combinations(verts, 3):
            face = frozenset(combo)
            faces_in_order.append(face)
    return faces_in_order

def build_adjacency_matrix_int(faces):
    n = len(faces)
    ordered_faces = [tuple(sorted(f)) for f in faces]
    vertex_to_faces = defaultdict(set)
    for idx, f in enumerate(ordered_faces):
        for v in f:
            vertex_to_faces[v].add(idx)
    A = np.zeros((n, n), dtype=np.int64)
    face_sets = [frozenset(f) for f in ordered_faces]
    candidate_pairs = set()
    for v, fset in vertex_to_faces.items():
        flist = sorted(fset)
        for a_pos in range(len(flist)):
            for b_pos in range(a_pos + 1, len(flist)):
                candidate_pairs.add((flist[a_pos], flist[b_pos]))
    for i, j in candidate_pairs:
        if len(face_sets[i] & face_sets[j]) == 2:
            A[i, j] = 1
            A[j, i] = 1
    return A

def factor_D_L(L):
    body_centers, cube_corners = build_bcc_lattice(L)
    simplices = build_simplices(body_centers, cube_corners)
    faces = build_faces(simplices)
    A_int = build_adjacency_matrix_int(faces)
    n = A_int.shape[0]
    
    t0 = time.time()
    # 1. Nullspace of A + 3I
    mu = -3
    M = (A_int.astype(object) - mu * np.eye(n, dtype=object))
    dm_int = DomainMatrix.from_list_sympy(
        n, n, [[Rational(int(x)) for x in row] for row in M]
    )
    dm = dm_int.convert_to(QQ)
    ns = dm.nullspace()
    m = ns.shape[0]
    V = ns.transpose()
    t_null = time.time()
    print(f"  [L={L}] Nullspace computed in {t_null - t0:.2f}s, dim = {m}")
    
    # 2. Form B as DomainMatrix over QQ
    B_list = [[Rational(int(A_int[i, j]) + (3 if i == j else 0)) for j in range(n)] for i in range(n)]
    B_dm = DomainMatrix.from_list_sympy(n, n, B_list).convert_to(QQ)
    t_B = time.time()
    print(f"  [L={L}] B matrix built in {t_B - t_null:.2f}s")
    
    # 3. Compute G = V^T V, P0 = V * G_inv * Vt
    Vt = V.transpose()
    G = Vt * V
    t_G = time.time()
    print(f"  [L={L}] Gram matrix computed in {t_G - t_B:.2f}s")
    
    G_inv = G.inv()
    t_Ginv = time.time()
    print(f"  [L={L}] Gram inverse computed in {t_Ginv - t_G:.2f}s")
    
    P0 = V * G_inv * Vt
    t_P0 = time.time()
    print(f"  [L={L}] P0 computed in {t_P0 - t_Ginv:.2f}s")
    
    M = B_dm + P0
    t_M = time.time()
    print(f"  [L={L}] M matrix computed in {t_M - t_P0:.2f}s")
    
    # 4. Convert M to mpmath
    M_sympy = M.to_Matrix()
    
    mpmath.mp.dps = 100
    M_mp = mpmath.matrix(n, n)
    for i in range(n):
        for j in range(n):
            val = M_sympy[i, j]
            M_mp[i, j] = mpmath.mpf(int(val.p)) / mpmath.mpf(int(val.q))
    t_conv = time.time()
    print(f"  [L={L}] M converted to mpmath in {t_conv - t_M:.2f}s")
    
    # 5. Compute det(M) in mpmath
    print(f"  [L={L}] Computing determinant via mpmath...")
    d_val = mpmath.det(M_mp)
    D_L = int(mpmath.nint(d_val))
    sign = 1 if (n - m) % 2 == 0 else -1
    D_L = sign * abs(D_L)
    t_det = time.time()
    print(f"  [L={L}] Determinant computed in {t_det - t_conv:.2f}s")
    
    print(f"  [L={L}] Total time: {t_det - t0:.2f}s")
    return D_L, n, m, A_int

def main():
    actual_den_primes = {
        3: {2, 3, 5, 7, 11, 13, 17, 41},
        4: {2, 7, 17, 79, 103, 577, 647, 1471, 5153},
        5: {7, 11, 19, 29, 41, 59, 73, 101, 109, 131, 181, 191, 349, 821, 4051, 5051, 5059, 5431, 192499}
    }
    
    actual_dens = {
        3: 753512760,
        4: 701462004134974052096,
        5: 127410729674791834541463626533300993401954022909
    }
    
    for L in [3, 4, 5]:
        print(f"\n============================================================\nVERIFYING L = {L}\n============================================================")
        
        D_L, n, m, A_int = factor_D_L(L)
        den = actual_dens[L]
        
        # 1. Divisibility check
        divides = (D_L % den == 0)
        print(f"delta({L}) denominator divides D({L})? {divides}")
        
        D_L_abs = abs(D_L)
        D_L_primes = factorint(D_L_abs)
        
        # 2. Check if all denominator prime factors are in D_L_primes
        missing = [p for p in actual_den_primes[L] if p not in D_L_primes]
        if missing:
            print(f"  VERDICT: MISMATCH. The following prime factors are MISSING from D(L): {missing}")
        else:
            print(f"  VERDICT: DIVIDES EXACTLY. All actual denominator prime factors are contained in D(L).")
            
            # Show prime factors of the cancellation factor D(L) / den
            cancel_factor = D_L_abs // den
            cancel_primes = factorint(cancel_factor)
            print(f"  D({L}) / denominator has prime factors: {sorted(list(cancel_primes.keys()))}")
            
            # Let's map denominator primes to eigenvalues mu of A_int
            print("\n  Mapping denominator prime factors to eigenvalues of A:")
            evals = la.eigvalsh(A_int)
            # Find unique eigenvalues (grouped by 1e-5 tolerance)
            unique_evals = []
            for e in sorted(evals):
                if not unique_evals or abs(e - unique_evals[-1][0]) > 1e-5:
                    unique_evals.append([e, 1])
                else:
                    unique_evals[-1][1] += 1
            
            # For each prime p, we check which unique eigenvalues mu are related to it.
            # Specifically, we check if |mu + 3| (rounded or algebraically evaluated) contains p.
            # For irrationals, we cluster the eigenvalues that belong to the same Galois orbit.
            # A simple heuristic: check if any subset of unique eigenvalues has a product of |mu + 3|^mult
            # that is close to a multiple of p.
            # We will print the list of unique eigenvalues and their |mu + 3| value,
            # and indicate which integer eigenvalues or simple algebraic ones are responsible.
            print(f"    {'Eigenvalue mu':<15} | {'Mult':<5} | {'|mu + 3|':<15} | {'Note'}")
            print("    " + "-" * 55)
            for mu_val, mult in unique_evals:
                gap = abs(mu_val + 3)
                if gap < 1e-5:
                    note = "Flat band (excluded)"
                else:
                    # check if gap is close to integer
                    if abs(gap - round(gap)) < 1e-4:
                        note = f"~ {round(gap)}"
                    elif abs(gap**2 - round(gap**2)) < 1e-4:
                        note = f"~ sqrt({round(gap**2)})"
                    else:
                        note = ""
                print(f"    {mu_val:<15.5f} | {mult:<5} | {gap:<15.5f} | {note}")

if __name__ == "__main__":
    main()
