# -*- coding: utf-8 -*-
"""
verify_open_boundary_gap_modular.py
"""
import sys
import io
import itertools
import time
import os
from collections import defaultdict
from math import gcd
import numpy as np
from sympy import Rational
from sympy.polys.matrices import DomainMatrix
from sympy.polys.domains import GF

# Force UTF-8 output
if hasattr(sys.stdout, 'buffer') and getattr(sys.stdout, 'encoding', '').lower() != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# Results path
script_dir = os.path.dirname(os.path.abspath(__file__))
results_path = os.path.join(script_dir, "verify_open_boundary_gap_modular_results.txt")

_LOG = []
def log(s=""):
    print(s)
    _LOG.append(s)
    with open(results_path, 'w', encoding='utf-8') as f:
        f.write("\n".join(_LOG) + "\n")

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

def check_L(L, den_primes, m_Q):
    log(f"\n============================================================\nVERIFYING L = {L} (m_Q = {m_Q})\n============================================================")
    body_centers, cube_corners = build_bcc_lattice(L)
    simplices = build_simplices(body_centers, cube_corners)
    faces = build_faces(simplices)
    A_int = build_adjacency_matrix_int(faces)
    n = A_int.shape[0]
    
    # B = A + 3I
    B = A_int.copy()
    for i in range(n):
        B[i, i] += 3
        
    log(f"Matrix size: {n}x{n}")
    
    missing = []
    for p in sorted(list(den_primes)):
        t0 = time.time()
        # Compute nullspace of B mod p
        B_list = [[int(x) % p for x in row] for row in B]
        dm_p = DomainMatrix.from_list_sympy(n, n, B_list).convert_to(GF(p))
        ns_p = dm_p.nullspace()
        m_p = ns_p.shape[0]
        t1 = time.time()
        
        divides = (m_p > m_Q)
        log(f"  p = {p:<6}: nullspace dim over GF(p) = {m_p:<4} -> divides D({L})? {divides} (time: {t1-t0:.3f}s)")
        if not divides:
            missing.append(p)
            
    if missing:
        log(f"\nVERDICT FOR L = {L}: MISMATCH. Primes in denominator that DO NOT divide D(L): {missing}")
    else:
        log(f"\nVERDICT FOR L = {L}: MATCH. All denominator primes divide D(L).")

def main():
    actual_den_primes = {
        3: {2, 3, 5, 7, 11, 13, 17, 41},
        4: {2, 7, 17, 79, 103, 577, 647, 1471, 5153},
        5: {7, 11, 19, 29, 41, 59, 73, 101, 109, 131, 181, 191, 349, 821, 4051, 5051, 5059, 5431, 192499}
    }
    
    m_Q = {3: 108, 4: 288, 5: 600}
    
    check_L(3, actual_den_primes[3], m_Q[3])
    check_L(4, actual_den_primes[4], m_Q[4])
    check_L(5, actual_den_primes[5], m_Q[5])

if __name__ == "__main__":
    main()
