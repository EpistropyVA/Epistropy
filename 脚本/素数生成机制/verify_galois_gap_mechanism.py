# -*- coding: utf-8 -*-
"""
verify_galois_gap_mechanism.py
"""
import sys
import io
import itertools
import time
from fractions import Fraction
from collections import defaultdict
from math import gcd
import numpy as np
import mpmath
from sympy import primefactors, factorint

# Force UTF-8 output
if hasattr(sys.stdout, 'buffer') and getattr(sys.stdout, 'encoding', '').lower() != 'utf-8':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# Reuse logic from prime_generation_L_scan.py
def build_oh_ops():
    ops = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            mat = np.zeros((3, 3), dtype=int)
            for col, (row, s) in enumerate(zip(perm, signs)):
                mat[row, col] = s
            ops.append(mat)
    return ops

OH_OPS = build_oh_ops()

def build_bcc_lattice(L):
    return list(itertools.product(range(L), repeat=3))

def enumerate_simplex_faces(bc_ijk, L):
    i, j, k = bc_ijk
    bc_v = ('bc', i, j, k)
    orig_corners = []
    for dx, dy, dz in itertools.product((0, 1), repeat=3):
        ox, oy, oz = i + dx, j + dy, k + dz
        wx, wy, wz = ox % L, oy % L, oz % L
        orig_corners.append(((ox + oy + oz) % 2, ('c', wx, wy, wz)))
    even_corners = [v for (par, v) in orig_corners if par == 0]
    odd_corners  = [v for (par, v) in orig_corners if par == 1]
    faces = []
    for tet_corners in (even_corners, odd_corners):
        simplex_verts = [bc_v] + tet_corners
        for combo in itertools.combinations(simplex_verts, 3):
            faces.append(frozenset(combo))
    return faces

def translate_vertex(v, shift, L):
    si, sj, sk = shift
    if v[0] == 'bc':
        _, i, j, k = v
        return ('bc', (i + si) % L, (j + sj) % L, (k + sk) % L)
    else:
        _, cx, cy, cz = v
        return ('c', (cx + si) % L, (cy + sj) % L, (cz + sk) % L)

def translate_face(face, shift, L):
    return frozenset(translate_vertex(v, shift, L) for v in face)

def build_all_faces(body_centers, L):
    ref_bc = (0, 0, 0)
    ref_faces = enumerate_simplex_faces(ref_bc, L)
    face_to_idx = {}
    bc_face_indices = []
    global_idx = 0
    for bc_ijk in body_centers:
        local_indices = []
        for ref_face in ref_faces:
            shifted_face = translate_face(ref_face, bc_ijk, L)
            if shifted_face not in face_to_idx:
                face_to_idx[shifted_face] = global_idx
                global_idx += 1
            local_indices.append(face_to_idx[shifted_face])
        bc_face_indices.append(local_indices)
    return face_to_idx, bc_face_indices, ref_faces

def build_adjacency_matrix(face_to_idx):
    N = len(face_to_idx)
    A = np.zeros((N, N), dtype=float)
    all_faces_list = [None] * N
    for face, idx in face_to_idx.items():
        all_faces_list[idx] = face
    vertex_to_faces = defaultdict(set)
    for face, idx in face_to_idx.items():
        for v in face:
            vertex_to_faces[v].add(idx)
    candidate_pairs = set()
    for fset in vertex_to_faces.values():
        flist = sorted(fset)
        for a in range(len(flist)):
            for b in range(a + 1, len(flist)):
                candidate_pairs.add((flist[a], flist[b]))
    for i, j in candidate_pairs:
        if len(all_faces_list[i] & all_faces_list[j]) == 2:
            A[i, j] = 1.0
            A[j, i] = 1.0
    return A

def build_transfer_blocks(body_centers, bc_face_indices, A_full, L):
    n_bc = len(body_centers)
    reorder = []
    for bc_idx in range(n_bc):
        reorder.extend(bc_face_indices[bc_idx])
    A_reordered = A_full[np.ix_(reorder, reorder)]
    T = {}
    for j, bc_ijk in enumerate(body_centers):
        Rc = tuple((r + 1) % L - 1 for r in bc_ijk)
        block = A_reordered[:20, j * 20:(j + 1) * 20]
        T[Rc] = T.get(Rc, np.zeros((20, 20))) + block
    return T

def build_H_k(T, k_vec):
    H = np.zeros((20, 20), dtype=complex)
    for R, block in T.items():
        phase = np.exp(1j * np.dot(k_vec, np.array(R, dtype=float)))
        H += phase * block
    return H

def compute_oh_orbits(L):
    remaining = set(itertools.product(range(L), repeat=3))
    orbits = []
    while remaining:
        rep = min(remaining)
        orbit = set()
        n = np.array(rep, dtype=int)
        for M in OH_OPS:
            rotated = tuple(int(x) % L for x in M @ n)
            orbit.add(rotated)
        orbits.append((rep, frozenset(orbit)))
        remaining -= orbit
    orbits.sort(key=lambda x: x[0])
    return orbits

def collect_raw_gap_product_mp(orbit_rep, T, L, dps=80):
    k_vec = np.array([2.0 * np.pi * float(n) / L for n in orbit_rep])
    H = build_H_k(T, k_vec)
    evals = np.linalg.eigvalsh(H)
    non_flat = [e for e in evals if abs(e + 3.0) >= 1e-6]
    
    if not non_flat:
        return mpmath.mpf(0), len(evals), 0
        
    with mpmath.workdps(dps):
        product = mpmath.mpf(1)
        for e in non_flat:
            product *= (mpmath.mpf(e) + 3)
    return product, len(evals) - len(non_flat), len(non_flat)

def run_verification():
    L3 = 3
    body_centers_L3 = build_bcc_lattice(L3)
    face_to_idx_L3, bc_face_indices_L3, _ = build_all_faces(body_centers_L3, L3)
    A_full_L3 = build_adjacency_matrix(face_to_idx_L3)
    T = build_transfer_blocks(body_centers_L3, bc_face_indices_L3, A_full_L3, L3)
    
    actual_den_primes = {
        3: {2, 3, 5, 7, 11, 13, 17, 41},
        4: {2, 7, 17, 79, 103, 577, 647, 1471, 5153},
        5: {7, 11, 19, 29, 41, 59, 73, 101, 109, 131, 181, 191, 349, 821, 4051, 5051, 5059, 5431, 192499}
    }
    
    for L in [3, 4, 5]:
        print(f"\n============================================================\nVERIFYING L = {L}\n============================================================")
        orbits = compute_oh_orbits(L)
        
        # Build Galois classes of Oh orbits
        units = [a for a in range(1, L) if gcd(a, L) == 1]
        orbit_map = {}
        for idx, (rep, orb) in enumerate(orbits):
            for pt in orb:
                orbit_map[pt] = idx
                
        visited = [False] * len(orbits)
        galois_classes = []
        for i in range(len(orbits)):
            if visited[i]:
                continue
            gclass = {i}
            rep_i = orbits[i][0]
            for a in units:
                scaled = tuple((a * x) % L for x in rep_i)
                j = orbit_map.get(scaled)
                if j is not None:
                    gclass.add(j)
            gclass = sorted(gclass)
            for idx in gclass:
                visited[idx] = True
            galois_classes.append(gclass)
            
        print(f"Total orbits: {len(orbits)}")
        print(f"Total Galois classes: {len(galois_classes)}")
        print(f"{'Class Rep':<12} | {'Class Size':<10} | {'Galois Norm Value':<25} | {'Prime Factors'}")
        print("-" * 75)
        
        P_mechanism = set()
        for gc in galois_classes:
            # Multiply gap products over the Galois class
            dps = max(80, len(gc) * 20)
            with mpmath.workdps(dps):
                norm = mpmath.mpf(1)
                for idx in gc:
                    rep = orbits[idx][0]
                    prod, _, _ = collect_raw_gap_product_mp(rep, T, L, dps)
                    norm *= prod
                
                # Convert to rational integer
                norm_rounded = int(mpmath.nint(norm))
                
            if abs(norm_rounded) > 1:
                # Find prime factors
                p_facs = sorted(list(factorint(abs(norm_rounded)).keys()))
                P_mechanism.update(p_facs)
                rep_str = str(orbits[gc[0]][0])
                print(f"{rep_str:<12} | {len(gc):<10} | {norm_rounded:<25} | {p_facs}")
            else:
                rep_str = str(orbits[gc[0]][0])
                print(f"{rep_str:<12} | {len(gc):<10} | {norm_rounded:<25} | []")
                
        print(f"\nUnion of prime factors generated by mechanism (P_mechanism):")
        print(f"  {sorted(list(P_mechanism))}")
        print(f"Actual denominator prime factors of delta({L}):")
        print(f"  {sorted(list(actual_den_primes[L]))}")
        
        missing = [p for p in actual_den_primes[L] if p not in P_mechanism]
        if missing:
            print(f"  VERDICT: MISMATCH. The following prime factors are MISSING from the mechanism output: {missing}")
        else:
            print(f"  VERDICT: MATCH. All actual denominator prime factors are contained in P_mechanism.")

if __name__ == "__main__":
    run_verification()
