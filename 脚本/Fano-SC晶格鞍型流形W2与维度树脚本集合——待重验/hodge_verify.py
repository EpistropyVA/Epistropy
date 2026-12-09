"""
Verification of Hodge Decomposition on W^2 under PSL(2,7)
"""
import sys
import io
import itertools
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import numpy as np

# === §1 Generate GL(3, F2) ===
print("1. Generating GL(3, F2) of order 168...")
elements = []
for p in itertools.product([0, 1], repeat=9):
    M = np.array(p).reshape(3, 3)
    det = int(np.round(np.linalg.det(M))) % 2
    if det == 1:
        elements.append(M)
assert len(elements) == 168
print(f"   Successfully generated {len(elements)} matrices.")

# === §2 Conjugacy Classes of GL(3, F2) ===
print("\n2. Computing conjugacy classes...")
classes = [] # list of lists of matrix indices
visited = set()

# Helper to hash matrices
def mat_hash(M):
    return tuple(M.flatten())

mat_to_idx = {mat_hash(M): i for i, M in enumerate(elements)}

for i in range(168):
    if i in visited:
        continue
    g = elements[i]
    # Compute conjugacy class of g
    cc = []
    for x in elements:
        # compute x * g * x^-1 in F2
        # since it's F2, det is 1, inverse can be computed in F2
        # we can compute inverse using numpy and then mod 2
        x_inv = np.linalg.inv(x)
        # adjugate formula for 3x3 over F2: since det = 1, x_inv = adj(x) mod 2
        # we can do it exactly
        x_inv_exact = np.round(x_inv * np.linalg.det(x)).astype(int) % 2
        g_conj = (x @ g @ x_inv_exact) % 2
        idx = mat_to_idx[mat_hash(g_conj)]
        if idx not in cc:
            cc.append(idx)
    classes.append(cc)
    visited.update(cc)

print(f"   Found {len(classes)} conjugacy classes.")
# Sort classes by size, then by element order
def get_order(M):
    power = np.eye(3, dtype=int)
    for k in range(1, 10):
        power = (power @ M) % 2
        if np.array_equal(power, np.eye(3)):
            return k
    return 0

classes_info = []
for idx, cc in enumerate(classes):
    rep = elements[cc[0]]
    order = get_order(rep)
    classes_info.append({
        'index': idx,
        'size': len(cc),
        'order': order,
        'indices': cc
    })

# We want class order: 1, 2, 3, 4, 7a, 7b
# Sort classes_info:
classes_info.sort(key=lambda x: (x['order'], x['size']))
for i, c in enumerate(classes_info):
    print(f"   Class {i+1}: size = {c['size']}, element order = {c['order']}")

# === §3 Define W^2 Geometry ===
# Vertices (e1 to e7)
vertices = [
    np.array([1, 0, 0]), # e1
    np.array([0, 1, 0]), # e2
    np.array([1, 1, 0]), # e3
    np.array([0, 0, 1]), # e4
    np.array([1, 0, 1]), # e5
    np.array([0, 1, 1]), # e6
    np.array([1, 1, 1])  # e7
]

# Map vertex index (0 to 6) to label (e1 to e7)
v_labels = ['e1', 'e2', 'e3', 'e4', 'e5', 'e6', 'e7']

# Edges (21 oriented edges (i, j) with i < j)
edges = []
for i in range(7):
    for j in range(i+1, 7):
        edges.append((i, j))
assert len(edges) == 21

# Faces (7 oriented faces (i, j, k) with i < j < k corresponding to Fano lines)
# Lines: {e1,e2,e3}, {e1,e4,e5}, {e2,e4,e6}, {e3,e4,e7}, {e1,e6,e7}, {e2,e5,e7}, {e3,e5,e6}
# 0-indexed vertex indices:
# {0,1,2}, {0,3,4}, {1,3,5}, {2,3,6}, {0,5,6}, {1,4,6}, {2,4,5}
faces = [
    (0, 1, 2),
    (0, 3, 4),
    (1, 3, 5),
    (2, 3, 6),
    (0, 5, 6),
    (1, 4, 6),
    (2, 4, 5)
]
assert len(faces) == 7

# === §4 Construct Boundary Operators ===
print("\n3. Constructing boundary operators...")
d1 = np.zeros((7, 21))
for col_idx, (i, j) in enumerate(edges):
    d1[i, col_idx] = -1
    d1[j, col_idx] = 1

d2 = np.zeros((21, 7))
edge_to_idx = {e: idx for idx, e in enumerate(edges)}

for col_idx, (i, j, k) in enumerate(faces):
    # boundary of (i,j,k) = (j,k) - (i,k) + (i,j)
    # since i < j < k, (j,k), (i,k), (i,j) are all in sorted order
    e_jk = edge_to_idx[(j, k)]
    e_ik = edge_to_idx[(i, k)]
    e_ij = edge_to_idx[(i, j)]
    
    d2[e_jk, col_idx] = 1
    d2[e_ik, col_idx] = -1
    d2[e_ij, col_idx] = 1

print(f"   d1 shape: {d1.shape}, d2 shape: {d2.shape}")
d1_d2 = d1 @ d2
print(f"   d1 * d2 = 0 matrix norm: {np.linalg.norm(d1_d2)}")
assert np.linalg.norm(d1_d2) < 1e-10

# Ranks
rank_d1 = np.linalg.matrix_rank(d1)
rank_d2 = np.linalg.matrix_rank(d2)
print(f"   Rank(d1) = {rank_d1}")
print(f"   Rank(d2) = {rank_d2}")

# === §5 Hodge Projections on C1 ===
print("\n4. Computing Hodge projections on C1...")
# im(d1*) = im(d1^T)
# projection matrix: P1 = d1^T * (d1 * d1^T)^+ * d1
P_im_d1_star = d1.T @ np.linalg.pinv(d1 @ d1.T) @ d1

# im(d2)
# since d2 is full rank (rank 7), d2^T * d2 is invertible
P_im_d2 = d2 @ np.linalg.inv(d2.T @ d2) @ d2.T

# H1 = ker(d1) \cap ker(d2^T)
# P_H1 = I - P_im_d1_star - P_im_d2
I = np.eye(21)
P_H1 = I - P_im_d1_star - P_im_d2

# Verify orthogonality
print(f"   Tr(P_im_d1_star) = {np.trace(P_im_d1_star):.4f} (should be 6)")
print(f"   Tr(P_im_d2) = {np.trace(P_im_d2):.4f} (should be 7)")
print(f"   Tr(P_H1) = {np.trace(P_H1):.4f} (should be 8)")

# check orth: P_im_d1_star @ P_im_d2 = 0
print(f"   P_im_d1_star * P_im_d2 norm: {np.linalg.norm(P_im_d1_star @ P_im_d2):.4e}")
print(f"   P_im_d1_star * P_H1 norm: {np.linalg.norm(P_im_d1_star @ P_H1):.4e}")
print(f"   P_im_d2 * P_H1 norm: {np.linalg.norm(P_im_d2 @ P_H1):.4e}")

# === §6 Group Actions ===
print("\n5. Constructing representations on C0, C1, C2...")

def get_rep_C0(M):
    # 7x7 permutation matrix
    # M acts on vertex v_i: M*v_i mod 2
    D = np.zeros((7, 7))
    for i in range(7):
        v = vertices[i]
        Mv = (M @ v) % 2
        # find index of Mv in vertices
        for j in range(7):
            if np.array_equal(vertices[j], Mv):
                D[j, i] = 1
                break
    return D

def get_rep_C1(M):
    # 21x21 signed permutation matrix
    # M acts on edge (i, j): M*v_i mod 2, M*v_j mod 2
    D = np.zeros((21, 21))
    for col_idx, (i, j) in enumerate(edges):
        vi = vertices[i]
        vj = vertices[j]
        Mvi = (M @ vi) % 2
        Mvj = (M @ vj) % 2
        
        # find indices
        i_new, j_new = -1, -1
        for idx in range(7):
            if np.array_equal(vertices[idx], Mvi):
                i_new = idx
            if np.array_equal(vertices[idx], Mvj):
                j_new = idx
                
        # find edge index
        if i_new < j_new:
            row_idx = edge_to_idx[(i_new, j_new)]
            D[row_idx, col_idx] = 1
        else:
            row_idx = edge_to_idx[(j_new, i_new)]
            D[row_idx, col_idx] = -1
    return D

def get_rep_C2(M):
    # 7x7 signed permutation matrix
    # M acts on face (i, j, k): M*v_i, M*v_j, M*v_k mod 2
    D = np.zeros((7, 7))
    for col_idx, (i, j, k) in enumerate(faces):
        vi = vertices[i]
        vj = vertices[j]
        vk = vertices[k]
        Mvi = (M @ vi) % 2
        Mvj = (M @ vj) % 2
        Mvk = (M @ vk) % 2
        
        # find indices
        indices_new = []
        for v_curr in [Mvi, Mvj, Mvk]:
            for idx in range(7):
                if np.array_equal(vertices[idx], v_curr):
                    indices_new.append(idx)
                    break
        
        # We need the sign of the permutation that sorts indices_new
        # Let's count inversions
        sorted_indices = sorted(indices_new)
        # Find which face this is
        face_idx = faces.index(tuple(sorted_indices))
        
        # Find permutation sign
        # indices_new has 3 elements.
        # Bubble sort / count inversions:
        inversions = 0
        arr = list(indices_new)
        for x in range(3):
            for y in range(x+1, 3):
                if arr[x] > arr[y]:
                    inversions += 1
        sign = 1 if inversions % 2 == 0 else -1
        D[face_idx, col_idx] = sign
    return D

# Verify equivariance on a few random elements
print("   Verifying equivariance (commutation with d1 and d2)...")
eq_ok = True
for idx in range(10):
    M = elements[idx]
    D0 = get_rep_C0(M)
    D1 = get_rep_C1(M)
    D2 = get_rep_C2(M)
    
    # d1 * D1 = D0 * d1
    if np.linalg.norm(d1 @ D1 - D0 @ d1) > 1e-10:
        eq_ok = False
        print(f"     Failed d1 equivariance for matrix {idx}")
    # d2 * D2 = D1 * d2
    if np.linalg.norm(D1 @ d2 - d2 @ D2) > 1e-10:
        eq_ok = False
        print(f"     Failed d2 equivariance for matrix {idx}")
if eq_ok:
    print("   Equivariance VERIFIED for all checked elements!")

# === §7 Character Table and Decomposition ===
print("\n6. Setting up character table of PSL(2,7)...")

# Conjugacy classes order: 1, 2, 3, 4, 7a, 7b
# Let's find representatives and their classes
# We map classes_info to class indices 0..5
class_reps = []
for c in classes_info:
    class_reps.append(elements[c['indices'][0]])

# Define irreducible characters
# Rows: rho_1, rho_3, rho_3_prime, rho_6, rho_7, rho_8
# Classes: 1, 2, 3, 4, 7a, 7b
# values for 7a, 7b:
x = (-1 + 1j * np.sqrt(7)) / 2.0
x_bar = (-1 - 1j * np.sqrt(7)) / 2.0

irred_chars = {
    'rho_1':       np.array([1,  1,  1,  1,     1,     1], dtype=complex),
    'rho_3':       np.array([3, -1,  0,  1,     x, x_bar], dtype=complex),
    'rho_3_prime': np.array([3, -1,  0,  1, x_bar,     x], dtype=complex),
    'rho_6':       np.array([6,  2,  0,  0,    -1,    -1], dtype=complex),
    'rho_7':       np.array([7, -1,  1, -1,     0,     0], dtype=complex),
    'rho_8':       np.array([8,  0, -1,  0,     1,     1], dtype=complex)
}

# Verify orthonormality
class_sizes = np.array([c['size'] for c in classes_info], dtype=float)
print("   Verifying character orthonormality:")
for name1, char1 in irred_chars.items():
    for name2, char2 in irred_chars.items():
        val = np.sum(class_sizes * char1 * np.conj(char2)) / 168.0
        if name1 == name2:
            assert np.abs(val - 1.0) < 1e-10
        else:
            assert np.abs(val) < 1e-10
print("   Orthonormality VERIFIED!")

# === §8 Decompose Representations ===
print("\n7. Computing characters of C0, C1, C2, and their Hodge components...")

# Helper to compute character of a representation
def get_character(get_rep):
    char = np.zeros(6, dtype=complex)
    for c_idx, c in enumerate(classes_info):
        # average over class to get numerical stability
        traces = []
        for m_idx in c['indices']:
            M = elements[m_idx]
            rep = get_rep(M)
            traces.append(np.trace(rep))
        char[c_idx] = np.mean(traces)
    return char

# Character of C0, C1, C2
char_C0 = get_character(get_rep_C0)
char_C1 = get_character(get_rep_C1)
char_C2 = get_character(get_rep_C2)

# Characters of Hodge components in C1
# we can compute them as Trace(D1(g) @ P)
def get_hodge_character(P):
    char = np.zeros(6, dtype=complex)
    for c_idx, c in enumerate(classes_info):
        traces = []
        for m_idx in c['indices']:
            M = elements[m_idx]
            D1 = get_rep_C1(M)
            traces.append(np.trace(D1 @ P))
        char[c_idx] = np.mean(traces)
    return char

char_im_d1_star = get_hodge_character(P_im_d1_star)
char_im_d2 = get_hodge_character(P_im_d2)
char_H1 = get_hodge_character(P_H1)

# Helper to decompose character
def decompose(char, name=""):
    print(f"\n   Decomposition of {name}:")
    print(f"   Character: " + ", ".join(f"{v.real:.2f}" for v in char))
    for irred_name, irred_char in irred_chars.items():
        coeff = np.sum(class_sizes * char * np.conj(irred_char)) / 168.0
        coeff_rounded = int(np.round(coeff.real))
        if coeff_rounded > 0:
            print(f"      + {coeff_rounded} * {irred_name}")

decompose(char_C0, "C0 (Vertices, 7D)")
decompose(char_C2, "C2 (Faces, 7D)")
decompose(char_C1, "C1 (Edges, 21D)")

decompose(char_im_d1_star, "im(d1*) (Gradient / Source-Sink, 6D)")
decompose(char_im_d2, "im(d2) (Boundary / Potential, 7D)")
decompose(char_H1, "H1 (Harmonic / Cycles, 8D)")

print("\n" + "="*60)
print("VERIFICATION COMPLETED SUCCESSFULLY!")
print("="*60)
