"""
Verify PSL(2,7) representation decompositions on W2 chain complex.

AUDIT NOTE (v650)：本脚本算的是**无向**（集合置换）特征标——点 ρ₁⊕ρ₆ · 边 ρ₁⊕2ρ₆⊕ρ₈ · 面 ρ₁⊕ρ₆ · 标架 ρ₁⊕2ρ₆⊕ρ₇⊕ρ₈。
末尾 KEY RESULTS「W2 chain reps: r1, r6, r8 only · Missing from W2: r3, r3', r7」是无向口径；
**有向链复形**（带定向符号，C₁ ＝ ρ₆⊕ρ₇⊕ρ₈ · C₂ ＝ ρ₇，ρ₇ 在场）出自同目录 `hodge_verify.py`。
`维度树` H.2 表两栏的出处按此拆开（无向栏 ＋ Frames ← 本脚本 · 有向栏 ← hodge_verify）。
"""
import numpy as np
from itertools import combinations

# --- Fano plane setup ---
points = [(1,0,0),(0,1,0),(1,1,0),(0,0,1),(1,0,1),(0,1,1),(1,1,1)]

def xor(a, b):
    return tuple((x+y)%2 for x,y in zip(a,b))

lines = []
for i,j in combinations(range(7), 2):
    c = xor(points[i], points[j])
    k = points.index(c)
    line = frozenset([i,j,k])
    if line not in lines:
        lines.append(line)

edges = list(combinations(range(7), 2))
frames = [frozenset(t) for t in combinations(range(7), 3) if frozenset(t) not in lines]

print(f"Points: 7, Edges: {len(edges)}, Lines: {len(lines)}, Frames: {len(frames)}")

# --- Generate GL(3,F2) as permutations of 7 points ---
def mat_vec_f2(A, v):
    return tuple(sum(A[i][j]*v[j] for j in range(3))%2 for i in range(3))

def det_f2(A):
    return (A[0][0]*(A[1][1]*A[2][2]-A[1][2]*A[2][1])
           -A[0][1]*(A[1][0]*A[2][2]-A[1][2]*A[2][0])
           +A[0][2]*(A[1][0]*A[2][1]-A[1][1]*A[2][0])) % 2

gl3f2 = []
for entries in range(512):
    A = tuple(tuple((entries >> (i*3+j)) & 1 for j in range(3)) for i in range(3))
    if det_f2(A) == 1:
        gl3f2.append(A)

perms = []
for A in gl3f2:
    perm = tuple(points.index(mat_vec_f2(A, points[i])) for i in range(7))
    perms.append(perm)

print(f"|GL(3,F2)| = {len(perms)}")

# --- Conjugacy classes (by actual conjugation) ---
def compose(p, q):
    return tuple(p[q[i]] for i in range(7))

def inverse(p):
    inv = [0]*7
    for i in range(7): inv[p[i]] = i
    return tuple(inv)

assigned = set()
conj_classes = []
for idx in range(len(perms)):
    if idx in assigned:
        continue
    cls = set()
    for g_idx in range(len(perms)):
        conjugated = compose(perms[g_idx], compose(perms[idx], inverse(perms[g_idx])))
        c_idx = perms.index(conjugated)
        cls.add(c_idx)
        assigned.add(c_idx)
    conj_classes.append(sorted(cls))

def order_of(perm):
    cur = list(perm)
    for k in range(1, 8):
        if all(cur[i]==i for i in range(7)):
            return k
        cur = [perm[c] for c in cur]
    return -1

print(f"\nConjugacy classes ({len(conj_classes)}):")
for i, cls in enumerate(conj_classes):
    o = order_of(perms[cls[0]])
    print(f"  C{i}: order {o}, size {len(cls)}")

# --- Map to standard ordering: 1A(1), 2A(21), 3A(56), 4A(42), 7A(24), 7B(24) ---
std_map = {}
o7_list = []
for i, cls in enumerate(conj_classes):
    o = order_of(perms[cls[0]])
    sz = len(cls)
    if o == 1: std_map[i] = 0
    elif o == 2: std_map[i] = 1
    elif o == 3: std_map[i] = 2
    elif o == 4: std_map[i] = 3
    elif o == 7: o7_list.append(i)
std_map[o7_list[0]] = 4
std_map[o7_list[1]] = 5

# --- Compute characters ---
def count_fixed(perm, objects):
    return sum(1 for obj in objects if frozenset(perm[x] for x in obj) == obj)

def get_chi(count_fn):
    chi = [0]*6
    for i, cls in enumerate(conj_classes):
        chi[std_map[i]] = count_fn(perms[cls[0]])
    return chi

chi_pts = get_chi(lambda p: sum(1 for i in range(7) if p[i]==i))
chi_edg = get_chi(lambda p: count_fixed(p, [frozenset(e) for e in edges]))
chi_fac = get_chi(lambda p: count_fixed(p, lines))
chi_frm = get_chi(lambda p: count_fixed(p, frames))

print(f"\nComputed characters (indexed: 1A,2A,3A,4A,7A,7B):")
print(f"  points: {chi_pts}")
print(f"  edges:  {chi_edg}")
print(f"  faces:  {chi_fac}")
print(f"  frames: {chi_frm}")

# --- Character table ---
th = (-1 + 1j*np.sqrt(7))/2
thb = np.conj(th)
irr = {
    'r1':  [1, 1, 1, 1, 1, 1],
    'r3':  [3, -1, 0, 1, th, thb],
    'r3p': [3, -1, 0, 1, thb, th],
    'r6':  [6, 2, 0, 0, -1, -1],
    'r7':  [7, -1, 1, -1, 0, 0],
    'r8':  [8, 0, -1, 0, 1, 1],
}
csz = [1, 21, 56, 42, 24, 24]

def iprod(c1, c2):
    return sum(csz[i]*c1[i]*np.conj(c2[i]) for i in range(6)) / 168

print(f"\n=== Decompositions ===")
for name, chi in [("points",chi_pts), ("edges",chi_edg), ("faces",chi_fac), ("frames",chi_frm)]:
    print(f"\n  [{name}] = ", end="")
    parts = []
    for rn, rc in irr.items():
        m = iprod(chi, rc).real
        if abs(m) > 0.01:
            parts.append(f"{int(round(m))}{rn}" if round(m)!=1 else rn)
    print(" + ".join(parts))

# --- H1 ---
chi_H1 = [chi_edg[i] - chi_pts[i] - chi_fac[i] + 1 for i in range(6)]
print(f"\n  H1(W2) character: {chi_H1}")
print(f"  [H1] = ", end="")
parts = []
for rn, rc in irr.items():
    m = iprod(chi_H1, rc).real
    if abs(m) > 0.01:
        parts.append(f"{int(round(m))}{rn}" if round(m)!=1 else rn)
print(" + ".join(parts))

# --- Ad(SU(3)) = r3 x r3' - r1 ---
chi_adj = [irr['r3'][i] * np.conj(irr['r3'][i]) - 1 for i in range(6)]
print(f"\n  Ad(SU(3))|PSL = r3*r3'-r1 character: {[f'{x.real:.0f}' for x in chi_adj]}")
print(f"  r8 character:                         {irr['r8']}")
match = all(abs(chi_adj[i] - irr['r8'][i]) < 0.01 for i in range(6))
print(f"  Match: {match}")

# --- Summary ---
print(f"\n=== KEY RESULTS ===")
print(f"  W2 chain reps: r1, r6, r8 only")
print(f"  Missing from W2: r3, r3', r7")
print(f"  r7 in frames? Check above")
print(f"  H1(W2) = r8 = Ad(SU(3))|PSL(2,7)")
