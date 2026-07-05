"""
bcc_2_4_14_isotypic_naming.py

Follow-up 3 (stop-point: name the 6D register's 2+4 decomposition).

Facts established (exact) by bcc_2_4_14_shared_eigenspace.py /
_overlap_table.py / _principal_angles.py:
  - S = B_x+B_y+B_z and M = D1^T D1 both split 20D as (2,4,14) but do
    NOT share eigenspaces ([S,M] != 0, intersections 0/0/8).
  - Cross-sector overlaps are EXACTLY zero (2-sector _|_ 4-sector across
    operators); matched sectors are isoclinic (cos^2 = 4/25 twice,
    cos^2 = 1/4 four times).
This is the Schur fingerprint: sectors should be isotypic components of
a common symmetry group H. This script finds H and names the sectors.

Steps (pre-registered):
  N1: build the 48 point symmetries of the BC cell (axis permutation x
      flip subset), realize them as exact 20x20 permutation matrices
      R_g on the canonical face basis; verify group closure (order 48).
  N2: equivariance scan: H_S = {g : R_g S = S R_g},
      H_M = {g : R_g M = M R_g}, H = H_S & H_M. Report orders.
      Pre-registered prediction: H_S = all 48; H_M >= the S3 of axis
      permutations (order >= 6). No prediction for flips inside H_M.
  N3: for each sector projector P (S15, S6, S0, M100, M4, M0): verify
      R_g P = P R_g for all g in H (must hold if H-equivariant).
  N4: sector characters chi_P(g) = Tr(R_g P) (exact rationals) on H;
      irreducibility test <chi,chi>_H = (1/|H|) sum |chi(g)|^2:
      = 1 iff sector is a single irrep of H. Also test whether the
      matched sectors of S and M carry THE SAME character (isomorphic
      H-reps -- the representation-theoretic content of "isoclinic").
  N5: decompose the full 20D character into H-irreps via the class
      algebra (report <chi20,chi20> and sector containments).

Exact arithmetic. Results -> bcc_2_4_14_isotypic_naming_results.txt
"""

import io
import importlib.util
import itertools
import sys
from fractions import Fraction

import numpy as np
from sympy import Matrix, eye, nsimplify

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = ("d:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰")
PREV_PATH = BASE_DIR + "/bcc_diagonal_channel_composition.py"
OUT_PATH = BASE_DIR + "/bcc_2_4_14_isotypic_naming_results.txt"

_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


_spec = importlib.util.spec_from_file_location(
    "bcc_diagonal_channel_composition", PREV_PATH)
prevmod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prevmod)

tei = prevmod.to_exact_int
ref = prevmod.ref
_Td = ref.build_T_matrices()
T = {
    'x': tei(_Td[(1, 0, 0)]), 'X': tei(_Td[(-1, 0, 0)]),
    'y': tei(_Td[(0, 1, 0)]), 'Y': tei(_Td[(0, -1, 0)]),
    'z': tei(_Td[(0, 0, 1)]), 'Z': tei(_Td[(0, 0, -1)]),
}
REV = dict(zip('xyzXYZ', 'XYZxyz'))

B = {i: T[i] @ T[REV[i]] for i in 'xyz'}
S_np = B['x'] + B['y'] + B['z']
D1 = None
for w in itertools.permutations(['x', 'y', 'z']):
    Q = T[w[0]] @ T[w[1]] @ T[w[2]]
    D1 = Q.copy() if D1 is None else D1 + Q
M_np = D1.T @ D1

# ---------------------------------------------------------------- N1
log("=" * 72)
log("[N1] 48 point symmetries of the BC cell as 20x20 permutation matrices")
log("=" * 72)

REF_FACES = ref.REF_FACES  # canonical 20-face basis of BC (0,0,0)


def apply_sym(v, perm, flips):
    """Point symmetry about the cube body-center: permute axes then flip
    (x -> 1-x on corner coords). bc vertex is the fixed center."""
    if v[0] == 'bc':
        return v
    _, x, y, z = v
    coords = (x, y, z)
    newc = [coords[perm[i]] for i in range(3)]
    newc = [1 - newc[i] if flips[i] else newc[i] for i in range(3)]
    return ('c', newc[0], newc[1], newc[2])


group = []
for perm in itertools.permutations(range(3)):
    for flips in itertools.product((False, True), repeat=3):
        # face permutation induced on the 20 canonical faces
        images = []
        ok = True
        for f in REF_FACES:
            nf = frozenset(apply_sym(v, perm, flips) for v in f)
            if nf not in REF_FACES:
                ok = False
                break
            images.append(REF_FACES.index(nf))
        assert ok, f"symmetry ({perm},{flips}) does not preserve the face set"
        R = np.zeros((20, 20), dtype=object)
        for a, b in enumerate(images):
            R[b, a] = 1
        group.append(((perm, flips), R))

log(f"\n  group elements realized: {len(group)} (expected 48)")
# closure check on the permutation images
perm_tuples = set()
for _, R in group:
    perm_tuples.add(tuple(int(np.nonzero(R[:, a])[0][0]) for a in range(20)))
closure_ok = True
plist = list(perm_tuples)
pset = set(plist)
for p1 in plist[:8]:  # spot-check closure on a subset (full check O(48^2) fine too)
    for p2 in plist:
        comp = tuple(p1[p2[a]] for a in range(20))
        if comp not in pset:
            closure_ok = False
log(f"  distinct face-permutations: {len(perm_tuples)}; "
    f"closure spot-check: {'PASS' if closure_ok else 'FAIL'}")

# ---------------------------------------------------------------- N2
log("\n" + "=" * 72)
log("[N2] Equivariance scan")
log("=" * 72)


def commutes(R, A):
    return not np.any(R @ A - A @ R)


H_S = [(g, R) for g, R in group if commutes(R, S_np)]
H_M = [(g, R) for g, R in group if commutes(R, M_np)]
H = [(g, R) for g, R in group
     if commutes(R, S_np) and commutes(R, M_np)]
log(f"\n  |H_S| (commute with S)        = {len(H_S)}  (pre-reg: 48)")
log(f"  |H_M| (commute with M)        = {len(H_M)}  (pre-reg: >= 6)")
log(f"  |H|   (common)                = {len(H)}")
log(f"  H_M elements (perm, flips):")
for g, _ in H_M:
    log(f"    perm={g[0]}  flips={tuple(int(b) for b in g[1])}")

# ---------------------------------------------------------------- N3
log("\n" + "=" * 72)
log("[N3] Sector projectors are H-equivariant")
log("=" * 72)

Ms = Matrix(20, 20, lambda r, c: int(S_np[r, c]))
Mm = Matrix(20, 20, lambda r, c: int(M_np[r, c]))


def proj(Msym, lam):
    V = Matrix.hstack(*(Msym - eye(20) * lam).nullspace())
    return V * (V.T * V).inv() * V.T


sectors = {
    'S15': proj(Ms, 15), 'S6': proj(Ms, 6), 'S0': proj(Ms, 0),
    'M100': proj(Mm, 100), 'M4': proj(Mm, 4), 'M0': proj(Mm, 0),
}
n3_all = True
for name, P in sectors.items():
    Psym = P
    ok = all((Matrix(20, 20, lambda r, c: int(R[r, c])) * Psym
              - Psym * Matrix(20, 20, lambda r, c: int(R[r, c]))).is_zero_matrix
             for _, R in H)
    n3_all = n3_all and ok
    log(f"  [R_g, P_{name}] = 0 for all g in H: {'PASS' if ok else 'FAIL'}")

# ---------------------------------------------------------------- N4
log("\n" + "=" * 72)
log("[N4] Sector characters on H + irreducibility <chi,chi>_H")
log("=" * 72)

nH = len(H)
chars = {}
for name, P in sectors.items():
    ch = []
    for g, R in H:
        Rs = Matrix(20, 20, lambda r, c: int(R[r, c]))
        ch.append(nsimplify((Rs * P).trace()))
    chars[name] = ch

log(f"\n  |H| = {nH}. chi(g) = Tr(R_g P) per element (order as listed in N2... "
    f"same iteration order):")
for name, ch in chars.items():
    log(f"    chi_{name}: {[str(v) for v in ch]}")

log("")
for name, ch in chars.items():
    ip = sum(v * v for v in ch) / nH  # real characters (perm-conjugated projectors)
    log(f"  <chi_{name}, chi_{name}>_H = {nsimplify(ip)}"
        f"   ({'IRREDUCIBLE' if nsimplify(ip) == 1 else 'reducible / check'})")

log("")
for a, b in (('S15', 'M100'), ('S6', 'M4'), ('S0', 'M0')):
    same = chars[a] == chars[b]
    ipab = nsimplify(sum(u * v for u, v in zip(chars[a], chars[b])) / nH)
    log(f"  chi_{a} == chi_{b} elementwise: {same}   <chi_{a},chi_{b}>_H = {ipab}")

# full 20D character
chi20 = [nsimplify(sum(int(R[i, i]) for i in range(20))) for _, R in H]
ip20 = nsimplify(sum(v * v for v in chi20) / nH)
log(f"\n  full 20D character chi20: {[str(v) for v in chi20]}")
log(f"  <chi20, chi20>_H = {ip20}  (= sum of squared irrep multiplicities)")

with open(OUT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(_LOG) + "\n")
print(f"\n[results written to {OUT_PATH}]")
