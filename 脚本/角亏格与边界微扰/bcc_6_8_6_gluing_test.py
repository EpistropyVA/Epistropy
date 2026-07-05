"""
bcc_6_8_6_gluing_test.py

V's hypothesis after the (2,4,14) closure: the exact direct sum
    20D = im S (6D)  (+)  im M (6D)  (+)  dark := ker S & ker M (8D)
is a GLUING -- the 8D dark sector splices two 6D registers (possibly
"two different periods", direction-reversed copies) together.

Known exact facts feeding in:
  - im S and im M intersect trivially but are NOT orthogonal
    (Tr(P_S15 P_M100) = 8/25 != 0); dark IS orthogonal to both
    (dark = ker S & ker M, S,M symmetric).
  - The 42 broken point-group elements (any sign flip) conjugate
    B_i = T_i T_{-i} into the reverse bounce T_{-i} T_i -- candidates
    for exchanging the two registers.

Pre-registered tests:
  P1 (gluing/mediation): in the oblique basis U = [U_S | U_M | U_D]
      adapted to the direct sum, write each generator A in
      {T_x,T_y,T_z,T_X,T_Y,T_Z,T_0} as a 3x3 block matrix
      C = U^-1 A U. V's gluing reads: register->register direct blocks
      (M<-S and S<-M) vanish, register<->dark blocks do not.
      No strong prior -- NEGATIVE-as-is.
  P2 (period exchange): does some broken g (of the 42) map im S ONTO
      im M exactly (as subspaces)? Also: im S_rev (S_rev = sum
      T_{-i}T_i) vs im M vs im S.
  P3 (tick ledger): Tr(P_alpha T_0 P_alpha) for the three ORTHOGONAL
      sector projectors; global Tr(T_0) = 0 -- how the zero splits.

Exact arithmetic (sympy rational). Results ->
bcc_6_8_6_gluing_test_results.txt
"""

import io
import importlib.util
import itertools
import sys

import numpy as np
from sympy import Matrix, eye, nsimplify, zeros

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = ("d:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰")
PREV_PATH = BASE_DIR + "/bcc_diagonal_channel_composition.py"
OUT_PATH = BASE_DIR + "/bcc_6_8_6_gluing_test_results.txt"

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
    '0': tei(_Td[(0, 0, 0)]),
}
REV = dict(zip('xyzXYZ', 'XYZxyz'))

B = {i: T[i] @ T[REV[i]] for i in 'xyz'}
S_np = B['x'] + B['y'] + B['z']
S_rev_np = sum(T[REV[i]] @ T[i] for i in 'xyz')
D1 = None
for w in itertools.permutations('xyz'):
    Q = T[w[0]] @ T[w[1]] @ T[w[2]]
    D1 = Q.copy() if D1 is None else D1 + Q
M_np = D1.T @ D1


def sym(A):
    return Matrix(20, 20, lambda r, c: int(A[r, c]))


Ms, Mm, Msr = sym(S_np), sym(S_rev_np), None
Msr = sym(S_rev_np)
Mm = sym(M_np)

# bases: columnspace for images; common kernel for dark
U_S = Matrix.hstack(*Ms.columnspace())          # 20 x 6
U_M = Matrix.hstack(*Mm.columnspace())          # 20 x 6
K = Matrix.vstack(Ms, Mm)
U_D = Matrix.hstack(*K.nullspace())             # 20 x 8 (ker S & ker M)
log(f"[setup] dim imS={U_S.cols}, dim imM={U_M.cols}, dim dark={U_D.cols}")

U = Matrix.hstack(U_S, U_M, U_D)
assert U.rank() == 20, "direct-sum basis is not full rank"
Uinv = U.inv()

names = ['x', 'y', 'z', 'X', 'Y', 'Z', '0']
slices = {'S': (0, 6), 'M': (6, 12), 'D': (12, 20)}

# ---------------------------------------------------------------- P1
log("\n" + "=" * 72)
log("[P1] 3x3 block structure of generators in the oblique (S|M|D) basis")
log("     entry = rank of block  (block beta<-alpha of C = U^-1 A U)")
log("=" * 72)

block_ranks = {}
for nm in names:
    C = Uinv * sym(T[nm]) * U
    log(f"\n  T_{nm}:        from S     from M     from D")
    for beta in ('S', 'M', 'D'):
        r0, r1 = slices[beta]
        row = []
        for alpha in ('S', 'M', 'D'):
            c0, c1 = slices[alpha]
            blk = C[r0:r1, c0:c1]
            rk = blk.rank()
            block_ranks[(nm, beta, alpha)] = rk
            row.append(rk)
        log(f"    to {beta}:      " + "      ".join(f"{v:>4}" for v in row))

direct_SM = sum(block_ranks[(nm, 'M', 'S')] + block_ranks[(nm, 'S', 'M')]
                for nm in 'xyzXYZ')
via_dark = sum(block_ranks[(nm, 'D', 'S')] + block_ranks[(nm, 'M', 'D')]
               for nm in 'xyzXYZ')
log(f"\n  [P1 verdict] total direct register<->register rank over single "
    f"letters: {direct_SM}")
log(f"               total register<->dark rank over single letters: {via_dark}")
log(f"               V's mediated-gluing reading "
    f"{'SUPPORTED (direct = 0)' if direct_SM == 0 else 'NOT in pure form (direct != 0)'}")

# ---------------------------------------------------------------- P2
log("\n" + "=" * 72)
log("[P2] Period exchange: does a broken group element map imS onto imM?")
log("=" * 72)

REF_FACES = ref.REF_FACES


def apply_sym_v(v, perm, flips):
    if v[0] == 'bc':
        return v
    _, x, y, z = v
    coords = (x, y, z)
    newc = [coords[perm[i]] for i in range(3)]
    newc = [1 - newc[i] if flips[i] else newc[i] for i in range(3)]
    return ('c', newc[0], newc[1], newc[2])


def subspace_eq(A, Bm):
    return Matrix.hstack(A, Bm).rank() == A.cols == Bm.cols or \
        (A.cols == Bm.cols and Matrix.hstack(A, Bm).rank() == A.cols)


hits = []
for perm in itertools.permutations(range(3)):
    for flips in itertools.product((False, True), repeat=3):
        if not any(flips):
            continue  # unbroken S3 fixes both images anyway
        images = []
        for f in REF_FACES:
            nf = frozenset(apply_sym_v(v, perm, flips) for v in f)
            images.append(REF_FACES.index(nf))
        R = zeros(20, 20)
        for a, b in enumerate(images):
            R[b, a] = 1
        mapped = R * U_S
        if subspace_eq(mapped, U_M):
            hits.append((perm, flips))
log(f"\n  broken elements g with R_g(imS) = imM exactly: {len(hits)} / 42")
for h in hits[:12]:
    log(f"    perm={h[0]}  flips={tuple(int(b) for b in h[1])}")

# reverse-bounce image comparison
imSrev = Matrix.hstack(*Msr.columnspace())
eq_rev_M = subspace_eq(imSrev, U_M)
eq_rev_S = subspace_eq(imSrev, U_S)
log(f"\n  S_rev = sum T_-i T_i:  im S_rev == im M: {eq_rev_M}   "
    f"im S_rev == im S: {eq_rev_S}")
eigSrev = {int(k): int(v) for k, v in Msr.eigenvals().items()}
log(f"  spectrum of S_rev: {eigSrev}  (conjugate copy of {{15^2,6^4,0^14}} expected)")

# ---------------------------------------------------------------- P3
log("\n" + "=" * 72)
log("[P3] Tick ledger: Tr(P_alpha T0 P_alpha) with ORTHOGONAL projectors")
log("=" * 72)


def orth_proj(V):
    return V * (V.T * V).inv() * V.T


T0s = sym(T['0'])
total = 0
for name, V in (('imS', U_S), ('imM', U_M), ('dark', U_D)):
    P = orth_proj(V)
    val = nsimplify((P * T0s * P).trace())
    total += val
    log(f"  Tr(P_{name} T0 P_{name}) = {val}")
log(f"  (orthogonal-projector traces; sum = {nsimplify(total)}; "
    f"global Tr(T0) = {T0s.trace()} -- sums need not match exactly since "
    f"imS/imM are oblique to each other, overlap terms carry the rest)")

with open(OUT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(_LOG) + "\n")
print(f"\n[results written to {OUT_PATH}]")
