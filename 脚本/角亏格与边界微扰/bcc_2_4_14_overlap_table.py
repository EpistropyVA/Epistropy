"""
bcc_2_4_14_overlap_table.py

Follow-up to bcc_2_4_14_shared_eigenspace.py (NEGATIVE: eigenspaces of
S = B_x+B_y+B_z and M = D1^T D1 are NOT shared; ker&ker = 8, so the two
14-dim kernels together span all 20 dims).

This script measures HOW the two (2,4,14) splits sit against each other:
the exact 3x3 overlap table
    O(lam, mu) = Tr(P_S(lam) P_M(mu)),  lam in {15,6,0}, mu in {100,4,0},
where P are exact rational orthogonal projectors onto the eigenspaces.
Row sums must equal dim V_S(lam), column sums dim V_M(mu) (resolution of
identity) -- built-in cross-check. O(0,0) >= 8 known from intersection.

No pre-registered value for the table (exploratory); the pre-registered
CHECKS are the row/column sums and O(0,0) >= 8 consistency.

Exact arithmetic (sympy rational). Results ->
bcc_2_4_14_overlap_table_results.txt
"""

import io
import importlib.util
import itertools
import sys

from sympy import Matrix, Rational, eye, nsimplify

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = ("d:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰")
PREV_PATH = BASE_DIR + "/bcc_diagonal_channel_composition.py"
OUT_PATH = BASE_DIR + "/bcc_2_4_14_overlap_table_results.txt"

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
_Td = prevmod.ref.build_T_matrices()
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

Ms = Matrix(20, 20, lambda r, c: int(S_np[r, c]))
Mm = Matrix(20, 20, lambda r, c: int(M_np[r, c]))


def proj(Msym, lam):
    """Exact orthogonal projector onto eigenspace of symmetric Msym."""
    V = Matrix.hstack(*(Msym - eye(20) * lam).nullspace())
    G = V.T * V
    return V * G.inv() * V.T


log("=" * 72)
log("Overlap table O(lam,mu) = Tr(P_S(lam) P_M(mu))  [exact rationals]")
log("=" * 72)

lams = [15, 6, 0]
mus = [100, 4, 0]
PS = {lam: proj(Ms, lam) for lam in lams}
PM = {mu: proj(Mm, mu) for mu in mus}

# sanity: projectors resolve identity
idS = PS[15] + PS[6] + PS[0] - eye(20)
idM = PM[100] + PM[4] + PM[0] - eye(20)
log(f"\n[sanity] sum P_S == I: {idS.is_zero_matrix}   "
    f"sum P_M == I: {idM.is_zero_matrix}")

O = {}
log("\n           mu=100        mu=4          mu=0        | row sum (dim)")
for lam in lams:
    row = []
    for mu in mus:
        val = nsimplify((PS[lam] * PM[mu]).trace())
        O[(lam, mu)] = val
        row.append(val)
    rs = sum(row)
    log(f"  lam={lam:>3}:  " + "  ".join(f"{str(v):>10}" for v in row)
        + f"   | {rs}")
col_ok = all(sum(O[(lam, mu)] for lam in lams) == {100: 2, 4: 4, 0: 14}[mu]
             for mu in mus)
row_ok = all(sum(O[(lam, mu)] for mu in mus) == {15: 2, 6: 4, 0: 14}[lam]
             for lam in lams)
log(f"\n[checks] row sums = (2,4,14): {'PASS' if row_ok else 'FAIL'}   "
    f"col sums = (2,4,14): {'PASS' if col_ok else 'FAIL'}   "
    f"O(0,0) >= 8: {'PASS' if O[(0, 0)] >= 8 else 'FAIL'}")

# normalized overlaps: O / sqrt(d_lam * d_mu) would be cosine-like; report
# O / d_lam (fraction of V_S(lam) lying along V_M(mu)) as exact rationals
log("\nRow-normalized (fraction of each S-eigenspace seen by each M-eigenspace):")
for lam in lams:
    d = {15: 2, 6: 4, 0: 14}[lam]
    row = "  ".join(f"{str(nsimplify(O[(lam, mu)] / d)):>10}" for mu in mus)
    log(f"  lam={lam:>3}:  {row}")

with open(OUT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(_LOG) + "\n")
print(f"\n[results written to {OUT_PATH}]")
