"""
bcc_2_4_14_principal_angles.py

Follow-up 2: exact principal angles between matched sectors of the two
(2,4,14) splits (S = B_x+B_y+B_z vs M = D1^T D1).

Known from bcc_2_4_14_overlap_table.py (exact):
  cross-sector zeros: Tr(P_S15 P_M4) = 0, Tr(P_S6 P_M100) = 0
  matched overlaps:   Tr(P_S15 P_M100) = 8/25, Tr(P_S6 P_M4) = 1

Here: exact eigenvalues (cos^2 of principal angles) of
  A2 := P_S15 P_M100 P_S15  restricted to V_15(S)  (2 values, sum 8/25)
  A4 := P_S6  P_M4  P_M6... (P_S6 P_M4 P_S6) on V_6(S) (4 values, sum 1)
Exploratory -- no pre-registered values; checks are the trace sums.

Results -> bcc_2_4_14_principal_angles_results.txt
"""

import io
import importlib.util
import itertools
import sys

from sympy import Matrix, eye, nsimplify

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = ("d:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰")
PREV_PATH = BASE_DIR + "/bcc_diagonal_channel_composition.py"
OUT_PATH = BASE_DIR + "/bcc_2_4_14_principal_angles_results.txt"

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


def eigbasis(Msym, lam):
    return Matrix.hstack(*(Msym - eye(20) * lam).nullspace())


def proj(V):
    return V * (V.T * V).inv() * V.T


def principal_cos2(V_a, P_b):
    """Exact eigenvalues of P_a P_b P_a restricted to span(V_a):
    solve the generalized problem (V_a^T P_b V_a) w = c (V_a^T V_a) w."""
    A = V_a.T * P_b * V_a
    G = V_a.T * V_a
    Mres = G.inv() * A  # eigenvalues = cos^2 principal angles
    return Mres.eigenvals()


log("=" * 72)
log("Exact principal angles between matched (2,4,14) sectors")
log("=" * 72)

V15 = eigbasis(Ms, 15)
V6 = eigbasis(Ms, 6)
P100 = proj(eigbasis(Mm, 100))
P4 = proj(eigbasis(Mm, 4))

e2 = principal_cos2(V15, P100)
log(f"\n[2-sector] cos^2 principal angles V_15(S) vs V_100(M): "
    f"{ {str(nsimplify(k)): v for k, v in e2.items()} }")
s2 = sum(nsimplify(k) * v for k, v in e2.items())
log(f"           sum = {s2}  (target 8/25: {'PASS' if s2 == nsimplify('8/25') else 'FAIL'})")

e4 = principal_cos2(V6, P4)
log(f"\n[4-sector] cos^2 principal angles V_6(S) vs V_4(M): "
    f"{ {str(nsimplify(k)): v for k, v in e4.items()} }")
s4 = sum(nsimplify(k) * v for k, v in e4.items())
log(f"           sum = {s4}  (target 1: {'PASS' if s4 == 1 else 'FAIL'})")

with open(OUT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(_LOG) + "\n")
print(f"\n[results written to {OUT_PATH}]")
