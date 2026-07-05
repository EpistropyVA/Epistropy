"""
bcc_2_4_14_shared_eigenspace.py

v410 stop-point: the (2,4,14) multiplicity signature appears TWICE --
    S := B_x + B_y + B_z          spectrum {15^2, 6^4, 0^14}
    M := D1^T D1                  spectrum {100^2, 4^4, 0^14}
where B_i = T_i T_{-i} (bounce projectors, six-letter alphabet) and
D1 = sum over the 6 orderings of the length-3 walks using x,y,z once
each (positive letters only). Question: same multiplicity structure by
coincidence, or do the two operators share the SAME eigenspaces?

Pre-registered hypotheses (fixed before run, NEGATIVE reported as-is):
  P1 (strongest, implies all others): the unique quadratic p with
      p(15)=100, p(6)=4, p(0)=0, namely p(x) = (2x^2 - 10x)/3,
      maps S to M as an exact matrix identity:
          3*M == 2*S^2 - 10*S   (all 400 entries, exact integers).
      Trace pre-check done by hand: 2*Tr(S^2)-10*Tr(S) = 2*594-10*54
      = 648 = 3*216 = 3*Tr(M). Consistent, so the test is not dead
      on arrival -- but trace matching is 1 equation, P1 is 400.
  P2: [S, M] = 0 exactly (implied by P1; tested independently).
  P3: eigenspace intersections have full dimension:
      dim(V_15(S) & V_100(M)) = 2, dim(V_6(S) & V_4(M)) = 4,
      dim(ker S & ker M) = 14. (Equality of eigenspaces; implied by
      P1+spectra; tested independently via exact rank arithmetic.)

Exact arithmetic throughout (object-int numpy + sympy rational).
Reuses ref.build_T_matrices() verbatim from
bcc_diagonal_channel_composition.py.

Results -> bcc_2_4_14_shared_eigenspace_results.txt
"""

import io
import importlib.util
import itertools
import sys

import numpy as np
from sympy import Matrix, Rational, eye

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = ("d:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰")
PREV_PATH = BASE_DIR + "/bcc_diagonal_channel_composition.py"
OUT_PATH = BASE_DIR + "/bcc_2_4_14_shared_eigenspace_results.txt"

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

# --- build the two operators exactly as in their source scripts ---
B = {i: T[i] @ T[REV[i]] for i in 'xyz'}
S = B['x'] + B['y'] + B['z']

D1 = None
for w in itertools.permutations(['x', 'y', 'z']):
    Q = T[w[0]] @ T[w[1]] @ T[w[2]]
    D1 = Q.copy() if D1 is None else D1 + Q
M = D1.T @ D1

Ms = Matrix(20, 20, lambda r, c: int(S[r, c]))
Mm = Matrix(20, 20, lambda r, c: int(M[r, c]))

log("=" * 72)
log("(2,4,14) shared-eigenspace test: S = B_x+B_y+B_z  vs  M = D1^T D1")
log("=" * 72)

# --- P0 sanity: both spectra as recorded in v410 ---
eigS = {int(k): int(v) for k, v in Ms.eigenvals().items()}
eigM = {int(k): int(v) for k, v in Mm.eigenvals().items()}
log(f"\n[P0] spectra (exact): S -> {eigS}   M -> {eigM}")
p0 = (eigS == {15: 2, 6: 4, 0: 14}) and (eigM == {100: 2, 4: 4, 0: 14})
log(f"     matches recorded {{15^2,6^4,0^14}} / {{100^2,4^4,0^14}}: "
    f"{'PASS' if p0 else 'FAIL'}")

# --- P1: exact matrix identity 3M == 2S^2 - 10S ---
log("\n[P1] pre-registered interpolation identity  3*M == 2*S^2 - 10*S")
log("     (p(x)=(2x^2-10x)/3 is the unique quadratic with p(15)=100,")
log("      p(6)=4, p(0)=0; identity holds iff eigenspaces are shared)")
R = 3 * M - (2 * (S @ S) - 10 * S)
p1 = not np.any(R)
if p1:
    log("     HOLDS on all 400 entries (exact integers).")
else:
    nz = np.nonzero(R)
    log(f"     FAILS at {len(nz[0])} entries; first: "
        f"({nz[0][0]},{nz[1][0]}), residual={R[nz[0][0], nz[1][0]]}")

# --- P2: commutator ---
C = S @ M - M @ S
p2 = not np.any(C)
log(f"\n[P2] [S, M] == 0 exactly: {'PASS' if p2 else 'FAIL'}"
    + ("" if p2 else f"  (nonzero at {int(np.count_nonzero(C != 0))} entries)"))

# --- P3: eigenspace intersection dimensions via exact rank ---
log("\n[P3] eigenspace intersections (exact rank arithmetic):")


def eigenspace(Msym, lam):
    return (Msym - eye(20) * lam).nullspace()


def inter_dim(basis_a, basis_b):
    if not basis_a or not basis_b:
        return 0
    A = Matrix.hstack(*basis_a)
    Bm = Matrix.hstack(*basis_b)
    return A.cols + Bm.cols - Matrix.hstack(A, Bm).rank()


pairs = [(15, 100, 2), (6, 4, 4), (0, 0, 14)]
p3 = True
for lamS, lamM, target in pairs:
    va = eigenspace(Ms, lamS)
    vb = eigenspace(Mm, lamM)
    d = inter_dim(va, vb)
    ok = (len(va) == target and len(vb) == target and d == target)
    p3 = p3 and ok
    log(f"     V_{lamS}(S) [dim {len(va)}]  &  V_{lamM}(M) [dim {len(vb)}]"
        f"  ->  intersection dim = {d}  (target {target}: "
        f"{'PASS' if ok else 'FAIL'})")

overall = p0 and p1 and p2 and p3
log("\n" + "=" * 72)
log(f"[VERDICT] P0 spectra:{'PASS' if p0 else 'FAIL'} | "
    f"P1 3M=2S^2-10S:{'PASS' if p1 else 'FAIL'} | "
    f"P2 commute:{'PASS' if p2 else 'FAIL'} | "
    f"P3 eigenspaces equal:{'PASS' if p3 else 'FAIL'} | "
    f"OVERALL:{'PASS' if overall else 'FAIL'}")
if p1:
    log("\n  Consequence: M is a POLYNOMIAL in S -- the two (2,4,14) splits")
    log("  are one split. The 6D register's 2+4 decomposition is canonical:")
    log("  both the bounce-sum (six-letter, +- alphabet) and the diagonal-")
    log("  channel Gram (three-letter, + alphabet) read the same subspaces.")

with open(OUT_PATH, "w", encoding="utf-8") as f:
    f.write("\n".join(_LOG) + "\n")
print(f"\n[results written to {OUT_PATH}]")
