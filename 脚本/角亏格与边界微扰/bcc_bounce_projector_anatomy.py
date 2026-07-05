"""
bcc_bounce_projector_anatomy.py

Anatomy of the bounce projector B_i = T_i T_{-i} (B^2 = 9B, rank 2, symmetric)
and V's duality conjecture: does 2D (per axis) substitute for 20D?

Pre-registered:
  A1: eigenstructure of B_x -- eigenvalues {9,9,0^18}; identify the rank-2
      image (integer basis) and its support pattern over the 20 faces.
  A2: PREDICTION (fixed before run): rank(B_x + B_y + B_z) = 6
      (= flat-band multiplicity = 2 per axis x 3 axes).
  A3: overlap of the three planes: <B_i, B_j> for i != j; mutual angles.
  A4: compression test ("2D substitutes 20D"): P_x = B_x / 9. Compressed
      Gram g_c(a,b) = Tr((P T_a P)^T (P T_b P)) over single letters a,b in
      {x,y,z,X,Y,Z}: does the compressed table keep the {18, 2, 0}-type
      graded/superselected structure (up to one overall rational scale)?
  A5: tick content inside the plane: Tr(P T0 P) exact; compare to Tr(T0)/10
      (fair share = 120*2/20? report raw numbers, no forcing).

Exact arithmetic: integers for B (denominators deferred: P = B/9 handled by
tracking powers of 9 symbolically -- all reported values are Fractions).

Results -> bcc_bounce_projector_anatomy_results.txt
"""

import io
import importlib.util
import sys
from fractions import Fraction

import numpy as np
from sympy import Matrix

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = ("d:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰")
PREV_PATH = BASE_DIR + "/bcc_diagonal_channel_composition.py"
OUT_PATH = BASE_DIR + "/bcc_bounce_projector_anatomy_results.txt"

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
    '0': tei(_Td[(0, 0, 0)]),
}
REV = dict(zip('xyzXYZ', 'XYZxyz'))


def frob(A, B):
    return int(sum(int(a) * int(b) for a, b in zip(A.flat, B.flat)))


B = {i: T[i] @ T[REV[i]] for i in 'xyz'}

# ------------------------------------------------------------------ A1
log("=" * 72)
log("[A1] Eigenstructure of B_x (sympy exact)")
Mx = Matrix(20, 20, lambda r, c: int(B['x'][r, c]))
eig = Mx.eigenvals()
log(f"  eigenvalues: { {int(k): int(v) for k, v in eig.items()} }")
# integer basis of the eigenvalue-9 image: columns space of B_x
cs = Mx.columnspace()
log(f"  rank(B_x) = {len(cs)}")
for vi, v in enumerate(cs):
    sup = [(r, int(v[r])) for r in range(20) if v[r] != 0]
    log(f"  image basis vector {vi}: support (face_index, coeff) = {sup}")

# ------------------------------------------------------------------ A2
log()
log("[A2] PREDICTION rank(B_x+B_y+B_z) = 6")
S = B['x'] + B['y'] + B['z']
Ms = Matrix(20, 20, lambda r, c: int(S[r, c]))
rk = Ms.rank()
log(f"  rank(B_x+B_y+B_z) = {rk}  -> PREDICTION {'PASS' if rk == 6 else 'FAIL'}")
# is S itself (up to scale) a projector? S^2 vs c*S
S2 = S @ S
# check if S2 == c*S possible: compare ratios on nonzero entries
ratios = set()
ok = True
for r in range(20):
    for c in range(20):
        a, b = int(S2[r, c]), int(S[r, c])
        if b == 0:
            if a != 0:
                ok = False
        else:
            ratios.add(Fraction(a, b))
log(f"  S^2 proportional to S: {ok and len(ratios) == 1}"
    f"{'  (ratio ' + str(next(iter(ratios))) + ')' if ok and len(ratios) == 1 else '  (ratios: ' + str(sorted(ratios)[:6]) + ('...' if len(ratios) > 6 else '') + ')'}")
# minimal polynomial info: eigenvalues of S
Msy = Matrix(20, 20, lambda r, c: int(S[r, c]))
eigS = Msy.eigenvals()
log(f"  eigenvalues of S: { {str(k): int(v) for k, v in eigS.items()} }")

# ------------------------------------------------------------------ A3
log()
log("[A3] Plane overlaps")
for i, j in (('x', 'y'), ('x', 'z'), ('y', 'z')):
    log(f"  <B_{i}, B_{j}> = {frob(B[i], B[j])}   "
        f"(cos^2-scale: {Fraction(frob(B[i], B[j]), 162)})")

# ------------------------------------------------------------------ A4
log()
log("[A4] Compression test: P = B_x/9, g_c(a,b) = Tr((P T_a P)^T (P T_b P))")
AX = 'xyzXYZ'
Bx = B['x']
comp = {}
for a in AX:
    comp[a] = Bx @ T[a] @ Bx      # = 81 * P T_a P
vals = {}
log("        " + "".join(f"{n:>12}" for n in AX))
for a in AX:
    row = []
    for b in AX:
        g = Fraction(frob(comp[a], comp[b]), 81 * 81)  # exact Tr((PTaP)^T PTbP)
        row.append(g)
        vals.setdefault(g, []).append(a + b)
    log(f"{a:>7} " + "".join(f"{str(v):>12}" for v in row))
log(f"  distinct compressed values: {sorted(vals.keys())}")
full_vals = {}
for a in AX:
    for b in AX:
        full_vals.setdefault(Fraction(frob(T[a], T[b])), []).append(a + b)
log(f"  full-space single-letter values: {sorted(full_vals.keys())}")
# structural comparison: zero patterns preserved?
zc = {ab for g, l in vals.items() if g == 0 for ab in l}
zf = {ab for g, l in full_vals.items() if g == 0 for ab in l}
log(f"  zero-pattern: compressed zeros {len(zc)}, full zeros {len(zf)}, "
    f"compressed keeps all full zeros: {zf <= zc}, new zeros: {sorted(zc - zf)[:12]}")

# ------------------------------------------------------------------ A5
log()
log("[A5] Tick content of the plane")
PT0P = Bx @ T['0'] @ Bx
tr = Fraction(int(sum(int(PT0P[i, i]) for i in range(20))), 81)
log(f"  Tr(P T0 P) = {tr}    [reference: Tr(T0) = {int(sum(int(T['0'][i, i]) for i in range(20)))}, "
    f"20D->2D fair share would be Tr(T0)/10]")

log()
log("=" * 72)
with open(OUT_PATH, 'w', encoding='utf-8') as f:
    f.write('\n'.join(_LOG) + '\n')
log(f"[results written to {OUT_PATH}]")
