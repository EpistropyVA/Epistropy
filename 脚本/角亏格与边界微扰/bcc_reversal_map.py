"""
bcc_reversal_map.py

Neighborhood map of the discovery <T_x, T_{-x}> = 0 (exact orthogonality of
reversed directions, vs 2 = 18/9 for different axes).

Alphabet extended to 6 letters: x,y,z (positive axes) + X,Y,Z (reversals).

Pre-registered probes (NEGATIVE as-is, exact integer arithmetic):

  P1: full 7-operator Frobenius Gram table {T0, x,y,z,X,Y,Z}.
  P2: selection rules at length 2 -- norms of all 36 two-letter products.
      Known: ii = 0. Questions: iI (bounce)? Ii? iota-mixed?
  P3: bounce anatomy -- B_i = T_i T_{-i}: norm, <B_i, T0>, <B_i, T0^2>,
      <B_i, I>, whether B_x = B_y = B_z, whether T_i B_i-ish chains revive
      forbidden straight runs (T_x T_X T_x vs T_x T_0 T_x).
  P4: third-axis mediation verdict -- enumerate all words up to L=4 over the
      6-letter alphabet containing at least one letter from {i} and one from
      {I} for some axis i; test whether every NONZERO such word contains a
      letter from a different axis strictly between some i and I occurrence
      (i.e. reversal requires a third-party mediator). Report the minimal
      counterexamples if any.
  P5: extended endpoint law probe at L=4 (mixed-sign words): collect the
      distinct values of Tr(Q_w^T Q_w') for nonzero same-norm words; check
      whether values still live in 18*(1/3)^m * scale for integer m, and what
      the endpoint rule for reversal letters looks like.

Results -> bcc_reversal_map_results.txt
"""

import io
import importlib.util
import sys
from itertools import product

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = ("d:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰")
PREV_PATH = BASE_DIR + "/bcc_diagonal_channel_composition.py"
OUT_PATH = BASE_DIR + "/bcc_reversal_map_results.txt"

_LOG = []


def log(msg=""):
    line = str(msg)
    print(line, flush=True)
    _LOG.append(line)


_spec = importlib.util.spec_from_file_location(
    "bcc_diagonal_channel_composition", PREV_PATH)
prevmod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prevmod)

to_exact_int = prevmod.to_exact_int
_Td = prevmod.ref.build_T_matrices()
T = {
    'x': to_exact_int(_Td[(1, 0, 0)]), 'X': to_exact_int(_Td[(-1, 0, 0)]),
    'y': to_exact_int(_Td[(0, 1, 0)]), 'Y': to_exact_int(_Td[(0, -1, 0)]),
    'z': to_exact_int(_Td[(0, 0, 1)]), 'Z': to_exact_int(_Td[(0, 0, -1)]),
    '0': to_exact_int(_Td[(0, 0, 0)]),
}
AX = 'xyzXYZ'
AXIS = {'x': 'x', 'X': 'x', 'y': 'y', 'Y': 'y', 'z': 'z', 'Z': 'z'}
REV = {'x': 'X', 'X': 'x', 'y': 'Y', 'Y': 'y', 'z': 'Z', 'Z': 'z'}


def frob(A, B):
    return int(sum(int(a) * int(b) for a, b in zip(A.flat, B.flat)))


def Q(word):
    M = None
    for ch in word:
        M = T[ch] if M is None else M @ T[ch]
    return M


def is_zero(M):
    return all(int(v) == 0 for v in M.flat)


# ------------------------------------------------------------------ P1
log("=" * 72)
log("[P1] Frobenius Gram <A,B> = Tr(A^T B), operators {T0, x,y,z,X,Y,Z}")
ops = ['0'] + list(AX)
log("       " + "".join(f"{n:>7}" for n in ops))
for a in ops:
    log(f"{a:>6} " + "".join(f"{frob(T[a], T[b]):>7}" for b in ops))

# ------------------------------------------------------------------ P2
log()
log("[P2] Length-2 selection rules: ||T_a T_b||^2 (36 products)")
log("       " + "".join(f"{n:>7}" for n in AX))
for a in AX:
    row = []
    for b in AX:
        row.append(frob(T[a] @ T[b], T[a] @ T[b]))
    log(f"{a:>6} " + "".join(f"{v:>7}" for v in row))

# ------------------------------------------------------------------ P3
log()
log("[P3] Bounce anatomy: B_i = T_i T_{rev(i)}")
I20 = to_exact_int((prevmod.np.eye(20)).astype(object)) if hasattr(prevmod, 'np') else None
import numpy as np
I20 = np.eye(20, dtype=object)
T0 = T['0']
T0sq = T0 @ T0
bounces = {}
for i in 'xyz':
    B = T[i] @ T[REV[i]]
    Br = T[REV[i]] @ T[i]
    bounces[i] = (B, Br)
    log(f"  B_{i} = T_{i}T_{REV[i]}: ||B||^2={frob(B, B)}, "
        f"<B,T0>={frob(B, T0)}, <B,T0^2>={frob(B, T0sq)}, "
        f"<B,I>={frob(B, I20)}, B symmetric: {is_zero(B - B.T)}")
    log(f"  B'_{i} = T_{REV[i]}T_{i}: ||B'||^2={frob(Br, Br)}, "
        f"<B',T0>={frob(Br, T0)}, <B',I>={frob(Br, I20)}, "
        f"B' == B: {is_zero(B - Br)}")
bx, by = bounces['x'][0], bounces['y'][0]
bz = bounces['z'][0]
log(f"  B_x == B_y: {is_zero(bx - by)}, B_x == B_z: {is_zero(bx - bz)}")
S = bx + by + bz
log(f"  sum B_x+B_y+B_z: ||.||^2={frob(S, S)}, <.,T0>={frob(S, T0)}, "
    f"<.,T0^2>={frob(S, T0sq)}, <.,I>={frob(S, I20)}")
# straight-run revival: T_x T_X T_x vs T_x T_0 T_x
A1 = T['x'] @ T['X'] @ T['x']
A2 = T['x'] @ T0 @ T['x']
log(f"  T_x T_X T_x: ||.||^2={frob(A1, A1)}   (revives straight run? nonzero={not is_zero(A1)})")
log(f"  T_x T_0 T_x: ||.||^2={frob(A2, A2)}   <T_xT_XT_x, T_xT_0T_x>={frob(A1, A2)}")
log(f"  T_x T_X T_x == c*T_x? <A1,T_x>={frob(A1, T['x'])}, ||T_x||^2=18")

# ------------------------------------------------------------------ P4
log()
log("[P4] Third-axis mediation: nonzero words with both i and rev(i)")


def has_mediated_reversal(w):
    # for every axis pair occurrence: does some occurrence of i ... rev(i)
    # (or rev(i) ... i) have a different-axis letter strictly between?
    # We test the NEGATION on the word level: word is 'unmediated' if there
    # exist positions p<q with AXIS equal, letters opposite, and NO
    # different-axis letter between them.
    for p in range(len(w)):
        for q in range(p + 1, len(w)):
            if AXIS[w[p]] == AXIS[w[q]] and w[q] == REV[w[p]]:
                between = w[p + 1:q]
                if all(AXIS[ch] == AXIS[w[p]] for ch in between):
                    return False  # an unmediated reversal pair exists
    return True


for L in (2, 3, 4):
    total = nz = 0
    unmediated_nonzero = []
    for tup in product(AX, repeat=L):
        w = ''.join(tup)
        axes_pm = {}
        for ch in w:
            axes_pm.setdefault(AXIS[ch], set()).add(ch)
        if not any(len(s) == 2 for s in axes_pm.values()):
            continue  # need both i and rev(i) present for some axis
        total += 1
        qw = Q(w)
        if is_zero(qw):
            continue
        nz += 1
        if not has_mediated_reversal(w):
            unmediated_nonzero.append(w)
    log(f"  L={L}: words with some axis appearing in both signs: {total}, "
        f"nonzero: {nz}, NONZERO-with-unmediated-reversal: {len(unmediated_nonzero)}")
    if unmediated_nonzero:
        log(f"    counterexamples (V's claim FAILS here): {unmediated_nonzero[:12]}")
verdict_p4 = ("PASS (every nonzero reversal word is third-axis mediated)"
              if not unmediated_nonzero else "FAIL -- see counterexamples")
log(f"  [P4] VERDICT at L<=4: {verdict_p4}")

# ------------------------------------------------------------------ P5
log()
log("[P5] Extended endpoint-law probe at L=4, mixed-sign alphabet")
words4 = []
for tup in product(AX, repeat=4):
    w = ''.join(tup)
    qw = Q(w)
    if not is_zero(qw):
        words4.append((w, qw))
log(f"  nonzero L=4 words over 6-letter alphabet: {len(words4)}")
norms = {}
for w, qw in words4:
    norms.setdefault(frob(qw, qw), []).append(w)
log(f"  norm^2 spectrum: {sorted((k, len(v)) for k, v in norms.items())}")
# Gram values among the dominant norm class
main_norm = max(norms, key=lambda k: len(norms[k]))
main = [(w, qw) for (w, qw) in words4 if frob(qw, qw) == main_norm][:120]
vals = {}
for a in range(len(main)):
    for b in range(a + 1, len(main)):
        g = frob(main[a][1], main[b][1])
        vals[g] = vals.get(g, 0) + 1
log(f"  distinct Gram values within norm^2={main_norm} class "
    f"(first {len(main)} words): {sorted(vals.items())}")

log()
log("=" * 72)
with open(OUT_PATH, 'w', encoding='utf-8') as f:
    f.write('\n'.join(_LOG) + '\n')
log(f"[results written to {OUT_PATH}]")
