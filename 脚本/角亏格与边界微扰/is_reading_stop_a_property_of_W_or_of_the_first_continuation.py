# -*- coding: utf-8 -*-
"""
is_reading_stop_a_property_of_W_or_of_the_first_continuation.py

Computes (third person, finite horizon): on the 20x20 integer-matrix carrier of the 7 generators
(x X y Y z Z, T0), words of length <=4, continuations V of length 1..4.
 Definitions as in can_every_unread_computation_be_read_later.py / does_moving_force_nilpotency.py:
 unread W := nonzero, disp != 0, not nilpotent (W^32 != 0 mod either of 536870909, 536870879);
 continuation V := disp(W)+disp(V)=0 and W*V != 0.
 Task 1: the 18 W whose FIRST continuation (original script's order: by length, then words order)
   gives a nilpotent composite; for each, ALL continuations: total / composite nilpotent / not nilpotent.
 Task 2: for all unread W: minimal continuation length vs L1 norm of disp(W): equal / longer.
Scope: horizon only (20-face carrier, |W|<=4, |V|<=4); no universal claim.
Calibration (printed first, script exits if any fails): (1) T_x*T_X != 0; (2) disp('xy')=(1,1,0), L1=2;
 (3) 1578 unread, min-continuation distribution {1:432,2:630,3:396,4:120}, 1560/1578 composites non-nilpotent.
"""
import importlib.util
import io
import sys
from itertools import product
from collections import defaultdict

import numpy as np

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/角亏格与边界微扰"
_spec = importlib.util.spec_from_file_location("bcc_diagonal_channel_composition",
                                               BASE_DIR + "/bcc_diagonal_channel_composition.py")
prevmod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prevmod)
ref = prevmod.ref
_Td = ref.build_T_matrices()
_tei = prevmod.to_exact_int
disp = {'x': (1, 0, 0), 'X': (-1, 0, 0), 'y': (0, 1, 0), 'Y': (0, -1, 0), 'z': (0, 0, 1), 'Z': (0, 0, -1),
        '0': (0, 0, 0)}
PR = (536870909, 536870879)
N = 20
Tm = {p: {k: np.array([[int(x) % p for x in row] for row in _tei(_Td[v])], dtype=np.int64)
          for k, v in disp.items()} for p in PR}


def nz(Ms):
    return any(M.any() for M in Ms)


def nil(Ms):
    for p, M in zip(PR, Ms):
        P = M.copy()
        for _ in range(5):
            P = (P @ P) % p
        if P.any():
            return False
    return True


def pr(A, B):
    return [(a @ b) % p for a, b, p in zip(A, B, PR)]


def l1(d):
    return sum(abs(c) for c in d)


words = [''.join(w) for L in range(1, 5) for w in product('xXyYzZ0', repeat=L)]
WM = {}
for w in words:
    WM[w] = []
    for p in PR:
        M = np.eye(N, dtype=np.int64)
        for ch in w:
            M = (M @ Tm[p][ch]) % p
        WM[w].append(M)
D = {w: tuple(sum(disp[c][i] for c in w) for i in range(3)) for w in words}
bydisp = defaultdict(list)
for w in words:
    if nz(WM[w]):
        bydisp[D[w]].append(w)
for k in bydisp:
    bydisp[k].sort(key=len)
unread = [w for w in words if nz(WM[w]) and D[w] != (0, 0, 0) and not nil(WM[w])]
info = {}
for w in unread:
    conts = []
    for v in bydisp.get(tuple(-c for c in D[w]), []):
        C = pr(WM[w], WM[v])
        if nz(C):
            conts.append((v, nil(C)))
    info[w] = conts
out = []


def P(s=''):
    print(s)
    out.append(s)


NL = chr(10)
c1 = nz(pr(WM['x'], WM['X']))
c2 = (D['xy'] == (1, 1, 0) and l1(D['xy']) == 2)
minlen = defaultdict(int)
keeps = 0
nocont = []
for w in unread:
    if not info[w]:
        nocont.append(w)
        continue
    minlen[len(info[w][0][0])] += 1
    if not info[w][0][1]:
        keeps += 1
dist = dict(sorted(minlen.items()))
c3 = (len(unread) == 1578 and dist == {1: 432, 2: 630, 3: 396, 4: 120} and keeps == 1560)
P(f"CALIBRATION: (1) T_x*T_X!=0: {'REPRODUCED' if c1 else 'NOT'} | (2) xy disp (1,1,0) L1=2: {'REPRODUCED' if c2 else 'NOT'} | (3) 1578 / {dist} / {keeps}/1578: {'REPRODUCED' if c3 else 'NOT'} (got {len(unread)}, no-cont {len(nocont)})")
if not (c1 and c2 and c3):
    sys.exit(1)
first_nil = [w for w in unread if info[w] and info[w][0][1]]
P(NL + f"TASK 1: W with first continuation giving nilpotent composite: {len(first_nil)}")
P("W | disp | len | first V | #cont total | #composite nilpotent | #composite not nilpotent")
tn = tnn = allnil = 0
for w in first_nil:
    c = info[w]
    n = sum(1 for _, z in c if z)
    m = len(c) - n
    tn += n
    tnn += m
    allnil += (m == 0)
    P(f"{w} | {D[w]} | {len(w)} | {c[0][0]} | {len(c)} | {n} | {m}")
P(f"sum: nilpotent {tn}, not nilpotent {tnn}; W with ALL continuations nilpotent: {allnil}/{len(first_nil)}; W with >=1 non-nilpotent continuation: {len(first_nil) - allnil}")
P("not-nilpotent continuations (W: V list):")
for w in first_nil:
    P(f"  {w}: {[v for v, z in info[w] if not z]}")
eq = lo = 0
longer = []
for w in unread:
    if not info[w]:
        continue
    m = len(info[w][0][0])
    assert m >= l1(D[w])
    if m == l1(D[w]):
        eq += 1
    else:
        lo += 1
        longer.append((w, D[w], l1(D[w]), m))
P(NL + f"TASK 2: min continuation length vs L1(disp W) over {len(unread) - len(nocont)} W: equal {eq}, longer {lo}")
P(f"samples (W, disp, L1, minlen), {min(30, lo)} of {lo}:")
for t in longer[:30]:
    P("  " + str(t))
open(__file__[:-3] + "_results.txt", "w", encoding="utf-8").write(NL.join(out) + NL)
