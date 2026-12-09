# -*- coding: utf-8 -*-
"""
can_every_unread_computation_be_read_later.py

V (v557): 「没有读取也存在计算？有些读取在下一个周期，不在本周期。单纯就是两个元素碰撞、交互了。
自指动作不强制要求读数在本周期被确认。」
Objects (from does_moving_force_nilpotency.py): computation := W not nilpotent; readout := displacement 0.
"Unread computation in this period" := W with displacement != 0 and W not nilpotent (1578 words, length <= 4).
Deferred reading := a continuation V with disp(W) + disp(V) = 0 and W·V != 0 (the composite returns to place).

Questions:
  Q1  does every unread computation (length <= 4) admit a continuation V of length <= 4 that reads it?
  Q2  minimal continuation length distribution (how many letters later the reading comes)
  Q3  is the composite W·V itself a computation (not nilpotent)?  (reading that keeps computing)
Discriminating outcome: #W with no continuation (within the horizon) -- 0 => "deferred reading always
  available"; > 0 => computations that are never read within the horizon (pure collision).
Liveness / controls: (a) a read word (T0) is trivially continued by the empty word; (b) the nilpotent
  moving word T_x: its continuation T_X gives T_x T_X = B_x != 0 (known, D1 dictionary) -> machinery can find reads.
Nonzero / nilpotent tests mod two primes < 2^29 (as in does_moving_force_nilpotency.py).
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
PASS = []


def gate(name, ok):
    PASS.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")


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


def nonzero(Ms):
    return any(M.any() for M in Ms)


def nilpotent(Ms):
    for p, M in zip(PR, Ms):
        P = M.copy()
        for _ in range(5):
            P = (P @ P) % p
        if P.any():
            return False
    return True


def prod(A, B):
    return [(a @ b) % p for a, b, p in zip(A, B, PR)]


print("=" * 72)
print("can_every_unread_computation_be_read_later.py")
print("=" * 72)
bydisp = defaultdict(list)
for w in words:
    if nonzero(WM[w]):
        bydisp[D[w]].append(w)
for k in bydisp:
    bydisp[k].sort(key=len)

ctrl = nonzero(prod(WM['x'], WM['X']))
gate("control: T_x continued by T_X gives B_x != 0 (machinery can find a read)", ctrl)

unread = [w for w in words if nonzero(WM[w]) and D[w] != (0, 0, 0) and not nilpotent(WM[w])]
print(f"  unread computations (disp != 0, not nilpotent, length <= 4): {len(unread)}")
minlen = defaultdict(int)
never = []
keeps = 0
for w in unread:
    target = tuple(-c for c in D[w])
    found = None
    for v in bydisp.get(target, []):
        C = prod(WM[w], WM[v])
        if nonzero(C):
            found = (v, C)
            break
    if found is None:
        never.append(w)
    else:
        minlen[len(found[0])] += 1
        if not nilpotent(found[1]):
            keeps += 1
print(f"  minimal continuation length: {dict(sorted(minlen.items()))}")
print(f"  never read within horizon (continuations <= 4): {len(never)}  sample {never[:6]}")
print(f"  reading composite W·V still a computation (not nilpotent): {keeps}/{len(unread) - len(never)}")
gate("liveness: unread set non-empty and every found continuation verified nonzero", len(unread) > 0)
print(f"  DISCRIMINATING: never-read count = {len(never)} -> "
      f"{'deferred reading always available within horizon' if not never else 'some computations are never read within horizon'}")
print(f"\n  {sum(PASS)}/{len(PASS)} PASS  (discriminating count reported, not gated)")
