# -*- coding: utf-8 -*-
"""
does_moving_force_nilpotency.py

V (v557) pushed on 「计算位即读出位」: my first argument defined "computation" by the same two properties
that define the readout position (zero displacement + T^2 != 0) -> same-source self-proof, 0 bit.
Independent definitions (V's hint im/ker):
  computation  := im W ⊄ ker W  for some power, i.e. W NOT nilpotent (output re-enters as input)
  readout      := total displacement of W = (0,0,0)
Among the 7 generators each criterion alone selects T0. Are the criteria independent, or does
"moving => nilpotent" hold structurally?

Contingency over ALL words of length 1..4 in the 7 letters (7+49+343+2401 = 2800 words):
  rows: displacement zero / nonzero ; columns: nilpotent / not nilpotent
Discriminating cell: (displacement nonzero, NOT nilpotent).
  count = 0  -> "moving => nilpotent" holds on this word set: computation ⊆ readout (structural)
  count > 0  -> criteria independent at word level; generator-level coincidence is 1-of-7 only
Nilpotency: W^20 == 0 (20x20 matrices), computed mod two primes < 2^29 (no int64 overflow);
  a word is called nilpotent only if W^20 ≡ 0 mod both primes. Positive control: T_x (T_x^2 = 0 known);
  negative control: T0 (known non-nilpotent: breaks T_a^2 = 0).
Generators: imported from bcc_diagonal_channel_composition.ref.build_T_matrices (same as
  universal_grading_group_of_the_seven_generators.py), exact integers.
"""
import importlib.util
import io
import sys
from itertools import product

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
T = {k: np.array(_tei(_Td[v]), dtype=object) for k, v in disp.items()}
PR = (536870909, 536870879)
Tm = {p: {k: np.array([[int(x) % p for x in row] for row in M], dtype=np.int64) for k, M in T.items()} for p in PR}
N = 20
PASS = []


def gate(name, ok):
    PASS.append(ok)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")


def matmul(A, B, p):
    return (A @ B) % p


def word_mat(w, p):
    M = np.eye(N, dtype=np.int64)
    for ch in w:
        M = matmul(M, Tm[p][ch], p)
    return M


def nilpotent(w):
    for p in PR:
        M = word_mat(w, p)
        P = M.copy()
        # square 5 times -> M^32, enough since nilpotency index <= 20
        for _ in range(5):
            P = matmul(P, P, p)
        if P.any():
            return False
    return True


def is_zero(w):
    return not any(word_mat(w, p).any() for p in PR)


print("=" * 72)
print("does_moving_force_nilpotency.py")
print("=" * 72)
gate("controls: T_x nilpotent, T0 not nilpotent", nilpotent('x') and not nilpotent('0'))

table = {(dz, nil): 0 for dz in (True, False) for nil in (True, False)}
zero_words = 0
witnesses = []
for L in range(1, 5):
    for w in product('xXyYzZ0', repeat=L):
        w = ''.join(w)
        if is_zero(w):
            zero_words += 1
            continue
        d = tuple(sum(disp[c][i] for c in w) for i in range(3))
        dz = d == (0, 0, 0)
        nil = nilpotent(w)
        table[(dz, nil)] += 1
        if not dz and not nil and len(witnesses) < 5:
            witnesses.append((w, d))
print(f"  words 1..4: 2800, zero words {zero_words}, nonzero {sum(table.values())}")
print(f"                      nilpotent   not-nilpotent")
print(f"  displacement 0    : {table[(True, True)]:9d}   {table[(True, False)]:9d}")
print(f"  displacement != 0 : {table[(False, True)]:9d}   {table[(False, False)]:9d}")
if witnesses:
    print(f"  witnesses (moving, not nilpotent): {witnesses}")
gate("liveness: both displacement classes are populated by nonzero words",
     table[(True, True)] + table[(True, False)] > 0 and table[(False, True)] + table[(False, False)] > 0)
print(f"  DISCRIMINATING cell (moving AND not nilpotent) = {table[(False, False)]}  "
      f"-> {'moving => nilpotent holds on words <= 4' if table[(False, False)] == 0 else 'criteria independent'}")
print(f"\n  {sum(PASS)}/{len(PASS)} PASS  (the discriminating cell is reported, not gated)")
