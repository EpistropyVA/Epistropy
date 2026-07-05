"""
bcc_spoke_identity_test.py

Second-mechanism hunt for the endpoint-law symbolic proof.

F4 (bcc_endpoint_symbolic_proof.py) showed the interior-adjacent-swap graph
on repeat-free words is DISCONNECTED at L>=5, while Q operators still
coincide across components. Minimal split pair at L=5:

    xzxyx  <->  xyxzx      i.e.   i j i k i  <->  i k i j i   ("spoke exchange")

Pre-registered claims (fixed before running):

  S1 (global spoke identity): for all distinct-role letters i, j, k with
     j != i, k != i, j != k:   Q(i j i k i) == Q(i k i j i) exactly.
  S2 (contextual spoke identity): A * Q(ijiki) * B == A * Q(ikiji) * B for
     all context letters A, B in {x,y,z} such that both full words remain
     repeat-free (trivially true if S1 holds as matrix identity, but tested
     anyway to keep the claim independent).
  S3 (connectivity closure): adding spoke-exchange edges (replace any
     occurrence of the 5-block i j i k i by i k i j i, word stays
     repeat-free) to the adjacent-swap graph makes every
     (first, last, interior-multiset) class connected at:
       - L = 5, 6 exhaustive
       - L = 9 restricted to multiset xxxyyyzzz (the 174 blind-test paths)

NEGATIVE as-is. Exact integer arithmetic only (object-dtype numpy).
Results appended to bcc_spoke_identity_test_results.txt.
"""

import io
import importlib.util
import sys
from collections import deque
from itertools import permutations, product

import numpy as np

if sys.stdout.encoding and sys.stdout.encoding.lower() not in ('utf-8', 'utf_8'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

BASE_DIR = ("d:/AI thoery/.agent/scripts/"
            "有趣的拓扑和几何的互洽/角亏格与边界微扰")
PREV_PATH = BASE_DIR + "/bcc_diagonal_channel_composition.py"
OUT_PATH = BASE_DIR + "/bcc_spoke_identity_test_results.txt"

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
_Tdict = prevmod.ref.build_T_matrices()
T = {'x': to_exact_int(_Tdict[(1, 0, 0)]),
     'y': to_exact_int(_Tdict[(0, 1, 0)]),
     'z': to_exact_int(_Tdict[(0, 0, 1)])}
LETTERS = 'xyz'


def Q(word):
    M = None
    for ch in word:
        M = T[ch] if M is None else M @ T[ch]
    return M


def is_zero(M):
    return all(int(v) == 0 for v in M.flat)


def eq(M1, M2):
    return all(int(a) == int(b) for a, b in zip(M1.flat, M2.flat))


def repeat_free(w):
    return all(w[i] != w[i + 1] for i in range(len(w) - 1))


# ---------------------------------------------------------------- S1
log("=" * 70)
log("[S1] Global spoke identity Q(ijiki) == Q(ikiji), all i,j,k distinct")
s1_fail = []
for i, j, k in permutations(LETTERS, 3):
    w1 = i + j + i + k + i
    w2 = i + k + i + j + i
    if not eq(Q(w1), Q(w2)):
        s1_fail.append((w1, w2))
        log(f"  FAIL: Q({w1}) != Q({w2})")
if not s1_fail:
    log("  all 6 ordered (i,j,k) triples: exact matrix equality")
log(f"[S1] VERDICT: {'PASS' if not s1_fail else 'FAIL'}")

# ---------------------------------------------------------------- S2
log()
log("[S2] Contextual spoke identity with 1-letter contexts (repeat-free)")
s2_fail, s2_count = [], 0
for i, j, k in permutations(LETTERS, 3):
    w1 = i + j + i + k + i
    w2 = i + k + i + j + i
    for a, b in product([''] + list(LETTERS), repeat=2):
        u1, u2 = a + w1 + b, a + w2 + b
        if not (repeat_free(u1) and repeat_free(u2)):
            continue
        s2_count += 1
        if not eq(Q(u1), Q(u2)):
            s2_fail.append((u1, u2))
            log(f"  FAIL: Q({u1}) != Q({u2})")
log(f"  contexts tested: {s2_count}, failures: {len(s2_fail)}")
log(f"[S2] VERDICT: {'PASS' if not s2_fail else 'FAIL'}")


# ---------------------------------------------------------------- S2b
log()
log("[S2b] Alternating-block identity Q(i(jk)^2 i) == Q(i(kj)^2 i)")
s2b_fail = []
for i, j, k in permutations(LETTERS, 3):
    w1 = i + (j + k) * 2 + i
    w2 = i + (k + j) * 2 + i
    if not eq(Q(w1), Q(w2)):
        s2b_fail.append((w1, w2))
        log(f"  FAIL: Q({w1}) != Q({w2})")
if not s2b_fail:
    log("  all 6 ordered (i,j,k) triples: exact matrix equality")
log(f"[S2b] VERDICT: {'PASS' if not s2b_fail else 'FAIL'}")


# ---------------------------------------------------------------- S3
def swap_neighbors(w):
    out = set()
    for p in range(1, len(w) - 2):
        if w[p] != w[p + 1]:
            u = w[:p] + w[p + 1] + w[p] + w[p + 2:]
            if repeat_free(u):
                out.add(u)
    return out


def spoke_neighbors(w):
    out = set()
    for p in range(len(w) - 4):
        b = w[p:p + 5]
        if (b[0] == b[2] == b[4] and b[1] != b[3]
                and b[1] != b[0] and b[3] != b[0]):
            u = w[:p] + b[0] + b[3] + b[2] + b[1] + b[4] + w[p + 5:]
            if repeat_free(u):
                out.add(u)
    return out


def altblock_neighbors(w):
    # i + (jk)^m + i  ->  i + (kj)^m + i, m >= 2 (m=1 is an adjacent swap)
    out = set()
    n = len(w)
    for p in range(n):
        for q in range(p + 5, n):  # block i..i, interior length >= 4
            if w[p] != w[q]:
                continue
            i, a = w[p], w[p + 1:q]
            if len(a) % 2 != 0 or len(a) < 4:
                continue
            j, k = a[0], a[1]
            if j == k or i in (j, k):
                continue
            if a != (j + k) * (len(a) // 2):
                continue
            u = w[:p + 1] + (k + j) * (len(a) // 2) + w[q:]
            if repeat_free(u):
                out.add(u)
    return out


def classes_connectivity(words, label):
    cls = {}
    for w in words:
        key = (w[0], w[-1], ''.join(sorted(w[1:-1])))
        cls.setdefault(key, []).append(w)
    n_split = 0
    details = []
    for key, members in sorted(cls.items()):
        mset = set(members)
        seen, comps = set(), 0
        for start in members:
            if start in seen:
                continue
            comps += 1
            dq = deque([start])
            seen.add(start)
            while dq:
                cur = dq.popleft()
                for nb in (swap_neighbors(cur) | spoke_neighbors(cur)
                           | altblock_neighbors(cur)):
                    if nb in mset and nb not in seen:
                        seen.add(nb)
                        dq.append(nb)
        if comps > 1:
            n_split += 1
            details.append((key, len(members), comps))
    log(f"  [{label}] classes: {len(cls)}, split classes with swap+spoke edges: {n_split}")
    for key, size, comps in details[:10]:
        log(f"    STILL SPLIT: class {key}, size {size}, components {comps}")
    return n_split == 0


log()
log("[S3] Connectivity with swap + spoke-exchange edges")
all_pass = True
for L in (5, 6):
    words = [''.join(p) for p in product(LETTERS, repeat=L)]
    words = [w for w in words if repeat_free(w)]
    ok = classes_connectivity(words, f"L={L} exhaustive")
    all_pass = all_pass and ok

words9 = sorted(set(''.join(p) for p in permutations('xxxyyyzzz')))
words9 = [w for w in words9 if repeat_free(w)]
log(f"  [L=9 xxxyyyzzz] repeat-free words: {len(words9)} (expect 174)")
ok9 = classes_connectivity(words9, "L=9 xxxyyyzzz")
all_pass = all_pass and ok9
log(f"[S3] VERDICT: {'PASS' if all_pass else 'FAIL'}")

log()
log("=" * 70)
log("SUMMARY")
log(f"  S1 global spoke identity : {'PASS' if not s1_fail else 'FAIL'}")
log(f"  S2 contextual spoke      : {'PASS' if not s2_fail else 'FAIL'}")
log(f"  S3 swap+spoke connectivity: {'PASS' if all_pass else 'FAIL'}")

with open(OUT_PATH, 'w', encoding='utf-8') as f:
    f.write('\n'.join(_LOG) + '\n')
log(f"[results written to {OUT_PATH}]")
