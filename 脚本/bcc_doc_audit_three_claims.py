# -*- coding: utf-8 -*-
"""
bcc_doc_audit_three_claims.py -- doc-rot audit (v413 core review, 2026-07-06)

Three claims in Fano-SC协边流形与边界层析.md lack any results-file provenance
(session v410.5 computed them but never landed them on disk). This script
re-verifies each from scratch with exact integer arithmetic.

Pre-registered claims (doc wording):
  [C1] §2.5(c): 3M == 2*S'^2 - 10*S'  entrywise, all 400 entries exact
       (S' = sum T_i^T T_i, M = D1^T D1, D1 = sum_{sigma in S3} T_s1 T_s2 T_s3)
  [C2] §2.4 corollary: rank[ D | T0 D ] = 16  (D = 8-dim common kernel basis,
       i.e. T0 maps the inert subspace entirely out of itself)
  [C3] §2.6 corollary: "L=4 norm^2=18 class, 22464 reversed-endpoint pairs,
       Gram all zero". The count 22464 appears nowhere in the codebase --
       recount ordered pairs (w,w') in the b=0 (norm^2=18) L=4 class with
       opposite first letter OR opposite last letter, verify Tr(Q_w^T Q_w')=0
       for every such pair, and report the true count.

Negative results are logged as-is.
"""
import importlib.util, os, time, itertools
from fractions import Fraction
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "bcc_doc_audit_three_claims_results.txt")

def log(msg=""):
    print(msg, flush=True)
    with open(OUT, "a", encoding="utf-8") as f:
        f.write(str(msg) + "\n"); f.flush()

open(OUT, "w").close()

PREV = os.path.join(HERE, "bcc_diagonal_channel_composition.py")
_spec = importlib.util.spec_from_file_location("prev", PREV)
prevmod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(prevmod)
_Td = prevmod.ref.build_T_matrices()

n = 20
T = {}
T['x'] = np.array(prevmod.to_exact_int(_Td[(1, 0, 0)]).tolist(), dtype=object)
T['y'] = np.array(prevmod.to_exact_int(_Td[(0, 1, 0)]).tolist(), dtype=object)
T['z'] = np.array(prevmod.to_exact_int(_Td[(0, 0, 1)]).tolist(), dtype=object)
T['X'] = T['x'].T.copy(); T['Y'] = T['y'].T.copy(); T['Z'] = T['z'].T.copy()
T0 = np.array(prevmod.to_exact_int(_Td[(0, 0, 0)]).tolist(), dtype=object)
LET = "xyzXYZ"
NEG = {'x': 'X', 'y': 'Y', 'z': 'Z', 'X': 'x', 'Y': 'y', 'Z': 'z'}

t00 = time.time()

# [C1] 3M == 2*S'^2 - 10*S' entrywise --------------------------------------
log("[C1] claim: 3*M == 2*S'^2 - 10*S'  (all 400 entries, exact integers)")
Sp = T['x'].T @ T['x'] + T['y'].T @ T['y'] + T['z'].T @ T['z']
D1 = sum(T[a] @ T[b] @ T[c] for (a, b, c) in itertools.permutations("xyz"))
M = D1.T @ D1
lhs = 3 * M
rhs = 2 * (Sp @ Sp) - 10 * Sp
bad = sum(1 for i in range(n) for j in range(n) if lhs[i, j] != rhs[i, j])
log("  mismatched entries: %d / 400  -> %s" % (bad, "PASS" if bad == 0 else "FAIL"))
# control: the S version must FAIL at 152 entries (documented negative)
S = T['x'] @ T['x'].T + T['y'] @ T['y'].T + T['z'] @ T['z'].T
lhsS = 3 * M
rhsS = 2 * (S @ S) - 10 * S
badS = sum(1 for i in range(n) for j in range(n) if lhsS[i, j] != rhsS[i, j])
log("  control (S version): mismatched entries = %d (documented: 152)" % badS)

# [C2] rank[D | T0 D] = 16 ---------------------------------------------------
log("\n[C2] claim: rank[D | T0*D] = 16  (T0 ejects the inert subspace)")
# D = common kernel of all six letters = ker S  cap  ker S'  (exact rational nullspace)
def nullspace_exact(A):
    """exact rational nullspace basis (columns) via Fraction Gauss elimination"""
    m = A.shape[0]
    M_ = [[Fraction(int(A[i, j])) for j in range(A.shape[1])] for i in range(m)]
    cols = A.shape[1]
    piv = []
    r = 0
    for c in range(cols):
        p = next((i for i in range(r, m) if M_[i][c] != 0), None)
        if p is None:
            continue
        M_[r], M_[p] = M_[p], M_[r]
        pv = M_[r][c]
        M_[r] = [v / pv for v in M_[r]]
        for i in range(m):
            if i != r and M_[i][c] != 0:
                f = M_[i][c]
                M_[i] = [a - f * b for a, b in zip(M_[i], M_[r])]
        piv.append(c)
        r += 1
        if r == m:
            break
    free = [c for c in range(cols) if c not in piv]
    basis = []
    for fc in free:
        v = [Fraction(0)] * cols
        v[fc] = Fraction(1)
        for ri, pc in enumerate(piv):
            v[pc] = -M_[ri][fc]
        basis.append(v)
    return basis

SSp = S + Sp  # PSD sum: ker(S+S') = ker S cap ker S' = D (both PSD)
Dbasis = nullspace_exact(SSp)
log("  dim D = %d (expected 8)" % len(Dbasis))
Dm = np.array([[v[i] for v in Dbasis] for i in range(n)], dtype=object)  # 20x8
T0f = np.array([[Fraction(int(T0[i, j])) for j in range(n)] for i in range(n)], dtype=object)
T0D = T0f @ Dm
stack = np.concatenate([Dm, T0D], axis=1)  # 20 x 16

def rank_exact(A):
    m, c = A.shape
    M_ = [[Fraction(A[i, j]) for j in range(c)] for i in range(m)]
    r = 0
    for col in range(c):
        p = next((i for i in range(r, m) if M_[i][col] != 0), None)
        if p is None:
            continue
        M_[r], M_[p] = M_[p], M_[r]
        pv = M_[r][col]
        M_[r] = [v / pv for v in M_[r]]
        for i in range(m):
            if i != r and M_[i][col] != 0:
                f = M_[i][col]
                M_[i] = [a - f * b for a, b in zip(M_[i], M_[r])]
        r += 1
        if r == m:
            break
    return r

rk = rank_exact(stack)
log("  rank[D | T0*D] = %d (claim: 16)  -> %s" % (rk, "PASS" if rk == 16 else "FAIL"))

# [C3] L=4, b=0 class: reversed-endpoint pairs, Gram zero, true count --------
log("\n[C3] claim: L=4 norm^2=18 class has 22464 reversed-endpoint pairs, Gram all zero")
words = []
for w in itertools.product(LET, repeat=4):
    ok = True
    for i in range(3):
        if w[i + 1] == w[i] or w[i + 1] == NEG[w[i]]:  # zero word or bounce
            ok = False
            break
    if ok:
        words.append(w)
log("  b=0 nonzero L=4 words: %d (reversal_map P5 documented: 384)" % len(words))
Q = {}
for w in words:
    m_ = T[w[0]]
    for a in w[1:]:
        m_ = m_ @ T[a]
    Q[w] = m_
# precompute traces lazily; count pairs with opposite first OR opposite last letter
cnt = 0
nonzero_gram = 0
first_only = last_only = both = 0
for w1 in words:
    for w2 in words:
        of = (w2[0] == NEG[w1[0]])
        ol = (w2[3] == NEG[w1[3]])
        if not (of or ol):
            continue
        cnt += 1
        if of and ol:
            both += 1
        elif of:
            first_only += 1
        else:
            last_only += 1
        tr = int(np.trace(Q[w1].T @ Q[w2]))
        if tr != 0:
            nonzero_gram += 1
log("  reversed-endpoint ordered pairs (opp first OR opp last): %d" % cnt)
log("    breakdown: first-only=%d, last-only=%d, both=%d" % (first_only, last_only, both))
log("  pairs with nonzero Gram: %d  -> %s" % (nonzero_gram,
    "Gram-zero PASS" if nonzero_gram == 0 else "Gram-zero FAIL"))
log("  count matches doc's 22464: %s" % (cnt == 22464))

log("\n[done] %.1f s" % (time.time() - t00))
