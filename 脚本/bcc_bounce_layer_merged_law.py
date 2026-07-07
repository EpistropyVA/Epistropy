"""
bcc_bounce_layer_merged_law.py — v413 ledger item 12: bounce layer (b>0)
merged statement.

 [B1] norm grading for ALL L (upgrade of the L<=6 per-word check):
      claim  |Q_w|^2 = 18 * 9^b(w),  b = adjacent (a,-a) bounce pairs.
      Proof scheme: cell quadratic identity.  For X in the 2-dim cell
      span S(c,d) (v413: every cell is exactly 2-dim, basis words len<=4):
        Tr(T_a^T X^T X T_a) = 9 * Tr(X^T X)   if a = -d   (bounce step)
        Tr(T_a^T X^T X T_a) =     Tr(X^T X)   if a != d, -d (free step)
      Quadratic in X -> verify the 3 polarization entries on each cell
      basis (v11, v12, v22), every cell, every legal letter.  If it holds
      on cells, induction over word length gives the grading for ALL L
      (each appended letter multiplies the norm by 9^[bounce]).
      PRED: holds.
 [B2] merged trace law discovery: candidate
        Tr(Q_w^T Q_w') = 18 * 3^{b(w)+b(w')} * f(first) * f(last),
      f = 1 (same), 1/3 (different axis), 0 (opposite).
      Degenerations: b=b'=0 -> three-value endpoint law; w=w' -> [B1].
      Exhaustive same-length full-alphabet pairs L = 2..5 (vectorized).
      PRED: unknown — discovery run; mismatches tabulated by structure.
NEGATIVE results reported as-is.
"""
import importlib.util, os, time, itertools
from fractions import Fraction
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "bcc_bounce_layer_merged_law_results.txt")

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
LET = "xyzXYZ"
OPP = {'x': 'X', 'y': 'Y', 'z': 'Z', 'X': 'x', 'Y': 'y', 'Z': 'z'}

def repeat_free(w):
    return all(w[p] != w[p + 1] for p in range(len(w) - 1))

def bounces(w):
    return sum(1 for p in range(len(w) - 1) if w[p + 1] == OPP[w[p]])

def Qm(w):
    M = np.eye(n, dtype=object)
    for ch in w:
        M = M @ T[ch]
    return M

t00 = time.time()

# rebuild the 36 cell bases (same closure as bcc_rinf_pf_scalar_proof) -----
cells = {(c, b): {"basis": [], "rref": [], "words": []} for c in LET for b in LET}

def reduce_vec(vec, rref):
    r = [Fraction(int(x)) for x in vec]
    for piv, row in rref:
        coef = r[piv]
        if coef:
            for idx in range(n * n):
                if row[idx]:
                    r[idx] -= coef * row[idx]
    return r

def try_add(cell, vec, word):
    r = reduce_vec(vec, cell["rref"])
    piv = next((idx for idx in range(n * n) if r[idx] != 0), None)
    if piv is None:
        return False
    inv = Fraction(1) / r[piv]
    cell["rref"].append((piv, [x * inv for x in r]))
    cell["basis"].append(vec); cell["words"].append(word)
    return True

queue = []
for c in LET:
    v = T[c].reshape(n * n)
    if try_add(cells[(c, c)], v, c):
        queue.append((c, c, v, c))
while queue:
    c, d, v, word = queue.pop(0)
    M = v.reshape(n, n)
    for a in LET:
        if a == d:
            continue
        u = (M @ T[a]).reshape(n * n)
        if try_add(cells[(c, a)], u, word + a):
            queue.append((c, a, u, word + a))
log("[setup] 36 cell bases rebuilt, dims all %d"
    % max(len(cells[k]["basis"]) for k in cells))

# [B1] cell quadratic identities ---------------------------------------------
log("[B1] cell Gram step identities: Tr((XT_a)^T XT_a) = 9^[a=-d] Tr(X^T X)")
ok1 = True
for (c, d), cell in cells.items():
    B = [v.reshape(n, n) for v in cell["basis"]]
    for a in LET:
        if a == d:
            continue
        mult = 9 if a == OPP[d] else 1
        for p in range(len(B)):
            for q in range(p, len(B)):
                lhs = int(np.trace((B[p] @ T[a]).T @ (B[q] @ T[a])))
                rhs = mult * int(np.trace(B[p].T @ B[q]))
                if lhs != rhs:
                    ok1 = False
                    log("  FAIL cell(%s,%s) letter %s entry (%d,%d): %d vs %d"
                        % (c, d, a, p, q, lhs, rhs))
log("  -> %s" % ("PASS: polarized identity holds on every cell x letter;" if ok1 else "FAIL"))
if ok1:
    log("     induction on length => |Q_w|^2 = 18 * 9^b(w) for ALL L.  QED")

# [B2] merged trace law discovery ---------------------------------------------
def fval(a, b):
    if a == b:
        return Fraction(1)
    if b == OPP[a]:
        return Fraction(0)
    return Fraction(1, 3)

log("[B2] merged law candidate Tr = 18 * 3^(b+b') * f(first) * f(last)")
for L in range(2, 6):
    words = [w for w in ("".join(t) for t in itertools.product(LET, repeat=L))
             if repeat_free(w)]
    Qs = np.array([[int(x) for x in Qm(w).reshape(n * n)] for w in words],
                  dtype=np.int64)
    G = Qs @ Qs.T
    bs = np.array([bounces(w) for w in words])
    hit = miss = 0
    mism = {}
    for iw, w in enumerate(words):
        for jw in range(iw, len(words)):
            w2 = words[jw]
            pred = 18 * Fraction(3) ** (int(bs[iw]) + int(bs[jw])) \
                   * fval(w[0], w2[0]) * fval(w[-1], w2[-1])
            if Fraction(int(G[iw, jw])) == pred:
                hit += 1
            else:
                miss += 1
                key = (int(bs[iw]), int(bs[jw]),
                       str(fval(w[0], w2[0])), str(fval(w[-1], w2[-1])))
                if key not in mism:
                    mism[key] = [0, "%s,%s: got %d want %s"
                                 % (w, w2, G[iw, jw], pred)]
                mism[key][0] += 1
    log("  L=%d: %d pairs, hits %d, misses %d" % (L, hit + miss, hit, miss))
    for key, (cnt, ex) in sorted(mism.items(), key=lambda kv: -kv[1][0])[:8]:
        log("    miss class b=%d,b'=%d f1=%s f2=%s: %d  e.g. %s"
            % (key[0], key[1], key[2], key[3], cnt, ex))

log("")
log("total %.1fs" % (time.time() - t00))
