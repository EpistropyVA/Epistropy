"""
bcc_rinf_pf_scalar_proof.py — v413: full proof of the master relation R-inf
via finite span closure (closes the last open kernel, the Pfaffian scalar).

Reduction (pure algebra, from v412 [J1][J2]):
  R-inf(i,s):  Q(i s i) = Q(i rev(s) i)   for repeat-free i s i.
  Covariance Q(rev w) = J Q(w)^T J and T_i J = J T_i^T give
    Q(i rev(s) i) = T_i Q(rev s) T_i = J (T_i Q(s) T_i)^T J,
  hence  R-inf(i,s)  <=>  Phi_i(Q(s)) = 0,
    Phi_i(X) := T_i X T_i - J (T_i X T_i)^T J        (linear in X).

Proof strategy (this script, all arithmetic exact python ints / Fractions):
 [P1] T_a T_a^T T_a = 9 T_a for all six letters (rank 2, both singular
      values 3) -> SVD telescoping Q(s) = 3 U_{s1} [2x2 product] W_{sL}^T,
      predicting dim span{Q(s): s1=c, sL=b} <= 4.  PRED: holds.
 [P2] cell spans S(c,b) := span{Q(s): s repeat-free, s1=c, sL=b} built by
      exact closure iteration from length-1 seeds; fixpoint certificate:
      v T_a in span S(c,a) for every basis v of S(c,d), every a != d.
      By induction on |s| every admissible Q(s) lies in its cell span.
      PRED: dims <= 4, fixpoint at small word length.
 [P3] Phi_i = 0 on the basis of every cell (c,b) with c != i, b != i,
      for all six i.  Linearity + [P2] closure  =>  R-inf(i,s) for ALL
      window lengths; being a matrix identity it holds in every context.
      PRED: holds (520K-case evidence, zero counterexamples).
NEGATIVE results reported as-is; a [P3] failure vector would be mined for
a minimal explicit counterexample word.
"""
import importlib.util, os, time
from fractions import Fraction
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "bcc_rinf_pf_scalar_proof_results.txt")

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

# J: fixed-point-free involutive permutation from v412 [J1]
pairs = [(0, 15), (1, 14), (2, 12), (3, 13), (4, 11), (5, 10),
         (6, 19), (7, 18), (8, 17), (9, 16)]
J = np.zeros((n, n), dtype=object)
for i, k in pairs:
    J[i, k] = 1; J[k, i] = 1
assert np.array_equal(J @ J, np.eye(n, dtype=object))
for a in LET:
    assert np.array_equal(T[a].T, J @ T[a] @ J), "J intertwiner fails on " + a
log("[J] involution verified: T_a^T = J T_a J for all six letters, J^2 = I")

t00 = time.time()

# [P1] rank-2 equal-singular-value structure -------------------------------
log("[P1] T_a T_a^T T_a == 9 T_a (rank 2, both singular values 3)")
ok = True
for a in LET:
    if not np.array_equal(T[a] @ T[a].T @ T[a], 9 * T[a]):
        ok = False; log("  FAIL at " + a)
log("  -> %s" % ("PASS" if ok else "FAIL"))

# [P2] cell span closure ----------------------------------------------------
# cell (c,b): basis = original integer vectors (flattened Q-products);
# rref = list of (pivot_index, Fraction row normalized to pivot 1).
cells = {(c, b): {"basis": [], "rref": [], "words": []} for c in LET for b in LET}

def reduce_vec(vec, rref):
    """Reduce exact vector against rref rows; return residual (Fractions)."""
    r = [Fraction(int(x)) for x in vec]
    for piv, row in rref:
        coef = r[piv]
        if coef:
            for idx in range(n * n):
                if row[idx]:
                    r[idx] -= coef * row[idx]
    return r

def try_add(cell, vec, word):
    """Exact membership test; add to basis if independent. Return added?"""
    r = reduce_vec(vec, cell["rref"])
    piv = next((idx for idx in range(n * n) if r[idx] != 0), None)
    if piv is None:
        return False
    inv = Fraction(1) / r[piv]
    cell["rref"].append((piv, [x * inv for x in r]))
    cell["basis"].append(vec)
    cell["words"].append(word)
    return True

# seeds: length-1 words
queue = []
for c in LET:
    v = T[c].reshape(n * n)
    if try_add(cells[(c, c)], v, c):
        queue.append((c, c, v, c))

# closure iteration: extend every new basis vector by every legal letter
step = 0
while queue:
    c, d, v, word = queue.pop(0)
    M = v.reshape(n, n)
    for a in LET:
        if a == d:
            continue
        u = (M @ T[a]).reshape(n * n)
        if try_add(cells[(c, a)], u, word + a):
            queue.append((c, a, u, word + a))
    step += 1

dims = {k: len(cells[k]["basis"]) for k in cells}
maxdim = max(dims.values())
maxlen = max(len(w) for k in cells for w in cells[k]["words"])
log("[P2] closure fixpoint reached: %d extension rounds" % step)
log("  cell dims (rows=first letter, cols=last letter %s):" % LET)
for c in LET:
    log("   %s: %s" % (c, " ".join(str(dims[(c, b)]) for b in LET)))
log("  max cell dim %d (telescoping bound 4: %s), max basis word length %d"
    % (maxdim, "CONFIRMED" if maxdim <= 4 else "EXCEEDED", maxlen))
log("  closure certificate: every basis vector v in S(c,d), every a != d,")
log("  v*T_a reduced to zero against S(c,a) basis -> by induction every")
log("  admissible Q(s) lies in its cell span.")
log("  cell basis words: " + " | ".join(
    "%s%s:%s" % (c, b, ",".join(cells[(c, b)]["words"]))
    for c in LET for b in LET))

# [P3] Phi_i = 0 on admissible cell bases -----------------------------------
log("[P3] Phi_i(X) = T_i X T_i - J (T_i X T_i)^T J on cells c,b != i")
allpass = True
for i in LET:
    bad = 0; tested = 0
    for c in LET:
        for b in LET:
            if c == i or b == i:
                continue
            for v, w in zip(cells[(c, b)]["basis"], cells[(c, b)]["words"]):
                X = v.reshape(n, n)
                M = T[i] @ X @ T[i]
                tested += 1
                if not np.array_equal(M, J @ M.T @ J):
                    bad += 1; allpass = False
                    if bad <= 4:
                        log("  FAIL i=%s cell(%s,%s) basis word %s" % (i, c, b, w))
    log("  i=%s: %d basis vectors tested, %d failures -> %s"
        % (i, tested, bad, "PASS" if bad == 0 else "FAIL"))

log("")
if allpass and ok:
    log("THEOREM (R-inf, all lengths): for every letter i and every")
    log("repeat-free word s with s1 != i != sL,  Q(i s i) = Q(i rev(s) i).")
    log("Proof = [J] involution + covariance reduction (pure algebra)")
    log("      + [P2] finite exact closure certificate")
    log("      + [P3] Phi_i = 0 on finite cell bases.  QED")
else:
    log("NEGATIVE: chain did not close; see failures above.")
log("total %.1fs" % (time.time() - t00))
