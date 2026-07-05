"""
bcc_rinf_mechanism_chain.py — mechanism chain for the master relation R-inf.

Chain to verify (each step exact):
 [J1] existence of an inversion intertwiner J: symmetric involution with
      T_a^T = J T_a J for a in {x,y,z} (then automatically for X,Y,Z).
      Found numerically (nullspace), then verified in exact integers.
 [J2] reversal covariance: Q(rev(w)) = J Q(w)^T J for all words (spot: all
      repeat-free w, L<=5, full alphabet).
 [J3] equivalence: R-inf for window v=isi  <=>  Q(v)J symmetric.
 [J4] rank-2 bottleneck: Q(v)J symmetric  <=>  P'_i K P'_i = 0 where
      K := Q(s)J - (Q(s)J)^T, P'_i = T_i^T T_i / 9  (single Pfaffian scalar).
      Verify P'_i K P'_i = 0 for all windows |s|<=5 (full alphabet).
 [J5] algebra-specificity: for random integer NON-path M, P'_i K P'_i != 0
      generically — the vanishing is a property of the path algebra, not of
      the compression. (Shows the remaining open piece is real content.)
NEGATIVE results reported as-is.
"""
import importlib.util, os, time
import itertools
import numpy as np
import sympy as sp

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "bcc_rinf_mechanism_chain_results.txt")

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

T = {}
T['x'] = np.array(prevmod.to_exact_int(_Td[(1, 0, 0)]).tolist(), dtype=np.int64)
T['y'] = np.array(prevmod.to_exact_int(_Td[(0, 1, 0)]).tolist(), dtype=np.int64)
T['z'] = np.array(prevmod.to_exact_int(_Td[(0, 0, 1)]).tolist(), dtype=np.int64)
T['X'] = T['x'].T.copy(); T['Y'] = T['y'].T.copy(); T['Z'] = T['z'].T.copy()
LET = "xyzXYZ"
n = 20

def repeat_free(w):
    return all(w[i] != w[i+1] for i in range(len(w)-1))

def Qm(w):
    M = np.eye(n, dtype=np.int64)
    for ch in w:
        M = M @ T[ch]
    return M

t00 = time.time()

# [J1] permutation intertwiner J via backtracking ----------------------------
log("[J1] inversion intertwiner J: permutation with T_a^T = J T_a J")
cand = [[] for _ in range(n)]
for i in range(n):
    for k in range(n):
        if all(sorted(T[a][:, i]) == sorted(T[a][k, :]) and
               sorted(T[a][i, :]) == sorted(T[a][:, k]) for a in "xyz"):
            cand[i].append(k)
pi = [-1]*n; used = [False]*n
order = sorted(range(n), key=lambda i: len(cand[i]))
def bt(d):
    if d == n:
        return True
    i = order[d]
    for k in cand[i]:
        if used[k]:
            continue
        if all(all(T[a][k, pi[order[dd]]] == T[a][order[dd], i] and
                   T[a][pi[order[dd]], k] == T[a][i, order[dd]] for a in "xyz")
               for dd in range(d)):
            pi[i] = k; used[k] = True
            if bt(d+1):
                return True
            pi[i] = -1; used[k] = False
    return False
if not bt(0):
    log("  NO permutation J -> chain stops")
    raise SystemExit
J = np.zeros((n, n), dtype=np.int64)
for i in range(n):
    J[i, pi[i]] = 1
assert np.array_equal(J, J.T) and np.array_equal(J @ J, np.eye(n, dtype=np.int64))
assert all(np.array_equal(T[a].T, J @ T[a] @ J) for a in "xyz")
log("  J = fixed-point-free involutive permutation, pairs %s"
    % sorted(tuple(sorted((i, pi[i]))) for i in range(n) if i < pi[i]))
log("  exact: T_a^T = J T_a J for a=x,y,z (hence all six letters)")

# [J2] reversal covariance ----------------------------------------------------
log("[J2] Q(rev(w)) == J Q(w)^T J, all repeat-free words L<=5, full alphabet")
bad = tot = 0
for L in (2, 3, 4, 5):
    for tup in itertools.product(LET, repeat=L):
        w = "".join(tup)
        if not repeat_free(w):
            continue
        tot += 1
        if not np.array_equal(Qm(w[::-1]), J @ Qm(w).T @ J):
            bad += 1
            if bad <= 5:
                log("  FAIL: %s" % w)
log("  words %d, failures %d -> %s" % (tot, bad, "PASS" if bad == 0 else "FAIL"))

# [J3]+[J4] window reduction --------------------------------------------------
log("[J3/J4] windows v=isi: R-inf <-> Q(v)J symmetric <-> P'_i K P'_i = 0")
bad3 = bad4 = tot = 0
for slen in (1, 2, 3, 4, 5):
    for i in LET:
        for s in itertools.product(LET, repeat=slen):
            s = "".join(s)
            v = i + s + i
            if not repeat_free(v):
                continue
            tot += 1
            Qv = Qm(v); QJ = Qv @ J
            sym = np.array_equal(QJ, QJ.T)
            rinf = np.array_equal(Qv, Qm(i + s[::-1] + i))
            if sym != rinf or not rinf:
                bad3 += 1
                if bad3 <= 5:
                    log("  J3 FAIL: %s sym=%s rinf=%s" % (v, sym, rinf))
            M = Qm(s)
            K = M @ J - J @ M.T
            # P'_i K P'_i = T_i^T T_i K T_i^T T_i / 81; zero iff T_i K T_i^T = 0
            if np.any(T[i] @ K @ T[i].T):
                bad4 += 1
                if bad4 <= 5:
                    log("  J4 FAIL: %s" % v)
log("  windows %d, J3 failures %d, J4 (T_i K T_i^T != 0) failures %d -> %s"
    % (tot, bad3, bad4, "PASS" if bad3 == bad4 == 0 else "FAIL"))

# [J5] algebra specificity ----------------------------------------------------
log("[J5] control: random non-path integer M -> is T_i K T_i^T generically 0?")
rng = np.random.default_rng(7)
nz = 0
for trial in range(50):
    M = rng.integers(-3, 4, size=(n, n)).astype(np.int64)
    K = M @ J - J @ M.T
    if np.any(T['x'] @ K @ T['x'].T):
        nz += 1
log("  50 random M: nonzero compressions %d (expect ~50 if path-specific)" % nz)

log("")
log("total %.1fs" % (time.time() - t00))
