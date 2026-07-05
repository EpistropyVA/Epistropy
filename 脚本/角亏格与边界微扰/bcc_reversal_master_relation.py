"""
bcc_reversal_master_relation.py — full-alphabet identity audit + master
relation test for the connectivity lemma.

Context (v412 finding): the v410 connectivity test (bcc_spoke_identity_test
S3) ran on the 3-letter alphabet {x,y,z} and its edge set ALREADY included
the general alternating-block family R3_m (m>=2), so doc 2.2's "R1+R2
suffice" is a bookkeeping error. Over the FULL 6-letter alphabet with
R1+R2 only, classes split at L=6 and L=8 (bcc_connectivity_boundary_case),
and every split pair has the alternating-block shape i (jk)^m i.

This script (exact integer arithmetic via numpy int64; entries stay far
below 2^63 for L<=12):
 [I1] R1 interior swap identity over all 6 letters (incl. opposite pairs
      like x,-x), all 1-letter repeat-free contexts.  PRED: holds.
 [I2] R2 spoke identity over all 6 letters (i,j,k symbol-distinct, so
      j=-i etc. now included).  PRED: holds.
 [I3] R3_m alternating block, m=2,3,4, all 6 letters.  PRED: holds.
 [I4] MASTER RELATION R-inf: Q(A. i s i .B) == Q(A. i rev(s) i .B) for any
      interior block s (the window bounded by two equal letters, interior
      reversed), |s| = 1..5, all 1-letter contexts.  R1 is NOT of this form;
      R2 (s=jik) and R3_m (s=(jk)^m j k ... ) ARE.  PRED: unknown — this is
      the candidate single relation subsuming R2+R3_m, same root as the
      reversal algebra T_{-i} = T_i^T (doc 2.6).
NEGATIVE results reported as-is.
"""
import importlib.util, os, time
import itertools
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "bcc_reversal_master_relation_results.txt")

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

def np_int(M):
    import sympy as sp
    A = sp.Matrix(M) if not hasattr(M, "shape") else M
    return np.array(prevmod.to_exact_int(_Td[(1,0,0)]).tolist(), dtype=object)

import sympy as sp
T = {}
T['x'] = np.array(prevmod.to_exact_int(_Td[(1, 0, 0)]).tolist(), dtype=np.int64)
T['y'] = np.array(prevmod.to_exact_int(_Td[(0, 1, 0)]).tolist(), dtype=np.int64)
T['z'] = np.array(prevmod.to_exact_int(_Td[(0, 0, 1)]).tolist(), dtype=np.int64)
T['X'] = T['x'].T.copy(); T['Y'] = T['y'].T.copy(); T['Z'] = T['z'].T.copy()
LET = "xyzXYZ"
n = T['x'].shape[0]

def Q(w):
    M = np.eye(n, dtype=np.int64)
    for ch in w:
        M = M @ T[ch]
    return M

def repeat_free(w):
    return all(w[i] != w[i+1] for i in range(len(w)-1))

def contexts_for(core):
    """1-letter contexts a,b keeping a+core+b repeat-free; plus empty."""
    outs = [("", "")]
    for a in LET:
        if a != core[0]:
            outs.append((a, ""))
    for b in LET:
        if b != core[-1]:
            outs.append(("", b))
    for a in LET:
        for b in LET:
            if a != core[0] and b != core[-1]:
                outs.append((a, b))
    return outs

t00 = time.time()

# [I1] R1 over 6 letters
log("[I1] R1 interior swap, full alphabet, 1-letter contexts both sides")
bad = 0; tot = 0
for i, j in itertools.permutations(LET, 2):
    core1, core2 = i + j, j + i
    for a in LET:
        for b in LET:
            w1 = a + core1 + b; w2 = a + core2 + b
            if not (repeat_free(w1) and repeat_free(w2)):
                continue
            tot += 1
            if not np.array_equal(Q(w1), Q(w2)):
                bad += 1
                if bad <= 6:
                    log("  FAIL: %s vs %s" % (w1, w2))
log("  pairs tested %d, failures %d  -> %s" % (tot, bad, "PASS" if bad == 0 else "FAIL"))

# [I2] R2 over 6 letters (opposites now allowed as j,k or even j=-i)
log("[I2] R2 spoke i j i k i <-> i k i j i, full alphabet, with/without contexts")
bad = 0; tot = 0
for i, j, k in itertools.permutations(LET, 3):
    w1 = i + j + i + k + i; w2 = i + k + i + j + i
    for a, b in contexts_for(w1):
        u1, u2 = a + w1 + b, a + w2 + b
        tot += 1
        if not np.array_equal(Q(u1), Q(u2)):
            bad += 1
            if bad <= 6:
                log("  FAIL: %s vs %s" % (u1, u2))
log("  cases tested %d, failures %d  -> %s" % (tot, bad, "PASS" if bad == 0 else "FAIL"))

# [I3] R3_m, m=2,3,4, full alphabet
for m in (2, 3, 4):
    log("[I3] R3_m alternating block i (jk)^%d i, full alphabet, no context" % m)
    bad = 0; tot = 0
    for i, j, k in itertools.permutations(LET, 3):
        w1 = i + (j + k) * m + i; w2 = i + (k + j) * m + i
        tot += 1
        if not np.array_equal(Q(w1), Q(w2)):
            bad += 1
            if bad <= 6:
                log("  FAIL: %s vs %s" % (w1, w2))
    log("  cases %d, failures %d  -> %s" % (tot, bad, "PASS" if bad == 0 else "FAIL"))

# [I4] master relation: interior reversal of i-bounded window
log("[I4] MASTER R-inf: Q(a. i s i .b) == Q(a. i rev(s) i .b), |s|=1..5")
for slen in (1, 2, 3, 4, 5):
    bad = 0; tot = 0; nontriv = 0
    t0 = time.time()
    for i in LET:
        for s in itertools.product(LET, repeat=slen):
            s = "".join(s)
            w1 = i + s + i; w2 = i + s[::-1] + i
            if not (repeat_free(w1) and repeat_free(w2)):
                continue
            if w1 == w2:
                continue
            nontriv += 1
            # no-context check first; context check only on window equality
            q1, q2 = Q(w1), Q(w2)
            if not np.array_equal(q1, q2):
                bad += 1
                if bad <= 8:
                    log("  FAIL(global): %s vs %s" % (w1, w2))
                continue
            for a, b in contexts_for(w1):
                if (a, b) == ("", ""):
                    continue
                tot += 1
                u1, u2 = a + w1 + b, a + w2 + b
                if not np.array_equal(Q(u1), Q(u2)):
                    bad += 1
                    if bad <= 8:
                        log("  FAIL(context): %s vs %s" % (u1, u2))
    log("  |s|=%d: windows %d, context cases %d, failures %d -> %s  (%.1fs)"
        % (slen, nontriv, tot, bad, "PASS" if bad == 0 else "FAIL", time.time()-t0))

log("")
log("total %.1fs" % (time.time() - t00))
