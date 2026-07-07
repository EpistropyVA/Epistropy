"""
bcc_full_alphabet_normal_form.py — v413: normal form theorem for the FULL
6-letter path algebra (the true merged statement of ledger item 12).

Claim (implied at L<=5 by the merged trace law via Cauchy-Schwarz equality):
    Q_w = 3^{b(w)} * Ehat^L_{first,last}
where Ehat depends only on (first letter, last letter, length L), and the
Ehat states are expected to cycle with period 2 (as in the positive case).

 [M1] collapse check L = 1..7: within each (L, c, b) group all normalized
      operators coincide: 3^{bmax-b(w)} Q_w identical.  PRED: holds.
 [M2] Ehat state periodicity across L (36-cell states, scalar-normalized).
      PRED: period 2 from small L.
 [M3] transfer consistency on the cycle states:
      Ehat_{cd} T_a = 3^{[a=-d]} * Ehat'_{ca}  for every cell, every a != d,
      independent of d-history => induction gives the normal form for ALL L.
      PRED: holds.
 [M4] trace table on cycle states: Tr(Ehat_{cb}^T Ehat_{c'b'}) =
      18 f(c,c') f(b,b'), f in {1, 1/3, 0} => merged law
      Tr(Q_w^T Q_w') = 18 * 3^{b+b'} f f  for ALL same-length pairs, all L.
      PRED: holds.
Together: [M1-M4] = normal form theorem; three-value endpoint law, 9^b
grading, R-inf, and the R1 domain criterion all become corollaries.
NEGATIVE results reported as-is.
"""
import importlib.util, os, time, itertools
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "bcc_full_alphabet_normal_form_results.txt")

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

def bounces(w):
    return sum(1 for p in range(len(w) - 1) if w[p + 1] == OPP[w[p]])

t00 = time.time()

# [M1] + state collection ------------------------------------------------------
log("[M1] full-alphabet collapse Q_w = 3^b(w) Ehat^L_{c,b}, L = 1..7")
LMAX = 7
states = {}          # L -> dict cell -> (matrix(int, at b=0 scale), ok-flag)
ok1 = True
words = list(LET)
Qc = {w: T[w] for w in LET}
for L in range(1, LMAX + 1):
    if L > 1:
        newQ = {}
        words2 = []
        for w in words:
            Mw = Qc[w]
            for a in LET:
                if a != w[-1]:
                    newQ[w + a] = Mw @ T[a]
                    words2.append(w + a)
        words, Qc = words2, newQ
    groups = {}
    for w in words:
        groups.setdefault((w[0], w[-1]), []).append(w)
    st = {}
    bad = 0
    for cell, ws in groups.items():
        # normalize to b=0 scale: Ehat = Q_w / 3^b -> compare Q_w vs 3^b * ref
        ref_w = min(ws, key=bounces)
        b0 = bounces(ref_w)
        assert b0 == 0 or all(bounces(w) >= b0 for w in ws)
        ref = Qc[ref_w] * (3 ** b0 if False else 1)   # keep raw; compare scaled
        for w in ws:
            db = bounces(w) - b0
            if not np.array_equal(Qc[w], ref * (3 ** db)):
                bad += 1; ok1 = False
                if bad <= 3:
                    log("  FAIL L=%d cell(%s,%s): %s vs %s" % (L, cell[0], cell[1], ref_w, w))
        # store Ehat at the ref scale divided by 3^b0 (b0 should be 0 for all cells at L>=2? report)
        st[cell] = (ref, b0)
    states[L] = st
    log("  L=%d: %d words, %d cells, collapse %s (min-bounce per cell: %s)"
        % (L, len(words), len(st), "OK" if bad == 0 else "FAIL(%d)" % bad,
           "all 0" if all(v[1] == 0 for v in st.values())
           else str(sorted(set(v[1] for v in st.values())))))

# [M2] periodicity --------------------------------------------------------------
log("[M2] Ehat state periodicity (36-cell states)")
def state_eq(L1, L2):
    s1, s2 = states[L1], states[L2]
    if set(s1) != set(s2):
        return False
    for cell in s1:
        M1, b1 = s1[cell]; M2, b2 = s2[cell]
        # compare M1/3^b1 == M2/3^b2 cross-multiplied
        if not np.array_equal(M1 * (3 ** b2), M2 * (3 ** b1)):
            return False
    return True
period = None; L1s = None
for p in (1, 2, 3, 4):
    for Ls in range(2, LMAX - p + 1):
        if all(state_eq(Lx, Lx + p) for Lx in range(Ls, LMAX - p + 1)):
            period, L1s = p, Ls
            break
    if period:
        break
log("  %s" % ("period %d from L=%d" % (period, L1s) if period else "NO period <= 4 (NEGATIVE)"))

# [M3] transfer consistency on cycle states -------------------------------------
ok3 = True
if period:
    log("[M3] cycle-state transfer: Ehat_{cd} T_a == 3^[a=-d] Ehat'_{ca}")
    for Ls in range(L1s, L1s + period):
        S, S2 = states[Ls], states[Ls + 1]
        for (c, d), (M, b) in S.items():
            for a in LET:
                if a == d:
                    continue
                M2, b2 = S2[(c, a)]
                bounce = 1 if a == OPP[d] else 0
                # (M/3^b) T_a == 3^bounce * M2/3^b2
                if not np.array_equal((M @ T[a]) * (3 ** b2),
                                      M2 * (3 ** (b + bounce))):
                    ok3 = False
                    log("  FAIL L=%d cell(%s,%s) letter %s" % (Ls, c, d, a))
        log("  state s_%d: %s" % (Ls, "OK" if ok3 else "FAIL"))

# [M4] trace table on cycle states -----------------------------------------------
def fnum(a, b):   # 9*f to stay integral: 9, 3, 0
    if a == b:
        return 9
    if b == OPP[a]:
        return 0
    return 3

ok4 = True
if period:
    log("[M4] cycle-state trace table: Tr(Ehat^T Ehat') = 18 f f")
    for Ls in range(L1s, L1s + period):
        S = states[Ls]
        bad = 0
        for (c, b), (M, bb) in S.items():
            for (c2, b2), (M2, bb2) in S.items():
                tr = int(np.trace(M.T @ M2))          # = 9^?; scale 3^{bb+bb2}
                # want Tr(Ehat^T Ehat') = 18 f(c,c2) f(b,b2)
                # tr / 3^{bb+bb2} == 18 * (fnum/9)(c,c2) * (fnum/9)(b,b2)
                lhs = tr * 81
                rhs = 18 * fnum(c, c2) * fnum(b, b2) * (3 ** (bb + bb2))
                if lhs != rhs:
                    bad += 1; ok4 = False
                    if bad <= 4:
                        log("  FAIL L=%d (%s%s|%s%s): tr=%d" % (Ls, c, b, c2, b2, tr))
        log("  state s_%d: %d cell pairs, %d failures -> %s"
            % (Ls, len(S) ** 2, bad, "PASS" if bad == 0 else "FAIL"))

log("")
if ok1 and period and ok3 and ok4:
    log("NORMAL FORM THEOREM (full 6-letter alphabet, all lengths):")
    log("  Q_w = 3^{b(w)} Ehat^{L mod 2}_{first(w), last(w)}   (L >= %d)" % L1s)
    log("  with the finite Ehat tables cycling with period %d." % period)
    log("Corollaries: 9^b norm grading; merged trace law")
    log("  Tr(Q_w^T Q_w') = 18*3^{b+b'} f(first) f(last)  (same length, all L);")
    log("  three-value endpoint law (b=0); positive endpoint law; flatness.")
    log("QED")
else:
    log("NEGATIVE: see failures above.")
log("total %.1fs" % (time.time() - t00))
