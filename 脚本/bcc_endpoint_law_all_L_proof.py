"""
bcc_endpoint_law_all_L_proof.py — v413: endpoint law for ALL lengths via
per-length collapse + state periodicity (supersedes the general-L
connectivity/rearrangement lemma, ledger item 4).

Chain:
  Endpoint law (same-length positive pairs)  <=>  per-length collapse
  Q_w = E^L_{c,b} for every positive repeat-free w: c->b, |w|=L
  (Cauchy-Schwarz equality, both directions, since |Q_w|^2 = 18 always).

  The state s_L := (E^L_{c,b})_{c,b} evolves by right transfer
  E^{L+1}_{c,a} = E^L_{c,b} T_a  (any b != a), PROVIDED the choice of b
  does not matter (consistency C_L).  Each E lives in a 2-dim cell
  (v413 R-inf proof) with constant norm 18 -> bounded orbit -> expect a
  finite cycle.

Proof obligations (all exact integer/Fraction arithmetic):
 [E1] enumeration L = 1..12: per-length collapse holds (all positive
      words with equal endpoints share one operator).  PRED: holds.
 [E2] periodicity: s_{L+p} = s_L exactly for some small p and all
      enumerated L >= L1.  PRED: small period.
 [E3] on each distinct cycle state S: consistency C — for every c, a:
      S[c,b] T_a is the same matrix for every b != a (and equals the
      next state's [c,a]).  With [E2] this closes the induction: collapse
      + transfer valid for ALL L >= L1.  PRED: holds.
 [E4] on each distinct cycle state S: trace law
      Tr(S[c,b]^T S[c',b']) = 18 f(c,c') f(b,b'), f = 1 (equal) or 1/3.
      Plus direct all-pairs check for small L (1..6) covering pre-cycle.
      PRED: holds  =>  THEOREM: endpoint law for all same-length positive
      pairs, every L; flatness collapse for every L.
NEGATIVE results reported as-is.
"""
import importlib.util, os, time, itertools
from fractions import Fraction
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "bcc_endpoint_law_all_L_proof_results.txt")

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
POS = "xyz"

t00 = time.time()

# [E1] enumeration + collapse ------------------------------------------------
LMAX = 12
log("[E1] per-length collapse, positive alphabet, L = 1..%d" % LMAX)
states = {}   # L -> dict (c,b) -> matrix (as tuple-flattened for compare)
mats = {}     # L -> dict (c,b) -> np object matrix
collapse_ok = True
words_by_len = {1: list(POS)}
for L in range(2, LMAX + 1):
    words_by_len[L] = [w + a for w in words_by_len[L - 1] for a in POS if a != w[-1]]
Qcache = {c: T[c] for c in POS}
for L in range(1, LMAX + 1):
    newcache = {}
    cell = {}
    bad = 0
    for w in words_by_len[L]:
        M = Qcache[w] if L == 1 else Qcache[w[:-1]] @ T[w[-1]]
        newcache[w] = M
        key = (w[0], w[-1])
        if key not in cell:
            cell[key] = (w, M)
        elif not np.array_equal(cell[key][1], M):
            bad += 1; collapse_ok = False
            if bad <= 3:
                log("  COLLAPSE FAIL L=%d: %s vs %s" % (L, cell[key][0], w))
    Qcache = newcache
    mats[L] = {k: v[1] for k, v in cell.items()}
    states[L] = {k: tuple(int(x) for x in v[1].reshape(n * n)) for k, v in cell.items()}
    log("  L=%2d: %4d words, %d cells, collapse %s"
        % (L, len(words_by_len[L]), len(cell), "OK" if bad == 0 else "FAIL(%d)" % bad))

# [E2] periodicity -----------------------------------------------------------
log("[E2] state periodicity (full 9-cell states, L >= 3)")
period = None; L1 = None
for p in range(1, 6):
    for Ls in range(3, LMAX - p + 1):
        if all(states[Lx] == states[Lx + p] for Lx in range(Ls, LMAX - p + 1)):
            period, L1 = p, Ls
            break
    if period:
        break
if period is None:
    log("  NO period found up to p=5, LMAX=%d -> NEGATIVE, need Krylov fallback" % LMAX)
else:
    log("  s_{L+%d} = s_L exactly for all enumerated L >= %d" % (period, L1))

# [E3] consistency on cycle states -------------------------------------------
ok3 = True
if period:
    log("[E3] transfer consistency C on the %d distinct cycle state(s)" % period)
    for Ls in range(L1, L1 + period):
        S = mats[Ls]
        for c in POS:
            for a in POS:
                ref = None
                for b in POS:
                    if b == a:
                        continue
                    Mnext = S[(c, b)] @ T[a]
                    if ref is None:
                        ref = Mnext
                    elif not np.array_equal(ref, Mnext):
                        ok3 = False
                        log("  C FAIL state L=%d c=%s a=%s (b-choice matters)" % (Ls, c, a))
                # must equal the recorded next state
                nxt = mats[Ls + 1][(c, a)]
                if not np.array_equal(ref, nxt):
                    ok3 = False
                    log("  C FAIL state L=%d c=%s a=%s (mismatch with s_{L+1})" % (Ls, c, a))
        log("  state s_%d: consistency %s" % (Ls, "OK" if ok3 else "FAIL"))

# [E4] trace law on cycle states + small-L direct ----------------------------
def f(a, b):
    return Fraction(1) if a == b else Fraction(1, 3)

ok4 = True
if period:
    log("[E4] trace law on cycle states: Tr(S_cb^T S_c'b') = 18 f(c,c') f(b,b')")
    for Ls in range(L1, L1 + period):
        S = mats[Ls]
        bad = 0
        for (c, b) in S:
            for (c2, b2) in S:
                tr = int(np.trace(S[(c, b)].T @ S[(c2, b2)]))
                if Fraction(tr) != 18 * f(c, c2) * f(b, b2):
                    bad += 1; ok4 = False
                    if bad <= 3:
                        log("  TRACE FAIL L=%d (%s%s,%s%s): %d" % (Ls, c, b, c2, b2, tr))
        log("  state s_%d: 81 pairs, %d failures -> %s" % (Ls, bad, "PASS" if bad == 0 else "FAIL"))
    log("[E4b] direct all-pairs check, L = 1..6 (pre-cycle coverage)")
    for L in range(1, 7):
        Qc = {}
        for w in words_by_len[L]:
            M = np.eye(n, dtype=object)
            for ch in w:
                M = M @ T[ch]
            Qc[w] = M
        bad = 0; tot = 0
        for w in words_by_len[L]:
            for w2 in words_by_len[L]:
                tot += 1
                tr = int(np.trace(Qc[w].T @ Qc[w2]))
                if Fraction(tr) != 18 * f(w[0], w2[0]) * f(w[-1], w2[-1]):
                    bad += 1; ok4 = False
                    if bad <= 3:
                        log("  FAIL L=%d %s,%s: %d" % (L, w, w2, tr))
        log("  L=%d: %d pairs, %d failures -> %s" % (L, tot, bad, "PASS" if bad == 0 else "FAIL"))

log("")
if collapse_ok and period and ok3 and ok4:
    log("THEOREM (endpoint law, ALL lengths, positive alphabet):")
    log("  (i)  collapse: every positive repeat-free word w (|w|=L>=1) has")
    log("       Q_w = E^L_{first,last}; the state cycle has period %d from L=%d." % (period, L1))
    log("  (ii) Tr(Q_w^T Q_w') = 18 (1/3)^m for same-length positive pairs,")
    log("       m = [first mismatch] + [last mismatch], for EVERY length L.")
    log("Proof = [E1] base enumeration (L<=%d) + [E2] exact cycle" % LMAX)
    log("      + [E3] consistency on cycle states (induction step, all L)")
    log("      + [E4] trace law on cycle states + direct small L.  QED")
    log("Corollary: the general-L connectivity/rearrangement lemma is no")
    log("longer needed for the endpoint law (superseded).")
else:
    log("NEGATIVE: see failures above.")
log("total %.1fs" % (time.time() - t00))
