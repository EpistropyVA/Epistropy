"""
bcc_operator_census_r1_domain.py — v413 follow-ups from V's questions.

 [C1] operator census: how many DISTINCT operators does the positive path
      algebra image actually contain?  The all-L proof showed states
      s_{L+2} = s_L for L >= 3, giving <= 3+6+9+9 = 27, but did NOT check
      whether the L=1,2 operators coincide with the corresponding cycle
      state entries (E^1_cc ?= E^3_cc, E^2_cb ?= E^4_cb).  If they do, the
      true count is 18 and the 3/6 split is a short-word boundary effect
      (short words cannot realize all 9 endpoint cells), not a new layer.
      PRED: open — this is the question.
 [C2] R1 validity domain on the full 6-letter alphabet (ledger item 11).
      Conjecture (seam bounce): for w = A i j B -> w' = A j i B (both
      repeat-free), let b(.) = number of adjacent (a, -a) bounce pairs and
      Db = b(w') - b(w).  Then
        Db != 0  =>  Q(w) != Q(w')   (norm 18*9^b differs — forced),
        Db == 0  =>  Q(w) == Q(w')   (the conjectural content).
      Exhaustive L = 4..7, all words, all adjacent swap positions.
      PRED: zero (Db=0, unequal) cases and zero (Db!=0, equal) cases.
NEGATIVE results reported as-is.
"""
import importlib.util, os, time, itertools
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "bcc_operator_census_r1_domain_results.txt")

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
T['x'] = np.array(prevmod.to_exact_int(_Td[(1, 0, 0)]).tolist(), dtype=np.int64)
T['y'] = np.array(prevmod.to_exact_int(_Td[(0, 1, 0)]).tolist(), dtype=np.int64)
T['z'] = np.array(prevmod.to_exact_int(_Td[(0, 0, 1)]).tolist(), dtype=np.int64)
T['X'] = T['x'].T.copy(); T['Y'] = T['y'].T.copy(); T['Z'] = T['z'].T.copy()
POS = "xyz"; LET = "xyzXYZ"
OPP = {'x': 'X', 'y': 'Y', 'z': 'Z', 'X': 'x', 'Y': 'y', 'Z': 'z'}

t00 = time.time()

# [C1] census ----------------------------------------------------------------
log("[C1] distinct-operator census, positive alphabet, L = 1..12")
seen = {}   # bytes -> first (L, word)
per_L = {}
words = list(POS)
for L in range(1, 13):
    if L > 1:
        words = [w + a for w in words for a in POS if a != w[-1]]
    reps = {}
    for w in words:
        M = np.eye(n, dtype=np.int64)
        for ch in w:
            M = M @ T[ch]
        key = M.tobytes()
        cell = (w[0], w[-1])
        if cell not in reps:
            reps[cell] = key
        if key not in seen:
            seen[key] = (L, w)
    per_L[L] = reps
log("  total distinct operators across L=1..12: %d" % len(seen))
# cross-layer identifications
for (La, Lb) in ((1, 3), (2, 4), (3, 5), (4, 6)):
    shared = sum(1 for cell, k in per_L[La].items()
                 if cell in per_L[Lb] and per_L[Lb][cell] == k)
    log("  E^%d vs E^%d: %d/%d cells carry the SAME operator"
        % (La, Lb, shared, len(per_L[La])))
# overlap between the two cycle states
s3 = set(per_L[3].values()); s4 = set(per_L[4].values())
log("  cycle states s3 (odd) vs s4 (even): %d common operators" % len(s3 & s4))

# [C2] R1 domain, full alphabet ----------------------------------------------
log("")
log("[C2] R1 seam-bounce conjecture, full alphabet, exhaustive L = 4..7")

def bounces(w):
    return sum(1 for p in range(len(w) - 1) if w[p + 1] == OPP[w[p]])

def repeat_free(w):
    return all(w[p] != w[p + 1] for p in range(len(w) - 1))

grand = {"eq0": 0, "neq0": 0, "eq1": 0, "neq1": 0}
for L in range(4, 8):
    cnt = {"eq0": 0, "neq0": 0, "eq1": 0, "neq1": 0}
    exs = []
    Qc = {}
    for tup in itertools.product(LET, repeat=L):
        w = "".join(tup)
        if not repeat_free(w):
            continue
        M = np.eye(n, dtype=np.int64)
        for ch in w:
            M = M @ T[ch]
        Qc[w] = M
    for w, Mw in Qc.items():
        # interior swaps only: both contexts nonempty (endpoints preserved),
        # boundary swaps change an endpoint and are excluded by the
        # endpoint law itself
        for p in range(1, L - 2):
            i, j = w[p], w[p + 1]
            w2 = w[:p] + j + i + w[p + 2:]
            if w2 not in Qc or w2 <= w:   # each unordered pair once
                continue
            eq = np.array_equal(Mw, Qc[w2])
            db0 = (bounces(w2) == bounces(w))
            k = ("eq" if eq else "neq") + ("0" if db0 else "1")
            cnt[k] += 1
            if k in ("neq0", "eq1") and len(exs) < 4:
                exs.append("%s: %s vs %s" % (k, w, w2))
    for k in cnt:
        grand[k] += cnt[k]
    log("  L=%d: Db=0 eq %d / neq %d ; Db!=0 eq %d / neq %d"
        % (L, cnt["eq0"], cnt["neq0"], cnt["eq1"], cnt["neq1"]))
    for e in exs:
        log("    counterexample " + e)

verdict = (grand["neq0"] == 0 and grand["eq1"] == 0)
log("  grand: Db=0 eq %d / neq %d ; Db!=0 eq %d / neq %d -> %s"
    % (grand["eq0"], grand["neq0"], grand["eq1"], grand["neq1"],
       "CONJECTURE HOLDS: R1 valid <=> seam bounce count unchanged"
       if verdict else "CONJECTURE FAILS (see counterexamples)"))

log("")
log("total %.1fs" % (time.time() - t00))
