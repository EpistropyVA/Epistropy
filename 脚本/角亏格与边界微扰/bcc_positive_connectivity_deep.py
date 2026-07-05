"""
bcc_positive_connectivity_deep.py — connectivity lemma on its native domain:
the POSITIVE 3-letter alphabet {x,y,z} (v409 endpoint law's proven scope).

[I5] R-inf identity check on positive alphabet, window interior |s| <= 7,
     all 1-letter contexts (exact integer numpy).  PRED: holds (full-alphabet
     version passed |s|<=5 with 520800 context cases).
[C1] class connectivity (first,last,multiset), L=5..12, three edge sets:
       A: R1 only
       B: R1+R2
       C: R1+R-inf   (R-inf = reverse interior of any same-letter-bounded
                      window; subsumes R2 and all R3_m)
     Records the minimal L where each edge set first splits, and whether C
     stays connected — the lemma's computational frontier.
NEGATIVE results reported as-is.
"""
import importlib.util, os, time
import itertools
import numpy as np
from collections import deque, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "bcc_positive_connectivity_deep_results.txt")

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
LETP = "xyz"
n = T['x'].shape[0]

def repeat_free(w):
    return all(w[i] != w[i+1] for i in range(len(w)-1))

def Qmat(w):
    M = np.eye(n, dtype=np.int64)
    for ch in w:
        M = M @ T[ch]
    return M

t00 = time.time()
log("[I5] R-inf on positive alphabet: Q(a. i s i .b) == Q(a. i rev(s) i .b)")
for slen in range(2, 8):
    bad = tot = 0
    t0 = time.time()
    for i in LETP:
        for s in itertools.product(LETP, repeat=slen):
            s = "".join(s)
            w1 = i + s + i; w2 = i + s[::-1] + i
            if not (repeat_free(w1) and repeat_free(w2)) or w1 == w2:
                continue
            q1, q2 = Qmat(w1), Qmat(w2)
            if not np.array_equal(q1, q2):
                bad += 1
                if bad <= 5:
                    log("  FAIL(global): %s vs %s" % (w1, w2))
                continue
            for a in [""] + [c for c in LETP if c != i]:
                for b in [""] + [c for c in LETP if c != i]:
                    tot += 1
                    if not np.array_equal(Qmat(a+w1+b), Qmat(a+w2+b)):
                        bad += 1
                        if bad <= 5:
                            log("  FAIL(ctx): %s|%s|%s" % (a, w1, b))
    log("  |s|=%d: context cases %d, failures %d -> %s (%.1fs)"
        % (slen, tot, bad, "PASS" if bad == 0 else "FAIL", time.time()-t0))

log("")
log("[C1] connectivity, positive alphabet, edge sets A=R1, B=R1+R2, C=R1+R-inf")

def nb_R1(w):
    L = len(w); out = []
    for t in range(1, L-2):
        if w[t] != w[t+1]:
            v = w[:t] + w[t+1] + w[t] + w[t+2:]
            if repeat_free(v):
                out.append(v)
    return out

def nb_R2(w):
    L = len(w); out = []
    for q in range(0, L-4):
        i, j, i2, k, i3 = w[q:q+5]
        if i == i2 == i3 and j != k and j != i and k != i:
            out.append(w[:q] + i + k + i + j + i + w[q+5:])
    return out

def nb_Rinf(w):
    L = len(w); out = []
    for p in range(L):
        for q in range(p+3, L):     # window w[p..q], interior length >= 2
            if w[p] != w[q]:
                continue
            v = w[:p+1] + w[p+1:q][::-1] + w[q:]
            if v != w and repeat_free(v):
                out.append(v)
    return out

def split_count(words, nbf):
    cls = defaultdict(list)
    for w in words:
        cls[(w[0], w[-1], "".join(sorted(w)))].append(w)
    nsplit = 0; example = None
    for k, members in cls.items():
        mset = set(members); seen = set(); comps = 0
        for s0 in members:
            if s0 in seen:
                continue
            comps += 1
            dq = deque([s0]); seen.add(s0)
            while dq:
                cur = dq.popleft()
                for v in nbf(cur):
                    if v in mset and v not in seen:
                        seen.add(v); dq.append(v)
        if comps > 1:
            nsplit += 1
            if example is None:
                example = (k, len(members), comps)
    return len(cls), nsplit, example

for L in range(5, 13):
    words = ["".join(p) for p in itertools.product(LETP, repeat=L)]
    words = [w for w in words if repeat_free(w)]
    t0 = time.time()
    res = {}
    for name, nbf in [("A:R1", nb_R1),
                      ("B:R1+R2", lambda w: nb_R1(w) + nb_R2(w)),
                      ("C:R1+Rinf", lambda w: nb_R1(w) + nb_Rinf(w))]:
        ncls, nsplit, ex = split_count(words, nbf)
        res[name] = (nsplit, ex)
    log("L=%2d words %5d classes %4d | splits A=%d B=%d C=%d  (%.1fs)%s"
        % (L, len(words), ncls, res["A:R1"][0], res["B:R1+R2"][0],
           res["C:R1+Rinf"][0], time.time()-t0,
           "" if res["C:R1+Rinf"][0] == 0 else "  C-EXAMPLE %s" % (res["C:R1+Rinf"][1],)))

log("")
log("total %.1fs" % (time.time() - t00))
