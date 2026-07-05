"""
bcc_endpoint_law_full_alphabet.py — scope audit of the endpoint law over the
FULL 6-letter alphabet {x,y,z,X,Y,Z} (X := -x etc., T_X = T_x^T).

Trigger (v412): Q(Xxyz) != Q(Xyxz) — two nonzero paths with equal endpoints.
If the endpoint law Tr(Q_w^T Q_w') = 18*(1/3)^m held on the full alphabet,
the m=0 flatness corollary would force equality. So either the law's scope
is the positive-alphabet (no bounce pairs), or m needs redefinition.

[E0] norms: ||Q_w||^2 for all repeat-free words L=2..5, full alphabet.
     Law predicts 18 for every word. Count violations; bin violating words
     by whether they contain a bounce pair (i followed by -i).
[E1] full pair test at L=4: Tr(Q^T Q') vs 18*(1/3)^m for all pairs;
     violation census by bounce content of the pair.
Exact integer arithmetic (numpy int64; L<=5 entries far below 2^63).
NEGATIVE results reported as-is.
"""
import importlib.util, os, time
import itertools
import numpy as np
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "bcc_endpoint_law_full_alphabet_results.txt")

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
INV = dict(zip("xyzXYZ", "XYZxyz"))
n = T['x'].shape[0]

def repeat_free(w):
    return all(w[i] != w[i+1] for i in range(len(w)-1))

def has_bounce(w):
    return any(INV[w[i]] == w[i+1] for i in range(len(w)-1))

def words(L):
    for tup in itertools.product(LET, repeat=L):
        w = "".join(tup)
        if repeat_free(w):
            yield w

def Qmat(w):
    M = np.eye(n, dtype=np.int64)
    for ch in w:
        M = M @ T[ch]
    return M

t00 = time.time()

log("[E0] norm audit: ||Q_w||^2 (law predicts 18), by bounce content")
for L in (2, 3, 4, 5):
    t0 = time.time()
    stats = Counter()   # (has_bounce, norm value bucket) -> count
    vals_nb = Counter(); vals_b = Counter()
    nz = 0
    for w in words(L):
        Qw = Qmat(w)
        g = int(np.tensordot(Qw, Qw, axes=2))   # Tr(Q^T Q)
        if g == 0:
            continue
        nz += 1
        (vals_b if has_bounce(w) else vals_nb)[g] += 1
    log("L=%d nonzero words %d  (%.1fs)" % (L, nz, time.time()-t0))
    log("  no-bounce words: norm^2 census %s" % dict(sorted(vals_nb.items())))
    log("  bounce words:    norm^2 census %s" % dict(sorted(vals_b.items())))

log("")
log("[E1] pair audit at L=4: Tr(Q^T Q') vs 18*(1/3)^m")
t0 = time.time()
W = [(w, Qmat(w)) for w in words(4)]
W = [(w, q) for w, q in W if np.any(q)]
ok = viol = 0
viol_census = Counter()
for a in range(len(W)):
    wa, qa = W[a]
    for b in range(a, len(W)):
        wb, qb = W[b]
        m = (wa[0] != wb[0]) + (wa[-1] != wb[-1])
        tr9 = 9 * int(np.tensordot(qa, qb, axes=2))   # 9*Tr(Q^T Q') vs 18*3^(2-m)
        pred = 18 * 3 ** (2 - m)
        if tr9 == pred:
            ok += 1
        else:
            viol += 1
            key = ("bounce" if (has_bounce(wa) or has_bounce(wb)) else "CLEAN",
                   m)
            viol_census[key] += 1
            if viol_census[key] == 1:
                log("  first violation [%s m=%d]: %s vs %s : 9Tr=%d pred=%d"
                    % (key[0], m, wa, wb, tr9, pred))
log("pairs ok %d, violations %d  (%.1fs)" % (ok, viol, time.time()-t0))
log("violation census (bounce-content, m): %s" % dict(viol_census))
log("")
log("total %.1fs" % (time.time() - t00))
