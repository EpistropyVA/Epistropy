"""Is the chain complex of RP^n (S^n / antipodal S^0-deck) the alternating (sigma-1, N) complex on the trivial module?
A  RP^n = boundary of the (n+1)-cross-polytope / (-I), n = 1..6, Z-homology by Smith normal form (no textbook input)
B  alternating complex Z <-d1- Z <-d2- ... <-dn- Z, d_k = 1 + (-1)^k  (sigma-1 on odd k, N = 1+sigma on even k)
   claim: H_k(A) == H_k(B) for every k <= n, every n.
   FAIL arm: shifted pattern d_k = 1 - (-1)^k must disagree somewhere.
C  noon's RP^2_6 (face list copied from is_orientation_only_needed_to_glue_the_local_f2_pieces.py S4) gives the same H.
D  Z[C2]: idempotents over Z are only 0, 1; 0 -> Z^- -> Z[C2] -> Z -> 0 has no equivariant section over Z;
   Z(1+s) + Z(1-s) has index 2 in Z[C2]; over Q the idempotents (1 +- s)/2 exist.
"""
import itertools
from fractions import Fraction

def snf_diag(M):
    """invariant factors (nonzero) of integer matrix M (list of rows)"""
    A = [row[:] for row in M]
    if not A or not A[0]:
        return []
    r, c = len(A), len(A[0])
    diag = []
    t = 0
    while t < min(r, c):
        piv = None
        for i in range(t, r):
            for j in range(t, c):
                if A[i][j] != 0 and (piv is None or abs(A[i][j]) < abs(A[piv[0]][piv[1]])):
                    piv = (i, j)
        if piv is None:
            break
        i, j = piv
        A[t], A[i] = A[i], A[t]
        for row in A:
            row[t], row[j] = row[j], row[t]
        while True:
            done = True
            for i in range(t + 1, r):
                q = A[i][t] // A[t][t]
                if q:
                    A[i] = [a - q * b for a, b in zip(A[i], A[t])]
                if A[i][t] != 0:
                    done = False
            for j in range(t + 1, c):
                q = A[t][j] // A[t][t]
                if q:
                    for row in A:
                        row[j] -= q * row[t]
                if A[t][j] != 0:
                    done = False
            if done:
                bad = [(i, j) for i in range(t + 1, r) for j in range(t + 1, c) if A[i][j] % A[t][t]]
                if not bad:
                    break
                i, j = bad[0]
                A[t] = [a + b for a, b in zip(A[t], A[i])]
                continue
            # move smallest nonzero in row/col t to pivot
            cand = [(abs(A[i][t]), i, t) for i in range(t, r) if A[i][t]] + [(abs(A[t][j]), t, j) for j in range(t, c) if A[t][j]]
            _, i, j = min(cand)
            A[t], A[i] = A[i], A[t]
            for row in A:
                row[t], row[j] = row[j], row[t]
        diag.append(abs(A[t][t]))
        t += 1
    return diag

def homology(dims, bd):
    """dims[k] = rank C_k; bd[k] = matrix of d_k : C_k -> C_{k-1} (rows = C_{k-1}). returns list of (free rank, torsion list)"""
    out = []
    n = len(dims) - 1
    for k in range(n + 1):
        rk_dk = len(snf_diag(bd[k])) if k >= 1 and dims[k] and dims[k - 1] else 0
        f = snf_diag(bd[k + 1]) if k + 1 <= n and dims[k + 1] and dims[k] else []
        free = dims[k] - rk_dk - len(f)
        tors = sorted(x for x in f if x > 1)
        out.append((free, tors))
    return out

def rpn_cross(n):
    m = n + 1
    verts = [(i, s) for i in range(m) for s in (1, -1)]
    neg = lambda v: (v[0], -v[1])
    simp = {k: [] for k in range(n + 1)}
    for k in range(n + 1):
        for idx in itertools.combinations(range(m), k + 1):
            for sg in itertools.product((1, -1), repeat=k + 1):
                simp[k].append(tuple(zip(idx, sg)))  # ordered by axis index
    rep = {}
    reps = {k: [] for k in range(n + 1)}
    for k in range(n + 1):
        for s in simp[k]:
            ns = tuple(neg(v) for v in s)  # same axis order => orientation carried by -I
            key = min(s, ns)
            if key not in rep:
                rep[key] = len(reps[k]); reps[k].append(key)
            rep[s] = rep[key]
    dims = [len(reps[k]) for k in range(n + 1)]
    bd = [None]
    for k in range(1, n + 1):
        M = [[0] * dims[k] for _ in range(dims[k - 1])]
        for j, s in enumerate(reps[k]):
            for i in range(k + 1):
                f = s[:i] + s[i + 1:]
                M[rep[f]][j] += (-1) ** i
        bd.append(M)
    return dims, bd

def alternating(n, shift=False):
    dims = [1] * (n + 1)
    bd = [None] + [[[1 + (-1) ** k if not shift else 1 - (-1) ** k]] for k in range(1, n + 1)]
    return dims, bd

def complex_from_faces(F):
    V = sorted({v for f in F for v in f})
    E = sorted({tuple(sorted(e)) for f in F for e in itertools.combinations(f, 2)})
    vi = {v: i for i, v in enumerate(V)}; ei = {e: i for i, e in enumerate(E)}
    d1 = [[0] * len(E) for _ in V]
    for j, (a, b) in enumerate(E):
        d1[vi[b]][j] += 1; d1[vi[a]][j] -= 1
    d2 = [[0] * len(F) for _ in E]
    for j, f in enumerate(F):
        a, b, c = sorted(f)
        d2[ei[(b, c)]][j] += 1; d2[ei[(a, c)]][j] -= 1; d2[ei[(a, b)]][j] += 1
    return [len(V), len(E), len(F)], [None, d1, d2]

ok = []
print("n  H(RP^n cross-polytope)                       H(alternating)                          shifted")
any_shift_diff = False
for n in range(1, 7):
    hA = homology(*rpn_cross(n))
    hB = homology(*alternating(n))
    hS = homology(*alternating(n, shift=True))
    any_shift_diff |= (hA != hS)
    print(n, hA, hB, hS)
    ok.append((f"A=B n={n}", hA == hB))
    # check d^2 = 0 on the quotient complex (sanity, not evidence)
ok.append(("FAIL arm: shifted pattern disagrees", any_shift_diff))

RP2_6 = [(1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 6), (1, 2, 6),
         (2, 3, 5), (3, 4, 6), (2, 4, 5), (3, 5, 6), (2, 4, 6)]
hC = homology(*complex_from_faces(RP2_6))
print("noon RP^2_6:", hC)
ok.append(("C noon RP^2_6 == alternating n=2", hC == homology(*alternating(2))))

# D
idem_Z = [(a, b) for a in range(-5, 6) for b in range(-5, 6) if (a * a + b * b, 2 * a * b) == (a, b)]
ok.append(("D idempotents of Z[C2] (|a|,|b|<=5) only 0 and 1", sorted(idem_Z) == [(0, 0), (1, 0)]))
h = Fraction(1, 2)
idem_Q = [(a, b) for a in (0, h, 1) for b in (-h, 0, h) if (a * a + b * b, 2 * a * b) == (a, b)]
ok.append(("D over Q: (1+-s)/2 appear", (h, h) in idem_Q and (h, -h) in idem_Q))
# equivariant section of augmentation: fixed elements are c(1+s), augmentation 2c
ok.append(("D no c in Z with eps(c(1+s)) = 2c = 1", not any(2 * c == 1 for c in range(-100, 101))))
ok.append(("D index of Z(1+s)+Z(1-s) in Z[C2] = |det| = 2", abs(1 * (-1) - 1 * 1) == 2))

print()
for name, v in ok:
    print(("PASS " if v else "FAIL ") + name)
print(f"{sum(v for _, v in ok)}/{len(ok)}")
