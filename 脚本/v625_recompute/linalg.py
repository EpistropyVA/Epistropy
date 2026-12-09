"""Own linear algebra: Smith normal form over Z, rank / kernel over F_p.
Written from scratch for the v625 recompute arm; no import from .agent/scripts."""
from math import gcd


def snf_diag(A):
    """Return the Smith-normal-form diagonal (length min(m,n)) of integer matrix A (list of rows)."""
    M = [list(map(int, r)) for r in A]
    m = len(M)
    n = len(M[0]) if m else 0
    diag = []
    t = 0
    while t < min(m, n):
        # find nonzero pivot of minimal abs value in submatrix
        piv = None
        for i in range(t, m):
            for j in range(t, n):
                if M[i][j] != 0 and (piv is None or abs(M[i][j]) < abs(M[piv[0]][piv[1]])):
                    piv = (i, j)
        if piv is None:
            diag.extend([0] * (min(m, n) - t))
            break
        i, j = piv
        M[t], M[i] = M[i], M[t]
        for r in M:
            r[t], r[j] = r[j], r[t]
        while True:
            changed = False
            p = M[t][t]
            for i in range(t + 1, m):
                q = M[i][t] // p
                if q:
                    for c in range(t, n):
                        M[i][c] -= q * M[t][c]
                if M[i][t] != 0:
                    changed = True
            for j in range(t + 1, n):
                q = M[t][j] // p
                if q:
                    for r in range(t, m):
                        M[r][j] -= q * M[r][t]
                if M[t][j] != 0:
                    changed = True
            if changed:
                # move smallest nonzero in row t / col t to pivot
                best = (t, t)
                for i in range(t, m):
                    if M[i][t] != 0 and abs(M[i][t]) < abs(M[best[0]][best[1]]):
                        best = (i, t)
                for j in range(t, n):
                    if M[t][j] != 0 and abs(M[t][j]) < abs(M[best[0]][best[1]]):
                        best = (t, j)
                bi, bj = best
                M[t], M[bi] = M[bi], M[t]
                for r in M:
                    r[t], r[bj] = r[bj], r[t]
                continue
            # divisibility condition
            bad = None
            for i in range(t + 1, m):
                for j in range(t + 1, n):
                    if M[i][j] % p != 0:
                        bad = i
                        break
                if bad is not None:
                    break
            if bad is not None:
                for c in range(t, n):
                    M[t][c] += M[bad][c]
                continue
            break
        diag.append(abs(M[t][t]))
        t += 1
    return diag


def sizes_mod_k(A, k):
    """For integer matrix A (m x n) as a map (Z/k)^n -> (Z/k)^m: return (|ker|, |im|)."""
    m = len(A)
    n = len(A[0])
    d = snf_diag(A)
    im = 1
    for x in d:
        im *= k // gcd(x, k)  # gcd(0,k)=k -> factor 1
    return k ** n // im, im


def coker_mod_k(A, k):
    """Invariant factors of coker(A) over Z/k (list of cyclic orders, trivial ones dropped)."""
    m = len(A)
    d = snf_diag(A)
    d = d + [0] * (m - len(d))
    return [gcd(x, k) for x in d if gcd(x, k) != 1]


def rref_mod_p(A, p):
    M = [[x % p for x in r] for r in A]
    m = len(M)
    n = len(M[0]) if m else 0
    pivots = []
    r = 0
    for c in range(n):
        piv = next((i for i in range(r, m) if M[i][c]), None)
        if piv is None:
            continue
        M[r], M[piv] = M[piv], M[r]
        inv = pow(M[r][c], p - 2, p)
        M[r] = [(x * inv) % p for x in M[r]]
        for i in range(m):
            if i != r and M[i][c]:
                f = M[i][c]
                M[i] = [(a - f * b) % p for a, b in zip(M[i], M[r])]
        pivots.append(c)
        r += 1
        if r == m:
            break
    return M, pivots


def rank_mod_p(A, p):
    return len(rref_mod_p(A, p)[1])


def kernel_mod_p(A, p):
    """Basis (list of column vectors) of ker A over F_p."""
    n = len(A[0])
    M, piv = rref_mod_p(A, p)
    free = [c for c in range(n) if c not in piv]
    basis = []
    for f in free:
        v = [0] * n
        v[f] = 1
        for row, c in enumerate(piv):
            v[c] = (-M[row][f]) % p
        basis.append(v)
    return basis


def matmul(A, B, k=None):
    R = [[sum(A[i][t] * B[t][j] for t in range(len(B))) for j in range(len(B[0]))] for i in range(len(A))]
    if k:
        R = [[x % k for x in r] for r in R]
    return R


def transpose(A):
    return [list(r) for r in zip(*A)]
