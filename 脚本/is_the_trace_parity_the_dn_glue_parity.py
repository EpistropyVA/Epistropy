# sheng4 S4: the parity half. Exact arithmetic.
# (1) D_n*/D_n: split or not, order of s=(1/2,...,1/2), class of 2s ; |s|^2 vs |e_i|^2 ; n = 1..8
# (2) Tr(1) in F_{2^d}/F_2, d = 1..8 ; solvability of x^2+x=1 ; normal-basis coordinates of 1 and Tr as coordinate sum
from fractions import Fraction as F
from itertools import product

print('=== lattice side ===')
print('n | 2s=1^n in D_n (weight even)? | D_n*/D_n | |s|^2 | |s|^2==|e_i|^2 | #subsets of {0,1}^n with mean (1/2)1 (n<=4)')
def mean_half_count(n):
    V = list(product((0, 1), repeat=n))
    cnt = 0
    for mask in range(1, 1 << len(V)):
        S = [V[i] for i in range(len(V)) if mask >> i & 1]
        k = len(S)
        if all(F(sum(v[j] for v in S), k) == F(1, 2) for j in range(n)):
            cnt += 1
    return cnt
for n in range(1, 9):
    w = n  # weight of 1^n
    in_Dn = (w % 2 == 0)
    grp = '(Z/2)^2 split' if in_Dn else 'Z/4 non-split'
    s2 = F(n, 4)
    mh = mean_half_count(n) if n <= 4 else '-'
    print(n, '|', in_Dn, '|', grp, '|', s2, '|', s2 == 1, '|', mh)

print()
print('=== field side ===')
# irreducible polys for degrees 1..8 (as bit masks incl. leading term)
def polymulmod(a, b, mod, d):
    r = 0
    while b:
        if b & 1: r ^= a
        b >>= 1
        a <<= 1
        if a >> d & 1: a ^= mod
    return r
def is_irred(p, d):
    # brute force: no factor of degree 1..d//2
    for q in range(2, 1 << (d // 2 + 1)):
        dq = q.bit_length() - 1
        if dq < 1 or dq > d // 2: continue
        # polynomial division p mod q
        r = p
        while r and r.bit_length() - 1 >= dq:
            r ^= q << (r.bit_length() - 1 - dq)
        if r == 0:
            return False
    return True
def find_irred(d):
    if d == 1: return 0b10  # x (field F2 represented with mod x: elements {0,1})
    for p in range(1 << d, 1 << (d + 1)):
        if is_irred(p, d): return p
for d in range(1, 9):
    mod = find_irred(d)
    q = 1 << d
    if d == 1:
        mul = lambda a, b: a & b
    else:
        mul = lambda a, b, mod=mod, d=d: polymulmod(a, b, mod, d)
    def frob(a): return mul(a, a)
    def tr(a):
        s = 0; t = a
        for _ in range(d):
            s ^= t; t = frob(t)
        return s
    tr1 = tr(1)
    as_sol = [x for x in range(q) if mul(x, x) ^ x == 1]
    # normal basis: beta with {beta^(2^i)} linearly independent
    def rank(vs):
        basis = []
        for v in vs:
            for b in basis: v = min(v, v ^ b)
            if v: basis.append(v)
        return len(basis)
    nb = None
    for beta in range(1, q):
        orb = []; t = beta
        for _ in range(d):
            orb.append(t); t = frob(t)
        if rank(orb) == d:
            nb = orb; break
    # coordinates of 1 in normal basis: solve by brute force over F2^d
    coords1 = None
    for c in range(1 << d):
        v = 0
        for i in range(d):
            if c >> i & 1: v ^= nb[i]
        if v == 1: coords1 = c; break
    # check Tr(x) == coordinate-sum parity for all x (in this normal basis)
    def coords(x):
        for c in range(1 << d):
            v = 0
            for i in range(d):
                if c >> i & 1: v ^= nb[i]
            if v == x: return c
    ok = all(tr(x) == bin(coords(x)).count('1') % 2 for x in range(q))
    print('d=%d Tr(1)=%d  #solutions x^2+x=1: %d  1 in normal basis = %s (weight %d)  Tr == coord-sum parity for all x: %s'
          % (d, tr1, len(as_sol), format(coords1, '0%db' % d), bin(coords1).count('1'), ok))
