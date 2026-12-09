"""Does the doubling action leave a structure that separates the cuts the zero-divisor invariant cannot?

Second-order invariant of a grading (A0, A1): 'the grading IS a Cayley-Dickson doubling of its degree-0 part',
i.e. there is w in A1 with  phi(a, b) = a + b.w  an algebra isomorphism from CD(A0) onto A, where
CD(A0): (a, b)(c, d) = (ac - conj(d) b, da + b conj(c)).  Basis-free (automorphisms map gradings to gradings and
witnesses w to witnesses). Search: w over signed basis elements of A1 (a found w is a basis-free witness;
'none found' only covers basis candidates).
Claims:
  D0 calibration n=4, f=8: w = e8 works (the construction itself)
  D1 n=4, f=1..7 and 9..15: reported
  D2 n=5, f=16 (last doubling): w = e16 works
  D3 n=5, f=8 and f=24: reported -- if no basis w works while f=16 has one, the doubling trace separates the
     three cuts that the zero-divisor invariant could not
Falsification arm: a deliberately wrong formula (drop the conj on d) must fail even for f=8 at n=4.
"""
import numpy as np

rng = np.random.default_rng(3)


def conj(x):
    y = -x.copy()
    y[0] = x[0]
    return y


def cd(x, y):
    n = len(x)
    if n == 1:
        return x * y
    h = n // 2
    a, b, c, d = x[:h], x[h:], y[:h], y[h:]
    return np.concatenate([cd(a, c) - cd(conj(d), b), cd(d, a) + cd(b, conj(c))])


def is_doubling(n, fv, w, wrong=False, trials=25):
    N = 2 ** n
    f = lambda x: bin(x & fv).count("1") % 2
    A0 = [x for x in range(N) if f(x) == 0]

    def rand0():
        v = np.zeros(N)
        v[A0] = rng.normal(size=len(A0))
        return v

    def phi(a, b):
        return a + cd(b, w)

    for _ in range(trials):
        a, b, c, d = rand0(), rand0(), rand0(), rand0()
        lhs = cd(phi(a, b), phi(c, d))
        dd = d if wrong else conj(d)
        rhs = phi(cd(a, c) - cd(dd, b), cd(d, a) + cd(b, conj(c)))
        if not np.allclose(lhs, rhs, atol=1e-8):
            return False
    return True


def witnesses(n, fv):
    N = 2 ** n
    f = lambda x: bin(x & fv).count("1") % 2
    out = []
    for k in range(N):
        if f(k) == 1:
            for s in (1, -1):
                w = np.zeros(N)
                w[k] = s
                if is_doubling(n, fv, w):
                    out.append(s * k)
    return out


res = []
w8 = np.zeros(16)
w8[8] = 1
res.append(("D0 n=4 f=8: w = e8 is a CD-doubling witness", is_doubling(4, 8, w8)))
res.append(("ARM wrong formula fails for n=4 f=8, w=e8", not is_doubling(4, 8, w8, wrong=True)))

rep4 = {fv: witnesses(4, fv) for fv in range(1, 16)}
for fv, ws in rep4.items():
    print(f"n=4 f={fv:2d}: basis witnesses {ws}")
rep5 = {fv: witnesses(5, fv) for fv in (8, 16, 24)}
for fv, ws in rep5.items():
    print(f"n=5 f={fv:2d}: basis witnesses {ws}")
res.append(("D2 n=5 f=16: e16 is a witness", 16 in rep5[16]))
res.append(("D3 n=5: f=16 has a basis witness while f=8 and f=24 have none (reported)",
            bool(rep5[16]) and not rep5[8] and not rep5[24]))
for name, ok in res:
    print(("PASS " if ok else "FAIL ") + name)
print(f"TOTAL {sum(ok for _, ok in res)}/{len(res)}")
