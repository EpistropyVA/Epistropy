"""Does the 'equals swallows side kernels' law need a minus / a division?

Law (from does_the_equals_kernel_swallow_the_side_kernels.py):
    |P| = |f^-1(e)| * |g^-1(e)| * |im f ∩ im g|,   P = {(x, y) : f(x) = g(y)}
It holds when fibres are cosets of the kernel (torsor), i.e. when '=' is ker(f - g) or ker(f / g).

Three backgrounds on Z/n, maps are power/scale endomorphisms:
    ADD   (Z/n, +), f(x) = a x                      group, has minus      -> predict holds
    MUL   (Z/n, x), f(x) = x^a, all residues        monoid, no division  -> predict FAILs somewhere
    UNIT  ((Z/n)^x, x), f(x) = x^a, units only      group, has division  -> predict holds
e = identity of the background (0 for ADD, 1 for MUL / UNIT).
"""
from math import gcd


def count(xs, f, g, e):
    fx = [f(x) for x in xs]
    gy = [g(y) for y in xs]
    P = sum(fx.count(v) * gy.count(v) for v in set(fx))
    kf, kg = fx.count(e), gy.count(e)
    inter = len(set(fx) & set(gy))
    return P == kf * kg * inter


def run(N=30, A=6):
    out = {}
    for name in ("ADD", "MUL", "UNIT"):
        tot = ok = 0
        for n in range(2, N + 1):
            if name == "ADD":
                xs, e = list(range(n)), 0
                mk = lambda a: (lambda x: a * x % n)
            elif name == "MUL":
                xs, e = list(range(n)), 1
                mk = lambda a: (lambda x: pow(x, a, n))
            else:
                xs, e = [x for x in range(1, n) if gcd(x, n) == 1], 1
                mk = lambda a: (lambda x: pow(x, a, n))
            for a in range(1, A + 1):
                for b in range(1, A + 1):
                    tot += 1
                    ok += count(xs, mk(a), mk(b), e)
        out[name] = (ok, tot)
    return out


if __name__ == "__main__":
    out = run()
    for k, (ok, tot) in out.items():
        print(f"{k:5s} law holds {ok}/{tot}")
    assert out["ADD"][0] == out["ADD"][1]
    assert out["UNIT"][0] == out["UNIT"][1]
    assert out["MUL"][0] < out["MUL"][1]
    # where MUL fails: is it only because 0 / zero divisors are present?
    n, a, b = 4, 2, 1
    xs = list(range(n))
    print(f"example n={n}, f=x^{a}, g=x^{b}: fibres of f",
          {v: [x for x in xs if pow(x, a, n) == v] for v in set(pow(x, a, n) for x in xs)})
