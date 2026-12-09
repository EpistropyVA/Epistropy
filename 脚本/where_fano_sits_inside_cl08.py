# -*- coding: utf-8 -*-
"""Where does the Fano structure sit inside Cl(0,8) = M_16(R)?

Motivation. The mu series for the self-avoiding walk divides by 136, then by
16, then by 84. Arithmetic elsewhere shows 136 and 16 are Clifford numbers
(136 = dim Sym^2(R^16), 16 = dim Cl(3,1)) while 84 is a Fano number
(84 divides |PSL(2,7)| = 168; 136 and 16 do not). This file asks where the two
sides meet.

Setting. O is built by Cayley-Dickson doubling R -> C -> H -> O, giving an
8-dimensional algebra with basis e_0 .. e_7. Its signed monomial automorphism
group G (order 1344 as measured elsewhere) acts on V = R^8, fixing e_0. Write
V = R e_0 + V_7.

The framework records so(8) = Alt^2(V) = 28 = 7 + 21, with 21 the associator
defect space. Note Alt^2(R e_0 + V_7) = V_7 + Alt^2(V_7) = 7 + 21 and
21 = C(7,2), so the 21 is Alt^2(V_7).

Questions put to the machine:
  1. is Alt^2(V_7) irreducible under G, i.e. is <chi_21, chi_21> = 1?
  2. how many irreducible constituents do Sym^2(V), Alt^2(V), Sym^2(W) and
     Alt^2(W) carry, for W = V + V = R^16?
  3. what is the multiplicity of the 21 inside Sym^2(W) = 136 and inside
     Alt^2(W) = 120?

All multiplicities are computed as character inner products averaged over the
full group, not read off a dimension count.

Independent-source note. The group G is produced by brute-force search over
signed permutations, testing the automorphism condition against the
Cayley-Dickson multiplication table. The characters are then computed from the
matrices. Neither step consults the framework's stated value of 1344, which is
used only as a comparison line at the end.

Pre-registered predictions (a FAIL is reported as a FAIL):
  A1  |G| = 1344.
  A2  <chi_21, chi_21> = 1: the 21 is irreducible under G.
  A3  Alt^2(V) carries exactly 2 constituents, matching so(8) = 7 + 21.
  A4  the 21 appears inside Sym^2(W) = 136 with multiplicity at least 1.
  A5  Sym^2(V) = 36 splits as 1 + 35 with the 35 irreducible.
"""

import sys
from itertools import permutations, product

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")


# ---------- Cayley-Dickson construction of O ----------

def cd_conj(x):
    n = len(x)
    if n == 1:
        return x
    h = n // 2
    a, b = x[:h], x[h:]
    return cd_conj(a) + tuple(-t for t in b)


def cd_mul(x, y):
    n = len(x)
    if n == 1:
        return (x[0] * y[0],)
    h = n // 2
    a, b = x[:h], x[h:]
    c, d = y[:h], y[h:]
    left = tuple(p - q for p, q in zip(cd_mul(a, c), cd_mul(cd_conj(d), b)))
    right = tuple(p + q for p, q in zip(cd_mul(d, a), cd_mul(b, cd_conj(c))))
    return left + right


def basis(i, n=8):
    v = [0] * n
    v[i] = 1
    return tuple(v)


def mult_table():
    """table[i][j] = (k, sign) with e_i e_j = sign * e_k."""
    T = [[None] * 8 for _ in range(8)]
    for i in range(8):
        for j in range(8):
            p = cd_mul(basis(i), basis(j))
            nz = [(k, c) for k, c in enumerate(p) if c != 0]
            assert len(nz) == 1
            k, c = nz[0]
            T[i][j] = (k, c)
    return T


TAB = mult_table()


def automorphisms():
    """Signed monomial maps e_i -> s_i e_sigma(i) that respect the product.
    e_0 is fixed, since any algebra automorphism fixes the unit."""
    out = []
    idx = list(range(1, 8))
    pairs = [(i, j) for i in range(1, 8) for j in range(i + 1, 8)]
    for perm in permutations(idx):
        sigma = [0] + list(perm)
        for signs in product((1, -1), repeat=7):
            s = [1] + list(signs)
            ok = True
            for (i, j) in pairs:
                k, c = TAB[i][j]
                k2, c2 = TAB[sigma[i]][sigma[j]]
                # phi(e_i e_j) must equal phi(e_i) phi(e_j)
                if sigma[k] != k2 or c * s[k] != s[i] * s[j] * c2:
                    ok = False
                    break
            if ok:
                M = np.zeros((8, 8), dtype=np.int64)
                for i in range(8):
                    M[sigma[i], i] = s[i]
                out.append(M)
    return out


def main():
    lines = []
    w = lines.append
    w("Where the Fano structure sits inside Cl(0,8) = M_16(R)")
    w("")

    G = automorphisms()
    n = len(G)
    w("== reading 1: the group ==")
    w("  |G| (signed monomial automorphisms of O, brute force) = %d" % n)

    tr = np.array([np.trace(M) for M in G], dtype=np.float64)
    tr2 = np.array([np.trace(M @ M) for M in G], dtype=np.float64)

    # characters
    chi_V = tr                                   # R^8
    chi_7 = tr - 1.0                             # V_7
    chi_sym2V = (tr ** 2 + tr2) / 2              # 36
    chi_alt2V = (tr ** 2 - tr2) / 2              # 28
    chi_alt2V7 = (chi_7 ** 2 - tr2 + 1.0) / 2    # Alt^2(V_7) = 21
    chi_sym2V7 = (chi_7 ** 2 + tr2 - 1.0) / 2    # Sym^2(V_7) = 28
    # W = V + V, acting by g + g
    chi_W = 2 * tr
    trW2 = 2 * tr2
    chi_sym2W = (chi_W ** 2 + trW2) / 2          # 136
    chi_alt2W = (chi_W ** 2 - trW2) / 2          # 120

    def ip(a, b):
        return float(np.dot(a, b) / n)

    named = [
        ("V = R^8", chi_V, 8),
        ("V_7", chi_7, 7),
        ("Sym^2(V)", chi_sym2V, 36),
        ("Alt^2(V) = so(8)", chi_alt2V, 28),
        ("Alt^2(V_7) = the 21", chi_alt2V7, 21),
        ("Sym^2(V_7)", chi_sym2V7, 28),
        ("Sym^2(W) = 136", chi_sym2W, 136),
        ("Alt^2(W) = 120", chi_alt2W, 120),
    ]

    w("")
    w("== reading 2: dimension check and number of constituents ==")
    w("  space                    dim(stated)  chi(e)   <chi,chi>")
    for name, chi, d in named:
        w("  %-24s %6d     %6d   %9.4f" % (name, d, int(round(chi[0])), ip(chi, chi)))
    w("  <chi,chi> counts constituents with multiplicity squared; a value of 1")
    w("  means irreducible, 2 means two inequivalent constituents each once.")

    w("")
    w("== reading 3: multiplicity of the 21 and of the 7 ==")
    targets = [("V_7 (the 7)", chi_7), ("Alt^2(V_7) (the 21)", chi_alt2V7)]
    hosts = [("Alt^2(V) = so(8) = 28", chi_alt2V),
             ("Sym^2(V) = 36", chi_sym2V),
             ("Sym^2(W) = 136", chi_sym2W),
             ("Alt^2(W) = 120", chi_alt2W)]
    for hn, hc in hosts:
        parts = ", ".join("%s : %.4f" % (tn, ip(hc, tc)) for tn, tc in targets)
        w("  inside %-24s   %s" % (hn, parts))

    w("")
    w("== reading 4: trivial constituent (the trace direction) ==")
    triv = np.ones(n)
    for name, chi, d in named:
        w("  %-24s  multiplicity of trivial = %.4f" % (name, ip(chi, triv)))

    w("")
    w("== pre-registered predictions ==")
    a1 = (n == 1344)
    w("  A1  |G| = 1344                          : %s  (%d)"
      % ("PASS" if a1 else "FAIL", n))
    v21 = ip(chi_alt2V7, chi_alt2V7)
    a2 = abs(v21 - 1.0) < 1e-6
    w("  A2  the 21 is irreducible                : %s  (<chi,chi> = %.4f)"
      % ("PASS" if a2 else "FAIL", v21))
    v28 = ip(chi_alt2V, chi_alt2V)
    a3 = abs(v28 - 2.0) < 1e-6
    w("  A3  Alt^2(V) has exactly 2 constituents  : %s  (<chi,chi> = %.4f)"
      % ("PASS" if a3 else "FAIL", v28))
    m21 = ip(chi_sym2W, chi_alt2V7)
    a4 = m21 >= 1 - 1e-6
    w("  A4  the 21 occurs inside Sym^2(W) = 136  : %s  (multiplicity = %.4f)"
      % ("PASS" if a4 else "FAIL", m21))
    chi35 = chi_sym2V - triv
    v35 = ip(chi35, chi35)
    a5 = abs(ip(chi_sym2V, triv) - 1.0) < 1e-6 and abs(v35 - 1.0) < 1e-6
    w("  A5  Sym^2(V) = 1 + 35 with 35 irreducible: %s  (trivial mult %.4f, "
      "<35,35> = %.4f)"
      % ("PASS" if a5 else "FAIL", ip(chi_sym2V, triv), v35))

    w("")
    w("== reading 5: the meeting point, stated as measured ==")
    w("  256 = dim Cl(0,8) = dim M_16(R) = 16^2 = 136 + 120")
    w("      136 = dim Sym^2(R^16), 120 = dim Alt^2(R^16)  (arithmetic)")
    w("  the multiplicities above locate the Fano 21 inside those two spaces.")

    out = "\n".join(lines)
    print(out)
    with open("where_fano_sits_inside_cl08_results.txt", "w",
              encoding="utf-8") as f:
        f.write(out + "\n")


if __name__ == "__main__":
    main()
