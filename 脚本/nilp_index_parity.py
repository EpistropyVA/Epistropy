"""
Parity of the nilpotency index t(G) = 1 + sum_i (p^m_i - 1), and where a flag
exists at all along the framework's own trunk.

Two facts, both one line of arithmetic, verified by brute force below:
  p = 2 : every p^m_i - 1 is odd, so t = 1 + (r odd numbers) => t parity flips r
          => t is EVEN exactly when the number of cyclic factors r is ODD.
  p odd : every p^m_i - 1 is even => t is ALWAYS odd.

Scope: abelian p-groups. t(G) here is the degree of the product of truncated
polynomials (1+x+...+x^(p^m-1)) -- the Hilbert series of the graded algebra -- so it
shares its source with the closed form: NOT an independent check (v593). The
independent arm, I^k computed in the group algebra itself, is
nilp_index_group_algebra_direct.py.
"""
from itertools import product as ip

OUT = []
emit = OUT.append


def nilp_index(orders, p):
    """t(G) recomputed from the graded algebra F_p[x_i]/(x_i^(p^m_i))."""
    poly = [1]
    for m in orders:
        q = [1] * (p ** m)
        poly = [sum(poly[i] * q[k - i] for i in range(max(0, k - len(q) + 1),
                min(k, len(poly) - 1) + 1)) for k in range(len(poly) + len(q) - 1)]
    return len(poly)  # degree + 1


def main():
    emit("nilp_index_parity.py -- measured output\n")
    emit("t(G) = degree of the truncated-polynomial product (same source as the closed form;\n"
         "independent arm: nilp_index_group_algebra_direct.py).\n")
    emit("%-3s %-16s %-3s %-6s %-8s %-10s" % ("p", "invariants m_i", "r", "t(G)", "t parity", "closed form"))
    emit("-" * 60)
    bad = 0
    for p in (2, 3, 5):
        for r in (1, 2, 3):
            for ms in ip(*[(1, 2, 3)] * r):
                if list(ms) != sorted(ms, reverse=True):
                    continue
                t = nilp_index(ms, p)
                cf = 1 + sum(p ** m - 1 for m in ms)
                if t != cf:
                    bad += 1
                emit("%-3d %-16s %-3d %-6d %-8s %-10s"
                     % (p, str(ms), r, t, "even" if t % 2 == 0 else "odd",
                        "ok" if t == cf else "MISMATCH"))
    emit("\nclosed-form mismatches: %d" % bad)
    emit("")
    emit("p=2  : t even <=> r odd.  Parity tracks the NUMBER OF FACTORS, not the depth.")
    emit("p odd: t always odd, for every invariant vector above.")
    emit("")
    emit("Where a flag exists along the framework's trunk:")
    emit("  F_2 and the Frobenius tower F_2 -> F_4 -> F_8 : char 2, N nilpotent, flag exists.")
    emit("  Z                                             : 2 not invertible but not zero;")
    emit("                                                  (s-1)^2 = -2(s-1) != 0, no flag.")
    emit("  Q_p (p odd), R                                : 2 invertible => cancelling type,")
    emit("                                                  ker (+) im = V, no flag at all.")
    emit("  => the flag is a char-2 object. On the char-0 branches of the trunk the")
    emit("     question of index parity does not arise, because there is no index.")
    emit("")
    emit("NOT COMPUTED: non-abelian p-groups; any link to the framework's 0D readout law.")
    txt = "\n".join(OUT) + "\n"
    print(txt)
    open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8").write(txt)


if __name__ == "__main__":
    main()
