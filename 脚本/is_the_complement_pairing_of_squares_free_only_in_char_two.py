"""
Is the complement pairing j <-> m-j on the surviving operations free, and only in char 2?

Object: H*(RP^inf; F_2) = F_2[x], |x| = 1.  Total square Sq(x) = x + x^2, multiplicative
(Cartan) => Sq(x^m) = x^m (1+x)^m => Sq^j(x^m) = C(m,j) x^{m+j}.
S(m) := { j : C(m,j) != 0 in F_2 }  (the operations that survive on x^m).
Pairing tau_m : j -> m - j acts on S(m) (C(m,j) = C(m,m-j)).

== pre-registration (written before any readout) ==
C1  |S(m)| = 2^popcount(m)                          FAIL cell: any m <= N violating.
C2  S(2m) = 2*S(m)  (doubling the degree keeps the count; odd indices die)
                                                     FAIL cell: any m with S(2m) != {2j : j in S(m)}.
C3  |S(2m+1)| = 2 |S(m)|  (appending a 1-bit doubles the count)
                                                     FAIL cell: any m violating.
C4  tau_m has a fixed point on S(m)  <=>  m = 0.
    (proof sketch: fixed j = m/2 needs C(2k,k) odd; C(2k,k) is even for k >= 1.)
    This is a theorem; the gate tests the implementation.  Positive control: m = 0
    must show exactly 1 fixed point (else the fixed-point detector is dead).
                                                     FAIL cell: any m > 0 with a fixed point,
                                                     or m = 0 without one.
Contrast arm (the gate has teeth only if some other coefficient ring keeps fixed points):
    same S(m) and tau_m with coefficients Z, F_3, F_5.
    Prediction: Z keeps a fixed point for every even m; F_3 keeps one at m = 2 (C(2,1)=2).
                                                     FAIL cell of the arm: F_3 shows no fixed
                                                     point for any even m > 0 (then the contrast
                                                     cannot separate char 2 from char 3).

Two implementations of C(m,j) mod p, no shared code:
  arm L : Lucas digit test (base-p digits of j dominated by those of m).
  arm P : polynomial (1+x)^m expanded by repeated multiplication with coefficients mod p.
Scope: m <= N = 1024 for p = 2; m <= 300 for the contrast arms.
"""
import sys

N2 = 1024
NC = 300


def lucas_nonzero(m, j, p):
    while m or j:
        if j % p > m % p:
            return False
        m //= p
        j //= p
    return True


def poly_rows(nmax, p):
    """rows[m] = coefficients of (1+x)^m mod p (p=0 means over Z), by repeated multiplication."""
    rows = [[1]]
    for m in range(1, nmax + 1):
        prev = rows[-1]
        cur = [0] * (m + 1)
        for i, c in enumerate(prev):
            cur[i] += c          # * 1
            cur[i + 1] += c      # * x
        if p:
            cur = [c % p for c in cur]
        rows.append(cur)
    return rows


def survivors_from_row(row):
    return [j for j, c in enumerate(row) if c != 0]


def fixed_points(m, S):
    return [j for j in S if 2 * j == m]


def main():
    out = []
    w = out.append
    w("Is the complement pairing j <-> m-j on surviving squares free, and only in char 2?")
    w("")
    w("== pre-registration: see script docstring (C1-C4, contrast arm, FAIL cells) ==")
    w("")

    # ---------- p = 2, two arms ----------
    rowsP = poly_rows(N2 * 2 + 1, 2)
    SP = [survivors_from_row(rowsP[m]) for m in range(2 * N2 + 2)]
    SL = [[j for j in range(m + 1) if lucas_nonzero(m, j, 2)] for m in range(2 * N2 + 2)]
    arm_mismatch = [m for m in range(2 * N2 + 2) if SP[m] != SL[m]]
    w(f"-- p = 2, m <= {N2} (C2/C3 read up to {2*N2+1}) --")
    w(f"  arm L vs arm P mismatches: {len(arm_mismatch)} / {2*N2+2}")

    c1 = [m for m in range(N2 + 1) if len(SP[m]) != 2 ** bin(m).count('1')]
    c2 = [m for m in range(N2 + 1) if SP[2 * m] != [2 * j for j in SP[m]]]
    c3 = [m for m in range(N2 + 1) if len(SP[2 * m + 1]) != 2 * len(SP[m])]
    fx = {m: fixed_points(m, SP[m]) for m in range(N2 + 1)}
    c4_bad = [m for m in range(1, N2 + 1) if fx[m]]
    ctrl = fx[0]
    w(f"  C1 |S(m)| = 2^popcount(m): violations {len(c1)} / {N2+1}  {c1[:5]}")
    w(f"  C2 S(2m) = 2 S(m):         violations {len(c2)} / {N2+1}  {c2[:5]}")
    w(f"  C3 |S(2m+1)| = 2|S(m)|:    violations {len(c3)} / {N2+1}  {c3[:5]}")
    w(f"  C4 positive control m=0: fixed points {ctrl}  -> {'LIVE' if ctrl == [0] else 'DEAD'}")
    w(f"  C4 m>0 with a fixed point: {len(c4_bad)} / {N2}  {c4_bad[:5]}")
    # orbit structure of tau on S(m): free => |S|/2 pairs
    odd_sizes = [m for m in range(1, N2 + 1) if len(SP[m]) % 2]
    w(f"  m>0 with |S(m)| odd: {len(odd_sizes)}  (free pairing requires even)")
    w("  sample: m, S(m), pairs")
    for m in [0, 1, 2, 3, 4, 5, 6, 7, 8, 12]:
        S = SP[m]
        pairs = sorted({tuple(sorted((j, m - j))) for j in S})
        w(f"    m={m:<3} S={S}  pairs={pairs}")
    w("")

    # ---------- contrast arms ----------
    w(f"-- contrast arms, m <= {NC} --")
    for p, name in [(0, "Z"), (3, "F_3"), (5, "F_5")]:
        rows = poly_rows(NC, p)
        S = [survivors_from_row(rows[m]) for m in range(NC + 1)]
        if p:
            SLp = [[j for j in range(m + 1) if lucas_nonzero(m, j, p)] for m in range(NC + 1)]
            mm = sum(1 for m in range(NC + 1) if S[m] != SLp[m])
            chk = f"arm L vs P mismatches {mm}"
        else:
            chk = "arm L n/a over Z"
        even_pos = [m for m in range(2, NC + 1, 2)]
        with_fix = [m for m in even_pos if fixed_points(m, S[m])]
        w(f"  {name:<4} {chk} · even m>0 keeping the fixed point j=m/2: {len(with_fix)} / {len(even_pos)}"
          f" · first {with_fix[:8]}")
    w("")
    w("  FAIL cell of contrast arm: F_3 keeps no fixed point for even m>0 -> see F_3 line.")
    w("")

    # ---------- where the p=2 count sits relative to Z ----------
    w("-- count ratio |S_F2(m)| / |S_Z(m)| = 2^popcount(m) / (m+1), m = 2^k - 1 and 2^k --")
    for m in sorted({v for k in range(0, 11) for v in (2 ** k - 1, 2 ** k)}):
            if m <= N2:
                w(f"    m={m:<5} popcount={bin(m).count('1'):<2} |S_F2|={len(SP[m]):<5} |S_Z|={m+1}")
    text = "\n".join(out) + "\n"
    with open(__file__.replace('.py', '_results.txt'), 'w', encoding='utf-8') as f:
        f.write(text)
    sys.stdout.write(text)


if __name__ == '__main__':
    main()
