"""Recompute of 互洽（全） §1b.10 ⟦锚:填充率乘积过半 | 掉位条件⟧ — the original run's script was not found locally (v581).
Claim (verbatim from the section): k(Pr) <= k(P)+k(r) always; equality <=> Pr > 2^{k(P)+k(r)-1} <=> fill(P) fill(r) > 1/2;
"P,r <= 2000 all pairs, 0 exceptions". Also: fill(2^m - 1) = 1 - 2^{-m} is the largest fill among non-powers-of-2 with k = m.
k(n) := ceil(log2 n), computed as (n-1).bit_length()  (n >= 1; k(1) = 0). fill(n) := n / 2^{k(n)}.
Exact integer arithmetic only:  fill(P) fill(r) > 1/2  <=>  2 P r > 2^{k(P)+k(r)}.
Search space = all ordered pairs 1 <= P, r <= 2000 (= the claim's space; 4 000 000 pairs, exhaustive).
FAIL arm (pre-registered): threshold 1/2 -> 2/3 (3Pr > 2^{kP+kr+1}) must produce mismatches.
  (A first arm, k -> bit_length, was a dud: the two conditions differ only at Pr = 2^{k(P)+k(r)-1}, which no integer pair attains.)
Hand example: P = 3, r = 3: k = 2, 2; Pr = 9, k(9) = 4 = 2+2; 2*9 = 18 > 16 -> equality and condition agree.
              P = 3, r = 5: k = 2, 3; Pr = 15, k(15) = 4 < 5; 2*15 = 30 > 32 is False -> both say 'drops a bit'.
"""
N = 2000
k = lambda n: (n - 1).bit_length()

def run(kf, cond=lambda P, r, kP, kr: 2 * P * r > (1 << (kP + kr))):
    sub_fail = eq_mismatch = 0
    for P in range(1, N + 1):
        kP = kf(P)
        for r in range(1, N + 1):
            kr = kf(r); kPr = kf(P * r)
            if kPr > kP + kr:
                sub_fail += 1
            if (kPr == kP + kr) != cond(P, r, kP, kr):
                eq_mismatch += 1
    return sub_fail, eq_mismatch

out = []
def say(s=""):
    print(s); out.append(s)

# hand examples
assert k(3) == 2 and k(9) == 4 and (2 * 9 > 16)
assert k(5) == 3 and k(15) == 4 and not (2 * 15 > 32)

say(f"pairs tested: {N}x{N} = {N * N}")
s, m = run(k)
say(f"k = ceil(log2):  subadditivity failures = {s} · equality-vs-fill mismatches = {m}")
sb, mb = run(k, cond=lambda P, r, kP, kr: 3 * P * r > (1 << (kP + kr + 1)))
say(f"FAIL arm threshold 2/3:  mismatches = {mb}")

# Mersenne extremal claim, m = 2..14 (exhaustive over each k = m block)
mers_ok = True
for mm in range(2, 15):
    block = [n for n in range(2 ** (mm - 1) + 1, 2 ** mm)]  # k(n) = mm, non-powers of 2
    best = max(block, key=lambda n: n)  # fill = n / 2^mm increases with n
    mers_ok &= (best == 2 ** mm - 1) and all(k(n) == mm for n in block)
say(f"Mersenne 2^m-1 is the max-fill non-power with k = m, m = 2..14: {mers_ok}")

gates = [("G1 subadditive, 0 failures", s == 0),
         ("G2 equality <=> 2Pr > 2^(kP+kr), 0 mismatches", m == 0),
         ("FAIL arm: threshold 2/3 produces mismatches", mb > 0),
         ("G3 Mersenne extremal", mers_ok)]
say()
for name, v in gates:
    say(("PASS " if v else "FAIL ") + name)
say(f"{sum(v for _, v in gates)}/{len(gates)}")

if __name__ == "__main__":
    import os
    with open(os.path.splitext(__file__)[0] + "_results.txt", "w", encoding="utf-8") as fh:
        fh.write("\n".join(out) + "\n")
