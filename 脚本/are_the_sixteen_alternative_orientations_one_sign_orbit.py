"""Are the 16 alternative orientations of the labelled Fano plane exactly one orbit of the sign group?

Question (Fano机制 `⟦锚:标号Fano三十⟧`, D3 of closure/Fano机制_v671/fix_ledger.md):
the card writes "◇ 交错律约束在符号位上线性且恰为 ker 的对偶：数合，机制未证".
Proposed mechanism: sign change e_s -> -e_s is an algebra isomorphism that flips exactly the
orientation of the 3 lines through s (star(s)); so the 2^7 sign patterns act on the 2^7 line
orientations through the incidence matrix N (point -> lines through it). Orbits are cosets of im N.
If the alternative orientations are one orbit, then 16 = 2^rank N and the stabiliser is ker N.

Pre-registered (written before the run):
  P1  rank_F2(N) = 4 ; |ker N| = 8 ; ker N = {empty} u {7 line complements}
  P2  among the 2^7 orientations of the fixed labelled Fano plane, exactly 16 give an alternative algebra
  P3  for every alternative orientation O and every point s, the algebra after e_s -> -e_s has
      structure constants of orientation O xor star(s)   (7 x 16 checks)
  P4  the 16 alternative orientations are one orbit of F2^7 (orbit size 16), stabiliser = ker N, 2^7 = 16 * 8
  C1  control (expected FAIL of the P2-type count): perturb one line (swap one point) so the triple
      system is no longer a projective plane; count of alternative orientations should NOT be 16

Exact integer arithmetic only.
"""
from itertools import product

PTS = list(range(1, 8))                       # points 1..7 = nonzero vectors of F2^3 (binary labels)
def fano_lines():
    L = set()
    for a in PTS:
        for b in PTS:
            if a < b:
                c = a ^ b
                L.add(tuple(sorted((a, b, c))))
    return sorted(L)

def build_mult(lines, flips):
    """mult[i][j] = (sign, k) for basis e_i e_j = sign * e_k ; index 0 = identity."""
    m = [[None] * 8 for _ in range(8)]
    for i in range(8):
        m[0][i] = (1, i); m[i][0] = (1, i)
    for i in range(1, 8):
        m[i][i] = (-1, 0)
    for (a, b, c), f in zip(lines, flips):
        cyc = (a, b, c) if f == 0 else (a, c, b)
        x, y, z = cyc
        for (p, q, r) in ((x, y, z), (y, z, x), (z, x, y)):
            m[p][q] = (1, r); m[q][p] = (-1, r)
    return m

def mul_vec(m, u, v):
    w = [0] * 8
    for i in range(8):
        if u[i]:
            for j in range(8):
                if v[j]:
                    if m[i][j] is None:      # control arm only: pair not on any line => product 0
                        continue
                    s, k = m[i][j]
                    w[k] += s * u[i] * v[j]
    return w

E = [[1 if t == i else 0 for t in range(8)] for i in range(8)]
def assoc(m, i, j, k):
    a = mul_vec(m, mul_vec(m, E[i], E[j]), E[k])
    b = mul_vec(m, E[i], mul_vec(m, E[j], E[k]))
    return [x - y for x, y in zip(a, b)]

def is_alternative(m):
    for i in range(8):
        for j in range(8):
            for k in range(8):
                A = assoc(m, i, j, k)
                B = assoc(m, j, i, k)
                C = assoc(m, i, k, j)
                if any(x + y for x, y in zip(A, B)) or any(x + y for x, y in zip(A, C)):
                    return False
    return True

def rank_f2(rows):
    rows = [r for r in rows]; r = 0; ncol = len(rows[0])
    rows = [list(x) for x in rows]
    for c in range(ncol):
        piv = next((i for i in range(r, len(rows)) if rows[i][c]), None)
        if piv is None: continue
        rows[r], rows[piv] = rows[piv], rows[r]
        for i in range(len(rows)):
            if i != r and rows[i][c]:
                rows[i] = [x ^ y for x, y in zip(rows[i], rows[r])]
        r += 1
    return r

def main():
    out = []
    lines = fano_lines()
    assert len(lines) == 7
    # incidence: point s -> indicator over lines of "s in line"  (star(s))
    star = {s: tuple(1 if s in L else 0 for L in lines) for s in PTS}
    N = [star[s] for s in PTS]
    rk = rank_f2(N)
    def image(sigma):  # sigma: tuple over points -> flip vector over lines
        v = [0] * 7
        for s, bit in zip(PTS, sigma):
            if bit:
                v = [x ^ y for x, y in zip(v, star[s])]
        return tuple(v)
    ker = [sig for sig in product((0, 1), repeat=7) if not any(image(sig))]
    comps = [tuple(0 if s in L else 1 for s in PTS) for L in lines]
    p1 = rk == 4 and len(ker) == 8 and set(ker) == {tuple([0] * 7)} | set(comps)
    out.append(f"P1 rank_F2(N) = {rk} ; |ker N| = {len(ker)} ; ker = {{0}} u 7 line complements : {set(ker) == {tuple([0]*7)} | set(comps)}  => {'PASS' if p1 else 'FAIL'}")

    alts = [fl for fl in product((0, 1), repeat=7) if is_alternative(build_mult(lines, fl))]
    p2 = len(alts) == 16
    out.append(f"P2 alternative orientations among 2^7 = {len(alts)}  => {'PASS' if p2 else 'FAIL'}")

    # P3: sign change e_s -> -e_s ; new constants: e'_i e'_j = sign_i sign_j e_i e_j = sign_i sign_j s e_k = (sign_i sign_j sign_k s) e'_k
    ok3 = 0; tot3 = 0
    for fl in alts:
        m = build_mult(lines, fl)
        for s in PTS:
            sg = [1] * 8; sg[s] = -1
            m2 = [[None] * 8 for _ in range(8)]
            for i in range(8):
                for j in range(8):
                    c, k = m[i][j]
                    m2[i][j] = (c * sg[i] * sg[j] * sg[k], k)
            fl2 = tuple(f ^ st for f, st in zip(fl, star[s]))
            tot3 += 1
            ok3 += (m2 == build_mult(lines, fl2))
    p3 = ok3 == tot3 == 7 * 16
    out.append(f"P3 e_s -> -e_s gives orientation O xor star(s): {ok3}/{tot3}  => {'PASS' if p3 else 'FAIL'}")

    o0 = alts[0]
    orbit = {tuple(f ^ g for f, g in zip(o0, image(sig))) for sig in product((0, 1), repeat=7)}
    stab = [sig for sig in product((0, 1), repeat=7) if tuple(f ^ g for f, g in zip(o0, image(sig))) == o0]
    p4 = orbit == set(alts) and len(orbit) == 16 and set(stab) == set(ker) and 2 ** 7 == len(orbit) * len(stab)
    out.append(f"P4 orbit of one alternative orientation = all {len(orbit)} alternative ones : {orbit == set(alts)} ; stabiliser = ker N : {set(stab) == set(ker)} ; 2^7 = {len(orbit)} x {len(stab)}  => {'PASS' if p4 else 'FAIL'}")

    # C1 control: perturb one line (not a projective plane any more)
    bad = [list(L) for L in lines]
    bad[0] = sorted({bad[0][0], bad[0][1], next(p for p in PTS if p not in bad[0])})
    bad = [tuple(x) for x in bad]
    # need a well-defined multiplication: skip if two lines share a pair (then table is overwritten); count anyway
    alts_bad = [fl for fl in product((0, 1), repeat=7) if is_alternative(build_mult(bad, fl))]
    c1 = len(alts_bad) == 16
    out.append(f"C1 control (one line perturbed {lines[0]} -> {bad[0]}): alternative orientations = {len(alts_bad)}  => {'PASS (unexpected)' if c1 else 'FAIL (expected)'}")

    verdict = p1 and p2 and p3 and p4 and not c1
    out.append("")
    out.append("Reading: sign changes are algebra isomorphisms (P3), so they preserve alternativity; the 16 alternative"
               " orientations form a single sign orbit (P4) whose size is 2^rank N = 16 and whose stabiliser is"
               " ker N = {0} u 7 line complements (P1), |ker N| = 8 = 2^3. Hence 2^7 = 16 x 8 splits into the"
               " orientation side (im N) and the sign-automorphism side (ker N).")
    out.append(f"ALL: {'P1-P4 PASS, C1 FAIL as expected' if verdict else 'see lines above'}")
    print("\n".join(out))

if __name__ == "__main__":
    main()
