"""Is the cube's 3-fold rotation about the body diagonal (1,1,1) the Frobenius of F8?

Question.  Frobenius x -> x^2 on F2 is the identity ("channel of width 0").  On F8 it
moves things.  What exactly is fixed (occupies the channel), what moves, and is there
a cube-geometric picture of it?

Predictions registered before the run.
  N1  F8 = F2[t]/(t^3+t^2+1), beta = t: {beta, beta^2, beta^4} is a basis (normal basis).
      For t^3+t+1 the same triple is dependent (its trace is 0).
  N2  in normal-basis coordinates the Frobenius matrix is the cyclic permutation
      (x,y,z) -> (z,x,y) or its inverse: the cube's rotation about the body diagonal.
  N3  its fixed vectors are exactly {000, 111}; 111 = beta+beta^2+beta^4 = Tr(beta) = 1.
      So the channel's kernel F2 = {0,1} is the body diagonal.
  N4  the channel map x -> x^2 + x (Frob - id) is F2-linear with kernel F2 (dim 1) and
      image the trace-0 plane (dim 2) = {0} + one Frobenius orbit of size 3; the 8
      vertices split 1 + 1 + 3 + 3 under the rotation.
  N5  zeta -> zeta^-1 (complex conjugation) swaps the two cubic factors of Phi_7 mod 2
      (t^3+t+1 <-> t^3+t^2+1, reciprocal polynomials): the S0 of the infinite place acts
      on the 2-fibre by swapping the two primes above 2.
Control.  N1 must reject the dependent triple for t^3+t+1 (the test can say "not a basis").
"""
import sys
import io
import itertools

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
VERDICTS = []


def gate(name, ok, detail=""):
    VERDICTS.append((name, bool(ok)))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def make_field(poly_bits):
    def mul(a, b):
        r = 0
        for i in range(3):
            if (b >> i) & 1:
                r ^= a << i
        for d in (4, 3):
            if (r >> d) & 1:
                r ^= poly_bits << (d - 3)
        return r
    return mul


def rank_f2(vectors):
    rows, r = list(vectors), 0
    for bit in (4, 2, 1):
        piv = next((i for i in range(r, len(rows)) if rows[i] & bit), None)
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        for i in range(len(rows)):
            if i != r and rows[i] & bit:
                rows[i] ^= rows[r]
        r += 1
    return r


mulA = make_field(0b1011)   # t^3+t+1
mulB = make_field(0b1101)   # t^3+t^2+1
t = 0b010
sq = lambda mul, x: mul(x, x)

tripleA = [t, sq(mulA, t), sq(mulA, sq(mulA, t))]
tripleB = [t, sq(mulB, t), sq(mulB, sq(mulB, t))]
gate("N1 control: {a,a^2,a^4} for t^3+t+1 is NOT a basis", rank_f2(tripleA) < 3, f"rank {rank_f2(tripleA)}")
gate("N1 {b,b^2,b^4} for t^3+t^2+1 IS a basis (normal basis)", rank_f2(tripleB) == 3)

basis = tripleB
coords = {}
for c in itertools.product((0, 1), repeat=3):
    v = 0
    for ci, b in zip(c, basis):
        if ci:
            v ^= b
    coords[v] = c
frob = {c: coords[sq(mulB, v)] for v, c in coords.items()}
cyc1 = {c: (c[2], c[0], c[1]) for c in coords.values()}
cyc2 = {c: (c[1], c[2], c[0]) for c in coords.values()}
gate("N2 Frobenius in normal-basis coordinates is a cyclic permutation of the 3 axes",
     frob == cyc1 or frob == cyc2, "direction " + ("(x,y,z)->(z,x,y)" if frob == cyc1 else "(x,y,z)->(y,z,x)"))
fixed = sorted(c for c in coords.values() if frob[c] == c)
gate("N3 Frobenius fixes exactly 000 and 111", fixed == [(0, 0, 0), (1, 1, 1)], f"{fixed}")
one = next(v for v, c in coords.items() if c == (1, 1, 1))
gate("N3 the vertex 111 is the field element 1", one == 1)

AS = {v: sq(mulB, v) ^ v for v in range(8)}
ker = sorted(v for v in range(8) if AS[v] == 0)
img = sorted(set(AS.values()))
tr = lambda v: v ^ sq(mulB, v) ^ sq(mulB, sq(mulB, v))
gate("N4 kernel of x -> x^2+x is F2 = {0,1}", ker == [0, 1])
gate("N4 image is the trace-0 plane (4 elements)", img == sorted(v for v in range(8) if tr(v) == 0),
     f"image {img}, trace-0 {sorted(v for v in range(8) if tr(v) == 0)}")
orbits, seen = [], set()
for v in range(8):
    if v in seen:
        continue
    o = {v, sq(mulB, v), sq(mulB, sq(mulB, v))}
    seen |= o
    orbits.append(sorted(coords[x] for x in o))
gate("N4 vertices split 1+1+3+3 under the rotation", sorted(len(o) for o in orbits) == [1, 1, 3, 3],
     str(orbits))

# N5: reciprocal of t^3+t+1 is t^3+t^2+1
recip = lambda bits: int(format(bits, '04b')[::-1], 2)
gate("N5 zeta -> zeta^-1 swaps the two cubic factors of Phi_7 mod 2 (reciprocal polynomials)",
     recip(0b1011) == 0b1101 and recip(0b1101) == 0b1011)

n = sum(k for _, k in VERDICTS)
print(f"\n  PASS: {n} | FAIL: {len(VERDICTS) - n} | total verdicts: {len(VERDICTS)}")
