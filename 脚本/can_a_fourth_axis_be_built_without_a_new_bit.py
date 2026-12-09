# sheng4 S3: try to build a 4th axis satisfying `记` in extensions that add no new bit.
# Exact arithmetic (ints, Fractions). No floats.
from fractions import Fraction as F
from itertools import product

print('=== (Z/4)^3, 64 points: every reading of `记` (deck map D x line rule L) ===')
M = 4
pts = list(product(range(M), repeat=3))
ONE = (1, 1, 1)

def add(u, v): return tuple((a + b) % M for a, b in zip(u, v))
def neg(u): return tuple((-a) % M for a in u)
def smul(k, u): return tuple((k * a) % M for a in u)

# deck maps: x -> eps*x + c*1, eps in {+1,-1}, c in Z/4, excluding identity
decks = {}
for eps in (1, -1):
    for c in range(M):
        if eps == 1 and c == 0:
            continue
        name = ('x' if eps == 1 else '-x') + ('+%d*1' % c if c else '')
        decks[name] = (lambda e, cc: (lambda x: tuple((e * a + cc) % M for a in x)))(eps, c)
        decks[name].lifts_deck = (c % 2 == 1)   # reduces to x xor 111 mod 2
        decks[name].involution = (eps == -1) or (2 * c % M == 0)

# line rules: set of admissible origins O for ends a, b
def L_neg(a, b): return [neg(add(a, b))]                    # a + b + O = 0
def L_pos(a, b): return [add(a, b)]                         # O = a + b
def L_mid(a, b): return [O for O in pts if smul(2, O) == add(a, b)]   # a + b = 2O
rules = {'a+b+O=0': L_neg, 'O=a+b': L_pos, 'a+b=2O(mid)': L_mid}

cube = [p for p in pts if all(t in (0, 1) for t in p)]
cube_deck_pairs = [((0,0,0),(1,1,1)), ((1,0,0),(0,1,1)), ((0,1,0),(1,0,1)), ((0,0,1),(1,1,0))]

for dn, D in decks.items():
    for rn, L in rules.items():
        # all pairs {x, D(x)} with x != D(x)
        prs = set()
        for x in pts:
            y = D(x)
            if x != y:
                prs.add(tuple(sorted((x, y))))
        by_origin = {}
        for a, b in prs:
            for O in L(a, b):
                if O != a and O != b:
                    by_origin.setdefault(O, []).append((a, b))
        best = max((len(v) for v in by_origin.values()), default=0)
        # the 4 cube deck pairs: are they all D-pairs? common valid origin?
        cube_ok = all(tuple(sorted(p)) in prs for p in cube_deck_pairs)
        common = None
        if cube_ok:
            sets = []
            for a, b in cube_deck_pairs:
                sets.append(set(O for O in L(a, b) if O != a and O != b))
            common = set.intersection(*sets)
        print('D=%-8s L=%-12s lifts_deck=%-5s invol=%-5s #pairs=%3d max axes on one origin=%3d | cube 4 pairs are D-pairs=%-5s common valid origin=%s'
              % (dn, rn, D.lifts_deck, D.involution, len(prs), best, cube_ok, sorted(common) if common is not None else '-'))

print()
print('mod-2 reduction of origin 333 =', tuple(a % 2 for a in (3, 3, 3)), '; 333 = -1 = f(1) = f^2(0) in Z/4:', (1 - 2 * 1) % 4 == 3)

print()
print('=== D3* = Z^3 u (Z^3 + 1/2*1), window coords in [-2, 3] step 1/2 ===')
H = F(1, 2)
grid_int = [F(k) for k in range(-2, 4)]
grid_half = [F(k) + H for k in range(-3, 3)]
D3s = [p for p in product(grid_int, repeat=3)] + [p for p in product(grid_half, repeat=3)]
D3set = set(D3s)
def inD3s(p):
    ints = all(t.denominator == 1 for t in p)
    halves = all((t - H).denominator == 1 for t in p)
    return ints or halves
oneF = (F(1), F(1), F(1))
cubeF = [tuple(F(t) for t in p) for p in cube]
cdp = [tuple(tuple(F(t) for t in q) for q in pr) for pr in cube_deck_pairs]
def fadd(u, v): return tuple(a + b for a, b in zip(u, v))
def fneg(u): return tuple(-a for a in u)
rulesF = {
    'a+b+O=0': lambda a, b: fneg(fadd(a, b)),
    'O=a+b': lambda a, b: fadd(a, b),
    'a+b=2O(mid)': lambda a, b: tuple(t / 2 for t in fadd(a, b)),
}
for rn, L in rulesF.items():
    res = []
    for a, b in cdp:
        O = L(a, b)
        res.append((O, inD3s(O), O not in (a, b)))
    common = len(set(r[0] for r in res)) == 1
    print('L=%-12s origins of 4 cube deck pairs (complement deck x -> 1-x):' % rn,
          [tuple(str(t) for t in r[0]) for r in res], '| in D3*:', [r[1] for r in res], '| not an end:', [r[2] for r in res], '| common:', common)
s = (H, H, H)
print('s=1/2*1: 2s =', tuple(str(2 * t) for t in s), '; weight(2s)=3 odd => 2s not in D3 (checkerboard), class of e_i')
print('order of s in D3*/Z^3: 2 ; in D3*/2Z^3: 2s=(1,1,1) not in 2Z^3 => order 4 (non-split over the e7 bit)')

print()
print('=== F8 = F2[t]/(t^3+t^2+1): +, *, Frobenius closure ===')
# represent elements as ints 0..7 (poly basis), modulus t^3+t^2+1 (0b1101)
MOD = 0b1101
def gmul(a, b):
    r = 0
    while b:
        if b & 1: r ^= a
        b >>= 1
        a <<= 1
        if a & 0b1000: a ^= MOD
    return r
def frob(a): return gmul(a, a)
els = list(range(8))
ONE8 = 1
dpairs = sorted(set(tuple(sorted((x, x ^ ONE8))) for x in els))
print('deck pairs {x, x+1}:', dpairs)
print('line rule a+b+O=0 origins:', [a ^ b for a, b in dpairs])
# Frobenius action on deck pairs
fp = {p: tuple(sorted((frob(p[0]), frob(p[1])))) for p in dpairs}
print('Frobenius on deck pairs:', fp)
# exhaustive: assignments O: deck pairs -> F8 that are Frobenius-equivariant and O(P) not in P
cnt_equiv = 0; cnt_equiv_valid = 0; cnt_valid_on_01 = 0
for assign in product(els, repeat=len(dpairs)):
    A = dict(zip(dpairs, assign))
    if all(frob(A[p]) == A[fp[p]] for p in dpairs):
        cnt_equiv += 1
        if A[(0, 1)] not in (0, 1):
            cnt_valid_on_01 += 1
        if all(A[p] not in p for p in dpairs):
            cnt_equiv_valid += 1
print('Frobenius-equivariant origin assignments: %d ; with O({0,1}) not an end: %d ; with all 4 valid: %d' % (cnt_equiv, cnt_valid_on_01, cnt_equiv_valid))
# trace of 1 and Artin-Schreier x^2+x=1
print('solutions of x^2+x=1 in F8:', [x for x in els if gmul(x, x) ^ x == 1])
print('fixed points of Frobenius in F8:', [x for x in els if frob(x) == x])

print()
print('=== cone: F2^3 u {v} (9 points) ===')
# cone v*K over the cube vertex set: v adjacent to all 8. Origins for deck pairs under "path a-O-b in the 1-skeleton of v*Q3"
import itertools
Q3 = [(a, b) for a in range(8) for b in range(8) if a < b and bin(a ^ b).count('1') == 1]
edges = set(Q3) | set((x, 8) for x in range(8))
def adj(u, w): return (min(u, w), max(u, w)) in edges
for a, b in [(0, 7), (4, 3), (2, 5), (1, 6)]:
    mids = [O for O in range(9) if O not in (a, b) and adj(a, O) and adj(O, b)]
    print('deck pair', (format(a, '03b'), format(b, '03b')), 'common neighbours (path a-O-b):', ['v' if O == 8 else format(O, '03b') for O in mids])
allpairs = [(a, b) for a in range(8) for b in range(a + 1, 8)]
print('pairs of cube vertices having v as common neighbour: %d / %d' % (sum(1 for a, b in allpairs if adj(a, 8) and adj(8, b)), len(allpairs)))
print('|cone vertex set| = 9 ; 9 is a power of 2:', (9 & 8) == 9)
