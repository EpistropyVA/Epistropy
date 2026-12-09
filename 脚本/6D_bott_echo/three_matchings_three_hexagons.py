"""Three involutions, three hexagons, and two of W2's registered S3's on the six neighbours.

Inputs.  The six SC neighbours with the F8 structure of the_hole_around_the_occupant.py
(normal basis of t^3+t^2+1, x+=b^1 y+=b^2 z+=b^4 x-=b^5 y-=b^3 z-=b^6, e7 = 1).
W2's rigid S^2 azimuths (`W² ` table "S²刚性坐标（R=1）", copied verbatim):
  e1(100) 90°, e2(010) 330°, e4(001) 210°, e3(110) 30°, e5(101) 150°, e6(011) 270°.
SC geometric directions: x+=(1,0,0) ... z-=(0,0,-1) (`Fano机制 §9`).

W2's CAUTION `⟦锚:阶6要指名群⟧` registers three different S3's and says their equalities
with the coordination number 6 were "numerical, group not named":
  (1) Aut(PG(1,F2)) = S3   (2) Aut(8D cube basis) = S3   (3) the body-diagonal stabiliser
  inside O (rotations), which it states acts on the six as a torsor.

Predictions registered before the run.
  K1  t := a m a is the third involution of <a,m>; a, m, t are three disjoint perfect
      matchings between {+} and {-}; together they are all 9 edges of K_{3,3}.
  K2  a∪m = the hole loop; a∪t = the link of e7 on the handshake torus (Fano + inversion
      twin); m∪t = the azimuth ring of W2's rigid S^2 realisation (neighbours at 60° steps).
      a-edges are exactly the pairs 180° apart in azimuth.
  K3  <a,m> is Mobius PGL(2,F2) acting on P^1(F8) with the six = P^1(F8) minus P^1(F2) =
      a free orbit; P^1(F2) = {0, 1, inf} is fixed as a set.  => it is W2's S3 number (1),
      now with its action named.
  K4  the body-diagonal (111) stabiliser in O, acting on the six SC directions, is regular,
      and it is exactly the centraliser of <a,m> in Sym(6): (1) and (3) are the left and
      right regular actions of one S3 on the same six points.
  K5  the Galois Z/6 = <Frobenius, m> takes its 3-cycle from (3) and its involution from (1).
Control.  K4 must be able to fail: the stabiliser in O of the axis z (order 8, not 6) must
  NOT commute with <a,m>.
"""
import sys
import io
import itertools

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
VERDICTS = []


def gate(name, ok, detail=""):
    VERDICTS.append((name, bool(ok)))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f" -- {detail}" if detail else ""))


def mul(a, b):
    r = 0
    for i in range(3):
        if (b >> i) & 1:
            r ^= a << i
    for d in (4, 3):
        if (r >> d) & 1:
            r ^= 0b1101 << (d - 3)
    return r


def pw(a, n):
    r = 1
    for _ in range(n):
        r = mul(r, a)
    return r


beta = 0b010
basis = [beta, pw(beta, 2), pw(beta, 4)]
coord = {}
for c in itertools.product((0, 1), repeat=3):
    v = 0
    for ci, b in zip(c, basis):
        if ci:
            v ^= b
    coord[v] = ''.join(map(str, c))
elem = {s: v for v, s in coord.items()}
inv = lambda x: next(y for y in range(1, 8) if mul(x, y) == 1)
SC = {'x+': '100', 'x-': '011', 'y+': '010', 'y-': '101', 'z+': '001', 'z-': '110'}
N = list(SC)                                   # the six, as names
F = {n: elem[s] for n, s in SC.items()}
back = {v: n for n, v in F.items()}
perm = lambda fn: {n: back[fn(F[n])] for n in N}
a = perm(lambda x: x ^ 1)
m = perm(inv)
frob = perm(lambda x: mul(x, x))
comp = lambda p, q: {n: p[q[n]] for n in N}         # p after q
t = comp(a, comp(m, a))
plus = {'x+', 'y+', 'z+'}

matching = lambda p: {frozenset((n, p[n])) for n in N}
A, M, T = matching(a), matching(m), matching(t)
k33 = {frozenset((u, v)) for u in plus for v in set(N) - plus}
gate("K1 a, m, t are fixed-point-free involutions", all(p[p[n]] == n and p[n] != n for p in (a, m, t) for n in N))
gate("K1 the three matchings are disjoint and their union is K_{3,3}",
     not (A & M) and not (A & T) and not (M & T) and (A | M | T) == k33, f"t pairs {sorted(tuple(sorted(e)) for e in T)}")
gate("K1 t = a m a = m a m (third involution of <a,m>)", t == comp(m, comp(a, m)))


def is_hexagon(edges):
    adj = {n: [] for n in N}
    for e in edges:
        u, v = tuple(e)
        adj[u].append(v)
        adj[v].append(u)
    if any(len(adj[n]) != 2 for n in N):
        return False
    seen, cur, prev = {N[0]}, N[0], None
    for _ in range(5):
        nxt = [w for w in adj[cur] if w != prev][0]
        prev, cur = cur, nxt
        seen.add(cur)
    return len(seen) == 6


gate("K2 a∪m, a∪t, m∪t are each a single hexagon", all(is_hexagon(X | Y) for X, Y in ((A, M), (A, T), (M, T))))

# the handshake torus link of e7: triangles of Fano + inversion twin through e7
pts = list(range(1, 8))
lines = {frozenset((x, y, x ^ y)) for x in pts for y in pts if x < y}
twin = {frozenset(inv(x) for x in L) for L in lines}
e7 = 1
link = {frozenset(back[v] for v in (L - {e7})) for L in lines | twin if e7 in L}
gate("K2 link of e7 on the handshake torus = a∪t", link == A | T, f"{sorted(tuple(sorted(e)) for e in link)}")

az = {'x+': 90, 'y+': 330, 'z+': 210, 'z-': 30, 'y-': 150, 'x-': 270}
ring = {frozenset((u, v)) for u in N for v in N if u < v and (az[u] - az[v]) % 360 in (60, 300)}
diam = {frozenset((u, v)) for u in N for v in N if u < v and (az[u] - az[v]) % 360 == 180}
gate("K2 W2's azimuth ring (60° neighbours) = m∪t", ring == M | T)
gate("K2 pairs 180° apart in W2's azimuth = the a-edges", diam == A)

# K3: Mobius on P^1(F8)
INF = 'inf'
P1 = list(range(8)) + [INF]
def ma(x): return INF if x == INF else x ^ 1
def mm_(x): return 0 if x == INF else (INF if x == 0 else inv(x))
G, frontier = {tuple(P1)}, [tuple(P1)]
gens = [tuple(ma(x) for x in P1), tuple(mm_(x) for x in P1)]
while frontier:
    new = []
    for g in frontier:
        for h in gens:
            k = tuple(h[P1.index(x)] for x in g)
            if k not in G:
                G.add(k)
                new.append(k)
    frontier = new
orbits = []
left = set(P1)
while left:
    x0 = next(iter(left))
    o = {g[P1.index(x0)] for g in G}
    orbits.append(sorted(map(str, o)))
    left -= o
gate("K3 <x+1, 1/x> on P^1(F8) has order 6 with orbits {0,1,inf} and the six",
     len(G) == 6 and sorted(len(o) for o in orbits) == [3, 6], str(orbits))

# K4: body-diagonal stabiliser in O acting on SC directions
vec = {'x+': (1, 0, 0), 'x-': (-1, 0, 0), 'y+': (0, 1, 0), 'y-': (0, -1, 0), 'z+': (0, 0, 1), 'z-': (0, 0, -1)}
name_of = {v: k for k, v in vec.items()}
O = []
for p in itertools.permutations(range(3)):
    for s in itertools.product((1, -1), repeat=3):
        Mx = [[0] * 3 for _ in range(3)]
        for i in range(3):
            Mx[i][p[i]] = s[i]
        d = (Mx[0][0] * (Mx[1][1] * Mx[2][2] - Mx[1][2] * Mx[2][1]) - Mx[0][1] * (Mx[1][0] * Mx[2][2] - Mx[1][2] * Mx[2][0])
             + Mx[0][2] * (Mx[1][0] * Mx[2][1] - Mx[1][1] * Mx[2][0]))
        if d == 1:
            O.append(Mx)
act = lambda Mx, v: tuple(sum(Mx[i][j] * v[j] for j in range(3)) for i in range(3))
gate("liveness: |O| = 24", len(O) == 24)
stab111 = [Mx for Mx in O if act(Mx, (1, 1, 1)) in ((1, 1, 1), (-1, -1, -1))]
stab_perm = [{n: name_of[act(Mx, vec[n])] for n in N} for Mx in stab111]
gate("K4 the (111)-axis stabiliser in O has order 6 and is regular on the six",
     len(stab111) == 6 and len({p['x+'] for p in stab_perm}) == 6)
commutes = lambda p, q: comp(p, q) == comp(q, p)
gate("K4 it commutes with a and with m (it is inside the centraliser of <a,m>)",
     all(commutes(p, a) and commutes(p, m) for p in stab_perm))
# centraliser of <a,m> in Sym(6), by exhaustion
cent = [dict(zip(N, q)) for q in itertools.permutations(N)
        if commutes(dict(zip(N, q)), a) and commutes(dict(zip(N, q)), m)]
gate("K4 the centraliser of <a,m> in Sym(6) has order 6 and equals the (111)-stabiliser",
     len(cent) == 6 and sorted(map(lambda d: tuple(d[n] for n in N), cent)) == sorted(map(lambda d: tuple(d[n] for n in N), stab_perm)))
stabz = [Mx for Mx in O if act(Mx, (0, 0, 1)) in ((0, 0, 1), (0, 0, -1))]
stabz_perm = [{n: name_of[act(Mx, vec[n])] for n in N} for Mx in stabz]
gate("K4 control: the z-axis stabiliser (order 8) does NOT commute with <a,m>",
     len(stabz) == 8 and not all(commutes(p, a) and commutes(p, m) for p in stabz_perm))

gate("K5 Frobenius lies in the (111)-stabiliser (the 3-cycle of S3 number (3))",
     any(p == frob for p in stab_perm))
gate("K5 m lies in <a,m> but not in the (111)-stabiliser", not any(p == m for p in stab_perm))

n = sum(k for _, k in VERDICTS)
print(f"\n  PASS: {n} | FAIL: {len(VERDICTS) - n} | total verdicts: {len(VERDICTS)}")
