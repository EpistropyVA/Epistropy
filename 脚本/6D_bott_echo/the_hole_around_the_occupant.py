"""The six SC neighbours, two kinds of S0, and the closed even loop around the occupant.

Setting.  F8 = F2[t]/(t^3+t^2+1), beta = t, coordinates in the normal basis
(beta, beta^2, beta^4).  SC labels from `Fano机制 §9`: x+=100 x-=011 y+=010 y-=101
z+=001 z-=110 v0=111.  In the normal basis 111 = 1 (cube_diagonal_rotation_is_frobenius.py).

Conjectures (V, turn 7) turned into countable claims, registered before the run.
  H1  the 6 neighbours are exactly F8 minus F2 = the 6 non-identity roots beta^k,
      k = 1..6; the hub is beta^0.
  H2  additive S0   a(x) = x + 1 (translation by the occupant) pairs every neighbour
      with its SC antipode (x+ <-> x-, ...).
      multiplicative S0 m(x) = 1/x (complex conjugation on mu_7) pairs them differently.
  H3  <a, m> acting on the 6 is S3 (order 6, non-abelian), acting REGULARLY (one orbit,
      trivial stabilisers); its union of the two matchings is ONE closed 6-cycle
      (even, alternating a-edges and m-edges).  Failure: two 3-cycles-worth of 4-cycles
      (if a, m commuted) or several components.
  H4  the loop is bipartite with sides {x+,y+,z+} = logs {1,2,4} = QR and
      {x-,y-,z-} = logs {3,5,6} = non-QR: its even colouring is the quadratic character.
  H5  Frobenius f(x) = x^2 commutes with a and with m, is not in <a, m>, and rotates the
      loop by two steps: the loop winds around the body diagonal {0, 1} = ker(f - id).
  H6  the Galois group <f, m> = Z/6 also acts regularly on the 6 (x -> x^k, k in (Z/7)^x):
      two different regular order-6 structures on the same six neighbours, sharing
      exactly m.  (Z/6 abelian, S3 not.)
  H7  the channel map x -> x^2 + x is 2-to-1 onto the trace-0 plane and each fibre is
      {x, x + 1}: the occupant's translation is the deck transformation of the channel.
      (Artin-Schreier replaces Kummer: char != 2 double cover x -> x^2 has deck x -> -x.)
  H8  the 3-cycle a∘m (a Mobius map over F2) has no fixed point in F8 u {inf}; its fixed
      points solve x^2 + x + 1 = 0, i.e. live in F4, not F8.
Control.  H3 must be able to report "not one loop": the same union with m replaced by
  the C3v mirror swapping the x and y axes must give a different component structure.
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
SC = {'x+': '100', 'x-': '011', 'y+': '010', 'y-': '101', 'z+': '001', 'z-': '110', 'v0': '111'}
name = {elem[s]: n for n, s in SC.items()}
log = {pw(beta, k): k for k in range(7)}
inv = lambda x: next(y for y in range(1, 8) if mul(x, y) == 1)

six = [v for v in range(8) if v not in (0, 1)]
print("  neighbour : field element beta^k")
for n in ('x+', 'x-', 'y+', 'y-', 'z+', 'z-', 'v0'):
    print(f"    {n} = {SC[n]} = beta^{log[elem[SC[n]]]}")
gate("H1 the six neighbours are F8 minus F2, the hub is 1",
     sorted(elem[SC[n]] for n in SC if n != 'v0') == sorted(six) and elem['111'] == 1)

a = lambda x: x ^ 1
m = lambda x: inv(x)
gate("H2 a(x)=x+1 is the SC antipode on all six",
     all(name[a(elem[SC[p + '+']])] == p + '-' for p in 'xyz'))
mpairs = sorted(tuple(sorted((name[v], name[m(v)]))) for v in six if v < m(v))
gate("H2 m(x)=1/x pairs the six differently from the antipode", all(p[0][0] != p[1][0] for p in mpairs),
     f"m-pairs {mpairs}")


def generate(gens, dom):
    I = tuple(dom)
    G, frontier = {I}, [I]
    while frontier:
        new = []
        for g in frontier:
            for h in gens:
                k = tuple(h[dom.index(x)] for x in g)
                if k not in G:
                    G.add(k)
                    new.append(k)
        frontier = new
    return G


dom = six
A = tuple(a(x) for x in dom)
M = tuple(m(x) for x in dom)
S = generate([A, M], dom)
compose = lambda g, h: tuple(g[dom.index(h[i])] for i in range(len(dom)))
abelian = all(compose(g, h) == compose(h, g) for g in S for h in S)
orbit0 = {g[0] for g in S}
gate("H3 <a,m> has order 6 and is non-abelian (S3)", len(S) == 6 and not abelian)
gate("H3 <a,m> acts regularly on the six", len(orbit0) == 6)


def components(edge_maps):
    adj = {v: set() for v in dom}
    for f in edge_maps:
        for v in dom:
            adj[v].add(f(v))
            adj[f(v)].add(v)
    comps, seen = [], set()
    for v in dom:
        if v in seen:
            continue
        st, c = [v], set()
        while st:
            u = st.pop()
            if u in c:
                continue
            c.add(u)
            st.extend(adj[u] - c)
        seen |= c
        comps.append((len(c), sorted(len(adj[u]) for u in c)))
    return comps


comp = components([a, m])
gate("H3 union of the two matchings is ONE closed 6-cycle", comp == [(6, [2] * 6)], str(comp))
loop, cur, prev = [elem['100']], elem['100'], None
for step in range(6):
    nxt = a(cur) if step % 2 == 0 else m(cur)
    loop.append(nxt)
    cur = nxt
print("  loop: " + " -> ".join(f"{name[v]}(b^{log[v]})" for v in loop))

plus = {elem[SC[p + '+']] for p in 'xyz'}
gate("H4 bipartition {+}/{-} = logs {1,2,4} (QR) / {3,5,6}",
     sorted(log[v] for v in plus) == [1, 2, 4] and all((v in plus) != (a(v) in plus) and (v in plus) != (m(v) in plus) for v in six))

f = lambda x: mul(x, x)
F = tuple(f(x) for x in dom)
gate("H5 Frobenius commutes with a and m", compose(F, A) == compose(A, F) and compose(F, M) == compose(M, F))
gate("H5 Frobenius is not in <a,m>", F not in S)
gate("H5 Frobenius maps the loop to itself (rotation by two steps)",
     all(f(loop[i]) in (loop[(i + 2) % 6], loop[(i - 2) % 6]) for i in range(6)))
gate("H5 Frobenius fixes exactly {0, 1} = the body diagonal", [x for x in range(8) if f(x) == x] == [0, 1])

Z6 = generate([F, M], dom)
gate("H6 <f,m> is abelian of order 6 and regular on the six",
     len(Z6) == 6 and all(compose(g, h) == compose(h, g) for g in Z6 for h in Z6) and len({g[0] for g in Z6}) == 6)
gate("H6 the two order-6 structures share exactly {id, m}", S & Z6 == {tuple(dom), M}, f"|S ∩ Z6| = {len(S & Z6)}")

AS = {x: f(x) ^ x for x in range(8)}
tr = lambda x: x ^ f(x) ^ f(f(x))
fibres = {}
for x in range(8):
    fibres.setdefault(AS[x], []).append(x)
gate("H7 x -> x^2+x is 2-to-1 onto the trace-0 plane, every fibre is {x, x+1}",
     sorted(fibres) == sorted(x for x in range(8) if tr(x) == 0) and all(len(v) == 2 and v[0] ^ v[1] == 1 for v in fibres.values()))

INF = 'inf'
def mob_am(x):          # a(m(x)) = 1/x + 1 on P^1(F8)
    if x == INF:
        return 1
    if x == 0:
        return INF
    return inv(x) ^ 1
P1 = list(range(8)) + [INF]
fixed = [x for x in P1 if mob_am(x) == x]
o3 = all(mob_am(mob_am(mob_am(x))) == x for x in P1)
gate("H8 a∘m has order 3 on P^1(F8) and no fixed point there", o3 and fixed == [], f"fixed {fixed}")
roots8 = [x for x in range(8) if mul(x, x) ^ x ^ 1 == 0]
gate("H8 x^2+x+1 has no root in F8 (its roots live in F4)", roots8 == [])

# control: replace m by the C3v mirror swapping x and y axes (coordinate swap in the normal basis)
swap_xy = lambda x: elem[coord[x][1] + coord[x][0] + coord[x][2]]
comp_c = components([a, swap_xy])
gate("H3 control: antipode + xy-mirror does NOT give one 6-cycle", comp_c != [(6, [2] * 6)], str(comp_c))

n = sum(k for _, k in VERDICTS)
print(f"\n  PASS: {n} | FAIL: {len(VERDICTS) - n} | total verdicts: {len(VERDICTS)}")
