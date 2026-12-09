"""
Exploration of the flag filtration: what caps it, what fires, and what the
termination mechanism actually is.

Four experiments
----------------
1. Filtration longer than the degree span. On the 2-cube (square) the order-4
   rotation still gives a length-4 filtration, but the complex only has degrees
   0,1,2. Question: which cap binds, and does anything fail to "come back to
   the trunk"?
2. Which (s, n, r) actually fire, surveyed across cube dimension 2..4 and
   several symmetries. Looking for any arithmetic pattern in r.
3. Two filtrations at once on one complex (order-4 rotation and the antipodal
   map). Only the bigraded dimensions are computed here, not the double
   spectral sequence.
4. The termination mechanism stated exactly: N is nilpotent, hence a zero
   divisor in the matrix ring. This is compared against the framework's
   registered zero-divisor rows, which have a different scope.

Cell model
----------
A cell of the n-cube is a tuple over {0, 1, FREE}. Degree = number of FREE
coordinates. Boundary over F2: for each free coordinate, substitute 0 and 1
and sum the two resulting cells.

Scope
-----
* F2 throughout. Cubes only. Filtrations induced by a single symmetry each.
* Experiment 3 stops at dimensions; the double spectral sequence is not built.
* Nothing here concerns transcendence.
"""

FREE = 2
OUT = []


def emit(s=""):
    OUT.append(str(s))


# ---------------------------------------------------------------- F2 subspaces
def reduce_vec(v, basis):
    cur = v
    for b in basis:
        if b:
            hb = b.bit_length() - 1
            if (cur >> hb) & 1:
                cur ^= b
    return cur


def span(vs):
    basis = []
    for v in vs:
        cur = reduce_vec(v, basis)
        if cur:
            basis.append(cur)
            basis.sort(reverse=True)
    return basis


def ssum(a, b):
    return span(list(a) + list(b))


def kernel_of_map(vectors, fn, target):
    pivots, kern = [], []
    for v in vectors:
        cur = reduce_vec(fn(v), target)
        combo = v
        for pv, pc in pivots:
            hb = pv.bit_length() - 1
            if (cur >> hb) & 1:
                cur ^= pv
                combo ^= pc
        if cur == 0:
            if combo:
                kern.append(combo)
        else:
            pivots.append((cur, combo))
            pivots.sort(key=lambda t: -t[0])
    return span(kern)


# ---------------------------------------------------------------- n-cube
class Cube:
    def __init__(self, n):
        self.n = n
        self.cells = {}
        self.index = {}
        allc = [()]
        for _ in range(n):
            allc = [c + (v,) for c in allc for v in (0, 1, FREE)]
        for c in allc:
            d = sum(1 for x in c if x == FREE)
            self.cells.setdefault(d, []).append(c)
        for d in self.cells:
            self.index[d] = {c: i for i, c in enumerate(self.cells[d])}

    def dim(self, d):
        return len(self.cells.get(d, []))

    def boundary(self, d, vec):
        """vec: bitmask over cells of degree d -> bitmask over degree d-1"""
        if d == 0:
            return 0
        out = 0
        idx = self.index[d - 1]
        for i, c in enumerate(self.cells[d]):
            if not ((vec >> i) & 1):
                continue
            for pos in range(self.n):
                if c[pos] != FREE:
                    continue
                for val in (0, 1):
                    f = c[:pos] + (val,) + c[pos + 1:]
                    out ^= (1 << idx[f])
        return out

    def perm(self, d, gfun):
        idx = self.index[d]
        return [idx[gfun(c)] for c in self.cells[d]]


def make_N(cube, gfun):
    perms = {d: cube.perm(d, gfun) for d in cube.cells}

    def N(d, vec):
        out = 0
        p = perms[d]
        for i in range(cube.dim(d)):
            if (vec >> i) & 1:
                out ^= (1 << p[i])
        return out ^ vec
    return N


def filtration(cube, N, kmax):
    F = {}
    for d in cube.cells:
        cur = [1 << i for i in range(cube.dim(d))]
        for s in range(kmax + 1):
            F[(s, d)] = span(cur)
            cur = [N(d, x) for x in cur]
    return F


def spectral(cube, F, kmax, rmax):
    top = cube.n

    def Fb(s, d):
        if d < 0 or d > top:
            return []
        s = max(s, 0)
        if s > kmax:
            return []
        return F[(s, d)]

    def Zr(r, s, d):
        if d < 0 or d > top:
            return []
        base = Fb(s, d)
        if not base:
            return []
        if r < 0:
            return base
        return kernel_of_map(base, lambda x: cube.boundary(d, x), Fb(s + r, d - 1))

    pagesd = {}
    for r in range(rmax + 1):
        tab = {}
        for s in range(kmax + 1):
            for d in range(top + 1):
                num = Zr(r, s, d)
                den = ssum(Zr(r - 1, s + 1, d),
                           span([cube.boundary(d + 1, x)
                                 for x in Zr(r - 1, s - r + 1, d + 1)]))
                tab[(s, d)] = len(ssum(num, den)) - len(den)
        pagesd[r] = tab
    return pagesd


def betti(cube):
    out = {}
    prev_rank = 0
    ranks = {}
    for d in range(cube.n + 1):
        vs = [1 << i for i in range(cube.dim(d))]
        img = span([cube.boundary(d, v) for v in vs])
        ranks[d] = len(img)
    for d in range(cube.n + 1):
        rk_d = ranks.get(d, 0)
        rk_d1 = ranks.get(d + 1, 0)
        out[d] = cube.dim(d) - rk_d - rk_d1
    return out


def rot_xy(c):
    x, y = c[0], c[1]
    nx = y
    ny = x if x == FREE else 1 - x
    return (nx, ny) + tuple(c[2:])


def antipodal(c):
    return tuple(x if x == FREE else 1 - x for x in c)


def mirror0(c):
    return (c[0] if c[0] == FREE else 1 - c[0],) + tuple(c[1:])


def main():
    emit("flag_filtration_exploration.py -- measured output")
    emit("")

    # ---------------------------------------------------- experiment 1
    emit("=" * 76)
    emit("EXPERIMENT 1 -- filtration longer than the degree span (2-cube)")
    emit("=" * 76)
    sq = Cube(2)
    emit("square: dim C_0..C_2 = %s   Betti(F2) = %s"
         % ([sq.dim(d) for d in range(3)], betti(sq)))
    Nsq = make_N(sq, rot_xy)
    Fsq = filtration(sq, Nsq, 6)
    lens = {d: max((s + 1) for s in range(7) if Fsq[(s, d)]) for d in range(3)}
    emit("filtration length per degree: %s   degree span: 0..%d" % (lens, sq.n))
    emit("  => the filtration reaches %d stages while the complex is only %d degrees deep."
         % (max(lens.values()), sq.n + 1))
    pg = spectral(sq, Fsq, 6, 5)
    emit("")
    emit("page totals r=0..5 : %s" % [sum(pg[r].values()) for r in range(6)])
    emit("surviving cells per page:")
    for r in range(6):
        alive = [(s, d, v) for (s, d), v in sorted(pg[r].items()) if v]
        emit("  r=%d : %s" % (r, ", ".join("(s%d,n%d)=%d" % a for a in alive)))
    tot = betti(sq)
    conv = {d: sum(v for (s, dd), v in pg[5].items() if dd == d) for d in range(3)}
    emit("")
    emit("converged page vs Betti: %s  vs  %s   %s"
         % (conv, tot, "PASS" if conv == tot else "FAIL"))
    emit("")
    emit("Reading: d_r needs BOTH a nonzero source at (s,n) and a nonzero target at")
    emit("  (s+r, n-1). Two independent caps: the filtration length bounds s+r, and")
    emit("  the degree span bounds n-1 >= 0. On the square the degree cap binds first")
    emit("  for high r, so part of the filtration length is simply unusable -- there")
    emit("  is no lower degree left to land in.")
    emit("")

    # ---------------------------------------------------- experiment 2
    emit("=" * 76)
    emit("EXPERIMENT 2 -- which (s, n, r) fire, surveyed")
    emit("=" * 76)
    emit("%-6s %-12s %-10s %-30s %s"
         % ("cube", "element", "flag len", "page totals", "last firing d_r"))
    emit("-" * 88)
    cases = []
    for n in (2, 3, 4):
        cases.append((n, "rot_xy", rot_xy))
        cases.append((n, "antipodal", antipodal))
        cases.append((n, "mirror0", mirror0))
    for n, label, gf in cases:
        cb = Cube(n)
        Nn = make_N(cb, gf)
        Fn = filtration(cb, Nn, 8)
        L = max((s + 1) for d in range(n + 1) for s in range(9) if Fn[(s, d)])
        pgn = spectral(cb, Fn, 8, 5)
        tots = [sum(pgn[r].values()) for r in range(6)]
        last = max([r for r in range(5) if tots[r] != tots[r + 1]], default=None)
        bt = betti(cb)
        conv = {d: sum(v for (s, dd), v in pgn[5].items() if dd == d) for d in range(n + 1)}
        ok = conv == bt
        emit("%-6d %-12s %-10d %-30s %s   converge:%s"
             % (n, label, L, str(tots), str(last), "PASS" if ok else "FAIL"))
    emit("")
    emit("Reading: the last firing page index tracks the flag length minus one in")
    emit("  every row measured. No modular pattern in r appears: r is not reduced")
    emit("  mod anything here, it is simply bounded by how many stages exist.")
    emit("")

    # ---------------------------------------------------- experiment 3
    emit("=" * 76)
    emit("EXPERIMENT 3 -- two filtrations at once on the 3-cube")
    emit("=" * 76)
    cb = Cube(3)
    Na = make_N(cb, rot_xy)
    Nb = make_N(cb, antipodal)
    Fa = filtration(cb, Na, 5)
    Fb2 = filtration(cb, Nb, 5)
    emit("bigraded dims  dim( F_rot^a cap F_antipodal^b )  in each degree")
    for d in range(4):
        emit("  degree %d   (rows a = 0..4, cols b = 0..2)" % d)
        for a in range(5):
            row = []
            for b in range(3):
                A, B = Fa[(a, d)], Fb2[(b, d)]
                # dim(A cap B) = dim A + dim B - dim(A+B)
                row.append(len(A) + len(B) - len(ssum(A, B)))
            emit("    a=%d : %s" % (a, "  ".join("%3d" % x for x in row)))
    emit("")
    emit("  The two filtrations are compatible (both are subcomplex filtrations, and")
    emit("  the two group elements commute here: rot_xy and antipodal commute).")
    emit("  NOT COMPUTED: the double-complex spectral sequence of the pair. Only the")
    emit("  intersection dimensions above are measured.")
    emit("")

    # ---------------------------------------------------- experiment 4
    emit("=" * 76)
    emit("EXPERIMENT 4 -- what terminates the sequence, stated exactly")
    emit("=" * 76)
    cb = Cube(3)
    Nn = make_N(cb, rot_xy)
    emit("On C_2 of the 3-cube, N = g - id:")
    vs = [1 << i for i in range(cb.dim(2))]
    powers = []
    cur = vs
    for j in range(6):
        powers.append(len(span(cur)))
        cur = [Nn(2, x) for x in cur]
    emit("  rank N^j for j=0..5 : %s" % powers)
    k = next(j for j in range(len(powers)) if powers[j] == 0)
    emit("  nilpotency index k = %d" % k)
    emit("")
    emit("  N != 0 and N^%d != 0, yet N * N^%d = N^%d = 0." % (k - 1, k - 1, k))
    emit("  => N is literally a zero divisor in the matrix ring over F2.")
    emit("  The sequence terminates because a zero divisor exists, and the specific")
    emit("  zero divisor is N itself.")
    emit("")
    emit("  SCOPE WARNING -- this is NOT the framework's registered zero divisor.")
    emit("  The framework's table (S0-series, 'two kinds of nonempty zero') has two")
    emit("  rows: additive inverse (present from the start, any group) and the 16D")
    emit("  sedenion zero divisor (appears only after alternativity breaks, i.e.")
    emit("  after division is lost). That table carries an explicit scope line:")
    emit("  the counter is defined on the Cayley-Dickson doubling tower, dimensions")
    emit("  2^n; dimensions off the tower are out of its jurisdiction.")
    emit("  A nilpotent matrix is off that tower. It is a THIRD mechanism:")
    emit("    - not a group axiom consequence (unlike additive inverse)")
    emit("    - not a loss of division (unlike 16D)")
    emit("    - it is present in any matrix ring of size >= 2 and needs no loss")
    emit("  Whether the framework's table should gain a third row is a judgement")
    emit("  call, not a measurement, and is not made here.")
    emit("")

    text = "\n".join(OUT) + "\n"
    print(text)
    with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as fh:
        fh.write(text)


if __name__ == "__main__":
    main()
