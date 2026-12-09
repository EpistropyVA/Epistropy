# -*- coding: utf-8 -*-
"""
Does d_2 fire for order-4 elements of GL(3,2) on one Fano plane?

What is computed
----------------
S0-string §1b.26 (⟦锚:幂零旗 | 余数三读 | d3承重第二载体⟧) defines the
nilpotent-flag spectral sequence: g acts on an F_2 chain complex, N := g - id,
F^s := im N^s (decreasing filtration by subcomplexes), and

    Z_r^{s,n} = { x in F^s cap C_n : d x in F^{s+r} }
    E_r^{s,n} = Z_r^{s,n} / ( Z_{r-1}^{s+1,n} + d Z_{r-1}^{s-r+1,n+1} ),
    d_r : E_r^{s,n} -> E_r^{s+r,n-1}.

The "handshake ledger" of the same file records, unrun, that the 42 elements
of order 4 give nilpotency index 4 on the single Fano carrier and hence
max r = min(3,2) = 2, "d_2 has a source". This script runs it.

Carrier (copied verbatim from what_the_handshake_pays_for_H2.py, object A):
    "A  single Fano   full 1-skeleton K_7 plus the 7 Fano lines as faces"
i.e. the simplicial complex on the 7 nonzero vectors of F_2^3, with all 21
edges and the 7 Fano lines {a,b,c : a^b^c = 0} as 2-simplices. Cells [7,21,7],
F_2 Betti [1,8,0]. GL(3,2) acts by permuting vertices; N acts on the chain
groups (permutation modules), NOT on F_2^3.

Scope
-----
* F_2 coefficients; this one carrier; the filtration F^s = im N^s only.
* Elements of order 2 and 4 of GL(3,2) (all 21 + 42, not a sample).
* Not covered: LHS / Cartan-Leray spectral sequences, the handshake complex,
  any reading of what the page table means for the framework.

Gates
-----
G0  hand cell: single 3x3 Jordan block on F_2^3, residues rem_j computed by
    hand (written below as constants) must equal the code's residues.
G1  convergence: sum_s dim E_inf^{s,n} == dim H_n (Betti computed separately
    by ranks of the boundary). FAIL is printed, not explained away.
G2  bookkeeping: dim E_{r+1}^{s,n} == dim E_r^{s,n} - rank_out(s,n)
    - rank_out(s-r,n+1), with rank_out computed from Z_{r+1} independently.
G3  second implementation: persistence bars of flag_length_versus_page_depth.py
    (its analyse() is loaded from that file's source, unmodified); the set of
    pages with a nonzero d_r (bar lengths >= 1) must match the Z_r pages.
G4  guard + falsification arm: the machine refuses an N that is not nilpotent
    or does not commute with d. A random non-nilpotent N is fed; the guard
    must refuse. The unguarded formula is then also run on it and whatever
    comes out is printed.
G5  conjugacy: classes of order-4 (and order-2) elements are found by a
    search (conjugating by all 168), not assumed.
"""
import sys
import random
from itertools import combinations
from collections import Counter

sys.stdout.reconfigure(encoding="utf-8")
HERE = __file__.rsplit("/", 1)[0] if "/" in __file__ else "."
HERE = __file__.replace("\\", "/").rsplit("/", 1)[0]
OUT = []


def say(s=""):
    OUT.append(str(s))
    print(s)


# ---------------------------------------------------------------- F_2 algebra
def reduce_vec(v, basis):
    for b in basis:
        hb = b.bit_length() - 1
        if (v >> hb) & 1:
            v ^= b
    return v


def span(vs):
    basis = []
    for v in vs:
        c = reduce_vec(v, basis)
        if c:
            basis.append(c)
            basis.sort(reverse=True)
    return basis


def ssum(a, b):
    return span(list(a) + list(b))


def preimage_in(vectors, f, target):
    """span of { x in span(vectors) : f(x) in span(target) }"""
    piv, ker = [], []
    for v in vectors:
        cur = reduce_vec(f(v), target)
        combo = v
        for pv, pc in piv:
            hb = pv.bit_length() - 1
            if (cur >> hb) & 1:
                cur ^= pv
                combo ^= pc
        if cur == 0:
            if combo:
                ker.append(combo)
        else:
            piv.append((cur, combo))
            piv.sort(key=lambda t: -t[0])
    return span(ker)


def apply_cols(cols, v):
    out, i = 0, 0
    while v:
        if v & 1:
            out ^= cols[i]
        v >>= 1
        i += 1
    return out


def compose(a, b):          # (a o b) as columns
    return [apply_cols(a, c) for c in b]


def rank_cols(cols):
    return len(span(cols))


def power_ranks(cols, dim, upto):
    rk, cur = [dim], [1 << i for i in range(dim)]
    for _ in range(upto):
        cur = compose(cols, cur)
        rk.append(rank_cols(cur))
    return rk


def nil_index(cols, dim):
    rk = power_ranks(cols, dim, dim + 1)
    for k, r in enumerate(rk):
        if r == 0:
            return k, rk
    return None, rk


def jordan(rk):
    ge = [rk[i - 1] - rk[i] for i in range(1, len(rk))]   # blocks of size >= i
    blocks = []
    for i in range(len(ge)):
        cnt = ge[i] - (ge[i + 1] if i + 1 < len(ge) else 0)
        blocks += [i + 1] * cnt
    return tuple(sorted(blocks, reverse=True))


def residues(rk, k, dim):
    """rem_j = dim ker N^(k-j) - dim im N^j, j = 0..k"""
    return [(dim - rk[k - j]) - rk[j] for j in range(k + 1)]


# ---------------------------------------------------------------- carrier
V7 = list(range(1, 8))
FANO = [t for t in combinations(V7, 3) if t[0] ^ t[1] ^ t[2] == 0]
EDGES = list(combinations(V7, 2))
CELLS = {0: [(v,) for v in V7], 1: EDGES, 2: FANO}
IDX = {n: {c: i for i, c in enumerate(CELLS[n])} for n in CELLS}
DIM = {n: len(CELLS[n]) for n in CELLS}
DEGS = [0, 1, 2]


def bnd_cols(n):
    cols = []
    for c in CELLS[n]:
        m = 0
        for i in range(len(c)):
            m ^= 1 << IDX[n - 1][c[:i] + c[i + 1:]]
        cols.append(m)
    return cols


BND = {n: bnd_cols(n) for n in (1, 2)}


def d(n, v):
    return 0 if n == 0 else apply_cols(BND[n], v)


def betti():
    r = {n: rank_cols(BND[n]) for n in (1, 2)}
    r[0] = 0
    r[3] = 0
    return {n: DIM[n] - r[n] - r[n + 1] for n in DEGS}


# ---------------------------------------------------------------- GL(3,2)
def gl32():
    out = []
    for a in V7:
        for b in V7:
            for c in V7:
                if len({a, b, c, a ^ b, a ^ c, b ^ c, a ^ b ^ c} - {0}) == 7:
                    out.append((a, b, c))     # images of e1, e2, e4
    return out


def act(g, v):
    a, b, c = g
    return (a if v & 1 else 0) ^ (b if v & 2 else 0) ^ (c if v & 4 else 0)


def mul(g, h):              # g o h
    return tuple(act(g, x) for x in h)


def inv(g):
    for h in G:
        if mul(g, h) == (1, 2, 4):
            return h


def order(g):
    k, x = 1, g
    while x != (1, 2, 4):
        x = mul(g, x)
        k += 1
    return k


def perm_cols(g, n):
    return [1 << IDX[n][tuple(sorted(act(g, v) for v in c))] for c in CELLS[n]]


def N_cols(g, n):
    return [p ^ (1 << i) for i, p in enumerate(perm_cols(g, n))]


def N_on_F23(g):            # columns over basis e1,e2,e4 as bitmask 1,2,4
    return [act(g, 1) ^ 1, act(g, 2) ^ 2, act(g, 4) ^ 4]


G = gl32()


# ---------------------------------------------------------------- the machine
class Refused(Exception):
    pass


def spectral(Ncols, guard=True, rmax=6):
    """Ncols: {n: columns of N on C_n}. Returns dict with pages etc."""
    if guard:
        for n in DEGS:
            k, _ = nil_index(Ncols[n], DIM[n])
            if k is None:
                raise Refused("N not nilpotent on C_%d -> no flag, no filtration" % n)
        for n in (1, 2):
            for i in range(DIM[n]):
                v = 1 << i
                if d(n, apply_cols(Ncols[n], v)) != apply_cols(Ncols[n - 1], d(n, v)):
                    raise Refused("N does not commute with d on C_%d -> F^s not subcomplexes" % n)
    K = max(DIM.values()) + 2
    F = {}
    for n in DEGS:
        cur = [1 << i for i in range(DIM[n])]
        for s in range(K + 1):
            F[(s, n)] = span(cur)
            cur = [apply_cols(Ncols[n], x) for x in cur]
    flag_len = max(max([s for s in range(K + 1) if F[(s, n)]] + [-1]) + 1 for n in DEGS)

    def Fb(s, n):
        if n not in DIM:
            return []
        return F[(min(max(s, 0), K), n)]

    memo = {}

    def Z(r, s, n):
        key = (r, s, n)
        if key in memo:
            return memo[key]
        base = Fb(s, n)
        if not base:
            res = []
        elif r < 0 or n == 0:
            res = base
        else:
            res = preimage_in(base, lambda x: d(n, x), Fb(s + r, n - 1))
        memo[key] = res
        return res

    def den(r, s, n):
        a = Z(r - 1, s + 1, n)
        b = [d(n + 1, x) for x in Z(r - 1, s - r + 1, n + 1)] if n + 1 in DIM else []
        return ssum(a, span(b))

    S = range(-2, flag_len + 1)
    pages, rank_out = {}, {}
    for r in range(0, rmax + 1):
        for s in S:
            for n in DEGS:
                D = den(r, s, n)
                pages[(r, s, n)] = len(ssum(Z(r, s, n), D)) - len(D)
                rank_out[(r, s, n)] = len(ssum(Z(r, s, n), D)) - len(ssum(Z(r + 1, s, n), D))
    return dict(pages=pages, rank_out=rank_out, flag_len=flag_len, S=S, rmax=rmax, F=F)


def page_totals(res):
    return [sum(v for (r, s, n), v in res["pages"].items() if r == rr)
            for rr in range(res["rmax"] + 1)]


def gate_G2(res):
    ok = True
    for r in range(res["rmax"]):
        for s in res["S"]:
            for n in DEGS:
                lhs = res["pages"][(r + 1, s, n)]
                rhs = (res["pages"][(r, s, n)] - res["rank_out"][(r, s, n)]
                       - res["rank_out"].get((r, s - r, n + 1), 0))
                ok &= (lhs == rhs)
    return ok


def ranks_by_r(res):
    return [sum(v for (r, s, n), v in res["rank_out"].items() if r == rr)
            for rr in range(res["rmax"] + 1)]


def einf_ok(res, B):
    return all(sum(res["pages"][(res["rmax"], s, n)] for s in res["S"]) == B[n]
               for n in DEGS)


# ---------------------------------------------------------------- G3 second implementation
src = open(HERE + "/flag_length_versus_page_depth.py", encoding="utf-8").read()
src = src.split("# ---------- cycle graphs")[0]
ns = {"__name__": "borrowed"}
exec(compile(src.replace("sys.stdout.reconfigure(encoding='utf-8')", ""),
             "flag_length_versus_page_depth.py", "exec"), ns)
analyse = ns["analyse"]
BND_SET = {c: set() for c in CELLS[0]}
for n in (1, 2):
    for c in CELLS[n]:
        BND_SET[c] = {c[:i] + c[i + 1:] for i in range(len(c))}


def bars_pages(g):
    def perm(c):
        return tuple(sorted(act(g, v) for v in c))
    fl, mr, lens = analyse("fano", CELLS, BND_SET, perm)
    return fl, mr, lens


# ================================================================ run
B = betti()
say("=" * 76)
say("DOES d_2 FIRE FOR ORDER-4 ELEMENTS ON ONE FANO PLANE")
say("=" * 76)
say("carrier: single Fano = K_7 + 7 Fano lines as 2-simplices (object A of")
say("         what_the_handshake_pays_for_H2.py)")
say("cells by degree %s   F_2 Betti %s   degree span 2" % ([DIM[n] for n in DEGS], [B[n] for n in DEGS]))
say("filtration convention: F^s = im N^s (as §1b.26 / cube_spectral_sequence.py)")
say("|GL(3,2)| = %d   order distribution %s" % (len(G), dict(sorted(Counter(order(g) for g in G).items()))))
say()

# ---- G0 hand cell
say("-" * 76)
say("G0  hand cell: single 3x3 Jordan block on F_2^3")
say("-" * 76)
say("  hand: N^3 = 0, N^2 != 0 => k = 3, rank N^j = 3,2,1,0")
say("        rem_0 = dim ker N^3 - dim im N^0 = 3 - 3 = 0")
say("        rem_1 = dim ker N^2 - dim im N^1 = 2 - 2 = 0")
say("        rem_2 = dim ker N^1 - dim im N^2 = 1 - 1 = 0")
say("        rem_3 = dim ker N^0 - dim im N^3 = 0 - 0 = 0")
HAND = [0, 0, 0, 0]
J3 = [0, 1, 2]                      # N e1 = 0, N e2 = e1, N e3 = e2
k3, rk3 = nil_index(J3, 3)
code = residues(rk3, k3, 3)
say("  code: k = %d, ranks %s, rem %s  -> G0 %s" % (k3, rk3[:k3 + 1], code, "PASS" if code == HAND else "FAIL"))
say()
say("  why F_2^3 cannot carry index 4: on a 3-dim space N^3 = 0 always")
say("  (nilpotent index <= dim). g of order 4 => (g-1)^4 = g^4 - 1 = 0 but")
say("  (g-1)^2 = g^2 - 1 != 0, so the index on F_2^3 is 3 (block sizes <= 2")
say("  would give (g-1)^2 = 0, order <= 2). Measured below for all 42.")
say()

# ---- classify
O2 = [g for g in G if order(g) == 2]
O4 = [g for g in G if order(g) == 4]


def classes(S):
    left, out = set(S), []
    while left:
        g = min(left)
        cl = {mul(mul(h, g), inv(h)) for h in G}
        out.append(sorted(cl))
        left -= cl
    return out


C2, C4 = classes(O2), classes(O4)
say("-" * 76)
say("G5  conjugacy (search over all 168 conjugators)")
say("-" * 76)
say("  order 2: %d elements, %d class(es), sizes %s" % (len(O2), len(C2), [len(c) for c in C2]))
say("  order 4: %d elements, %d class(es), sizes %s" % (len(O4), len(C4), [len(c) for c in C4]))
say()


def profile(g):
    row = {}
    kF, rkF = nil_index(N_on_F23(g), 3)
    row["F23"] = (kF, jordan(rkF[:kF + 1]), residues(rkF, kF, 3))
    for n in DEGS:
        k, rk = nil_index(N_cols(g, n), DIM[n])
        row[n] = (k, jordan(rk[:k + 1]), residues(rk, k, DIM[n]))
    res = spectral({n: N_cols(g, n) for n in DEGS})
    row["flag_len"] = res["flag_len"]
    row["totals"] = tuple(page_totals(res))
    row["ranks"] = tuple(ranks_by_r(res))
    row["G1"] = einf_ok(res, B)
    row["G2"] = gate_G2(res)
    fl, mr, lens = bars_pages(g)
    fired = tuple(r for r, x in enumerate(row["ranks"]) if x and r >= 1)
    row["G3"] = (fl == res["flag_len"] and tuple(lens) == fired)
    row["bars"] = (fl, mr, tuple(lens))
    row["maxr"] = max([r for r, x in enumerate(row["ranks"]) if x] + [0])
    row["G6"] = gate_G6(res)
    return row, res


def gate_G6(res):
    """E_1^{s,n} recomputed as H_n(F^s/F^{s+1}) from ranks of the graded d."""
    F, fl = res["F"], res["flag_len"]

    def rk_gr(s, n):          # rank of gr_n -> gr_{n-1}
        if n == 0 or n not in DIM:
            return 0
        img = span([d(n, x) for x in F[(s, n)]])
        return len(ssum(img, F[(s + 1, n - 1)])) - len(F[(s + 1, n - 1)])
    ok = True
    for s in range(fl):
        for n in DEGS:
            h = (len(F[(s, n)]) - len(F[(s + 1, n)])) - rk_gr(s, n) - rk_gr(s, n + 1)
            ok &= (h == res["pages"][(1, s, n)])
    return ok


def print_full(g, label):
    row, res = profile(g)
    say("  representative %s  g = (e1,e2,e4) -> %s  order %d" % (label, g, order(g)))
    say("    %-8s %-6s %-18s %s" % ("space", "k", "Jordan type", "rem_j (j=0..k)"))
    kF, jF, rF = row["F23"]
    say("    %-8s %-6d %-18s %s" % ("F_2^3", kF, jF, rF))
    for n in DEGS:
        k, j, rr = row[n]
        say("    %-8s %-6d %-18s %s" % ("C_%d" % n, k, j, rr))
    say("    flag length (max over degrees, F^s != 0) = %d" % row["flag_len"])
    say("    filtration dims dim F^s cap C_n:")
    for s in range(row["flag_len"] + 1):
        say("      s=%d  %s" % (s, [len(res["F"][(s, n)]) for n in DEGS]))
    say("    pages dim E_r^{s,n} (rows s, cols n=0,1,2):")
    for r in range(0, res["rmax"] + 1):
        cells = []
        for s in range(0, row["flag_len"]):
            cells.append("s%d:%s" % (s, [res["pages"][(r, s, n)] for n in DEGS]))
        say("      r=%d  tot %-3d  %s" % (r, row["totals"][r], "  ".join(cells)))
    say("    rank d_r (total):  %s" % ", ".join("d%d=%d" % (r, x) for r, x in enumerate(row["ranks"]) if r < res["rmax"]))
    nz = [(r, s, n, v) for (r, s, n), v in res["rank_out"].items() if v and r >= 1]
    for r, s, n, v in sorted(nz):
        say("      d_%d : E^{%d,%d} -> E^{%d,%d}  rank %d" % (r, s, n, s + r, n - 1, v))
    say("    max r fired = %d   predicted min(flag-1, span) = min(%d, 2) = %d"
        % (row["maxr"], row["flag_len"] - 1, min(row["flag_len"] - 1, 2)))
    say("    G1 convergence E_inf == H: %s   G2 bookkeeping: %s   G3 bars %s: %s"
        % ("PASS" if row["G1"] else "FAIL", "PASS" if row["G2"] else "FAIL",
           row["bars"], "PASS" if row["G3"] else "FAIL"))
    say("    G6 E_1 == H(F^s/F^{s+1}) recomputed from graded ranks: %s"
        % ("PASS" if row["G6"] else "FAIL"))
    say()
    return row


def key(row):
    return (row["F23"], row[0], row[1], row[2], row["flag_len"], row["totals"], row["ranks"],
            row["G1"], row["G2"], row["G3"], row["G6"])


for label, S, CL in (("order 4", O4, C4), ("order 2 (control)", O2, C2)):
    say("-" * 76)
    say("%s: one representative per class, full table" % label.upper())
    say("-" * 76)
    reps = {}
    for i, cl in enumerate(CL):
        reps[i] = key(print_full(cl[0], "%s class %d" % (label, i)))
    say("  all %d elements of %s vs their class representative:" % (len(S), label))
    tally = Counter()
    for i, cl in enumerate(CL):
        for g in cl:
            row, _ = profile(g)
            tally[(i, key(row) == reps[i])] += 1
            tally[("maxr", row["maxr"])] += 1
            tally[("d2", row["ranks"][2])] += 1
    for kx, v in sorted(tally.items(), key=str):
        say("    %s : %d" % (kx, v))
    say()

# ---- G4 falsification arm
say("-" * 76)
say("G4  falsification arm: random non-nilpotent N")
say("-" * 76)
rng = random.Random(20260924)
while True:
    Nr = {n: [rng.getrandbits(DIM[n]) for _ in range(DIM[n])] for n in DEGS}
    if all(nil_index(Nr[n], DIM[n])[0] is None for n in DEGS):
        break
try:
    spectral(Nr, guard=True)
    say("  guarded machine: RAN (guard did not fire)  -> G4 FAIL")
except Refused as e:
    say("  guarded machine: REFUSED (%s)  -> G4 PASS" % e)
res = spectral(Nr, guard=False)
say("  unguarded formula on the same N: flag length %d (F^s never reaches 0 within %d steps: %s)"
    % (res["flag_len"], max(DIM.values()) + 2, res["flag_len"] > max(DIM.values())))
say("    page totals r=0..%d: %s" % (res["rmax"], page_totals(res)))
say("    E_inf == H: %s   bookkeeping: %s"
    % ("PASS" if einf_ok(res, B) else "FAIL", "PASS" if gate_G2(res) else "FAIL"))
say("    => the bare Z_r formula outputs a page table anyway; only the guard")
say("       (nilpotent + commutes with d) stops it.")
say()
fl_c, mr_c, lens_c = analyse("cycle4", {0: [("v", i) for i in range(4)], 1: [("e", i) for i in range(4)]},
                             {**{("v", i): set() for i in range(4)},
                              **{("e", i): {("v", i), ("v", (i + 1) % 4)} for i in range(4)}},
                             lambda c: (c[0], (c[1] + 1) % 4))
say("  positive control of the G3 bar machine (cycle m=4, C_4 rotation, its own")
say("  published row: flag 4, max r 1): flag %d, max r %d  -> %s"
    % (fl_c, mr_c, "PASS" if (fl_c, mr_c) == (4, 1) else "FAIL"))
say()

say("=" * 76)
say("READOUT")
say("=" * 76)
say("  nilpotency index 4 lives on the chain groups C_0, C_1, C_2 (permutation")
say("  modules on 7 points / 21 edges / 7 lines), Jordan (4,2,1) on C_0 and C_2;")
say("  on F_2^3 itself the index is 3 (single 3-block).")
say("  order 4: E_1 = E_inf, total 9 = sum of Betti. Every d_r with r >= 1 is zero;")
say("  max r fired = 0 (only d_0). The ledger's predicted max r = min(3,2) = 2 is")
say("  an upper bound that this carrier does not reach; d_2 = 0.")
say("  order 2: same, max r = 0 (ledger predicted 1).")

with open(HERE + "/does_d2_fire_for_order_four_elements_on_one_fano_results.txt", "w",
          encoding="utf-8") as fh:
    fh.write("\n".join(OUT) + "\n")
