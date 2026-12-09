"""
does_the_carry_refuse_a_symmetric_complement.py

算什么：W³ 刚性摆法 T 面集闭链空间 Z（29 维，𝔽₂）上，面集的几何对称群 G（O_h 中保 88 张面者）作用下，
        几个不变子空间有没有 **G-不变的补**（即能否保对称地写成直和），以及「进位」那个向量是什么。
        判法：取适配基 (b_1..b_m | c_1..c_k)，G 的每个元写成块上三角 [[A, X],[0, D]]；不变补存在 ⟺
        线性方程组 X ＝ S·D ＋ A·S 对全部 g ∈ G 有公共解 S（m×k，𝔽₂）。全部元素入方程，高斯消元判相容。
辖域：典范标号、正规基；𝔽₂；G 取几何对称（带符号坐标置换），不含抽象自同构。
对照（定理定死的格，用来核读数器两个方向都会响）：
  K1 循环群在 N 点上传递，子空间 ＝ 全和线 𝟙：N ＝ 3、7 有不变补；N ＝ 4、8 无。
  K2 8 点、C₇ 固定一点（有原点）：𝟙 有不变补。
预注册（运行前写）：
  E1 B ＝ Z₂(C₊)＋Z₂(C₋)（22 维）在 Z 中**无**不变补。FAIL 格：有。
  E2 平面部分 P（17 维，不含穿原点面的闭链）在 Z 中**无**不变补（`W³ §1.6`「⊕ 的补空间不典范」的可测形式）。FAIL 格：有。
  E3 8 条胞平面闭链张成的 8 维置换模里，全和线**无**不变补（等价于 G 在 8 条上传递）。FAIL 格：有。
  E4 同号类内（稳定子 H）：4 个环面张成里全和线**无**不变补。FAIL 格：有。
  E5 进位的身份：多数号为 ＋ 的 4 条胞闭链之和 ＋ 八面体 O ＝ 某一个四面体球面（4 张大面）；
     于是 8 条全和 ＝ 两个四面体球面之和（星形八面体表面）。FAIL 格：不等，照报实际支集面型。
证伪臂：K1／K2 任一格与定理不符 ⟹ 读数器坏，E1–E4 全部作废。
"""
import io
import itertools
import runpy
import contextlib
from collections import Counter
from functools import reduce

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽"
OUT = BASE + "/does_the_carry_refuse_a_symmetric_complement_results.txt"
_LOG = []


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


class Coord:
    def __init__(self, bas):
        self.piv = {}
        for i, v in enumerate(bas):
            w, t = v, 1 << i
            while w:
                h = w.bit_length() - 1
                if h in self.piv:
                    pw, pt = self.piv[h]
                    w ^= pw
                    t ^= pt
                else:
                    self.piv[h] = (w, t)
                    break
            assert w, "基线性相关"

    def __call__(self, v):
        t, w = 0, v
        while w:
            h = w.bit_length() - 1
            if h not in self.piv:
                return None
            pw, pt = self.piv[h]
            w ^= pw
            t ^= pt
        return t


def indep(vs):
    basis, out = {}, []
    for v in vs:
        w = v
        while w:
            h = w.bit_length() - 1
            if h in basis:
                w ^= basis[h]
            else:
                basis[h] = w
                out.append(v)
                break
    return out


def has_complement(bas, m, acts):
    """bas 前 m 个张成子空间；acts ＝ 作用（向量 → 向量）的列表。返回是否存在对全部 acts 不变的补。"""
    n = len(bas)
    k = n - m
    C = Coord(bas)
    low = (1 << m) - 1
    piv = {}
    for act in acts:
        cols = [C(act(v)) for v in bas]
        assert all(c is not None for c in cols), "作用不保持总空间"
        assert all(cols[j] >> m == 0 for j in range(m)), "子空间不是不变的"
        A = cols[:m]
        X = [cols[m + l] & low for l in range(k)]
        D = [cols[m + l] >> m for l in range(k)]
        for j in range(k):
            for i in range(m):
                mask = 0
                for l in range(k):
                    if (D[j] >> l) & 1:
                        mask ^= 1 << (i * k + l)
                for ip in range(m):
                    if (A[ip] >> i) & 1:
                        mask ^= 1 << (ip * k + j)
                rhs = (X[j] >> i) & 1
                while mask:
                    h = mask.bit_length() - 1
                    if h in piv:
                        pm, pr = piv[h]
                        mask ^= pm
                        rhs ^= pr
                    else:
                        piv[h] = (mask, rhs)
                        break
                if not mask and rhs:
                    return False
    return True


log("== 对照 K ==")
ok_k = True
for N, want in ((3, True), (4, False), (7, True), (8, False)):
    shift = lambda v, N=N: ((v << 1) | (v >> (N - 1))) & ((1 << N) - 1)
    ones = (1 << N) - 1
    got = has_complement([ones] + [1 << i for i in range(1, N)], 1, [shift])
    ok_k &= got == want
    log(f"  K1 循环群 N＝{N}：𝟙 有不变补 {got}（定理：{want}）{'PASS' if got == want else 'FAIL'}")


def c7_fix0(v):
    out = v & 1
    for i in range(1, 8):
        if (v >> i) & 1:
            out |= 1 << (1 + (i % 7))
    return out


got = has_complement([255] + [1 << i for i in range(1, 8)], 1, [c7_fix0])
ok_k &= got is True
log(f"  K2 8 点、C₇ 固定一点：𝟙 有不变补 {got}（定理：True）{'PASS' if got else 'FAIL'}")
log(f"读数器两个方向都响 : {'PASS' if ok_k else 'FAIL ⟹ 以下作废'}")

with contextlib.redirect_stdout(io.StringIO()):
    g = runpy.run_path(BASE + "/how_do_the_two_splittings_of_29_cross.py")
ALL, gi, zall, zp, zm = g["ALL"], g["gi"], g["zall"], g["zp"], g["zm"]
cell_plane, maj, O, HSMASK = g["cell_plane"], g["maj"], g["O"], g["HSMASK"]
plus, minus, zvecs, rank_bitmask, plane_basis, ftype = g["plus"], g["minus"], g["zvecs"], g["rank_bitmask"], g["plane_basis"], g["ftype"]
faceset = set(ALL)

G = []
for perm in itertools.permutations(range(3)):
    for signs in itertools.product((1, -1), repeat=3):
        mv = lambda p, perm=perm, signs=signs: tuple(signs[i] * p[perm[i]] for i in range(3))
        img = [frozenset(mv(p) for p in f) for f in ALL]
        if set(img) == faceset:
            G.append([gi[f] for f in img])


def make_act(fp):
    def act(v):
        out, i = 0, 0
        while v:
            if v & 1:
                out |= 1 << fp[i]
            v >>= 1
            i += 1
        return out
    return act


ACTS = [make_act(fp) for fp in G]
log(f"\n== 对称群 ==\n  保 88 张面的带符号坐标置换 {len(G)} 个（`W³` 记 24）")

Zb = indep(zall)
Bb = indep(zp + zm)
Pb = indep(plane_basis(zall))
assert len(Zb) == 29 and len(Bb) == 22 and len(Pb) == 17


def adapted(sub, total):
    return sub + [v for v in indep(sub + total)[len(sub):]]


e1 = has_complement(adapted(Bb, Zb), 22, ACTS)
log(f"\nE1 两类之和 B（22）在 Z（29）中有不变补 : {e1} —— 预注册「无」{'PASS' if not e1 else 'FAIL'}")
e2 = has_complement(adapted(Pb, Zb), 17, ACTS)
log(f"E2 平面部分 P（17）在 Z 中有不变补 : {e2} —— 预注册「无」{'PASS' if not e2 else 'FAIL'}")

s8 = reduce(lambda a, b: a ^ b, cell_plane)
perm_ok = all(sorted(act(v) for v in cell_plane) == sorted(cell_plane) for act in ACTS)
orbit = {cell_plane[0]}
frontier = [cell_plane[0]]
while frontier:
    nxt = []
    for v in frontier:
        for act in ACTS:
            w = act(v)
            if w not in orbit:
                orbit.add(w)
                nxt.append(w)
    frontier = nxt
e3 = has_complement([s8] + cell_plane[1:], 1, ACTS) if perm_ok else None
log(f"E3 G 置换 8 条胞闭链 {perm_ok} · 第一条的轨道长 {len(orbit)} · 全和线有不变补 : {e3} —— 预注册「无」{'PASS' if e3 is False else 'FAIL'}")

tori_p = [zvecs([b])[0] for b in plus]
H = [act for act in ACTS if sorted(act(t) for t in tori_p) == sorted(tori_p)]
st = reduce(lambda a, b: a ^ b, tori_p)
e4 = has_complement([st] + tori_p[1:], 1, H)
log(f"E4 类稳定子 H 阶 {len(H)} · 4 个环面张成里全和线有不变补 : {e4} —— 预注册「无」{'PASS' if not e4 else 'FAIL'}")

log("\n== E5 进位的身份 ==")
big = [f for f in ALL if all(all(p) for p in f)]
sph = {}
for f in big:
    sgn = {p[0] * p[1] * p[2] for p in f}
    if len(sgn) == 1:
        s = sgn.pop()
        sph[s] = sph.get(s, 0) | (1 << gi[f])
Sp, Sm = sph[1], sph[-1]
log(f"  四面体球面：各 {bin(Sp).count('1')}、{bin(Sm).count('1')} 张大面 · 是闭链 {rank_bitmask(Zb + [Sp]) == 29 and rank_bitmask(Zb + [Sm]) == 29}")
sp4 = reduce(lambda a, b: a ^ b, [cell_plane[i] for i in range(8) if maj[i] > 0])
sm4 = reduce(lambda a, b: a ^ b, [cell_plane[i] for i in range(8) if maj[i] < 0])


def hist(v):
    return dict(sorted(Counter(ftype(ALL[i]) for i in range(len(ALL)) if (v >> i) & 1).items()))


e5a = (sp4 ^ O) in (Sp, Sm) and (sm4 ^ O) in (Sp, Sm) and (sp4 ^ O) != (sm4 ^ O)
e5b = s8 == Sp ^ Sm
log(f"  Σ₊4 ＋ O 是四面体球面 {(sp4 ^ O) in (Sp, Sm)} · Σ₋4 ＋ O 是四面体球面 {(sm4 ^ O) in (Sp, Sm)} · 两者不同 {(sp4 ^ O) != (sm4 ^ O)}")
log(f"  8 条全和 ＝ 两球面之和 : {e5b}")
log(f"E5 : {'PASS' if e5a and e5b else 'FAIL'}")
log(f"  实际支集面型 (角点数, 轴点数, 族)：Σ₊4＋O {hist(sp4 ^ O)}")
log(f"                                   8 条全和 {hist(s8)}")
tm = reduce(lambda a, b: a ^ b, [zvecs([b])[0] for b in minus])
names = {"S₊": Sp, "S₋": Sm, "Σ环面₊": st, "Σ环面₋": tm, "O": O}
found = []
for r in range(0, 6):
    for combo in itertools.combinations(names, r):
        if reduce(lambda a, b: a ^ b, [names[c] for c in combo], 0) == s8:
            found.append(combo)
log(f"  8 条全和在 {{S₊, S₋, Σ环面₊, Σ环面₋, O}} 中的写法：{found if found else '无'}")


def inv_dim(basis):
    rows = []
    for v in basis:
        big_v = 0
        for a_i, act in enumerate(ACTS):
            big_v |= (act(v) ^ v) << (a_i * len(ALL))
        rows.append(big_v)
    return len(basis) - rank_bitmask(rows)


log(f"  G-不变向量的维数：Z 中 {inv_dim(Zb)} · B 中 {inv_dim(Bb)} · 8 条全和不变 {all(act(s8) == s8 for act in ACTS)}")
io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")
