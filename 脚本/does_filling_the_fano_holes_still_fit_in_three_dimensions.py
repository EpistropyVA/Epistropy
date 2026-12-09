"""两问。

C 臂：杀 H₁ 用 2-胞（Fano 7 面 + 8 张非线三元组，秩 15）。闭成 F₂-acyclic 之后，
      K 还过得了 ind <= 2（放进 R³ 的必要条件）吗？
      全枚举 8 元组，模 GL(3,2) 取轨道，逐轨道算 ind。
      预注册：若全部 ind=3 ⟹「F₂-acyclic 的 Fano 填充放不进 R³」成立；
              若存在 ind=2 ⟹ 该句判死（本臂不给强制）。
      对照：过一点的锥（15 面，K6 的锥）acyclic，而 K6 非平面 ⟹ 必 ind>=3；
            若读 2，w³ 这格是空闸。

D 臂：Conway–Gordon。K₆ 的任何直线嵌入里 10 对不相交三角形的 lk 和为奇。
      K₇ 70 对分两批：(Fano 线, 非线) 28 对 · (非线, 非线) 42 对。
      预注册：28 批恒偶（线的补是四面体，四个面的边界和为 0，lk 线性 ⟹ 和为 0），
              42 批恒奇（70 批 = 7 x 奇）。若 28 批出现奇数 ⟹ 该推导错。
      lk mod 2 = 三角形 B 的边穿过实心三角形 A 的次数 mod 2，整数坐标精确算。
"""
import itertools, random, sys, time
from collections import Counter
import how_many_dimensions_does_keeping_cells_apart_cost as H

LINES = H.fano_lines()
PTS = list(range(1, 8))
NONLINE = [t for t in itertools.combinations(PTS, 3) if t not in LINES]
EDGES = list(itertools.combinations(PTS, 2))
EIDX = {e: i for i, e in enumerate(EDGES)}


def bd(t):
    x = 0
    for e in itertools.combinations(t, 2):
        x ^= 1 << EIDX[e]
    return x


def gl32():
    out = []
    for a, b, c in itertools.product(PTS, repeat=3):
        if c in (a, b, a ^ b) or a == b:
            continue
        m = {}
        for i in PTS:
            v = 0
            if i & 1:
                v ^= a
            if i & 2:
                v ^= b
            if i & 4:
                v ^= c
            m[i] = v
        out.append(m)
    assert len(out) == 168
    return out


def arm_C():
    base = {}

    def reduce(x, pivots):
        while x:
            h = x.bit_length() - 1
            if h in pivots:
                x ^= pivots[h]
            else:
                return x
        return 0

    pivots = {}
    for t in LINES:
        r = reduce(bd(t), pivots)
        assert r
        pivots[r.bit_length() - 1] = r
    sols = []

    def dfs(start, chosen, piv):
        if len(chosen) == 8:
            sols.append(tuple(chosen))
            return
        for i in range(start, len(NONLINE)):
            r = reduce(bd(NONLINE[i]), piv)
            if r == 0:
                continue
            p2 = dict(piv)
            p2[r.bit_length() - 1] = r
            dfs(i + 1, chosen + [i], p2)

    dfs(0, [], pivots)
    print(f"[C] Fano+8 面 F₂ 杀 H₁ 的 8 元组数: {len(sols)}（C(28,8)=3108105）")
    G = gl32()
    tidx = {t: i for i, t in enumerate(NONLINE)}
    perms = []
    for g in G:
        perms.append([tidx[tuple(sorted(g[x] for x in t))] for t in NONLINE])
    seen = set()
    reps = []
    for s in sols:
        if s in seen:
            continue
        orb = {tuple(sorted(p[i] for i in s)) for p in perms}
        seen |= orb
        reps.append((s, len(orb)))
    print(f"[C] GL(3,2) 轨道数: {len(reps)}")
    dist = Counter()
    wdist = Counter()
    ex = {}
    t0 = time.time()
    for s, n in reps:
        F = LINES + [NONLINE[i] for i in s]
        ind, o, c = H.powers_of_w(F)
        dist[ind] += 1
        wdist[ind] += n
        ex.setdefault(ind, F)
    print(f"[C] ind 分布（轨道）{dict(dist)} · （8 元组）{dict(wdist)} · 耗时 {time.time()-t0:.0f}s")
    # 第二道必要条件：嵌入 R³ ⟹ 每个顶点的 link 图嵌入 S²（平面图）。与 ind 无共用算法。
    import networkx as nx
    joint = Counter()
    for s, n in reps:
        F = LINES + [NONLINE[i] for i in s]
        ind, _, _ = H.powers_of_w(F)
        ok = True
        for v in PTS:
            G_ = nx.Graph()
            for t in F:
                if v in t:
                    a, b = [x for x in t if x != v]
                    G_.add_edge(a, b)
            if not nx.check_planarity(G_)[0]:
                ok = False
                break
        joint[(ind, ok)] += n
    print(f"[C] (ind, 全部 link 平面) 的 8 元组分布 {dict(joint)}")
    cone_ok = nx.check_planarity(nx.complete_graph(6))[0]
    print(f"[C] 对照 K6 平面性 {cone_ok}（须 False）")
    for k, F in ex.items():
        print(f"[C] 例 ind={k}: {F[7:]}")
    cone = [(0, a, b) for a, b in itertools.combinations(range(1, 7), 2)]
    ind, o, c = H.powers_of_w(cone)
    print(f"[C] 对照 K6 的锥 15 面 ind={ind} {'PASS' if ind >= 3 else 'FAIL 空闸'}")
    return ex


def det3(a, b, c):
    return (a[0] * (b[1] * c[2] - b[2] * c[1])
            - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0]))


def sub(p, q):
    return (p[0] - q[0], p[1] - q[1], p[2] - q[2])


def orient(a, b, c, d):
    return det3(sub(b, a), sub(c, a), sub(d, a))


def sgn(x):
    return (x > 0) - (x < 0)


class Degenerate(Exception):
    pass


def seg_tri(p, q, a, b, c):
    s1, s2 = orient(a, b, c, p), orient(a, b, c, q)
    if s1 == 0 or s2 == 0:
        raise Degenerate
    if sgn(s1) == sgn(s2):
        return 0
    u, v, w = orient(p, q, a, b), orient(p, q, b, c), orient(p, q, c, a)
    if u == 0 or v == 0 or w == 0:
        raise Degenerate
    return int(sgn(u) == sgn(v) == sgn(w))


def lk2(A, B, P):
    a, b, c = (P[x] for x in A)
    return sum(seg_tri(P[x], P[y], a, b, c)
               for x, y in itertools.combinations(B, 2)) % 2


def arm_D(n=4000, seed=20261031):
    rng = random.Random(seed)
    T = list(itertools.combinations(PTS, 3))
    pairs = [(a, b) for a, b in itertools.combinations(T, 2) if not set(a) & set(b)]
    assert len(pairs) == 70
    cls = {}
    for a, b in pairs:
        cls[(a, b)] = (a in LINES) + (b in LINES)
    assert Counter(cls.values()) == Counter({0: 42, 1: 28})
    res = Counter()
    k6odd = 0
    minlinked = 99
    done = 0
    per_line_nonzero = 0
    while done < n:
        P = {v: tuple(rng.randint(-10 ** 6, 10 ** 6) for _ in range(3)) for v in PTS}
        try:
            vals = {p: lk2(p[0], p[1], P) for p in pairs}
        except Degenerate:
            continue
        s28 = sum(v for p, v in vals.items() if cls[p] == 1) % 2
        s42 = sum(v for p, v in vals.items() if cls[p] == 0) % 2
        res[(s28, s42)] += 1
        ok = True
        for v0 in PTS:
            sub_ = [x for p, x in vals.items() if v0 not in p[0] + p[1]]
            assert len(sub_) == 10
            ok &= sum(sub_) % 2 == 1
        k6odd += ok
        for L in LINES:
            s = sum(x for p, x in vals.items() if L in p) % 2
            per_line_nonzero += s
        minlinked = min(minlinked, sum(vals.values()))
        done += 1
    print(f"[D] {n} 次随机直线嵌入 K₇：(Σ28,Σ42) 分布 {dict(res)}")
    print(f"[D] 七个 K₆ 全奇的次数 {k6odd}/{n} · 单条线与其四面对 lk 和非零的次数 {per_line_nonzero} · 最少相扣对数 {minlinked}")


if __name__ == "__main__":
    if "C" in sys.argv:
        arm_C()
    if "D" in sys.argv:
        arm_D()
