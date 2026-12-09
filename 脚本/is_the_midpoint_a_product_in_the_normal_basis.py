"""
is_the_midpoint_a_product_in_the_normal_basis.py

算什么：𝔽₈ 正规基 {β, β², β⁴}（`W³ §1.6` 辖域：唯一与卦限几何相容的标号）下，
        「中点标号」＝ 两个基之和（汉明重 2）。逐对比较 两基之和 与 两基之积，
        并列出每个元素的平方、每对基的积在正规基坐标下的汉明重。
辖域：两种模 x³+x+1 · x³+x²+1 各算一遍；精确 GF(2) 算术（位运算）。
预注册（运行前写）：
  M1 两基之积 β^(2^i)·β^(2^j) 恒等于第三个基与某元素之和？——不预判，只报。
  M2 若「中点 ＝ 积」成立，应对全部 3 对、两种模都成立（结构性）；否则判为不成立。
证伪臂：换多项式基 {1, x, x²}，同一比较应不再给出「积 ＝ 某两基之和」的整齐对应。
"""
import io

OUT = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/is_the_midpoint_a_product_in_the_normal_basis_results.txt"
_LOG = []


def log(m=""):
    print(m, flush=True)
    _LOG.append(str(m))


def mul(a, b, mod):
    r = 0
    while b:
        if b & 1:
            r ^= a
        b >>= 1
        a <<= 1
        if a & 8:
            a ^= mod
    return r


def coords(v, basis):
    """v 在 basis 下的 GF(2) 坐标（穷举 8 种组合）。"""
    for m in range(8):
        s = 0
        for k in range(3):
            if (m >> k) & 1:
                s ^= basis[k]
        if s == v:
            return tuple((m >> k) & 1 for k in range(3))
    raise ValueError


def run(mod, name):
    sq = lambda a: mul(a, a, mod)
    normals = [b for b in range(1, 8) if len({b, sq(b), sq(sq(b))}) == 3 and (b ^ sq(b) ^ sq(sq(b))) != 0
               and len({coords_or_none(x) for x in []}) == 0]
    # 正规元：{b, b², b⁴} 线性无关
    def indep(bs):
        span = {0}
        for b in bs:
            span |= {x ^ b for x in span}
        return len(span) == 8
    normals = [b for b in range(1, 8) if indep([b, sq(b), sq(sq(b))])]
    log(f"\n== 模 {name}：正规元 {normals} ==")
    beta = normals[0]
    N = [beta, sq(beta), sq(sq(beta))]
    rows = []
    for i in range(3):
        for j in range(i + 1, 3):
            s = N[i] ^ N[j]
            p = mul(N[i], N[j], mod)
            cs, cp = coords(s, N), coords(p, N)
            rows.append((i, j, cs, cp, s == p))
            log(f"  基{i}+基{j} 坐标 {cs} · 基{i}·基{j} 坐标 {cp} · 相等 {s == p}")
    for i in range(3):
        log(f"  基{i}² 坐标 {coords(mul(N[i], N[i], mod), N)}")
    tr = N[0] ^ N[1] ^ N[2]
    log(f"  三基之和（迹）坐标 {coords(tr, N)} · 值 {tr}")
    return rows, N


def poly_check(mod, name):
    P = [1, 2, 4]
    hits = 0
    for i in range(3):
        for j in range(i + 1, 3):
            p = mul(P[i], P[j], mod)
            if p in {P[a] ^ P[b] for a in range(3) for b in range(a + 1, 3)}:
                hits += 1
    log(f"  证伪臂（多项式基，模 {name}）：两基之积落在某两基之和上 {hits}/3")
    return hits


ok = True
for mod, name in ((0b1011, "x³+x+1"), (0b1101, "x³+x²+1")):
    rows, N = run(mod, name)
    ok &= all(r[4] for r in rows)
    poly_check(mod, name)
log(f"\nM2 「两基之积 ＝ 同两基之和（中点标号）」对全部 3 对、两种模成立：{'是' if ok else '否'}")
io.open(OUT, "w", encoding="utf-8").write("\n".join(_LOG) + "\n")
