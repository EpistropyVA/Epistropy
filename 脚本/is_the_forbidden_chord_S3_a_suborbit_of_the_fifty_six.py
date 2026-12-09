# -*- coding: utf-8 -*-
"""
辖域：q=2，F_2^3 的 8 点；AGL(3,2) 全 1344 元穷举；所有计数为穷举非抽样。

问的是什么：⟦锚:禁弦即S3⟧ 的 32 张面（16-cell）与 ⟦锚:八个平移像闭合⟧ 的 56 张
三角面（C(8,3) 全集），在同一个 8 点集上是什么关系。板上原记「映射未造，按住不焊」。

读数（本脚本产出，不下「是不是同一个 W^3 的两影」这一判定）：
  R1  56 在 AGL(3,2)（阶 1344）下传递；32 在全群下不封闭
  R2  令 v = 111（对径配对方向 / 甲板）。Stab(111) 阶 192，指数 1344/192 = 7
  R3  56 在 Stab(111) 下裂成两个轨道，大小 24 + 32
  R4  那个大小 32 的轨道，与禁弦 16-cell 的 32 张面，是不是同一个集合（逐元素）
  R5  大小 24 的那个轨道，是不是恰为「用到被禁弦」的三元组
  R6  7 个方向各给一个 32-面集合，AGL(3,2) 在这 7 个集合上是否传递

预注册（跑之前写死，跑完不改）：
  P1  |Stab_{AGL}(111)| = 192，且 1344 / 192 = 7
  P2  56 在 Stab(111) 下的轨道大小谱 = [24, 32]
  P3  R4 为 True（若为 False，则「32 是 56 的子轨道」这条整个不成立）
  P4  含至少一条禁弦的三元组数 = 4 * 6 = 24（每三元组至多含一条，因两条要 4 个点）
  P5  7 个方向给出 7 个互异的 32-集合，且 AGL(3,2) 在其上传递
证伪臂：把 v 换成一个非零向量以外的东西（v = 000）应使「禁弦」概念退化，
  P1-P5 应当全部失效——若换 v=000 后读数不变，说明闸没在测方向这一位。
"""

from itertools import combinations, product

PTS = list(range(8))  # F_2^3 编码为 0..7 的位向量


def gl32():
    """GL(3,2) 全体：3x3 可逆 F_2 矩阵，按 (M e1, M e2, M e4) 三列编码为作用表。"""
    out = []
    for cols in product(range(8), repeat=3):
        # 线性映射 x -> sum_i x_i * cols[i]
        act = []
        for x in PTS:
            y = 0
            for i in range(3):
                if (x >> i) & 1:
                    y ^= cols[i]
            act.append(y)
        if len(set(act)) == 8:
            out.append(tuple(act))
    return out


def agl32(linear):
    """AGL(3,2) = 平移 x 线性部分。返回 (作用表, 线性部分) 对。"""
    out = []
    for lin in linear:
        for t in PTS:
            out.append((tuple(lin[x] ^ t for x in PTS), lin))
    return out


def orbits(perms, objs):
    """并查集求轨道。objs 为可哈希对象列表，perms 为 8 点上的作用表。"""
    idx = {o: i for i, o in enumerate(objs)}
    par = list(range(len(objs)))

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            par[ra] = rb

    for p in perms:
        for o in objs:
            img = tuple(sorted(p[x] for x in o))
            if img not in idx:
                return None  # 不封闭
            union(idx[o], idx[img])
    buckets = {}
    for o in objs:
        buckets.setdefault(find(idx[o]), []).append(o)
    return sorted(buckets.values(), key=len)


def chord_free_triples(v):
    """禁弦 v：禁掉全部 {x, x^v} 弦，返回不含任何被禁弦的三元组。"""
    if v == 0:
        return [t for t in combinations(PTS, 3)]  # v=000 时 x^v=x，无真弦，退化
    bad = {frozenset((x, x ^ v)) for x in PTS}
    out = []
    for t in combinations(PTS, 3):
        if not any(frozenset(p) in bad for p in combinations(t, 2)):
            out.append(t)
    return out


def run(v, tag, lines):
    lin = gl32()
    full = agl32(lin)
    all56 = list(combinations(PTS, 3))

    lines.append("=" * 70)
    lines.append(f"{tag}  （禁弦方向 v = {v:03b} = {v}）")
    lines.append("=" * 70)

    # R1
    ob_full = orbits([p for p, _ in full], all56)
    lines.append(f"AGL(3,2) 阶（实测）: {len(full)}")
    lines.append(f"R1  56 在全群下轨道大小谱: {[len(o) for o in ob_full]}")

    # R2
    stab = [(p, m) for p, m in full if m[v] == v] if v != 0 else full
    stab_perms = list({p for p, _ in stab})
    lines.append(f"R2  Stab({v:03b}) 阶: {len(stab_perms)}"
                 f" | 指数 1344/{len(stab_perms)} = "
                 f"{1344 // len(stab_perms) if 1344 % len(stab_perms) == 0 else 'N/A'}")
    lines.append(f"    P1 (阶=192 且指数=7): "
                 f"{len(stab_perms) == 192 and 1344 // len(stab_perms) == 7}")

    # R3
    ob_stab = orbits(stab_perms, all56)
    spec = [len(o) for o in ob_stab]
    lines.append(f"R3  56 在 Stab 下轨道大小谱: {spec}")
    lines.append(f"    P2 (谱=[24,32]): {spec == [24, 32]}")

    # R4 / R5
    cf = set(chord_free_triples(v))
    lines.append(f"R5  不含禁弦的三元组数: {len(cf)} | 含禁弦: {56 - len(cf)}")
    lines.append(f"    P4 (含禁弦数=24): {56 - len(cf) == 24}")
    big = set(max(ob_stab, key=len))
    small = set(min(ob_stab, key=len))
    lines.append(f"R4  大轨道 == 不含禁弦集（逐元素）: {big == cf}")
    lines.append(f"    P3: {big == cf}")
    lines.append(f"R5  小轨道 == 含禁弦集（逐元素）: {small == set(all56) - cf}")
    if big != cf:
        lines.append(f"    对称差元素: {sorted(big ^ cf)}")

    # R6
    sets = {}
    for w in range(1, 8):
        sets[w] = frozenset(chord_free_triples(w))
    distinct = len(set(sets.values()))
    lines.append(f"R6  7 个非零方向给出的 32-集合，互异个数: {distinct}")
    # AGL 在这 7 个集合上传递？
    reach = {sets[1]}
    frontier = [sets[1]]
    while frontier:
        cur = frontier.pop()
        for p, _ in full:
            img = frozenset(tuple(sorted(p[x] for x in t)) for t in cur)
            if img not in reach:
                reach.add(img)
                frontier.append(img)
    lines.append(f"    AGL(3,2) 从其中一个出发可达的 32-集合个数: {len(reach)}")
    lines.append(f"    P5 (7 个互异且传递): "
                 f"{distinct == 7 and len(reach) == 7 and reach == set(sets.values())}")
    lines.append("")


def main():
    lines = []
    run(7, "主臂：v = 111（框架的甲板方向）", lines)
    run(1, "对照臂：v = 001（另一个非零方向，应同形）", lines)
    run(0, "证伪臂：v = 000（退化，禁弦概念失效，P1-P5 应当全部塌掉）", lines)
    text = "\n".join(lines)
    print(text)
    with open(__file__.replace(".py", "_results.txt"), "w", encoding="utf-8") as f:
        f.write(text)


if __name__ == "__main__":
    main()
