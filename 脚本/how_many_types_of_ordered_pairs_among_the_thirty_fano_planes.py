"""7 点上 30 个带标号 Fano 平面（STS(7)）的 870 个有序对分几型。

问句：谱序列 §5.0.2 写「870 个有序对只有两型」（编号矩阵：无公共块 240 ／ 含 3 的 630），§8.4.2 写「两两公共块数只取
      0／1／3（120／210／105 对）」。两处数的是不是同一件事、型数到底是 2 还是 3。
算什么：枚举全部 30 个 STS(7)；对每个有序对 (A, B) 算公共块数与编号矩阵 M_ij ＝ A 的第 i 条线与 B 的第 j 条线的共用边数；
        固定 A₀，算 Stab(A₀) ≤ S₇ 在其余 29 个上的轨道。
预注册（先写）：
  P1 STS 个数 30 · Stab(A₀) 阶 168
  P2 有序对按公共块数 {0: 240, 1: 420, 3: 210}，别的值不出现
  P3 Stab(A₀) 在其余 29 个上恰三条轨道 8 ／ 14 ／ 7，与公共块数 0 ／ 1 ／ 3 一一对应
  P4 编号矩阵的元素多重集恰三种，与公共块数一一对应；「只含 0/1 且行列和全 3」恰 240
证伪格：P2 出现 0／1／3 之外的公共块数，或 P3 轨道数 ≠ 3，即 FAIL。
对照臂：把 30 个里的一个换成非 STS 的 7 个三元组（两点对被覆盖两次），公共块数分布须改变（读数器对输入敏感）。
辖域：7 点，全枚举（5040 个置换 · 30 个平面 · 870 个有序对），整数精确。
运行：python how_many_types_of_ordered_pairs_among_the_thirty_fano_planes.py
"""
import itertools
import collections
import os

BASE = [(0, 1, 2), (0, 3, 4), (0, 5, 6), (1, 3, 5), (1, 4, 6), (2, 3, 6), (2, 4, 5)]


def image(plane, perm):
    return frozenset(frozenset(perm[x] for x in line) for line in plane)


def is_sts(plane):
    cover = collections.Counter()
    for line in plane:
        for pair in itertools.combinations(sorted(line), 2):
            cover[pair] += 1
    return len(plane) == 7 and len(cover) == 21 and set(cover.values()) == {1}


def numbering_matrix(a, b):
    la, lb = sorted(map(sorted, a)), sorted(map(sorted, b))
    return [[len({frozenset(p) for p in itertools.combinations(x, 2)} & {frozenset(p) for p in itertools.combinations(y, 2)})
             for y in lb] for x in la]


def census(planes):
    dist = collections.Counter()
    for a, b in itertools.permutations(planes, 2):
        dist[len(a & b)] += 1
    return dict(sorted(dist.items()))


def main():
    out = []
    base = frozenset(frozenset(l) for l in BASE)
    assert is_sts(base)
    perms = list(itertools.permutations(range(7)))
    planes = sorted({image(base, p) for p in perms}, key=lambda pl: sorted(map(sorted, pl)))
    stab = [p for p in perms if image(base, p) == base]
    out.append(f"P1 STS 个数 {len(planes)} · Stab(A0) 阶 {len(stab)} : {'PASS' if (len(planes), len(stab)) == (30, 168) else 'FAIL'}")

    dist = census(planes)
    out.append(f"P2 有序对按公共块数 {dist} · 合计 {sum(dist.values())} : {'PASS' if dist == {0: 240, 1: 420, 3: 210} else 'FAIL'}")

    others = [pl for pl in planes if pl != base]
    seen, orbits = set(), []
    for pl in others:
        if pl in seen:
            continue
        orb = {image(pl, g) for g in stab}
        seen |= orb
        orbits.append(orb)
    orb_read = sorted((len(o), sorted({len(base & pl) for pl in o})) for o in orbits)
    out.append(f"P3 Stab(A0) 在其余 29 个上的轨道（大小 , 公共块数）{orb_read} : "
               f"{'PASS' if orb_read == [(7, [3]), (8, [0]), (14, [1])] else 'FAIL'}")

    mat_types = collections.defaultdict(collections.Counter)
    clean = 0
    for a, b in itertools.permutations(planes, 2):
        m = numbering_matrix(a, b)
        entries = tuple(sorted(collections.Counter(x for row in m for x in row).items()))
        mat_types[len(a & b)][entries] += 1
        if set(x for row in m for x in row) <= {0, 1} and all(sum(r) == 3 for r in m) and all(sum(c) == 3 for c in zip(*m)):
            clean += 1
    for k in sorted(mat_types):
        out.append(f"   公共块 {k} : 编号矩阵元素多重集 {dict(mat_types[k])}")
    ok4 = all(len(v) == 1 for v in mat_types.values()) and len({next(iter(v)) for v in mat_types.values()}) == 3 and clean == 240
    out.append(f"P4 元素多重集与公共块数一一对应（三种）· 只含 0/1 且行列和全 3 的有序对 {clean} : {'PASS' if ok4 else 'FAIL'}")

    bad = frozenset(frozenset(l) for l in [(0, 1, 2), (0, 1, 3), (0, 5, 6), (1, 3, 5), (1, 4, 6), (2, 3, 6), (2, 4, 5)])
    ctrl = census([bad] + others)
    out.append(f"对照臂 换入一个非 STS（is_sts = {is_sts(bad)}）后分布 {ctrl} : {'改变 , 读数器有鉴别力' if ctrl != dist else '未变 , 读数器无鉴别力'}")
    out.append("读数 : 870 ＝ 240（0 块）＋ 420（1 块）＋ 210（3 块）; 按「有无公共块」是两类（240 ／ 630）, 按 S₇ 轨道是三型 ; "
               "无序对 120 ／ 210 ／ 105")
    text = "\n".join(out)
    print(text)
    here = os.path.splitext(os.path.abspath(__file__))[0]
    with open(here + "_results.txt", "w", encoding="utf-8", newline="\n") as f:
        f.write(text + "\n")


if __name__ == "__main__":
    main()
