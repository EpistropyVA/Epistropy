"""框架双 Fano ＝ 握手环面 T²：同 7 点上两套 STS(7)，无公共块（`⟦锚:K7环面即双Fano握手⟧`）。能不能再加第三套，使三套两两无公共块？
即：「两个」在 T² 上是不是满的——这条上界不经 8 ＝ 7 ＋ 1。
运行：python can_three_fano_planes_on_seven_points_be_pairwise_block_disjoint.py

预注册：P1 7 点上的标号 Fano 面（STS(7)）30 个 · P2 无公共块的对 120（每个 8 个伙伴）· P3 两两无公共块的最大集合 ＝ 2
C1（证伪臂）去掉「无公共块」条件 ⟹ 最大集合 > 2（应 FAIL）"""
import itertools

pts = range(7)
triples = list(itertools.combinations(pts, 3))
fanos = [frozenset(b) for b in itertools.combinations(triples, 7)
         if all(sum(1 for t in b if a in t and c in t) == 1 for a, c in itertools.combinations(pts, 2))]
n = len(fanos)
disj = [(i, j) for i, j in itertools.combinations(range(n), 2) if not (fanos[i] & fanos[j])]
partners = {i: sum(1 for p in disj if i in p) for i in range(n)}


def max_family(ok):
    best = 1
    for k in (2, 3):
        if any(all(ok(a, b) for a, b in itertools.combinations(c, 2)) for c in itertools.combinations(range(n), k)):
            best = k
    return best


best = max_family(lambda a, b: not (fanos[a] & fanos[b]))
print(f"标号 Fano {n} · 无公共块的对 {len(disj)} · 每个的伙伴数 {sorted(set(partners.values()))} · 两两无公共块最大 {best}")
res = {"P1 STS(7) 30": n == 30, "P2 无公共块 120 对 · 每个 8 伙伴": len(disj) == 120 and set(partners.values()) == {8},
       "P3 两两无公共块至多 2": best == 2,
       "C1 证伪臂：去掉无公共块条件（应 FAIL）": max_family(lambda a, b: True) == 2}
for k, v in res.items():
    print(k, "PASS" if v else "FAIL")
