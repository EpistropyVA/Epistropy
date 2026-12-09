"""
does_each_cross_pair_glue_along_one_relation.py

算什么：`W³` 表 ④ 的 E²₁,₁(S) ＝ f(n₊) ＋ f(n₋)（`what_gives_the_cells_seven_four_zero.py` 事后读数，255/255）的机制。
        MV 谱序列（覆盖 {K_b}）第 1 行 E¹_{p,1} ＝ ⊕_{|I|＝p+1} H₁(K_I)。若每个含两种号的 I 有 H₁(K_I) ＝ 0，
        则第 1 行链复形分裂为 C₊ 部分 ⊕ C₋ 部分（删元素保持同号），E²₁,₁ 逐类相加；
        f 只依赖 n，因 G⁺ ≅ A₄ 在 4 份同号拷贝的 k-子集上传递。
        另问：异号对的交是否即 `W³ ⟦锚:跨类七即八面体骨架⟧` 中 I（八面体 1-骨架）的棱，一对一棱。
辖域：典范标号、正规基；面集同 `is_the_class_intersection_a_sphere_with_eight_holes.py`；K_b 取 14 面环面复形的闭包；𝔽₂；全量。
预注册（运行前写）：
  P1 16 个异号对中 4 个对径对交为空；其余 12 对各自的交恰为一条棱（2 点 1 棱 0 面），12 条两两不同，且等于 I 的 12 条棱。
     FAIL 格：任一对交出多于一条棱 · 棱重复 · 棱集 ≠ I 的棱集。
  P2 全部含两种号的子集（|I| ≥ 2，穷举）交复形 H₁ ＝ 0。FAIL 格：任一 H₁ ≠ 0。
不设的闸（复述）：E²₁,₁(S) ＝ E²₁,₁(S∩C₊) ＋ E²₁,₁(S∩C₋) 已由上游 255/255 测过。
"""
import io
import itertools
import contextlib
import runpy

BASE = "D:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/"
OUT = BASE + "does_each_cross_pair_glue_along_one_relation_results.txt"


def main():
    log = []
    g = runpy.run_path(BASE + "is_the_class_intersection_a_sphere_with_eight_holes.py")
    Cx, rank = g["Cx"], g["rank"]
    s = io.open(g["SRC"], encoding="utf-8").read()
    h = {}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(s[:s.index("for k in range(2, 9):")], g["SRC"], "exec"), h)
    FACES_OF, lab = h["FACES_OF"], h["ns"]["lab"]
    AX = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
    Z0 = next(x for x in range(8) if lab[x] == (0, 0, 0))
    ax = {}
    for b in range(8):
        d = h["ns"]["loc_B"](b, Z0)[1:]
        for i, t in enumerate(AX):
            if d == t:
                ax[b] = (i, 1)
            if tuple(-x for x in d) == t:
                ax[b] = (i, -1)
    Kb = {b: Cx(FACES_OF[b]) for b in range(8)}
    plus = [b for b in range(8) if ax[b][1] > 0]
    minus = [b for b in range(8) if ax[b][1] < 0]
    Cp = Cx(set().union(*(FACES_OF[b] for b in plus)))
    Cm = Cx(set().union(*(FACES_OF[b] for b in minus)))
    IE = set(Cp.E) & set(Cm.E)

    def inter(S):
        F = set.intersection(*(set(Kb[b].F) for b in S))
        E = set.intersection(*(set(Kb[b].E) for b in S))
        V = set.intersection(*(set(Kb[b].V) for b in S))
        return F, E, V

    def h1(F, E, V):
        E, V = sorted(E), sorted(V)
        if not E:
            return 0
        ei = {e: i for i, e in enumerate(E)}
        vi = {v: i for i, v in enumerate(V)}
        r1 = rank([(1 << vi[a]) | (1 << vi[c]) for a, c in E])
        r2 = rank([sum(1 << ei[tuple(sorted(e))] for e in itertools.combinations(f, 2)) for f in F])
        return len(E) - r1 - r2

    empty, single, other, edges = 0, 0, [], []
    for a in plus:
        for b in minus:
            F, E, V = inter([a, b])
            anti = ax[a][0] == ax[b][0]
            if anti:
                empty += (not V)
                if V:
                    other.append(("对径非空", a, b, len(V), len(E), len(F)))
            elif len(F) == 0 and len(E) == 1 and len(V) == 2:
                single += 1
                edges.append(next(iter(E)))
            else:
                other.append(("非单棱", a, b, len(V), len(E), len(F)))
    p1 = empty == 4 and single == 12 and not other and len(set(edges)) == 12 and set(edges) == IE
    log.append(f"P1 对径异号对交为空 {empty}/4 · 非对径对交为单棱 {single}/12 · 例外 {other} · 棱两两不同 {len(set(edges)) == 12}"
               f" · 棱集 ＝ I 的 12 棱 {set(edges) == IE} —— {'PASS' if p1 else 'FAIL'}")
    bad, n = [], 0
    for k in range(2, 9):
        for S in itertools.combinations(range(8), k):
            if {ax[b][1] for b in S} != {1, -1}:
                continue
            n += 1
            r = h1(*inter(S))
            if r:
                bad.append((S, r))
    p2 = not bad
    log.append(f"P2 含两种号的子集 {n} 个，交复形 H₁ ≠ 0 者 {len(bad)} —— {'PASS' if p2 else 'FAIL'}")
    log.append(f"总判 : {'PASS' if p1 and p2 else 'FAIL'}")
    print("\n".join(log))
    io.open(OUT, "w", encoding="utf-8").write("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
