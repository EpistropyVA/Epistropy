"""四棱中转与两张准入表。见过旧计数，单源代表复核，不导入旧计算。

SC 单位步，源为前两正轴端点，四条接收棱按两步连接。按模二及原手、
反手两种七色表查分配。只用原手的 f_v 与 φ 验在位表问题。固定一次
走法后，遍 2^15 个本期输入，比较有限输出代表上的全称判断与沿途观测。
对可判路枚举附加原表单项的全部子集，不枚举自适应决策树。
镜像七色仅用于几何，不替换原手的共同商。
"""
from itertools import product
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from experiment import Experiment

U, V, W = (1, 0, 0), (0, 1, 0), (0, 0, 1)
AXES = (U, V, W)
HANDS = ((1, 2, 4), (1, 4, 2))


def step(p, d, k=1):
    return tuple(x + k * z for x, z in zip(p, d))


def number(y):
    return sum((a % 2) << i for i, a in enumerate(y))


def phase(y, weights=HANDS[0]):
    return sum(a * b for a, b in zip(y, weights)) % 7


def pair(y):
    # 由输出读分支和七色。七色的位号接在八支之后。
    a, b, c = y
    return number((b - 1, c - 1, a - 1)), 8 + phase(y)


def representatives():
    # 反向从每支造 7 个输出 f_v(-tu)，独立于实际圈上的 pair(y)。
    for v in product(range(2), repeat=3):
        a, b, c = v
        for t in range(7):
            y = (1 + 2 * (t + a) - c, 1 + 2 * b - a, 1 + 2 * c - b)
            yield y, (number(v), 8 + phase(y))


def paths(p, q):
    # 从同层单位方脸对角确定源两侧的第三点，再按第一步方向搜索八步圈。
    def adjacent(a):
        return {step(step(a, i), j, -1) for i in AXES for j in AXES if i != j}

    lo, hi = sorted(adjacent(p) & adjacent(q), key=number)
    stops = (p, hi, q, lo, p)

    def walk(i, prefix):
        if i == 4:
            yield prefix
            return
        for d in AXES:
            for k in (-1, 1):
                y = step(stops[i], d, k)
                if sum(abs(a - b) for a, b in zip(y, stops[i+1])) == 1:
                    yield from walk(i + 1, prefix + [stops[i], y])

    yield from walk(0, [])


def sides(path):
    return "".join("U" if sum(y) > sum(path[0]) else "D" for y in path[1::2])


def counts(routes, weights):
    simple = [p for p in routes if len(set(p)) == 8]
    eight = [p for p in simple if len(set(map(number, p))) == 8]

    def seven(p):
        return len({phase(y, weights) for y in p}) == 7

    score = [len(routes), len(simple), len(eight), sum(map(seven, simple)),
             sum(map(seven, routes))]
    return score, [p for p in eight if seven(p)]


def comparisons(bits, pairs):
    return tuple(((bits >> b) ^ (bits >> c)) & 1 for b, c in pairs)


def main():
    with Experiment(__file__, goal="单源实走的双覆盖及两种读权，旧计数非盲",
                    scope="固定中层源 u,v 及其相邻两层，原手整格输出取 56 个代表",
                    method="单位步生成圈，按全域逐对判真值，逐组搜沿途同读异答的输入") as e:
        keys = ["".join(k) for k in product("UD", repeat=4)]
        e.register("REP", "正向输出各对一次，与逆读吻合，单层只占四支")
        e.register("GEO", "计数和唯一中转分配，换手四处翻转", keys=HANDS)
        e.register("RX", "共端选路可行，固定接收棱上平行源要求相反")
        e.register("FULL", "分读可判恰在双齐，逐路搜同读异答", keys=keys)
        e.register("ONLY", "只读相符位可判全域相符", keys=keys, expect=False)
        e.register("ADD", "双齐圈只给相符位时最少添七个原表单项，最小集有 3×2⁶ 个")

        reps = list(representatives())
        pairs = {d for _, d in reps}
        middle = {pair((a, b, 1 - a - b)) for a, b in product(range(14), repeat=2)}
        e.observe("REP", len(reps) == len(pairs) == 56 and all(pair(y) == d for y, d in reps)
                  and len(middle) == 28 and len({b for b, _ in middle}) == 4,
                  evidence={"整格": len(pairs), "中层": len(middle),
                            "中层支号": sorted({b for b, _ in middle})})
        routes = list(paths(U, V))
        for weights, wanted in zip(HANDS, ("UDDU", "DUUD")):
            score, winners = counts(routes, weights)
            win = [sides(p) for p in winners]
            e.observe("GEO", score == [16, 9, 2, 3, 5] and win == [wanted], key=weights,
                      evidence={"全、单、单八、单七、全七": score, "双齐": win,
                                "位置": winners})

        requests = {}
        for common in (U, V):
            for end in (W, (1, 1, -1)):
                path, = counts(list(paths(common, end)), HANDS[0])[1]
                route, = [y for a, y, b in zip(path[::2], path[1::2], path[2::2] + path[:1])
                          if {a, b} == {U, V}]
                requests[str(number(common)) + str(number(end))] = sum(route) > sum(U)
        e.observe("RX", requests == {"14": False, "17": False, "24": True, "27": True},
                  evidence={"接收12的上行要求": requests})

        # 全域真值逐一由正向代表计算，不预置“十五位同值”或唯一优胜路。
        truth = [all(bool(x & (1 << b)) == bool(x & (1 << c)) for b, c in pairs)
                 for x in range(1 << 15)]
        for path in routes:
            local = [pair(y) for y in path]
            exposed = sum(1 << b for b in {i for p in local for i in p})
            full, test = {}, {}
            for x, ok in enumerate(truth):
                full.setdefault(x & exposed, {}).setdefault(ok, x)
                test.setdefault(comparisons(x, local), {}).setdefault(ok, x)
            eight = len(set(map(number, path))) == 8
            seven = len(set(map(phase, path))) == 7
            for name, groups in (("FULL", full), ("ONLY", test)):
                clash = next((list(g.values()) for g in groups.values() if len(g) == 2), None)
                decisive = clash is None
                ok = decisive == (eight and seven) if name == "FULL" else decisive
                e.observe(name, ok, key=sides(path),
                          evidence={"原址": list(map(number, path)), "七色": list(map(phase, path)),
                                    "观测数": len(groups), "同读异答": clash, "可判": decisive})
            if eight and seven:
                # 逐项比较全对才会与肯定答案冲突。枚举可附读的原位子集，
                # 分开所有相符位全对的肯定、否定两类输入。
                yes = [x for x, ok in enumerate(truth) if ok]
                no = [x for x, ok in enumerate(truth) if not ok and not any(comparisons(x, local))]
                sizes = [0] * 16
                for mask in range(1 << 15):
                    hits = {x & mask for x in yes}
                    if not any((x & mask) in hits for x in no):
                        sizes[mask.bit_count()] += 1
                e.observe("ADD", not any(sizes[:7]) and sizes[7] == 192 and 384 in no,
                          evidence={"相符位全对仍有冲突的表数": len(no), "肯定表": yes,
                                    "按位数列可判子集数": sizes, "翻支7和色0": 384 in no})
    return e.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
