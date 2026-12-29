"""复核两步反例并检验按前驱侧选收缩的推论，非盲复核。

两支自由穿插，顶点名只含侧别及侧内次序。每个输入只交末态的有名胞及 D。
预测 A 三种延续均有 h²=0、D²=I 且旧列不改。
预测 B 旧端压回的同计数末态全同。预测 C 前驱选点法逐字可逆。
负例 D 用旧端法仍可由末态分开 +- 与 -+，应失败。
"""
from collections import Counter
from itertools import combinations, product
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment import Experiment

T = (0, 1, 2)  # a,b,c；两支的根端为 +3、−3
LIMIT = 8


def closure(simplex):
    return {face for k in range(len(simplex) + 1)
            for face in combinations(sorted(simplex), k)}


def boundary(face):
    return {face[:j] + face[j+1:] for j in range(len(face))}


def cone(vertex, chain):
    return {tuple(sorted((*s, vertex))) for s in chain if vertex not in s}


def apply(columns, chain):
    out = set()
    for s in chain:
        out ^= columns[s]
    return out


def read_last(D):
    # 仅按当前有名顶点与 D 读取。首笔固定选 a，b 的次数恰为已有后继的负侧步数。
    steps = {v for (v,) in (x for x in D if len(x) == 1) if abs(v) > 3}
    if not steps:
        return None, {}
    prev = {}
    for v in steps:
        h = D[v,] ^ {()}  # 去掉增广边界
        if h == cone(0, {(v,)}):
            prev[v] = 1
        elif h == {(0, 1)} | cone(1, {(v,)}):
            prev[v] = -1
        else:
            raise ValueError(("未约定的新顶列", v, h))
    end = sum(v < 0 for v in steps) - sum(s == -1 for s in prev.values())
    if end not in (0, 1):
        raise ValueError(end)
    return 1 - 2 * end, prev


def decode(D):
    side, prev = read_last(D)
    back = []
    while prev:
        v = max((v for v in prev if v * side > 0), key=abs)
        back.append(side)
        side = prev.pop(v)
    if back and side != 1:
        raise ValueError("首笔没有选 a")
    return tuple(reversed(back))


def grow(h, D, side, rule):
    p = max((s[0] for s in h if len(s) == 1 and s[0]*side >= 3), key=abs)
    z = p + side
    target = p
    if rule == "history":
        last, _ = read_last(D)
        target = int(last == -1)
    elif rule == "first" and any(len(s) == 5 for s in h):
        target = 0
    out = h.copy()
    for s in closure((*T, p, z)) - h.keys():
        # 模二。含压回目标时，压回像退化为零。
        image = set() if target in s else {tuple(sorted(target if v == z else v for v in s))}
        out[s] = apply(h, image) ^ cone(target, {s} ^ image)
    return out


def run(word, rule):
    initial = closure((*T, 3)) | closure((*T, -3))
    h = {s: cone(0, {s}) for s in initial}
    D = {s: boundary(s) ^ h[s] for s in h}
    for side in word:
        h = grow(h, D, side, rule)
        D = {s: boundary(s) ^ h[s] for s in h}
    return h, D


def fingerprint(D):
    return frozenset((s, frozenset(col)) for s, col in D.items())


def expected_words():
    # 预登记按位掩码取键，与实测的笛卡尔积分别生成。
    for n in range(LIMIT + 1):
        for mask in range(1 << n):
            word = tuple(-1 if mask & (1 << j) else 1 for j in range(n))
            for rule in ("parent", "history", "first"):
                yield n, rule, word


def main():
    sizes = range(LIMIT + 1)
    rules = ("parent", "history", "first")
    with Experiment(__file__, goal="核自由穿插在不同收缩延续下是否同读",
                    scope=f"长度 0 至 {LIMIT} 的正负侧字，模二增广链，三种延续",
                    method="重建所有单形及每个基列，独立复算平方，按末态列比较及倒读") as e:
        e.register("A", "D²=I，h²=0，旧列延续", keys=list(product(sizes, rules)))
        e.register("B", "固定侧计数时旧端法的全部末态相同", keys=sizes)
        e.register("C", "前驱法从交付解码全部执行", keys=sizes)
        e.register("D", "旧端法能分开两次异侧交换", expect=False)
        e.register("E", "首笔旧端、其后压回 a 能分开两次异侧交换")
        e.register("实访", "每种规则逐字交付完整的有名基列", keys=expected_words())
        visits = {rule: Counter() for rule in rules}
        for n in sizes:
            for rule in rules:
                bad, failed, bins = [], [], {}
                ncols = 0
                for word in product((1, -1), repeat=n):
                    h, D = run(word, rule)
                    old = run(word[:-1], rule)[1] if word else {}
                    ncols += len(D)
                    if (any(D[s] != col for s, col in old.items())
                            or any(apply(h, h[s]) or apply(D, D[s]) != {s} for s in D)):
                        bad.append(word)
                    if rule == "parent":
                        first = bins.setdefault(word.count(1), fingerprint(D))
                        if fingerprint(D) != first:
                            failed.append(word)
                    elif rule == "history" and decode(D) != word:
                        failed.append(word)
                    # 两根体各有 16 个面（含空面），公共面及其子面占 8 个。
                    # 每次四单形与旧复形交于一个三单形，故新增 32−16 列。
                    cols = len(D)
                    e.observe("实访", len(word) == n and h.keys() == D.keys() and cols == 24 + 16*n,
                              key=(n, rule, word), evidence={"列数": cols})
                    visits[rule][word] += 1
                visited = sum(v for w, v in visits[rule].items() if len(w) == n)
                e.observe("A", not bad, key=(n, rule),
                          evidence={"失败": bad, "字数": visited, "列数": ncols})
                if rule != "first":
                    e.observe("B" if rule == "parent" else "C", not failed, key=n,
                              evidence={"失败": failed, "字数": visited, "按正侧次数分组": len(bins) if bins else None})
        for name, rule in (("D", "parent"), ("E", "first")):
            pair = [run(w, rule)[1] for w in [(1, -1), (-1, 1)]]
            e.observe(name, pair[0] != pair[1],
                      evidence=[sorted(d[4,] ^ {()}) for d in pair])
        e.note("每种延续按完成检查的选侧字计数，含空字，另做的前缀复查与两笔校准不重计",
               evidence={rule: {"实访": seen.total(), "不同字": len(seen), "重复": seen.total()-len(seen)}
                         for rule, seen in visits.items()})
    return e.exit_code


if __name__ == "__main__":
    sys.exit(main())
