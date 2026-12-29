"""Q₃ 的三轴计数与首拒判定。运行 python -X utf8 -B 脚本/系统论/axis_pairs.py

从 0 沿棱走，不重访。前缀含初态 0 和访满八点的满路。可延指能补成
满路（允许零步）。首拒指本条不可延、删去末点可延，其后各步另计。
T=(已到点数, 已到点中与 0 相邻的点数)。G=(Gx,Gy,Gz) 初值全零。
翻轴 i 时，读另两轴 j,k 的位，按 i 的固定四格表给 Gi 加 ±1，不乘行进方向。
轴序 x,y,z 对应点号的 1,2,4 位。j,k 依次为循环中的后两轴。每张表用
0..15 编号，第 j位+2×k位 号二进位为 1 取 +1，为 0 取 −1（低位编号 0）。
三张表分别选择，不取对称商。正轮 x 读 y、y 读 z、z 读 x，高正低负。
默认记录为 (T,G)。辨史要求各历史记录互异。分流只要求可延和首拒
两组记录不交。预期来自先前的有限试算，本次为非盲复验。
"""
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment import Experiment


AXES = (1, 2, 4)
FORWARD = (10, 10, 10)


def histories():
    """后序 DFS，所有后继先算完，避免 any 短路漏分支。"""
    possible = {}

    def visit(p):
        children = [visit(p + (p[-1] ^ a,)) for a in AXES if p[-1] ^ a not in p]
        possible[p] = len(p) == 8 or any(children)
        return possible[p]

    visit((0,))
    good = {p for p in possible if possible[p]}
    first = {p for p in possible if p not in good and p[:-1] in good}
    return set(possible), good, first


def counters(p, tables):
    g = [0, 0, 0]
    for u, v in zip(p, p[1:]):
        i = AXES.index(u ^ v)
        j, k = AXES[(i + 1) % 3], AXES[(i + 2) % 3]
        slot = int(bool(u & j)) + 2 * int(bool(u & k))
        g[i] += 1 if tables[i] & (1 << slot) else -1
    return tuple(g)


def path(p):
    return "".join(map(str, p))


def main():
    with Experiment(__file__, goal="复验三轴计数可辨的 Q₃ 前缀与首拒，非盲",
                    scope="0 起自避棱路，含初态、满路。T 加三整数计数，三张任意 ±1 四格表。",
                    method="DFS 判可延，逐表按完整记录分组，逐个核对两种轮读及翻号") as e:
        e.register("paths", "全体、可延、首拒、拒后、满路依次 112、88、6、18、18")
        e.register("cal", "01326457 正轮 G 为 (−1,1,−1)")
        e.register("tables", "枚举 4096 种，辨可延、分流、兼得、辨满路依次 16、968、16、16")
        e.register("exact", "达标表恰为正反三循环逐轴独立翻号", keys=("辨可延", "兼得", "辨满路"))
        # 高正低负只读一个横向轴时，读 j 对应 1010₂，读 k 对应 1100₂。
        choices = list(product((10, 12), repeat=3))
        e.register("pairs", "高正低负读单轴，可延记录类数两轮读为 88，其余为 79", keys=choices)
        e.register("counts", "正轮可延 T、G、合读，合读含首拒及全体依次 12、40、88、94、106")
        e.register("reject", "正轮两史同读，0157326 可延，0237546 的首拒前缀是 02375")
        e.register("control", "正轮不拦首拒也可辨全部历史", expect=False)

        all_paths, good, first = histories()
        later = all_paths - good - first
        full = {p for p in all_paths if len(p) == 8}
        sizes = list(map(len, (all_paths, good, first, later, full)))
        e.observe("paths", sizes == [112, 88, 6, 18, 18],
                  evidence={"规模": sizes, "首拒": sorted(map(path, first)),
                            "可延按点数": Counter(map(len, good))})
        t = {p: (len(p), sum(x in AXES for x in p)) for p in all_paths}
        g = {p: counters(p, FORWARD) for p in all_paths}
        record = {p: (t[p], g[p]) for p in all_paths}
        calibration = g[tuple(map(int, "01326457"))]
        e.observe("cal", calibration == (-1, 1, -1), evidence=calibration)

        valid, separate, complete = set(), set(), set()
        classes = {}
        for table in product(range(16), repeat=3):
            records = {p: (t[p], counters(p, table)) for p in good | first}
            values = {records[p] for p in good}
            classes[table] = len(values)
            if len(values) == len(good):
                valid.add(table)
            if values.isdisjoint(records[p] for p in first):
                separate.add(table)
            if len({records[p] for p in full}) == len(full):
                complete.add(table)
        both = valid & separate
        sizes = list(map(len, (classes, valid, separate, both, complete)))
        e.observe("tables", sizes == [4096, 16, 968, 16, 16],
                  evidence={"表数": sizes, "辨可延的表号": sorted(valid)})
        # 逐轴翻号是四位取补，正轮 10 ↔ 5，反轮 12 ↔ 3。
        target = set(product((10, 5), repeat=3)) | set(product((12, 3), repeat=3))
        for key, actual in (("辨可延", valid), ("兼得", both), ("辨满路", complete)):
            e.observe("exact", actual == target, key=key,
                      evidence={"多": sorted(actual - target), "少": sorted(target - actual)})
        for table in choices:
            expected = 88 if len(set(table)) == 1 else 79
            e.observe("pairs", classes[table] == expected, key=table,
                      evidence={"可延类数": classes[table], "分流": table in separate})

        counts = [len({data[p] for p in good}) for data in (t, g, record)]
        counts += [len({record[p] for p in subset}) for subset in (good | first, all_paths)]
        e.observe("counts", counts == [12, 40, 88, 94, 106], evidence=counts)
        a, b = (tuple(map(int, s)) for s in ("0157326", "0237546"))
        rejected = [path(b[:i]) for i in range(1, len(b) + 1) if b[:i] in first]
        e.observe("reject", record[a] == record[b] and a in good and b in later
                  and rejected == ["02375"],
                  evidence={path(a): record[a], path(b): record[b], "后者首拒": rejected})
        groups = defaultdict(list)
        for p in sorted(all_paths):
            groups[record[p]].append(path(p))
        collisions = [v for v in groups.values() if len(v) > 1]
        e.observe("control", not collisions, evidence={"正轮全体同读组": collisions})
    return e.exit_code


if __name__ == "__main__":
    sys.exit(main())
