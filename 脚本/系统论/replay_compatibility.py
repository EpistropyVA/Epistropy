"""已知读数复跑，非盲测。运行 python -X utf8 -B 脚本/系统论/replay_compatibility.py

BCC 的方向对只取长二字、共同末字母不同轴。两条长五字逐前缀另算。
W³ 取刚性坐标约定 b、正规基。原文 T 为两色并，下文 twin 单指乘法孪生。
每个非空子集独立决定哪些中点在场，拆棱只改边界表示，不作几何全细分。
"""
from collections import Counter
from fractions import Fraction
from itertools import combinations, product
from pathlib import Path
import sys

import numpy as np

scripts = Path(__file__).resolve().parents[1]
bcc_dir = scripts / "角亏格与边界微扰"
sys.path[:0] = [str(scripts), str(bcc_dir)]
from experiment import Experiment
import bcc_diagonal_channel_composition as bcc


LETTERS = "xXyYzZ"
LABELS = dict(zip(LETTERS, map(set, ("12", "34", "13", "24", "14", "23"))))
WORDS = ("xXyxy", "xyxXy")
FANO = [t for t in combinations(range(1, 8), 3) if t[0] ^ t[1] ^ t[2] == 0]
TWIN = [(1, 2, 4), (1, 3, 7), (1, 5, 6), (2, 3, 5),
        (2, 6, 7), (3, 4, 6), (4, 5, 7)]


def jaccard(a, b):
    return Fraction(len(a & b), len(a | b))


def directions(e):
    blocks = bcc.ref.build_T_matrices()
    steps = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    T = {c: bcc.to_exact_int(blocks[d]) for c, d in zip(LETTERS, steps)}
    q = {(a, z): T[a] @ T[z] for a, z in product(LETTERS, repeat=2)
         if a.lower() != z.lower()}
    wrong = dict(LABELS, X=LABELS["y"], y=LABELS["X"])
    failed = []
    counts = Counter()
    for a, b in product(LETTERS, repeat=2):
        # 逐个共同末字母读取 Tr(Q^t Q')，保留分子，分母固定为 18。
        traces = {z: int(np.trace(q[a, z].T @ q[b, z])) for z in LETTERS
                  if (a, z) in q and (b, z) in q}
        counts.update(traces.values())
        target = jaccard(LABELS[a], LABELS[b])
        ok = len(traces) == (4 if a.lower() == b.lower() else 2)
        e.observe("J", ok and all(t == 18 * target for t in traces.values()), key=a+b,
                  evidence={"各末字母的迹": traces, "交并比": str(target)})
        if any(t != 18 * jaccard(wrong[a], wrong[b]) for t in traces.values()):
            failed.append(a+b)
    e.observe("J_swap", len(failed) == 8, evidence={"交换 X 与 y 后失配的方向对": failed})
    e.note("所有允许的三字母组合按迹计数", evidence=dict(counts))

    ends = []
    for word, expected in zip(WORDS, ([2], [4])):
        m = np.eye(20, dtype=object)
        norms, turns = [], []
        for i, c in enumerate(word, 1):
            if i > 1 and word[i-2] == c.swapcase():
                turns.append(i)
            m = m @ T[c]
            norms.append(bcc.norm2(m))
        e.observe("prefix", turns == expected and norms == [
            18 * 9**sum(t <= i for t in expected) for i in range(1, len(word)+1)
        ], key=word, evidence={"非空前缀范数平方": norms, "折返到达步": turns})
        ends.append(m)
    diff = ends[0] - ends[1]
    e.observe("end", diff.shape == (20, 20) and not np.any(diff),
              evidence={"形状": diff.shape, "差的非零项": int(np.count_nonzero(diff))})


def point(b, x):
    bits = (4, 2, 1)
    base = [int(not (x & bit)) if x.bit_count() == 2 else (-1 if x & bit else 1)
            for bit in bits]
    return tuple(-v if b & bit else v for bit, v in zip(bits, base))


def faces(copies, lines):
    return {tuple(sorted(point(b, x) for x in line)) for b in copies for line in lines}


def rank(columns):
    pivots = {}
    for col in columns:
        while col:
            pivot = col.bit_length() - 1
            if pivot not in pivots:
                pivots[pivot] = col
                break
            col ^= pivots[pivot]
    return len(pivots)


def boundaries(fano, twin, split):
    # 两色共用同一棱坐标，位掩码的异或实现模二加法。
    vertices = set().union(*fano, *twin)
    index = {}

    def edge(a, b):
        return 1 << index.setdefault(tuple(sorted((a, b))), len(index))

    def column(face):
        v = 0
        for a, b in combinations(face, 2):
            sums = tuple(i+j for i, j in zip(a, b))
            mid = tuple(i//2 for i in sums)
            if split and all(i % 2 == 0 for i in sums) and mid in vertices:
                v ^= edge(a, mid) ^ edge(mid, b)
            else:
                v ^= edge(a, b)
        return v

    f, t = ([v for face in color if (v := column(face))] for color in (fano, twin))
    ranks = [rank(f), rank(t), rank(f+t)]
    sizes = [len(f), len(t), len(f+t)]
    return {"非零边界面数": sizes, "秩": ranks, "核维数": [n-r for n, r in zip(sizes, ranks)],
            "交维数": ranks[0] + ranks[1] - ranks[2]}


def w3(e, subsets):
    histogram = Counter()
    for s in subsets:
        f, t = faces(s, FANO), faces(s, TWIN)
        raw, cut = (boundaries(f, t, split) for split in (False, True))
        n = len(s)
        odd = sum(b.bit_count() % 2 for b in s)
        d, dc = raw["交维数"], cut["交维数"]
        histogram[n, min(odd, n-odd), d, dc] += 1
        valid = not f.intersection(t) and len(t) == 7*n and len(f) >= 7
        if n == 8:
            valid &= len(f) == 32 and raw["核维数"] == [1, 3, 29]
        e.observe("faces", valid, key=s, evidence={
            "重叠面数": len(f & t), "原棱": raw, "拆棱": cut})
        if n <= 3 or n == 8:
            target = 6 if n == 3 and odd in (0, 3) else n
            expected = [25, 19] if n == 8 else [target, target]
            e.observe("intersection", [d, dc] == expected, key=s,
                      evidence={"奇号份数": odd, "原棱与拆棱": [d, dc], "预计": expected})
    e.note("每行依次为份数、少数号份数、原棱交维数、拆棱交维数、子集数",
           evidence=[[*k, count] for k, count in sorted(histogram.items())])


def main():
    subsets = [s for n in range(1, 9) for s in combinations(range(8), n)]
    with Experiment(__file__, goal="已见读数复跑，保留交换标签与拆棱对照",
                    scope="BCC 36 有序方向对和两条五步词，W³ 255 个非空拷贝子集",
                    method="整数矩阵积与有理交并比，模二消元。数组顺序为 FANO、孪生、两色并",
                    inputs=[bcc.__file__, bcc.ref.__file__]) as e:
        e.register("J", "所有允许共同末字母的归一化迹等于交并比",
                   keys=[a+b for a, b in product(LETTERS, repeat=2)])
        e.register("J_swap", "只交换 X 与 y 的标签会使八个有序方向对失配")
        e.register("prefix", "折返步与每个非空前缀的范数平方符合预期", keys=WORDS)
        e.register("end", "两词末矩阵逐项相同")
        e.register("faces", "两色面不重叠，孪生面全异，八份原棱核维数为 1、3、29", keys=subsets)
        e.register("intersection", "一至三份交维数均保留，八份由 25 变 19",
                   keys=[s for s in subsets if len(s) <= 3 or len(s) == 8])
        directions(e)
        w3(e, subsets)
    return e.exit_code


if __name__ == "__main__":
    sys.exit(main())
