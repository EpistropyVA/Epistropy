"""固定 O 的抽象三角扇与四相平面投影。运行 python -X utf8 -B check_fan.py。

O=-1，源点 P_t=t 各异。目标 Q_j=j，j=0,1,2,3。只比较同长度的历史。
正向外沿 e_j=[Q_j,Q_{j+1 mod 4}]，径向 R_j=[O,Q_j]，扇面 F_j=[O,e_j]。
历史为逐步给出的 ±1 串。下文的链求和只描述某项查询交付的记录。
按串、系数、切口编号预登记，每次完整检查后回填一项。整圈样例另查，不重计。
10 与 12 计两圈扇面取界后非零边的条数。再由首径减去这些边界，分别剩 9 与 11 条。
"""
from collections import Counter
from itertools import product
from math import comb
from pathlib import Path
import sys

sys.dont_write_bytecode = True
root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from experiment import Experiment

O = -1
LIMIT = 8
RINGS = ("Z", "F2")
TURN = {"++++": 1, "----": -1, "++++++++": 2, "++++----": 0, "----++++": 0, "--------": -2}


def chain(terms, ring):
    """按排序顶点作基。整数用置换符号，F2 独立用奇次出现的单形集合。"""
    if ring == "F2":
        odd = set()
        for face, weight in terms:
            if weight % 2:
                odd.symmetric_difference_update([tuple(sorted(face))])
        return dict.fromkeys(odd, 1)
    out = Counter()
    for face, weight in terms:
        inv = sum(x > y for i, x in enumerate(face) for y in face[i+1:])
        out[tuple(sorted(face))] += (-1)**inv * weight
    return {face: weight for face, weight in out.items() if weight}


def boundary(c, ring):
    return chain(((f[:i] + f[i+1:], a * (-1)**i)
                  for f, a in c.items() for i in range(len(f))), ring)


def project(c, loc, ring):
    return chain(((tuple(loc[x] for x in f), a) for f, a in c.items()), ring)


def predicted(s, ring):
    # 在整数线上消去来回步后只剩从 0 到 s 的有向区间。每四步覆盖整圈。
    q, r = divmod(s, 4)
    weights = [q + int(j < r) for j in range(4)]
    edge = [((j, (j+1) % 4), a) for j, a in enumerate(weights)]
    cells = chain((((O,) + f, a) for f, a in edge), ring)
    return cells, chain(edge + [((O, 0), 1), ((O, r), -1)], ring)


def outer(b, ring):
    # 排序基 [0,3] 与规定的 [3,0] 反向。
    return [b.get((j, j+1), 0) for j in range(3)] + [b.get((0, 3), 0) * (-1 if ring == "Z" else 1)]


def trace(word):
    pos = [0]
    for letter in word:
        pos.append((pos[-1] + (1 if letter == "+" else -1)) % 4)
    return {O: O, **dict(enumerate(pos))}


def triangles(n):
    return [((O, t, t+1), 1) for t in range(n)]


def inspect_word(word, ring, seam=None):
    loc, n = trace(word), len(word)
    faces = triangles(n)
    cells = chain(faces, ring)
    b = boundary(cells, ring)
    image = project(cells, loc, ring)
    ib = boundary(image, ring)
    src = chain([((t, t+1), 1) for t in range(n)] + [((O, 0), 1), ((O, n), -1)], ring)
    goal = predicted(word.count("+") - word.count("-"), ring)
    checks = {"原链": b == src, "投影与取界交换": project(b, loc, ring) == ib,
              "整段与净步预测": (image, ib) == goal, "界平方": not boundary(b, ring) and not boundary(ib, ring)}
    bad = [key for key, ok in checks.items() if not ok]
    visits = []
    for k in range(1, n):
        # 切开后令右半的 P_k 取新名 P_{n+1}，仍读相同相位。
        left = boundary(chain(faces[:k], ring), ring)
        right = boundary(chain(faces[k:], ring), ring)
        glued = chain([*left.items(), *right.items()], ring)
        new = n + 1
        split_r = [((O, new, k+1), 1), *faces[k+1:]]
        cut = boundary(chain(faces[:k] + split_r, ring), ring)
        radii = chain([((O, 0), 1), ((O, n), -1), ((O, k), -1), ((O, new), 1)], ring)
        # 直接把拆名的右段首点识别回 P_k，核逐边完整性。
        restored = project(cut, {**{j: j for j in loc}, new: k}, ring)
        same_image = project(cut, {**loc, new: loc[k]}, ring) == ib
        actual_radii = {f: a for f, a in cut.items() if O in f}
        ok = (glued == b and cut != b and restored == b and actual_radii == radii
              and len(glued) == n + 2 and len(cut) == n + 4 and same_image)
        if not ok:
            bad.append(f"切口{k}")
        visits.append((k, ok, {"原界边数": [len(glued), len(cut)], "拆名径数": len(actual_radii),
                               "恢复共名原界": restored == b, "投影同界": same_image}))
        if seam is not None and k == 4:
            seam.update({"共名与拆名的原界边数": [len(glued), len(cut)],
                         "拆名原径端与系数": sorted((f[1], a) for f, a in cut.items() if O in f),
                         "共名与拆名的投影界相等": same_image,
                         "依次读两段投影外沿": [outer(project(x, loc, ring), ring) for x in (left, right)]})
    return bad, b, ib, visits


def cut_keys():
    # 从每个非空真前缀取位置。实际测量用 inspect_word 里的整数循环。
    for n in range(LIMIT+1):
        for letters in product("+-", repeat=n):
            word = "".join(letters)
            for ring in RINGS:
                for k, _ in enumerate(word[1:], 1):
                    yield word, ring, k


def check_two_turns(e, word, ring, b, seam):
    # 分开构造两段扇面。右段的起点另名 9，右段首条外沿须随之换名。
    left = [(O, t, t+1) for t in range(4)]
    right = [(O, 9, 5)] + [(O, t, t+1) for t in range(5, 8)]
    split = boundary(chain(((f, 1) for f in left + right), ring), ring)
    first = {(O, 0): 1}
    x, y = (chain([*first.items(), *((edge, -a) for edge, a in c.items())], ring)
            for c in (b, split))
    expected_x = chain([((O, 8), 1)] + [((t, t+1), -1) for t in range(8)], ring)
    expected_y = chain([((O, 8), 1), ((O, 4), 1), ((O, 9), -1), ((9, 5), -1)]
                       + [((t, t+1), -1) for t in range(8) if t != 4], ring)
    counts = [len(b), len(split)]
    delivery = [len(x), len(y)]
    ok = (counts == seam.get("共名与拆名的原界边数") == [10, 12] and delivery == [9, 11]
          and x == expected_x and y == expected_y
          and boundary(x, ring) == boundary(y, ring) == boundary(first, ring))
    e.observe("两圈界与交付", ok, key=(word, ring),
              evidence={"共名与拆名的扇面界边数": counts, "X₈与拆名后R₀减扇面界的边数": delivery,
                        "共名交付径数与拆名交付径数": [sum(O in f for f in z) for z in (x, y)]})


def readings(word, b, bz, bf):
    loc = trace(word)
    n = len(word)
    # 只读原链的外沿边及允许的标签。P_t 的下标在这一读法中可读。
    raw = tuple(sorted((u, v) for u, v in b if u != O))
    annotated = tuple((u, loc[u], v, loc[v]) for u, v in raw)
    directed = tuple(sorted(Counter((loc[u], loc[v]) for u, v in raw).items()))
    return {"只读下标边": raw, "只读末相": loc[n], "投影整数界": tuple(sorted(bz.items())),
            "投影模二界": tuple(sorted(bf.items())), "投影有向边次数": directed, "下标边附相位": annotated}


def first_pair(groups):
    return next((v[:2] for v in groups.values() if len(v) > 1), None)


def split_read(word, ring):
    loc = trace(word)
    cells = triangles(8)
    return tuple(tuple(sorted(project(boundary(chain(part, ring), ring), loc, ring).items()))
                 for part in (cells[:4], cells[4:]))


def main():
    with Experiment(__file__, goal="核四相扇的取界、投影、共用接点与读回范围",
                    scope="固定 O、初相 0，0..8 步所有正反串及各内部切口，Z 与 F2。历史比较固定长度",
                    method="逐单形删顶点求界，整数逆序计符号、F2 集合异或，独立对照净步区间与手算圈数") as e:
        e.register("圈", "原界留 n 条外沿和首末两径。投影只留每边相同的带符号圈数或其奇偶",
                   keys=product(TURN, RINGS))
        e.register("两圈界与交付", "两圈共名与拆名的扇面界各有 10、12 条边，各用 R₀ 减去该界后有 9、11 条边",
                   keys=product((w for w in TURN if len(w) == 8), RINGS))
        e.register("内部切口", "共名重合，拆名改变原界，识别回去能恢复原界，按位置投影同界",
                   keys=cut_keys())
        e.register("删片", "正转四步删一片后投影仍是正向一圈", keys=product(range(4), RINGS), expect=False)
        e.register("全串", "原界、投影取界、边界平方、净步预测和所有内部切口判据符合",
                   keys=product(range(LIMIT+1), RINGS))
        e.register("读回", "同长度整界的整数类按净步、模二类按净步模 8 分，原下标边附相位可回读全串",
                   keys=range(LIMIT+1))
        e.register("分段", "八步按前后四步分读，整数有 5² 类、模二有 4² 类。若各段单向则分别为 4 和 1 类",
                   keys=RINGS)
        e.register("歧义", "给定长度最短同读异史的步数符合手算",
                   keys=["只读下标边", "只读末相", "投影整数界", "投影模二界", "投影有向边次数", "模二同而整数异"])
        for word, turns in TURN.items():
            for ring in RINGS:
                seam = {}
                bad, b, ib, visits = inspect_word(word, ring, seam)
                radius = sorted((f[1], a) for f, a in b.items() if O in f)
                edges = outer(ib, ring)
                ok = (len(b) == len(word)+2 and radius == [(0, 1), (len(word), -1 if ring == "Z" else 1)]
                      and all(O not in f for f in ib) and edges == [turns if ring == "Z" else turns % 2]*4)
                ok &= [k for k, _, _ in visits] == list(range(1, len(word)))
                e.observe("圈", ok and not bad, key=(word, ring), evidence={"原界边数": len(b), "原径端与系数": radius,
                          "投影外沿": edges, "投影径数": sum(O in f for f in ib), **seam})
                if len(word) == 8:
                    check_two_turns(e, word, ring, b, seam)
        for k, ring in product(range(4), RINGS):
            faces = triangles(4)
            faces.pop(k)
            ib = project(boundary(chain(faces, ring), ring), trace("++++"), ring)
            e.observe("删片", outer(ib, ring) == [1]*4 and len(ib) == 4, key=(k, ring),
                      evidence={"外沿": outer(ib, ring), "径数": sum(O in f for f in ib)})
        witness = {}
        seen_words = {ring: Counter() for ring in RINGS}
        seen_cuts = {ring: Counter() for ring in RINGS}
        for n in range(LIMIT+1):
            words = ["".join(w) for w in product("+-", repeat=n)]
            records = {}
            for ring in RINGS:
                fails = {}
                visited = 0
                for w in words:
                    bad, b, ib, visits = inspect_word(w, ring)
                    for k, passed, evidence in visits:
                        e.observe("内部切口", passed, key=(w, ring, k), evidence=evidence)
                        seen_cuts[ring][w, k] += 1
                        visited += 1
                    if Counter(k for k, _, _ in visits) != Counter(range(1, n)):
                        bad.append("内部切口漏检或重复")
                    if bad:
                        fails[w] = bad
                    if ring == "Z":
                        records[w] = (b, ib)
                    else:
                        records[w] = readings(w, *records[w], ib)
                    seen_words[ring][w] += 1
                ok = not fails and len(set(words)) == 2**n
                e.observe("全串", ok, key=(n, ring), evidence={"串数": len(words),
                          "内部切口": visited, "异常": fails})
            groups = {}
            for w, obs in records.items():
                for label, value in obs.items():
                    groups.setdefault(label, {}).setdefault(value, []).append(w)
            sizes = {k: len(v) for k, v in groups.items()}
            for label, bins in groups.items():
                if label not in witness and (pair := first_pair(bins)):
                    witness[label] = pair
            for part in groups["投影模二界"].values():
                for w in part[1:]:
                    if records[w]["投影整数界"] != records[part[0]]["投影整数界"]:
                        witness.setdefault("模二同而整数异", [part[0], w])
            ok = sizes["下标边附相位"] == 2**n
            for label, classes in (("投影整数界", n+1), ("投影模二界", min(4, n+1))):
                ok &= sizes[label] == classes
                for part in groups[label].values():
                    steps = [2*w.count("+")-n for w in part]
                    if label == "投影整数界":
                        ok &= len(set(steps)) == 1 and len(part) == comb(n, part[0].count("+"))
                    else:
                        ok &= len({s % 8 for s in steps}) == 1
            e.observe("读回", ok, key=n, evidence={"各读法区分类数": sizes,
                      "整数各类串数": sorted(map(len, groups["投影整数界"].values())),
                      "模二各类串数": sorted(map(len, groups["投影模二界"].values()))})
            if n == 8:
                for ring in RINGS:
                    parts = {w: split_read(w, ring) for w in words}
                    counts = (len(set(parts.values())), len({parts[w] for w in TURN if len(w) == n}))
                    e.observe("分段", counts == ((25, 4) if ring == "Z" else (16, 1)), key=ring,
                              evidence={"全部 256 串类数": counts[0], "每段各自单向的 4 串类数": counts[1]})
        for label, n in [("只读下标边", 1), ("只读末相", 2), ("投影整数界", 2), ("投影模二界", 2),
                         ("投影有向边次数", 4), ("模二同而整数异", 4)]:
            pair = witness.get(label)
            e.observe("歧义", bool(pair and len(pair[0]) == n), key=label, evidence={"见证": pair, "预期步数": n})
        e.note("按系数分别计主循环实访，含空串，另做的整圈示例不重计",
               evidence={ring: {"实访串": seen_words[ring].total(), "不同串": len(seen_words[ring]),
                                "实访切口": seen_cuts[ring].total(), "不同切口": len(seen_cuts[ring])}
                         for ring in RINGS})
    return e.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
