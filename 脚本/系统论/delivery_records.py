"""从路线、方向字、允许对集和选侧字重建交付。已读到预期的有限复验。

python -X utf8 脚本/系统论/delivery_records.py
独立列出每个四串的全部原像并排序，再检验逐步编号与读回。
选侧字只交末态顶集与父子对，不计算链自检矩阵。各项范围见结果登记。
"""
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations, groupby, permutations, product
from math import comb, prod
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment import Experiment


LENGTHS = range(7)
ORDERS = range(2, 7)
PERIODS = range(9)
AXES = (1, -1, 2, -2, 3, -3)
TABLE = dict(zip(AXES, ("12", "34", "13", "24", "14", "23")))
SITES = "1234"
CORNERS = (7, 1, 2, 4)


def main():
    with Experiment(
        __file__, goal="核对点名、方脸登记、逐步编号和两侧穿插交付的有限读数",
        scope="Q₃ 从 0 起全部非空自避前缀及各起点 0..7 步棱路，六向字 0..6 步，"
              "2..6 处非空允许对集，0..8 期自由选侧字。只验末态四顶集与父子对，不验链延续。",
        method="点名排列筛棱路，按到达面取奇角。全字按四串分组排序。"
               "两步端名多重集求交。逐次替换四顶集并比较出生前快照。",
    ) as e:
        # 预测和反例先登记。各层全查，记录总量与首个偏差。
        e.register("校准", "0132 与 0231 逐步同交 0112，按点号分别为 0121 与 0211")
        e.register("去点名", "0132 与 0231 可由点集和逐步计数区分", expect=False)
        e.register("跳步", "允许一次跨非棱后，0123 与 0213 仍能按点名区分", expect=False)
        e.register("剥点", "112 条前缀按点名分 112 类，逐步分 70 类，按诱导度逐条剥回")
        e.register("面", "24 条有向棱的到达面与方向表相符，例路同位移仍有不同 d(1)")
        e.register("正逆", "01326457 的点名计数、剥序、方脸对、四串及逆走符合例值")
        e.register("定起点", "固定起点后四串区分全部棱路，允许折返", keys=range(8))
        e.register("去起点", "四串能区分从 0 和 1 各过 01 再返回的棱路", expect=False)
        e.register("平衡", "四串 23,31,12,空 有相容原路", expect=False)
        e.register("缺串", "给长度和其余两串足以求指定倒放串", keys=permutations(SITES, 2), expect=False)
        e.register("次数", "实际次数集等于总和 2t 且各处 0..t 的整数解集，位移换算逐字相符", keys=LENGTHS)
        e.register("原像", "每组全同轴段及段内正步数，大小为二项积，最大为中央二项数，"
                   "禁立即折返者唯一", keys=LENGTHS)
        e.register("倒放", "逐字按每组三串预测另一倒放串，逐前缀核 z 累加", keys=LENGTHS)
        e.register("编号", "穷举排序给出的每个编号、末步与前态均符合追加和反读式", keys=LENGTHS)
        e.register("局部编号", "末段编号连同四串能区分 12 34 13 24 与 34 12 13 24", expect=False)
        e.register("配对", "参与且可缺席时两步同增量只出现在四处的七种补对并", keys=ORDERS)
        e.register("去缺席", "允许对 12,13 的共同两步增量为均匀列", expect=False)
        e.register("穿插", "给定 r,s，末态顶集和父子对相同，全序数 C(n,r)，末侧至多两种，"
                   "每个正侧子体出生前恰有 s+1 种复形", keys=PERIODS)
        e.register("末侧", "末次父体可区分 +−+ 与 −++ 的倒数第二侧", expect=False)
        check_cube(e)
        check_words(e)
        check_pairs(e)
        check_births(e)
    return e.exit_code


def adjacent(a, b):
    return (a ^ b).bit_count() == 1


def counts(path):
    step = tuple(sum(adjacent(u, v) for u in path[:i]) for i, v in enumerate(path))
    return step, tuple(sorted(zip(path, step)))


def peel(named):
    last = []
    live = dict(named)
    while live:
        candidates = [v for v in live if live[v] == sum(adjacent(v, u) for u in live)]
        if len(candidates) != 1:
            return None
        last.append(candidates[0])
        del live[last[-1]]
    return tuple(last)


def face(a, b):
    bit = a ^ b
    return "".join(i for i, v in zip(SITES, CORNERS) if (v & bit) == (b & bit))


def record(pairs):
    logs = {i: "" for i in SITES}
    for i, j in pairs:
        logs[i] += j
        logs[j] += i
    return tuple(logs.values())


def cube(path):
    pairs = tuple(face(a, b) for a, b in zip(path, path[1:]))
    return pairs, record(pairs)


def check_cube(e):
    a, b = counts((0, 1, 3, 2)), counts((0, 2, 3, 1))
    named = [tuple(dict(data[1]).values()) for data in (a, b)]
    e.observe("校准", a[0] == b[0] == (0, 1, 1, 2) and named == [(0, 1, 2, 1), (0, 2, 1, 1)],
              evidence={"按步": [a[0], b[0]], "按点": named})
    e.observe("去点名", (a[0], dict(a[1]).keys()) != (b[0], dict(b[1]).keys()),
              evidence=[a, b])
    jump = [counts(path)[1] for path in ((0, 1, 2, 3), (0, 2, 1, 3))]
    e.observe("跳步", jump[0] != jump[1] or peel(jump[0]) is not None, evidence=jump)
    paths = set()
    for t in range(8):
        for tail in permutations(range(1, 8), t):
            path = (0,) + tail
            if all(adjacent(u, v) for u, v in zip(path, tail)):
                paths.add(path)
    steps, labels, bad = set(), set(), []
    for path in sorted(paths):
        step, label = counts(path)
        steps.add((frozenset(path), step))
        labels.add(label)
        if peel(label) != path[::-1]:
            bad.append(path)
    dead = {p for p in paths if len(p) < 8 and
            not any(adjacent(p[-1], u) for u in set(range(8)).difference(p))}
    e.observe("剥点", len(paths) == len(labels) == 112 and len(steps) == 70 and not bad and bool(dead),
              evidence={"按步长分层": [sum(len(p) == t+1 for p in paths) for t in range(8)],
                        "前缀": len(paths), "按点": len(labels), "按步": len(steps),
                        "未走满且不能再接一棱": len(dead), "剥错": bad[:1]})
    full = {p for p in paths if len(p) == 8}
    lost = paths - {p[:i] for p in full for i in range(1, 9)}
    e.note("追加区分两种停止条件。下列分层从 0 步数到 7 步。", evidence={
        "未走满且不能再接一棱": len(dead), "不能再接的分层": [sum(len(p) == i for p in dead) for i in range(1, 9)],
        "不能延成满路": len(lost), "不能延满的分层": [sum(len(p) == i for p in lost) for i in range(1, 9)],
        "能接一棱却不能延满的例路": min(lost-dead, default=None)})
    directed = [(u, v) for u, v in permutations(range(8), 2) if adjacent(u, v)]
    faces = Counter((v-u, face(u, v)) for u, v in directed)
    p, q = (0, 1, 3, 2, 6, 4, 5, 7), (0, 4, 6, 2, 3, 1, 5, 7)
    d1 = [dict(counts(path)[1])[1] for path in (p, q)]
    z = [tuple(map(len, cube(path)[1])) for path in (p, q)]
    expected = Counter({((1 if d > 0 else -1) * 2**(abs(d)-1), pair): 4 for d, pair in TABLE.items()})
    e.observe("面", faces == expected and z[0] == z[1] == (5, 3, 3, 3) and d1 == [1, 2],
              evidence={"点号差、角对、条数": [(*k, n) for k, n in sorted(faces.items())],
                        "01326457 与 04623157 的 d(1)": d1, "次数": z})
    pairs, logs = cube(p)
    back, reverse = cube(p[::-1])
    label = counts(p)[1]
    removed = strip(logs)
    ok = (tuple(dict(label).values()) == (0, 1, 2, 1, 2, 2, 1, 3) and peel(label) == p[::-1]
          and pairs == tuple("12 13 34 14 24 12 13".split()) and logs == ("23423", "141", "141", "312")
          and removed == pairs[::-1] and back == tuple("24 34 13 23 12 24 34".split())
          and reverse == ("32", "4314", "4124", "2323") and reverse_site(logs[1:], "1") == "32")
    e.observe("正逆", ok, evidence={"按点": label, "剥点": peel(label), "实走": pairs, "四串": logs,
              "剥对": removed, "逆向": back, "逆四串": reverse,
              "合计": [len(a)+len(b) for a, b in zip(logs, reverse)]})
    for t in range(8):
        sizes = []
        for start in range(8):
            group = set()
            for flips in product((1, 2, 4), repeat=t):
                path = [start]
                for bit in flips:
                    path.append(path[-1] ^ bit)
                group.add(cube(path)[1])
            sizes.append(len(group))
        e.observe("定起点", sizes == [3**t]*8, key=t, evidence={"逐起点四串类数": sizes})
    u, v = cube((0, 1, 0)), cube((1, 0, 1))
    e.observe("去起点", u[1] != v[1], evidence=[u, v])


DIRECTION = {pair: d for d, pair in TABLE.items()}


def strip(logs, sites=SITES):
    live = dict(zip(sites, logs))
    removed = []
    while any(live.values()):
        for i, j in combinations(sites, 2):
            if live[i].endswith(j) and live[j].endswith(i):
                removed.append(i+j)
                live[i], live[j] = live[i][:-1], live[j][:-1]
                break
        else:
            return None
    return tuple(removed)


def reverse_site(others, target):
    pairs = strip([s.replace(target, "") for s in others], SITES.replace(target, ""))
    if pairs is None:
        return None
    return "".join(str(10-int(target)-int(a)-int(b)) for a, b in pairs)


def logs_of(word):
    return record(TABLE[d] for d in word)


def reversed_word(word):
    return tuple(-d for d in reversed(word))


@lru_cache(maxsize=65536)
def tail_run(logs):
    # 只读四串。末段内互补对剥离次序任意。
    moves = [DIRECTION[pair] for pair in strip(logs)]
    axis, group = next(groupby(moves, key=abs))
    last = list(group)
    return axis, len(last), last.count(axis)


def append_rank(logs, rank, move):
    if not any(logs):
        return rank
    axis, n, p = tail_run(logs)
    if axis != abs(move):
        return rank
    h, r = divmod(rank, comb(n, p))
    positive = int(move > 0)
    return h * comb(n+1, p+positive) + r + positive * comb(n, p+1)


def read_last(logs, rank):
    axis, n, p = tail_run(logs)
    h, r = divmod(rank, comb(n, p))
    b = comb(n-1, p)
    positive = int(r >= b)
    move = axis if positive else -axis
    pair = TABLE[move]
    prior = tuple(s[:-1] if i in pair else s for i, s in zip(SITES, logs))
    return prior, h * comb(n-1, p-positive) + r - positive*b, move


def segments(word):
    # 排序基准直接从原字分段，各段由右向左比较符号，负在正前。
    return tuple((axis, tuple(x > 0 for x in run)[::-1]) for axis, run in groupby(word, abs))


def check_words(e):
    cycle = ("23", "31", "12", "")
    e.observe("平衡", strip(cycle) is not None, evidence={"四串": cycle, "剥对": strip(cycle)})
    for i, j in permutations(SITES, 2):
        rest = [k for k in SITES if k not in (i, j)]
        w = tuple(DIRECTION["".join(sorted((j, k)))] for k in rest)
        words = w, w[::-1]
        visible = [(tuple(map(len, logs)), tuple(logs[int(k)-1] for k in rest))
                   for logs in map(logs_of, words)]
        out = [logs_of(reversed_word(word))[int(i)-1] for word in words]
        e.observe("缺串", visible[0] != visible[1] or out[0] == out[1], key=(i, j),
                  evidence={"原字": words, "长度和所读两串": visible, "目标倒放串": out})

    previous = {}
    for t in LENGTHS:
        fibers = defaultdict(list)
        for word in product(AXES, repeat=t):
            fibers[logs_of(word)].append(word)
        seen, ranks = set(), {}
        failures = defaultdict(list)
        largest = max(map(len, fibers.values()))
        for logs, words in fibers.items():
            z = tuple(map(len, logs))
            seen.add(z)
            shape = tuple((axis, len(seq), sum(seq)) for axis, seq in segments(words[0]))
            predicted = prod(comb(n, p) for _, n, p in shape)
            if len(words) != predicted:
                failures["原像"].append((logs, len(words), predicted))
            rev = tuple(reverse_site(logs[:i]+logs[i+1:], s) for i, s in enumerate(SITES))
            for rank, word in enumerate(sorted(words, key=segments)):
                ranks[word] = rank
                x = [word.count(k)-word.count(-k) for k in (1, 2, 3)]
                if any(2*zi != t + sum(v if c & (1 << k) else -v for k, v in enumerate(x))
                       for zi, c in zip(z, CORNERS)):
                    failures["次数"].append((word, z, x))
                this = tuple((axis, len(seq), sum(seq)) for axis, seq in segments(word))
                no_return = all(a != -b for a, b in zip(word, word[1:]))
                if this != shape or (no_return and len(words) != 1):
                    failures["原像"].append((word, shape, this))
                back = reversed_word(word)
                if logs_of(back) != rev:
                    failures["倒放"].append((word, rev, logs_of(back)))
                for k in range(t+1):
                    left = tuple(a+len(b) for a, b in zip(z, logs_of(back[:k])))
                    right = tuple(len(a)+k for a in logs_of(word[:t-k]))
                    if left != right:
                        failures["倒放"].append((word, k, left, right))
                if word:
                    prior = logs_of(word[:-1]), previous[word[:-1]], word[-1]
                    if append_rank(*prior) != rank or read_last(logs, rank) != prior:
                        failures["编号"].append((word, rank, append_rank(*prior), read_last(logs, rank)))
                elif rank != 0:
                    failures["编号"].append((word, rank))

        if t == 4:
            w, v = (1, -1, 2, -2), (-1, 1, 2, -2)
            full = [ranks[w], ranks[v]]
            local = [g % 2 for g in full]
            if full != [0, 2] or local != [0, 0]:
                failures["编号"].append((w, v, full, local))
            e.observe("局部编号", logs_of(w) != logs_of(v) or local[0] != local[1],
                      evidence={"四串": [logs_of(w), logs_of(v)], "全编号": full, "末段": local})
        feasible = {z for z in product(range(t+1), repeat=4) if sum(z) == 2*t}
        extra = {"次数": {"实得": len(seen), "整数解": len(feasible),
                         "对称差样本": sorted(seen ^ feasible)[:1]},
                 "原像": {"最大组": largest, "中央二项数": comb(t, t//2)},
                 "倒放": {"倒放串逐字核": 4*len(ranks), "累计式逐前缀核": (t+1)*len(ranks)},
                 "编号": {"非空字末步核": len(ranks) if t else 0}}
        for name, data in extra.items():
            ok = (name != "次数" or seen == feasible) and (name != "原像" or largest == comb(t, t//2))
            e.observe(name, len(ranks) == 6**t and ok and not failures[name], key=t,
                      evidence={"字数": len(ranks), "四串类": len(fibers), **data,
                                "偏差数": len(failures[name]), "首偏差": failures[name][:1]})
        previous = ranks


def common(family):
    # 排好的四个端名表示两步总增量，允许端名重复。
    return set.intersection(*[{"".join(sorted(p+q)) for q in family} for p in family])


def check_pairs(e):
    groups = (("12", "34"), ("13", "24"), ("14", "23"))
    unions = {tuple(sorted(p for group in sub for p in group))
              for k in (1, 2, 3) for sub in combinations(groups, k)}
    for m in ORDERS:
        sites = "123456"[:m]
        pairs = ["".join(p) for p in combinations(sites, 2)]
        winners = {}
        total = covered = eligible = 0
        for size in range(1, len(pairs)+1):
            for family in combinations(pairs, size):
                total += 1
                if set("".join(family)) != set(sites):
                    continue
                covered += 1
                if any(all(i in p for p in family) for i in sites):
                    continue
                eligible += 1
                same = common(family)
                if same:
                    winners[family] = sorted(same)
        expected = {family: ["1234"] for family in unions} if m == 4 else {}
        e.observe("配对", total == 2**comb(m, 2)-1 and winners == expected, key=m,
                  evidence={"非空对集": total, "全参与": covered, "兼可缺席": eligible,
                            "合格": len(winners), "允许对集与共同端名": list(winners.items())})
    sums = common(("12", "13"))
    e.observe("去缺席", not sums or any(len(set(Counter(row).values())) == 1 for row in sums),
              evidence={"共同端名": sorted(sums), "次数": [dict(Counter(s)) for s in sorted(sums)]})


def subdivide(word):
    triangle = frozenset("abc")
    tips = {side: side+"0" for side in "+-"}
    active = {triangle | {tip} for tip in tips.values()}
    counts = Counter()
    edges, parents, before = set(), [], {}
    for side in word:
        parent = triangle | {tips[side]}
        parents.append(parent)
        counts[side] += 1
        tips[side] = side+str(counts[side])
        children = {parent - {v} | {tips[side]} for v in parent}
        if side == "+":
            before[counts[side]] = (children, frozenset(active))
        active.remove(parent)
        active.update(children)
        edges.update((parent, child) for child in children)
    return (frozenset(active), frozenset(edges)), parents, before


def check_births(e):
    for n in PERIODS:
        words, states, endings = Counter(), defaultdict(set), defaultdict(set)
        children, snapshots = defaultdict(set), defaultdict(set)
        for word in product("+-", repeat=n):
            delivery, _, before = subdivide(word)
            r = word.count("+")
            words[r] += 1
            states[r].add(delivery)
            endings[r].add(word[-1:])
            for j, (born, prior) in before.items():
                children[r, j].update(born)
                snapshots[r, j].add(prior)
        rows, wrong = [], []
        for r in range(n+1):
            s = n-r
            answers = [len(snapshots[r, j]) for j in range(1, r+1)]
            rows.append([r, words[r], len(states[r]), len(endings[r]), answers])
            if (words[r] != comb(n, r) or len(states[r]) != 1 or len(endings[r]) != 1+int(r*s > 0)
                    or any(len(y) != 2+3*n or len(edges) != 4*n for y, edges in states[r])
                    or any(len(children[r, j]) != 4 for j in range(1, r+1)) or answers != [s+1]*r):
                wrong.append(r)
        e.observe("穿插", not wrong and sum(words.values()) == 2**n, key=n,
                  evidence={"r、字数、交付数、末侧数(空字计空答)、各 j 出生前复形数": rows,
                            "偏差所处 r": wrong})
    u, v = [subdivide(w)[1] for w in ("+-+", "-++")]
    e.observe("末侧", u[-1] != v[-1] or u[-2] == v[-2],
              evidence={"两路历次父体": [[sorted(t) for t in path] for path in (u, v)]})


if __name__ == "__main__":
    sys.exit(main())
