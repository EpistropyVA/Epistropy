"""Q₃ 有限查询。运行 python -X utf8 -B 脚本/系统论/有限模型/queries.py

历史是从 0 起的非空简单棱路，连已走死的都交付。P 只给无序已访点集 S 与
无序去重的方向集族 D，P+ 再给当前端点 x。C 为能接且能满扫的下一点集合，
R 为前一端点，初态空记为 '-'。新输入只给 y，保证沿棱且未访，不验拒识。
0132 和 0231 同 P、同 R，只有前者可接 6。01376 接 2 的 I 新，依旧走死。

每份交付内按不同答案编号给静态码。若同答案下，同一个 y 迫使下期答案分裂，
分裂的端点须异码。按端点顺序贪心着色作为上界，用实际冲突集另证下界。
当前交付与额外码一同作为记录，编码、解码、转移表为共知常量，不计表长。
"""
from collections import Counter, defaultdict
from itertools import combinations, pairwise, permutations, product
from pathlib import Path
import sys

scripts = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(scripts), str(scripts / "王冠")]
from experiment import Experiment, read_result
import crown_scan as scan

CASES = list(product(("P", "P+"), ("C", "R", "CR")))


def group(items, key):
    groups = defaultdict(list)
    for item in items:
        groups[key(item)].append(item)
    return groups


def records(h):
    return (scan.digits(sorted(h)), scan.digits(sorted(set(scan.directions(h).values()))),
            str(h[-1]))


def answer(c, r, q):
    return {"C": (c,), "R": (r,), "CR": (c, r)}[q]


def append_point(p, y):
    s, d = map(set, p[:2])
    i = sum(a for a in (1, 2, 4) if str(y ^ a) in s)
    out = (''.join(sorted(s | {str(y)})), ''.join(sorted(d | {str(i)})))
    return out + (str(y),) if len(p) == 3 else out


def model(e):
    # 一边为原脚本 DFS、方向集判据，另一边遍历逐长排列，直接从满路抄出可接点。
    rows = sorted(scan.paths(), key=lambda h: (len(h), h))
    via_perm = {(0,) + t for n in range(8) for t in permutations(range(1, 8), n)
                if all((x ^ y).bit_count() == 1 for x, y in pairwise((0,) + t))}
    full = {h for h in via_perm if len(h) == 8}
    viable = {f[:i] for f in full for i in range(1, 9)}
    trans = {h: {y: h + (y,) for y in range(8) if h + (y,) in via_perm} for h in rows}
    count = sum(map(len, trans.values()))
    e.observe("domain", set(rows) == via_perm and len(rows) == 112 and len(full) == 18
              and len(viable) == 88 and count == 111,
              evidence=[len(rows), len(full), len(viable), count])
    obs, truth, bad = {}, {}, []
    for h in rows:
        s, d, x = records(h)
        c = scan.digits(sorted({f[len(h)] for f in full if len(h) < 8 and f[:len(h)] == h}))
        r = str(h[-2]) if len(h) > 1 else "-"
        # 另按各对已访点的汉明距离核 D。另由逐步转移到达反取前一端点。
        ds = {sum(u ^ v for u in h[:j] if (u ^ v).bit_count() == 1)
              for j, v in enumerate(h)}
        allowed = sorted(y for y, child in trans[h].items()
                         if len(set(scan.directions(child).values())) == len(child))
        prev = [str(a[-1]) for a in rows if h in trans[a].values()] or ["-"]
        if d != scan.digits(sorted(ds)) or c != scan.digits(allowed) or prev != [r]:
            bad.append(scan.digits(h))
        obs[h] = (s, d, x)
        truth[h] = (c, r)
    e.observe("cross", not bad, evidence={"checked": len(rows), "mismatch": bad})
    a, b, z, w = [tuple(map(int, p)) for p in ("0132", "0231", "01376", "013762")]
    e.observe("calibrate", obs[a][:2] == obs[b][:2] and truth[a] == ("6", "3")
              and truth[b] == ("5", "3") and trans[z][2] == w and w not in viable
              and len(obs[w][1]) > len(obs[z][1]) and truth[z][0] == truth[w][0] == "",
              evidence={scan.digits(h): [obs[h], truth[h]] for h in (a, b, z, w)})
    return rows, trans, obs, truth


def conflicts(code, trans):
    # 键只读旧记录和输入点。输出是含新交付的整条新记录。
    table, owner, bad = {}, {}, []
    for h, children in trans.items():
        for y, nxt in children.items():
            key = (code[h], y)
            old = owner.setdefault(key, h)
            if table.setdefault(key, code[nxt]) != code[nxt]:
                bad.append([scan.digits(old), scan.digits(h), y, table[key], code[nxt]])
    return table, bad


def encode(block, goals, trans):
    # 不同答案异码。同答案按末点分组，共同输入若会迫使异答就禁止同色。
    # 只求上界，最优性须再看共用 y 的强制区分数。
    static, online = {}, {}
    groups = group(block, goals.get)
    offset = 0
    for index, q in enumerate(sorted(groups)):
        by_x = group(groups[q], lambda h: h[-1])
        colors = {}
        for x in sorted(by_x):
            h = by_x[x][0]
            used = set()
            for t, color in colors.items():
                k = by_x[t][0]
                if any(goals[trans[h][y]] != goals[trans[k][y]]
                       for y in trans[h].keys() & trans[k].keys()):
                    used.add(color)
            colors[x] = next(i for i in range(len(used) + 1) if i not in used)
            for v in by_x[x]:
                static[v], online[v] = index, offset + colors[x]
        offset += max(colors.values()) + 1
    return static, online


def solve(e, case, rows, trans, obs, truth):
    mode, query = case
    p = {h: obs[h][:2 if mode == "P" else 3] for h in rows}
    q = {h: answer(*truth[h], query) for h in rows}
    blocks = group(rows, p.get)
    ranks = [{}, {}]
    static_lb = dynamic_lb = 0
    for base, block in blocks.items():
        for target, mapping in zip(ranks, encode(block, q, trans)):
            target.update(mapping)
        # 不同本期答案强制异码。固定一个共同输入 y 时，
        # 同时能出现的 (本期答案, 下期答案) 也强制异码。
        by_q = group(block, q.get)
        if len(by_q) > static_lb:
            static_lb = len(by_q)
            sw = [base, [[scan.digits(v[0]), k] for k, v in sorted(by_q.items())]]
        for y in range(8):
            pairs = {(q[h], q[trans[h][y]]): scan.digits(h) for h in block if y in trans[h]}
            if len(pairs) > dynamic_lb:
                dynamic_lb = len(pairs)
                dw = [base, y, [[v, *k] for k, v in sorted(pairs.items())]]
    if dynamic_lb <= static_lb:
        dynamic_lb, dw = static_lb, sw
    codes = [{h: (p[h], rank[h]) for h in rows} for rank in ranks]
    ub = [max(rank.values()) + 1 for rank in ranks]
    decode_bad = []
    for i, code in enumerate(codes):
        decoder = {}
        for h in rows:
            if decoder.setdefault(code[h], q[h]) != q[h]:
                decode_bad.append([i, scan.digits(h)])
    largest = max(blocks.values(), key=len)
    e.observe("storage", ub == [static_lb, dynamic_lb] and not decode_bad, key=case,
              evidence={"lower": [static_lb, dynamic_lb], "upper": ub,
                        "bits": [(n - 1).bit_length() for n in ub],
                        "static": sw, "online": dw, "decode_bad": decode_bad,
                        "blocks": len(blocks), "largest": list(map(scan.digits, largest)),
                        "max_histories": len(largest),
                        "answer_histogram": sorted(Counter(len({q[h] for h in b})
                                                            for b in blocks.values()).items())})
    table0, first = conflicts(codes[0], trans)
    table, bad = conflicts(codes[1], trans)
    # 从初态重放，额外码用表，基础交付独立由 S、D、y 更新。
    reached = {(0,): codes[1][(0,)]}
    replays = []
    for h in rows[1:]:
        prev, y = reached[h[:-1]], h[-1]
        got = table[prev, y]
        reached[h] = got
        if got != codes[1][h] or got[0] != append_point(prev[0], y):
            replays.append(scan.digits(h))
    e.observe("step", not bad and not replays and len(reached) == 112, key=case,
              evidence={"updates": len(reached)-1, "static_first_conflict": first[:1],
                        "distinct_inputs": [len(table0), len(table)],
                        "conflicts": bad, "replay_bad": replays})
    # 正控制。禁用最高有效位，若有额外位，必有读错或更新冲突。
    low = (ub[1] - 1).bit_length()
    if low:
        shrunk = {h: (p[h], ranks[1][h] % (1 << (low - 1))) for h in rows}
        merged = [[scan.digits(a), scan.digits(b)] for a, b in combinations(rows, 2)
                  if shrunk[a] == shrunk[b] and q[a] != q[b]]
        _, fail = conflicts(shrunk, trans)
        control = bool(merged or fail)
        witness = [merged[:1], fail[:1]]
    else:
        # 零附加位时抹掉交付中的末点作阳性对照。
        merged = [[scan.digits(a), scan.digits(b)] for a, b in combinations(rows, 2)
                  if p[a][:2] == p[b][:2] and q[a] != q[b]]
        control, witness = bool(merged), merged[:1]
    e.observe("erase", control, key=case, evidence={"bits": low, "witness": witness})
    return ranks


def main():
    with Experiment(__file__, goal="求六格最少附加位，区分静态查询与逐步复用",
                    scope="Q₃ 自 0 出发全部非空简单路。仅合法新点输入，含已死及进入死路的步",
                    method="DFS 与排列对账，按答案分组，固定共同新点求下界，着色编码后查表重放",
                    inputs=[scan.__file__]) as e:
        e.register("domain", "112 条历史、18 条满路、88 条可延、111 条转移")
        e.register("cross", "满路截断和方向查重逐步同答，前驱与历史倒数第二点同答")
        e.register("calibrate", "0132 与 0231 同 P 同前驱，能接 6 有别。01376 接 2 仍死")
        e.register("storage", "静态及在线编码分别达到静态与共同输入所证下界，逐条正确解码", keys=CASES)
        e.register("step", "从初态按旧记录与新点重放全部 111 步，含交付、额外码", keys=CASES)
        e.register("erase", "在线抹一位即破坏解码或更新，零附加位时改抹末点", keys=CASES)
        data = model(e)
        rows, trans, obs, truth = data
        all_ranks = [solve(e, c, *data) for c in CASES]
        e.note("码表。每行依次为历史 S D x C R 六格静态码 六格在线码。空 C 用 -，初态 R 用 -。"
               "六格顺序 P 下 C R CR，P+ 下 C R CR。转移读上一行对应记录与新增点，按实际父子前缀配表。",
               evidence=[" ".join([scan.digits(h), *obs[h], truth[h][0] or "-", truth[h][1],
                                   *(scan.digits(r[i][h] for r in all_ranks) for i in (0, 1))])
                         for h in rows])
    result = read_result(e.path, run_id=e.run_id, sha256=e.sha256)
    for row in result["observations"]:
        if row["name"] == "storage":
            v = row["evidence"]
            print(row["key"], v["lower"], v["upper"], v["bits"], v["max_histories"])
    return e.exit_code


if __name__ == "__main__":
    sys.exit(main())
