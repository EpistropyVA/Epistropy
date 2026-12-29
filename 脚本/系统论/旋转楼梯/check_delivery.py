"""有名扇形与四角投影的有限复验。运行 python -X utf8 check_delivery.py。

原件 O=-1，P_j=j。投影保留 O，P_j 变成 j mod 4，绕行边取朝向 (3,0)。
S1 固定一条 R_n，只加已走过的不同外沿边，每条给一个系数。
S2 先测有名路径前缀，再允许任意次序每次交一张尚未交过的面。
反例已知，n=2..8 七项强断言预期为假。
另验零片和一片仅有平凡排列，单径判据限于有名原件。
"""
from fractions import Fraction
from itertools import permutations, product
from math import factorial
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiment import Experiment

O = -1
NS = range(9)
MODES = ("原件", "四角")


def collect(terms):
    """整数链，键为定向单形。保留负系数，空元组表示增广生成元。"""
    result = {}
    for simplex, coefficient in terms:
        result[simplex] = result.get(simplex, 0) + coefficient
    return {s: k for s, k in result.items() if k}


def subtract(a, b):
    return collect([*a.items(), *((s, -k) for s, k in b.items())])


def boundary(chain):
    return collect((s[:i] + s[i+1:], (-1)**i * k)
                   for s, k in chain.items() for i in range(len(s)))


def cone(chain):
    return collect(((O,) + s, k) for s, k in chain.items() if O not in s)


def D(chain):
    return collect([*boundary(chain).items(), *cone(chain).items()])


def show(chain):
    return [[list(s), k] for s, k in sorted(chain.items())]


def solve_binary(points, edges):
    """直接把端点逐个翻转，与整数链实现分开。位串从第一条边开始。"""
    solutions, tried = [], 0
    for bits in product((0, 1), repeat=len(edges)):
        tried += 1
        odd = {O, points[-1]}
        for bit, (a, b) in zip(bits, edges):
            if bit:
                odd.symmetric_difference_update((a, b))
        if odd == {O, points[0]}:
            solutions.append("".join(map(str, bits)))
    return solutions, tried


def incidence_rank(points, edges):
    """顶点×外沿边的整数关联矩阵，在有理数上精确消元。"""
    rows = [[Fraction((b == v) - (a == v)) for a, b in edges]
            for v in dict.fromkeys(points)]
    r = 0
    for col in range(len(edges)):
        pivot = next((i for i in range(r, len(rows)) if rows[i][col]), None)
        if pivot is None:
            continue
        rows[r], rows[pivot] = rows[pivot], rows[r]
        div = rows[r][col]
        rows[r] = [x / div for x in rows[r]]
        for i in range(r + 1, len(rows)):
            m = rows[i][col]
            rows[i] = [x - m*y for x, y in zip(rows[i], rows[r])]
        r += 1
    return r


def check_fan(e, mode, n):
    p = [i if mode == "原件" else i % 4 for i in range(n + 1)]
    walk = list(zip(p, p[1:]))
    edges = list(dict.fromkeys(walk))
    triangles = [(O, a, b) for a, b in walk]
    omega = {(p[0],): 1, (O,): -1}
    basis = {(), (O,), *((v,) for v in p), *((O, v) for v in p),
             *edges, *triangles}
    key = (mode, n)
    loop = mode == "四角" and n >= 4
    answers, tried = solve_binary(p, edges)
    expected = "1" * n if not loop else "1" * (n % 4) + "0" * (4 - n % 4)
    wanted = {expected}
    if loop:
        wanted.add("".join("1" if b == "0" else "0" for b in expected))
    edge_count = min(n, 4) if mode == "四角" else n
    e.observe("S1-F2", set(answers) == wanted and tried == 2**edge_count,
              key=key, evidence={"边": edges, "枚举": tried, "解": answers})
    if mode == "四角" and n in (3, 4):
        e.observe("校准", answers == {3: ["111"], 4: ["0000", "1111"]}[n],
                  key=n, evidence={"解": answers, "枚举": tried})
    rank = incidence_rank(p, edges)
    cycle = {edge: 1 for edge in edges}
    cycle_ok = not loop or (len(cycle) == 4 and not boundary(cycle))
    e.observe("S1-Z", len(edges) - rank == int(loop) and cycle_ok, key=key,
              evidence={"列": len(edges), "秩": rank, "核秩": len(edges)-rank,
                        "全边和的边界": show(boundary(cycle))})

    errors = []
    for s in sorted(basis):
        unit = {s: 1}
        if (D(D(unit)) != unit or boundary(boundary(unit)) or cone(cone(unit))
                or not set(D(unit)) <= basis):
            errors.append(s)
    e.observe("S2-D2", not errors and len(basis) == 2*len(set(p)) + 2*len(edges) + 2,
              key=key, evidence={"增广基数": len(basis), "坏列": errors})

    xs = []
    for t, v in enumerate(p):
        # X 从外沿逐步构造，重复经过投影边时累加次数。右端另由三角形列表构造。
        g = collect((edge, 1) for edge in walk[:t])
        x = subtract({(O, v): 1}, g)
        xs.append(x)
        target = subtract(omega, collect((s, 1) for s in triangles[:t]))
        residual = subtract(D(x), target)
        e.observe("S2-X", boundary(x) == omega and not residual, key=(*key, t),
                  evidence={"X": show(x), "∂X": show(boundary(x)), "DX减目标": show(residual)})
        if t:
            step = D(subtract(xs[t-1], x))
            e.observe("S2-step", step == {triangles[t-1]: 1}, key=(*key, t),
                      evidence={"交付": show(step)})
    if loop:
        # 少算一圈 G 即给 X 加回一圈。n=4 时直接回到 R₀。
        y = collect([*xs[-1].items(), *cycle.items()])
        delta = subtract(D(y), D(xs[-1]))
        e.observe("投影变异", boundary(y) == omega and y == xs[n-4] and len(delta) == 4
                  and all(len(s) == 3 and k == 1 for s, k in delta.items()),
                  key=n, evidence={"Y": show(y), "Y减X": show(subtract(y, xs[-1])),
                                   "DY减DX": show(delta)})
    if mode == "原件":
        check_orders(e, n, triangles, omega, xs)
    elif n == 4:
        check_reverse(e, triangles, omega, xs)


def check_reverse(e, triangles, omega, xs):
    """同一有名四片倒序交付，只在四角投影中检查单径。模二消去两次同向的 R₀。"""
    for ring in ("Z", "F2"):
        def reduce_chain(c):
            return c if ring == "Z" else {s: 1 for s, a in c.items() if a % 2}

        def radii(c):
            return sorted([s[1], a] for s, a in c.items() if s[0] == O)

        history = [xs[0]]
        valid = True
        for face in reversed(triangles):
            y = reduce_chain(subtract(history[-1], boundary({face: 1})))
            valid &= reduce_chain(boundary(y)) == reduce_chain(omega)
            valid &= reduce_chain(D(subtract(history[-1], y))) == {face: 1}
            history.append(y)
        forward = list(map(reduce_chain, xs))
        reverse_radii = list(map(radii, history))
        unique = all(len(v) == 1 for v in reverse_radii)
        expected = [[[0, 1]]] + [([[0, 2], [j, -1]] if ring == "Z" else [[j, 1]])
                                  for j in (3, 2, 1)] + [[[0, 1]]]
        ok = (valid and history[-1] == forward[-1] and history[1] != forward[1]
              and all(len(radii(c)) == 1 for c in forward)
              and reverse_radii == expected and unique == (ring == "F2"))
        e.observe("四角倒序", ok, key=ring,
                  evidence={"面号": [4, 3, 2, 1], "含起点逐步径向": reverse_radii,
                            "倒序逐步单径": unique, "正倒序同终态": history[-1] == forward[-1]})


def check_orders(e, n, triangles, omega, xs):
    """放宽到任意面次序。独立枚举子集状态、每次加一面的转移和完整排列。"""
    ys = {}
    for mask in range(1 << n):
        faces = {s: 1 for j, s in enumerate(triangles) if mask & (1 << j)}
        ys[mask] = subtract(xs[0], boundary(faces))
    good = {m for m, y in ys.items() if boundary(y) == omega}
    prefixes = [m for m in good if ys[m] in xs]
    # 不预指定径向边的终点或系数，只数非零径向边。
    single = {m for m in good if sum(s[0] == O for s in ys[m]) == 1}
    ok_moves = {(m, j) for m in good for j, face in enumerate(triangles)
                if not m & (1 << j) and (m | (1 << j)) in good
                and D(subtract(ys[m], ys[m | (1 << j)])) == {face: 1}}
    e.observe("变异覆盖", len(good) == 2**n and sorted(prefixes) == [2**t-1 for t in range(n+1)]
              and len(ok_moves) == n * (2**n) // 2, key=n,
              evidence={"同界子集": len(good), "前缀": len(prefixes),
                        "非前缀": len(good)-len(prefixes), "单张转移": len(ok_moves)})
    if n >= 2:
        y = ys[2]
        e.observe("跳步", boundary(y) == omega and y not in xs
                  and D(subtract(xs[0], y)) == {triangles[1]: 1}, key=n,
                  evidence={"R₀−∂T₂": show(y), "边界": show(boundary(y)),
                            "首张": show(D(subtract(xs[0], y)))})
    passed, ordered, radial, example = 0, 0, [], None
    for order in permutations(range(n)):
        m = 0
        one_radial = m in single
        for j in order:
            if (m, j) not in ok_moves:
                break
            m |= 1 << j
            one_radial &= m in single
        else:
            if ys[m] == xs[-1]:
                passed += 1
                if one_radial:
                    radial.append([j + 1 for j in order])
                if order == tuple(range(n)):
                    ordered += 1
                elif example is None:
                    example = [j + 1 for j in order]
    e.observe("排列覆盖", passed == factorial(n) and ordered == 1, key=n,
              evidence={"同界且终点一致": passed, "按实序": ordered})
    e.observe("一条径向边", single == set(prefixes) and radial == [list(range(1, n+1))],
              key=n, evidence={"一条径向边的子集掩码": sorted(single), "合格面排列": radial})
    if n >= 2:
        # 不能靠漏掉全部排列来“命中”负对照。另沿实测反例执行，要求中途出现多径。
        y, counts, trace = xs[0], [], []
        for index in example or []:
            face = triangles[index-1]
            z = subtract(y, boundary({face: 1}))
            counts.append(sum(s[0] == O for s in z))
            trace.append(boundary(z) == omega and D(subtract(y, z)) == {face: 1})
            y = z
        natural = list(range(1, n+1))
        ok = (sorted(example or []) == natural and example != natural and y == xs[-1]
              and all(trace) and any(c > 1 for c in counts))
        e.observe("反例重放", ok, key=n, evidence={"异序面号": example, "逐步径数": counts,
                                             "逐步同界且读出本片": trace, "同终态": y == xs[-1]})
    e.observe("强断言" if n >= 2 else "平凡排列", passed == ordered == 1, key=n,
              evidence={"逐步同界且终点一致": passed, "按实序": ordered,
                        "反例面号": example})


def main():
    with Experiment(__file__, goal="核查外沿补法、增广锥算子与同界能否强制单张交付的实序",
                    scope="n=0..8，有名路径与四角投影。全排列检验限原件，各有名面各交一次。四角另验四片倒序。",
                    method="F₂ 穷举外沿子集，整数链直接删点与添顶，精确关联秩，原件穷举面排列") as e:
        fans = list(product(MODES, NS))
        e.register("平凡排列", "零片和一片各只有一个排列，含空排列", keys=(0, 1))
        e.register("强断言", "放宽后逐步同界、每次一张、各面各一次且终点一致即可强制实序",
                   keys=range(2, 9), expect=False)
        e.register("反例重放", "实测异序各面恰交一次，逐步同界、同终态且中途出现多径", keys=range(2, 9))
        e.register("四角倒序", "四角投影正倒序同终态，倒序交片在模二下逐步单径，整数中间三步各有两径",
                   keys=("Z", "F2"))
        e.register("校准", "四角 n=3 只取全边，n=4 空与全边均可", keys=(3, 4))
        e.register("S1-F2", "原件唯一，投影首次闭环起有两解", keys=fans)
        e.register("S1-Z", "外沿整核秩在投影闭环后为一，全边和生成，其余为零", keys=fans)
        e.register("S2-D2", "增广基逐列满足 D²=I，∂²=h²=0，D 保持在基内", keys=fans)
        e.register("S2-X", "∂X_t=Ω 且 DX_t=Ω−ΣT_j，Ω=[P₀]−[O]",
                   keys=[(m, n, t) for m, n in fans for t in range(n+1)])
        e.register("S2-step", "D(X_{t−1}−X_t)=T_t",
                   keys=[(m, n, t) for m, n in fans for t in range(1, n+1)])
        e.register("投影变异", "投影少给一圈外沿仍同界，D 像相差四张面", keys=range(4, 9))
        e.register("变异覆盖", "全部面子集同界，恰 n+1 个对应前缀，每次添一张交付该面", keys=NS)
        e.register("跳步", "R₀−∂T₂ 同界，首张 T₂，状态不属于规定前缀", keys=range(2, 9))
        e.register("排列覆盖", "n! 条排列逐步同界且终点一致，只有一条按实序", keys=NS)
        e.register("一条径向边", "原件面排列每步限一条非零径向边，无须指定终点即可强制实序", keys=NS)
        for mode, n in fans:
            check_fan(e, mode, n)
    return e.exit_code


if __name__ == "__main__":
    sys.exit(main())
