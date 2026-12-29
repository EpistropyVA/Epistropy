"""小复算。顶点 i 用 1<<(i-1) 表示，单形 s 用顶点掩码，复形用各 1<<s 的并。

结果文件中 K、L、X 均用复形掩码。空面默认在内，不占位。
运行 python -X utf8 -B 脚本/系统论/有限模型/links.py
"""
from itertools import combinations, product
from pathlib import Path
import sys

_scripts = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_scripts))
from experiment import Experiment


def bits(mask):
    while mask:
        b = mask & -mask
        yield b
        mask ^= b


def faces(K):
    return (b.bit_length() - 1 for b in bits(K))


def boundary(s):
    if s.bit_count() == 1:
        return 0
    return sum(1 << (s ^ b) for b in bits(s))


BD = [boundary(s) for s in range(32)]


def rank(columns, omit=0):
    pivots = {}
    for s in faces(columns):
        v = BD[s] & ~omit
        while v:
            p = v.bit_length()
            if p not in pivots:
                pivots[p] = v
                break
            v ^= pivots[p]
    return len(pivots)


def legal(K, L):
    # 相对链复形所有次数直和。∂²=0，故无同调当且仅当核与像等维。
    relative = K ^ L
    return 2 * rank(relative, L) == relative.bit_count()


def subcomplexes(K):
    # 真面掩码必小于单形掩码，按升序逐一决定纳入或略过。
    family = [0]
    for s in faces(K):
        family += [A | (1 << s) for A in family if not BD[s] & ~A]
    return family[1:]


def choices(items):
    for r in range(len(items) + 1):
        yield from combinations(items, r)


def count_subcomplexes(K):
    # 独立核计。逐个非空顶点集选边，每个三边齐全且在 K 内的三角形可独立选。
    vertices, edges, triangles = [[s for s in faces(K) if s.bit_count() == r]
                                 for r in (1, 2, 3)]
    count = 0
    for V in choices(vertices):
        if V:
            for E in choices([e for e in edges if not e & ~sum(V)]):
                count += 2 ** sum(sum(not e & ~t for e in E) == 3 for t in triangles)
    return count


def next_complex(d, n, K, L):
    q = 1 << n
    return K | (1 << q) | sum(1 << (q | s) for s in faces(L) if s.bit_count() <= d)


def top(K, d):
    return sum(1 << s for s in faces(K) if s.bit_count() == d + 1)


def pure(K, d):
    facets = [s for s in faces(K) if not any(s != t and not s & ~t for t in faces(K))]
    return all(s.bit_count() == d + 1 for s in facets)


def calibration(e):
    # 单边固定顶点 1,2。满接成三边环，单端接成三点路径，路径有六棵非空子树。
    edge = (1 << 1) | (1 << 2) | (1 << 3)
    for label, L, expected in [("全边", edge, 1), ("单端", 1 << 1, 6)]:
        X = next_complex(1, 2, edge, L)
        permitted = [M for M in subcomplexes(X) if legal(X, M)]
        e.observe("control", legal(edge, L) and len(permitted) == expected
                  and X in permitted and top(X, 1).bit_count() == (3 if L == edge else 2),
                  key=label, evidence={"X": X, "合法下期": permitted})
    endpoints = (1 << 1) | (1 << 2)
    e.observe("control", not legal(edge, endpoints), key="仅两端应拒",
              evidence={"K": edge, "L": endpoints, "合法": legal(edge, endpoints)})


def main():
    with Experiment(__file__, goal="复算首期截断顶维及下期唯一性",
                    scope="F₂，d=1,2，K 顶点固定 1..n，1≤n≤4，dim K≤d，L 和下期 M 为含顶点子复形",
                    method="逐面增列所有子复形，顶点边组合计数核覆盖，按相对边界矩阵秩判两期合法") as e:
        keys = list(product((1, 2), range(1, 5)))
        e.register("control", "单边校准", keys=["全边", "单端", "仅两端应拒"])
        e.register("coverage", "K、L、M 各域无重复且独立计数相符，所有全接均合法", keys=keys)
        e.register("H", "对每个合法 L，dim H_d(X)=f_d(L)", keys=keys)
        e.register("unique", "对每个合法 L，下期仅全接合法 ⇔ L=K 且 K 纯 d 维", keys=keys)
        calibration(e)
        totals = dict.fromkeys(("K", "L", "合法L", "M", "合法M", "唯一"), 0)
        for d, n in keys:
            counts = dict.fromkeys(totals, 0)
            coverage_errors, h_errors, u_errors = [], [], []

            def checked(A):
                family = subcomplexes(A)
                expected = count_subcomplexes(A)
                if len(family) != expected or len(set(family)) != expected or A not in family:
                    coverage_errors.append([A, len(family), len(set(family)), expected])
                return family

            ambient = sum(1 << s for s in range(1, 1 << n) if s.bit_count() <= d + 1)
            required = sum(1 << (1 << i) for i in range(n))
            for K in checked(ambient):
                if K & required != required:
                    continue
                counts["K"] += 1
                for L in checked(K):
                    counts["L"] += 1
                    if not legal(K, L):
                        if K == L:
                            coverage_errors.append(["拒全接", K])
                        continue
                    counts["合法L"] += 1
                    X = next_complex(d, n, K, L)
                    T = top(X, d)
                    h, f = T.bit_count() - rank(T), top(L, d).bit_count()
                    if h != f:
                        h_errors.append([K, L, X, h, f])
                    candidates = checked(X)
                    permitted = [M for M in candidates if legal(X, M)]
                    counts["M"] += len(candidates)
                    counts["合法M"] += len(permitted)
                    if X not in permitted:
                        coverage_errors.append(["下期拒全接", K, L, X])
                    unique = permitted == [X]
                    counts["唯一"] += int(unique)
                    if unique != (L == K and pure(K, d)):
                        u_errors.append([K, L, X, unique, permitted[:2]])
            e.observe("coverage", not coverage_errors and 0 < counts["K"] <= counts["合法L"],
                      key=(d, n), evidence={"计数": counts, "异常": coverage_errors})
            e.observe("H", not h_errors, key=(d, n),
                      evidence={"合法L": counts["合法L"], "失配 K,L,X,h,f": h_errors})
            e.observe("unique", not u_errors, key=(d, n),
                      evidence={"合法L": counts["合法L"], "唯一": counts["唯一"],
                                "失配 K,L,X,实测唯一,合法M前二": u_errors})
            for k in totals:
                totals[k] += counts[k]
        e.note("合计按 (d,n,K)、(d,n,K,L)、(d,n,K,L,M) 分别计数，唯一按合法 L 计", evidence=totals)
    return e.exit_code


if __name__ == "__main__":
    sys.exit(main())
