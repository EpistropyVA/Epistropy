"""四面体复算。用有序元组的删顶与左插建整数矩阵，列为输入。"""
from itertools import combinations, product
from pathlib import Path
import sys

import numpy as np

_scripts = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_scripts))
from experiment import Experiment


V = (1, 2, 3, 4)
faces = [s for k in range(5) for s in combinations(V, k)]
eye = np.eye(16, dtype=np.int64)


def matrices():
    E = np.zeros((4, 16, 16), dtype=np.int64)
    I = np.zeros_like(E)
    for col, s in enumerate(faces):
        for j, v in enumerate(s):
            row = faces.index(s[:j] + s[j+1:])
            I[v-1, row, col] = (-1)**j
        for v in V:
            if v in s:
                continue
            word = (v,) + s
            inversions = sum(x > y for x, y in combinations(word, 2))
            row = faces.index(tuple(sorted(word)))
            E[v-1, row, col] = (-1)**inversions
    B = E + I
    omega = B[0] @ B[1] @ B[2] @ B[3]
    return I.sum(axis=0), np.concatenate((E - I, omega @ B))


def residual(x, y, same):
    return x @ y + y @ x + (2 * eye if same else 0)


def main():
    with Experiment(__file__, goal="核四面体反交换式与翻址",
                    scope="含空面 16 列，8 个 Γ，64 有序对",
                    method="删顶取交替号，左插取逆序号，整数矩阵相乘") as e:
        pairs = list(product(range(1, 9), repeat=2))
        e.register("control", "反转 Γ₁ 空面列破坏平方式，反转 ∂ 单点 1 列破坏边界平方")
        e.register("cal", "Γᵢ 空面到正单点，单点到负空面，∂ 单点到正空面", keys=V)
        e.register("boundary", "增广边界平方为零")
        e.register("Cl", "Γ 反交换子等于负二倍 Kronecker δ 乘单位矩阵", keys=pairs)
        e.register("flip", "前四翻指定顶，后四翻其余三顶，系数 ±1",
                   keys=product(range(1, 9), faces))
        d, G = matrices()
        bad, broken = G[0].copy(), d.copy()
        bad[:, 0] *= -1
        broken[:, 1] *= -1
        errors = [int(np.count_nonzero(r)) for r in
                  (residual(bad, bad, True), broken @ broken)]
        e.observe("control", all(errors), evidence={"非零元素数": errors})
        for i in V:
            m = G[i-1]
            cols = [m[:, 0], m[:, i], d[:, i]]
            e.observe("cal", np.array_equal(cols, [eye[i], -eye[0], eye[0]]),
                      key=i, evidence=np.array(cols).tolist())
        n = int(np.count_nonzero(d @ d))
        e.observe("boundary", n == 0, evidence={"非零元素数": n})
        checked_pairs, checked_columns = [], []
        for a, b in pairs:
            r = residual(G[a-1], G[b-1], a == b)
            n = int(np.count_nonzero(r))
            e.observe("Cl", n == 0, key=(a, b), evidence={"残差非零元素数": n})
            checked_pairs.append((a, b))
        for a, m in enumerate(G, 1):
            flip = {a} if a <= 4 else set(V) - {a-4}
            for col, s in enumerate(faces):
                actual = [(faces[j], int(v)) for j, v in enumerate(m[:, col]) if v]
                ok = (len(actual) == 1 and abs(actual[0][1]) == 1
                      and set(actual[0][0]) == set(s) ^ flip)
                e.observe("flip", ok, key=(a, s), evidence={"像": actual})
                checked_columns.append((a, tuple(s)))
        # 独立列出实际提交的键。重复、漏项及多余键另验，不从预测值填写次数。
        wanted_pairs = {(a, b) for a in range(1, 9) for b in range(1, 9)}
        wanted_columns = {(a, tuple(v for v in V if mask & (1 << (v - 1))))
                          for a in range(1, 9) for mask in range(1 << len(V))}
        groups = {}
        for name, seen, wanted in (("Cl", checked_pairs, wanted_pairs),
                                   ("flip", checked_columns, wanted_columns)):
            actual = set(seen)
            groups[name] = {"实交": len(seen), "不同键": len(actual),
                            "重复": len(seen) - len(actual),
                            "少交": sorted(wanted - actual), "多交": sorted(actual - wanted)}
            if actual != wanted or len(actual) != len(seen):
                raise ValueError((name, groups[name]))
        e.note("按完成观察的键核覆盖，另以顶点掩码生成应到胞址",
               evidence={"输入": {"生成元": len(G), "顶点": list(V), "胞址": len(faces)},
                         "实测": groups})
    return e.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
