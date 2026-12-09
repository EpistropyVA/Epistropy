"""which_multiplication_ledger_values_and_flag_dims.py

算什么：两条冷读核验（`S⁰串联` d 步 B21 · B25）。
  ① 乘法账 Σ_{i=0..n} q^i（q = 2^e，n ≥ 1）在 200 以下的全体，及其奇偶。
  ② 反例：g = (123)(45) 作用于 F2^5，N = g − id 的幂 N^j 的秩序列与稳定维数，对照「稳定维数 = n − 2^m」（ord g = 6，m = 1）。
辖域：整数精确；② 只核一个反例，不扫一般 g。秩为 F2 上位运算消元，单臂。
调用方：一次性核验，产出已被 `S⁰串联` 乘法账句与「ord 含奇素因子」表行消费。
"""
import os, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
os.chdir(os.path.dirname(os.path.abspath(__file__)))

vals = set()
for e in range(1, 8):
    q, s, n = 2 ** e, 1, 0
    while True:
        n += 1
        s += q ** n
        if s >= 200:
            break
        vals.add(s)
out = [f"① Σq^i < 200 全体: {sorted(vals)}  全奇: {all(v % 2 for v in vals)}"]


def rank2(M):
    M = M.copy() % 2
    r = 0
    for c in range(M.shape[1]):
        piv = next((i for i in range(r, M.shape[0]) if M[i, c]), None)
        if piv is None:
            continue
        M[[r, piv]] = M[[piv, r]]
        for i in range(M.shape[0]):
            if i != r and M[i, c]:
                M[i] ^= M[r]
        r += 1
    return r


perm = {0: 1, 1: 2, 2: 0, 3: 4, 4: 3}  # (123)(45)，0 起
G = np.zeros((5, 5), dtype=np.int64)
for i, j in perm.items():
    G[j, i] = 1
N = (G + np.eye(5, dtype=np.int64)) % 2  # char 2：g − id ＝ g + id
P, dims = np.eye(5, dtype=np.int64), []
for _ in range(8):
    P = (P @ N) % 2
    dims.append(rank2(P))
out.append(f"② rank N^j, j=1..8: {dims}  稳定维数 {dims[-1]}  对照 n−2^m = {5 - 2}")
txt = "\n".join(out)
print(txt)
open("which_multiplication_ledger_values_and_flag_dims_results.txt", "w", encoding="utf-8").write(txt + "\n")
