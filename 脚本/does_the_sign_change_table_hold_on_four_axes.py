"""核对 W³ 正文「四轴读法：定向即核轴翻转」表，并补「半圈数」一格。

算什么：O_h 的 48 个 3x3 带符号置换矩阵 g，在四条体对角
t1=(1,1,1) t2=(1,-1,-1) t3=(-1,1,-1) t4=(-1,-1,1) 上诱导 g t_i = eps_i t_pi(i)；
四维表示 M_g e_i = eps_i e_pi(i)。逐元记 pi, eps, sgn pi, det3, det4, M_g 的 -1 特征空间维数,
该空间是否含 1=(1,1,1,1)，对合且 det4=+1 者的半圈数 = dim(-1 特征空间)/2。
辖域：只复算 `Fano—SC协边流形 W³.md` 锚「定向即核翻转」所在段的断言与表三行；
G（保 T 面集 24 元）不读面集，按正文以 sgn pi=+ 定义，并报「恰 24 个」一格。
证伪臂：t2 换代表向量 (-1,1,1)（同一直线），重跑断言 1 和 3。
预注册：校准 g=diag(-1,1,1) 先 assert；断言 1-6 各报计数；证伪臂预期断言 1 FAIL，
若仍 PASS 照报，不修脚本迁就。
"""
import itertools
import numpy as np

T0 = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
T1 = [(1, 1, 1), (-1, 1, 1), (-1, 1, -1), (-1, -1, 1)]  # t2 翻号

def O_h():
    out = []
    for p in itertools.permutations(range(3)):
        for s in itertools.product([1, -1], repeat=3):
            g = np.zeros((3, 3), int)
            for i in range(3):
                g[p[i], i] = s[i]
            out.append(g)
    return out

def perm_sign(p):
    s = 1
    p = list(p)
    for i in range(len(p)):
        while p[i] != i:
            j = p[i]
            p[i], p[j] = p[j], p[i]
            s = -s
    return s

def analyze(g, T):
    Tn = [np.array(t) for t in T]
    pi, eps = [], []
    for t in Tn:
        v = g @ t
        for j, u in enumerate(Tn):
            if (v == u).all():
                pi.append(j); eps.append(1); break
            if (v == -u).all():
                pi.append(j); eps.append(-1); break
        else:
            raise RuntimeError("not on axes")
    M = np.zeros((4, 4), int)
    for i in range(4):
        M[pi[i], i] = eps[i]
    ev = 4 - np.linalg.matrix_rank(M + np.eye(4))
    one = np.ones(4, int)
    cont1 = bool((M @ one == -one).all())
    inv = bool((g @ g == np.eye(3, dtype=int)).all())
    d4 = int(round(np.linalg.det(M)))
    half = ev // 2 if (inv and d4 == 1) else None
    return dict(pi=tuple(pi), eps=tuple(eps), sgn=perm_sign(pi), d3=int(round(np.linalg.det(g))),
                d4=d4, ev=ev, c1=cont1, inv=inv, half=half, g=g,
                cons=len(set(eps)) == 1)

def kind(g):
    if not (np.abs(g) == np.eye(3, dtype=int)).all():
        return None
    n = int((np.diag(g) == -1).sum())
    return {0: "I", 1: "mirror", 2: "rot", 3: "-I"}[n]

def line(name, ok, info):
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {info}")

# ---- calibration
cal = analyze(np.diag([-1, 1, 1]), T0)
cal_ok = (cal['pi'] == (1, 0, 3, 2) and cal['sgn'] == 1 and cal['eps'] == (-1,) * 4
          and cal['d3'] == -1 and cal['ev'] == 2 and cal['c1'] and cal['half'] == 1)
print(f"CALIBRATION {'PASS' if cal_ok else 'FAIL'}: pi={cal['pi']} sgn={cal['sgn']} eps={cal['eps']} "
      f"det3={cal['d3']} dim(-1)={cal['ev']} contains1={cal['c1']} half={cal['half']}")
assert cal_ok, "calibration FAIL"

R = [analyze(g, T0) for g in O_h()]
n = len(R)

print("\n== 断言 ==")
c1 = sum(r['cons'] for r in R)
line("1 eps 对四轴一致", c1 == 48, f"{c1}/48")
c2 = sum(r['d3'] == r['eps'][0] * r['sgn'] for r in R)
line("2 det3 = eps*sgn pi", c2 == 48, f"{c2}/48")

# 3
print("3 表三行 (kind: det3, eps, dim(-1), contains1)  正文: rot(+,+,2,否) mirror(-,-,2,是) -I(-,-,4,[未写])")
exp = {"rot": (1, 1, 2, False), "mirror": (-1, -1, 2, True), "-I": (-1, -1, 4, True)}
ok3 = True
for k in ("rot", "mirror", "-I"):
    rs = [r for r in R if kind(r['g']) == k]
    cells = {(r['d3'], r['eps'][0] if r['cons'] else r['eps'], r['ev'], r['c1']) for r in rs}
    good = cells == {exp[k]}
    ok3 &= good
    print(f"   {k}: 个数={len(rs)} 读数={sorted(cells, key=str)} 正文={exp[k]} {'ok' if good else 'DIFF'}")
line("3 表三行逐格(个数 3/3/1)", ok3 and [sum(kind(r['g']) == k for r in R) for k in ("rot", "mirror", "-I")] == [3, 3, 1], "")

# 4
pure = [r for r in R if kind(r['g']) is not None]
a = sum((r['d3'] == -1) == r['c1'] for r in pure)
line("4a 纯变号元(8): det3=-1 <=> 含1", a == 8, f"{a}/8")
b = sum((r['d3'] == -1) == r['c1'] for r in R)
cex = [r for r in R if (r['d3'] == -1) != r['c1']]
from collections import Counter
cty = Counter((r['d3'], r['eps'][0], r['sgn'], r['ev'], r['c1']) for r in cex)
line("4b 全48元同命题(不算 FAIL)", b == 48, f"{b}/48 反例{len(cex)}个 类型(det3,eps,sgn,dim,含1)->个数 {dict(cty)}")

# 5
hk = {}
for r in R:
    k = kind(r['g'])
    if k in ("rot", "mirror", "-I"):
        hk.setdefault(k, set()).add(r['half'])
print(f"5 半圈数 rot/mirror/-I = {sorted(hk['rot'], key=str)}/{sorted(hk['mirror'], key=str)}/{sorted(hk['-I'], key=str)} (预期 1/1/2)")
line("5 半圈数", hk == {"rot": {1}, "mirror": {1}, "-I": {2}}, "")
dist = Counter(r['half'] for r in R if r['half'] is not None)
invs = sum(r['inv'] for r in R)
print(f"   对合总数={invs} (含 I); 其中 det4=+1 者半圈数分布(半圈数:个数)={dict(sorted(dist.items()))}; "
      f"对合但 det4=-1: {sum(r['inv'] and r['d4']==-1 for r in R)}")
for h in sorted(dist):
    print(f"     半圈{h}: sgn/d3 分布 {dict(Counter((r['sgn'], r['d3']) for r in R if r['half']==h))}")

# 6
G = [r for r in R if r['sgn'] == 1]
line("G 恰 24 个 (sgn pi=+)", len(G) == 24, f"{len(G)}; 其余 sgn=- {sum(r['sgn']==-1 for r in R)}")
c6 = sum(r['d4'] == 1 for r in G)
line("6 G 内 det4=+1", c6 == 24, f"{c6}/24")
print(f"   附: G 内 det3=eps {sum(r['d3']==r['eps'][0] for r in G)}/24")

# ---- falsification arm
print("\n== 证伪臂: t2 -> (-1,1,1) ==")
R1 = [analyze(g, T1) for g in O_h()]
f1 = sum(r['cons'] for r in R1)
line("F1 eps 对四轴一致", f1 == 48, f"{f1}/48 (基线 48/48)")
f2 = sum(r['d3'] == r['eps'][0] * r['sgn'] for r in R1 if r['cons'])
print(f"   F2(附) 一致元内 det3=eps*sgn: {f2}/{f1}")
print("F3 表三行逐格变化:")
for k in ("rot", "mirror", "-I"):
    for r0, r1 in zip(R, R1):
        if kind(r0['g']) == k:
            ch = [f for f in ('pi', 'eps', 'sgn', 'd3', 'd4', 'ev', 'c1', 'half') if r0[f] != r1[f]]
            d = np.diag(r0['g']).tolist()
            print(f"   {k} diag{d}: eps {r0['eps']}->{r1['eps']} pi {r0['pi']}->{r1['pi']} "
                  f"d4 {r0['d4']}->{r1['d4']} dim {r0['ev']}->{r1['ev']} 含1 {r0['c1']}->{r1['c1']} "
                  f"half {r0['half']}->{r1['half']} 变格={ch}")
nch = sum(any(r0[f] != r1[f] for f in ('pi', 'eps', 'd4', 'ev', 'c1', 'half')) for r0, r1 in zip(R, R1))
print(f"   48 元中任一四维读数变化者: {nch}")
