"""W² 残差迁移全链 ⚠ᵃ 更正用：𝔽₂³ 的 2-flat 在 8 点与 7 点（去原点）上各给几个 4 点 3-胞、覆盖几张三角面。
预注册：P1 2-flat 共 14（7 过原点）· P2 8 点上 14×4=56 张三角面各覆盖 1 次 · P3 7 点上 4 点者恰 7 个，覆盖 28 张、各 1 次
· P4 被覆盖的 28 张 ＝ 非共线三元组（35 − 7 条 Fano 线）· P5 过原点的 7 个去原点后是 Fano 线
对照（须 FAIL）：C1 声称 7 点上有 14 个 4 点 2-flat"""
from itertools import combinations
from collections import Counter
P=list(range(8))
flats=set()
for a in P:
    for u in range(1,8):
        for v in range(1,8):
            if u!=v:
                flats.add(frozenset({a,a^u,a^v,a^u^v}))
flats=[f for f in flats if len(f)==4]
through0=[f for f in flats if 0 in f]
R={}
R['P1']=(len(flats)==14 and len(through0)==7)
c8=Counter(t for f in flats for t in combinations(sorted(f),3))
R['P2']=(len(c8)==56 and set(c8.values())=={1})
seven=[f for f in flats if 0 not in f]
c7=Counter(t for f in seven for t in combinations(sorted(f),3))
R['P3']=(len(seven)==7 and len(c7)==28 and set(c7.values())=={1})
nz=range(1,8); trip=list(combinations(nz,3))
lines={t for t in trip if t[0]^t[1]^t[2]==0}
R['P4']=(set(c7)==set(trip)-lines and len(lines)==7)
R['P5']=({tuple(sorted(f-{0})) for f in through0}==lines)
R['C1(须FAIL)']=(len([f for f in flats if 0 not in f])==14)
for k,v in R.items(): print(k,'PASS' if v else 'FAIL')
