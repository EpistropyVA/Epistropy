import sys; sys.stdout.reconfigure(encoding='utf-8')
import itertools, math
from collections import Counter

def lattice(kind,R=3):
    pts=[]
    for c in itertools.product(range(-R,R+1),repeat=3):
        pts.append(tuple(float(x) for x in c))
        if kind=='BCC': pts.append(tuple(x+0.5 for x in c))
        if kind=='FCC':
            for d in [(0,.5,.5),(.5,0,.5),(.5,.5,0)]:
                pts.append(tuple(a+b for a,b in zip(c,d)))
    return pts

def multiplicity(kind, cands, tol=1e-9):
    pts=lattice(kind)
    out=Counter(); detail={}
    for q in cands:
        ds=sorted((sum((a-b)**2 for a,b in zip(q,p)),p) for p in pts)
        m=ds[0][0]
        k=sum(1 for d,_ in ds if abs(d-m)<tol)
        out[k]+=1
        detail.setdefault(k,(q,[p for d,p in ds if abs(d-m)<tol]))
    return out,detail

print("="*74)
print("最大交叠重数 = Voronoi 胞腔顶点处相遇的胞腔数")
print("="*74)

# SC：顶点候选 = 半整数格点偏移（立方体角）
sc_cands=[(0.5,0.5,0.5)]  # 立方 Voronoi 的顶点（相对格点在半整数处）
o,d=multiplicity('SC',sc_cands)
print("\nSC  查询点 %s"%(sc_cands[0],))
print("  等距最近格点数 = %d"%list(o.keys())[0])
print("  它们是: %s"%(sorted(d[list(o.keys())[0]][1]),))

# BCC：Voronoi = 截角八面体，顶点在 (0,±1/4,±1/2) 的置换处
bcc_cands=[]
for p in set(itertools.permutations([0,0.25,0.5])):
    for s in itertools.product([1,-1],repeat=3):
        bcc_cands.append(tuple(a*b for a,b in zip(p,s)))
bcc_cands=sorted(set(bcc_cands))
o,d=multiplicity('BCC',bcc_cands)
print("\nBCC 查询 %d 个截角八面体顶点候选"%len(bcc_cands))
print("  重数分布 =",dict(o))
kmax=max(o)
print("  最大重数 = %d"%kmax)
print("  示例顶点 %s 处相遇的格点: %s"%(d[kmax][0],sorted(d[kmax][1])))

# FCC 对照
fcc_cands=[]
for p in set(itertools.permutations([0.5,0.5,0.5])):
    fcc_cands.append(p)
fcc_cands+= [(0.25,0.25,0.25),(0.5,0.25,0.25),(0.5,0.5,0.25)]
o,d=multiplicity('FCC',fcc_cands)
print("\nFCC 对照 重数分布 =",dict(o),"  最大 =",max(o))

print()
print("="*74)
print("对账")
print("="*74)
print("  Lebesgue 下界 (3D): n+1 = 4")
print("  SC  最大重数 = 8 = 2³   ⟹ 比下界多 8/4 = 2 倍 = **多一位 (一个 S⁰)**")
print("  BCC 最大重数 = 4        ⟹ **恰好达到 Lebesgue 下界**")
print()
print("  ⟹ ✅ 上一轮的猜测坐实: BCC 是达到理论最省覆盖的那个，SC 不是")
print("  ⟹ SC 多付的那一位买到了什么？ 看它 8 个胞腔的身份:")
print("     SC 顶点处 8 个立方体 = 八个符号选择 (±,±,±) = **𝔽₂³ / 八卦限**")
print("     BCC 顶点处 4 个胞腔  = 无 ℤ₂³ 结构 (4 = 2², 但不是坐标符号)")
print("  ⟹ **SC 多付一位，买到的是『八卦限 = 可寻址的原点选择』**")
print()
print("  ⚠ 量纲自查 (R2): 这个『+1』是**位数** +1 (8=2×4)")
print("     而 Fano 的『+1』是**元素个数** +1 (8=7+1)")
print("     ⟹ **两个 +1 量纲不同，不得并账**")
