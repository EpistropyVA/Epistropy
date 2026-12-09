# -*- coding: utf-8 -*-
"""
算什么：W³ 刚性摆法（`⟦锚:八卦限拼装⟧`）下 8! 个换标号 φ，按「角度锁」的两种定义各数通过者，并报 odd₂／odd₃ 分布。
  A1 := 三个中点标号（wt 2：3, 5, 6）落在轴位 —— W³ §1.7 节头「合锁 φ」的定义
  A4 := 四项内积全对上 W² §4.3（基底两两 −1/3 · e₇↔基底 −1/3 · 中点两两 0 · e₇↔中点 −1/√3）—— W³ §1.6.6 锁表「角度」行的字面
辖域：坐标由 W³ §1.6.6–§1.7 的刚性摆法重建（rigid_core.py · rigid.py），孪生面集取 FANO 在正规基 θ³ ＝ θ² ＋ 1 下 x ↦ x⁻¹ 的像；8! 全量，整数精确（内积取浮点比 ±1/3、0、±1/√3）。
读数：closed₂ 1344 · closed₃ 0 · 最小 odd₃ 32（252 个）—— 与 W³ 正文逐项同（复现闸）；A1 720 个、odd₂ ∈ {12, 36, 48, 60}；A4 36 个、odd₂ 全 48、odd₃ ∈ {40 (6), 56 (18), 64 (12)}。
来历：为核 W³ 而写（v674），后移入本目录并重跑，见 phi_results.txt。
"""
import itertools
from collections import Counter
exec(open('d:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/which_relabelings_pass_the_w3_angle_lock_under_its_two_definitions/rigid_core.py',encoding='utf-8').read())
# loc0, loc from rigid.py
src=open('d:/AI thoery/.agent/scripts/有趣的拓扑和几何的互洽/which_relabelings_pass_the_w3_angle_lock_under_its_two_definitions/rigid.py',encoding='utf-8').read()
start=src.index('def loc0'); end=src.index("print('loc0'")
exec(src[start:end])
# normal-basis GF(8): theta^3=theta^2+1 ; label bits (x,y,z) -> x*th + y*th^2 + z*th^4
# polynomial rep in th: elements as ints bit i = th^i
def pmul(a,b):
    r=0
    for i in range(3):
        if (b>>i)&1: r^=a<<i
    for i in (4,3):
        if (r>>i)&1: r^=0b1101<<(i-3)   # th^3 = th^2+1 -> x^3+x^2+1 = 0b1101
    return r
th=0b010; th2=pmul(th,th); th4=pmul(th2,th2)
def lab2poly(v):
    x,y,z=bits(v); r=0
    if x: r^=th
    if y: r^=th2
    if z: r^=th4
    return r
poly2lab={lab2poly(v):v for v in range(8)}
assert len(poly2lab)==8
print('111 ->',lab2poly(7))
pinv={a:[b for b in range(1,8) if pmul(a,b)==1][0] for a in range(1,8)}
twinN=[frozenset(poly2lab[pinv[lab2poly(x)]] for x in L) for L in FANO]
assert not set(twinN)&set(FANO)
T=[tuple(L) for L in FANO]+[tuple(L) for L in twinN]
Fl=[tuple(L) for L in FANO]
def complex_counts(phi,blocks):
    c=Counter()
    for b in range(8):
        for L in blocks: c[frozenset(loc(b,phi[x]) for x in L)]+=1
    return c
def odd2(c):
    E=Counter(e for f in c for e in itertools.combinations(sorted(f),2))
    return sum(1 for v in E.values() if v%2)
def odd3(c): return sum(1 for v in c.values() if v%2)
ident=tuple(range(8))
print('canonical odd2',odd2(complex_counts(ident,Fl)),'odd3',odd3(complex_counts(ident,T)))
# O_h stabilisers of canonical FANO-32 and T-88 face sets
def ohs():
    for perm in itertools.permutations(range(3)):
        for s in itertools.product((1,-1),repeat=3):
            yield lambda p,perm=perm,s=s: tuple(s[i]*p[perm[i]] for i in range(3))
for name,bl in (('FANO',Fl),('T',T)):
    S=set(complex_counts(ident,bl))
    st=sum(1 for g in ohs() if set(frozenset(g(p) for p in f) for f in S)==S)
    print('Stab_Oh',name,len(S),st)
# twin invariance under coordinate permutations of labels
for perm in itertools.permutations(range(3)):
    P=lambda v: int(''.join(str(bits(v)[perm[i]]) for i in range(3)),2)
    print('perm',perm,'preserves twin', set(frozenset(P(x) for x in L) for L in twinN)==set(twinN))
# full scan
wt=lambda v: bin(v).count('1')
mid={3,5,6}
c2=0; c3=0; o3=Counter(); A1=[]; A4=[]
for phi in itertools.permutations(range(8)):
    cF=complex_counts(phi,Fl); cT=complex_counts(phi,T)
    a=odd2(cF); b=odd3(cT)
    c2+= (a==0); c3+=(b==0); o3[b]+=1
    # angle lock A1: labels of wt2 sit at axis seats
    if all(sum(abs(t) for t in loc0(phi[x]))==1 for x in mid): A1.append((phi,a,b))
print('closed2',c2,'closed3',c3,'min odd3',min(o3),o3[min(o3)])
print('A1 count',len(A1),'odd2 dist',sorted(Counter(a for _,a,_ in A1).items()),'odd3 dist',sorted(Counter(b for *_,b in A1).items()))
# four-condition angle lock
import math
def ip(p,q): return sum(i*j for i,j in zip(p,q))/math.sqrt(sum(i*i for i in p)*sum(j*j for j in q))
basis=[4,2,1]; e7=7
A4=[]
for phi,a,b in A1:
    P=lambda x: loc0(phi[x])
    ok=all(abs(ip(P(u),P(v))+1/3)<1e-9 for u,v in itertools.combinations(basis,2)) and all(abs(ip(P(e7),P(u))+1/3)<1e-9 for u in basis) and all(abs(ip(P(e7),P(m))+1/math.sqrt(3))<1e-9 for m in mid)
    if ok: A4.append((phi,a,b))
print('A4 count',len(A4),'odd2',Counter(a for _,a,_ in A4),'odd3',Counter(b for *_,b in A4))
