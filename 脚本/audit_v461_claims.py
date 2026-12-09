import sys; sys.stdout.reconfigure(encoding='utf-8')
import itertools, random, math

def rank_F2(M):
    if not M or not M[0]: return 0
    M=[r[:] for r in M]; rows,cols=len(M),len(M[0]); r=0
    for c in range(cols):
        p=next((i for i in range(r,rows) if M[i][c]&1),None)
        if p is None: continue
        M[r],M[p]=M[p],M[r]
        for i in range(rows):
            if i!=r and M[i][c]&1: M[i]=[(a+b)&1 for a,b in zip(M[i],M[r])]
        r+=1
    return r

def smith(M):
    M=[r[:] for r in M]
    if not M or not M[0]: return []
    rows,cols=len(M),len(M[0]); d=[]; r=c=0
    while r<rows and c<cols:
        best=None;piv=None
        for i in range(r,rows):
            for j in range(c,cols):
                if M[i][j]!=0 and (best is None or abs(M[i][j])<best): best=abs(M[i][j]);piv=(i,j)
        if piv is None: break
        i,j=piv; M[r],M[i]=M[i],M[r]
        for row in M: row[c],row[j]=row[j],row[c]
        done=False
        while not done:
            done=True
            for i in range(r+1,rows):
                q=M[i][c]//M[r][c]
                if q: M[i]=[a-q*b for a,b in zip(M[i],M[r])]
            for i in range(r+1,rows):
                if M[i][c]!=0: M[r],M[i]=M[i],M[r];done=False;break
            if not done: continue
            for j in range(c+1,cols):
                q=M[r][j]//M[r][c]
                if q:
                    for row in M: row[j]-=q*row[c]
            for j in range(c+1,cols):
                if M[r][j]!=0:
                    for row in M: row[c],row[j]=row[j],row[c];
                    done=False;break
        d.append(abs(M[r][c])); r+=1;c+=1
    return d

def graph_bnd(V,E,signed=False):
    vi={v:i for i,v in enumerate(V)}
    M=[[0]*len(E) for _ in V]
    for j,(a,b) in enumerate(E):
        if signed: M[vi[a]][j]-=1; M[vi[b]][j]+=1
        else: M[vi[a]][j]^=1; M[vi[b]][j]^=1
    return M

print("="*78)
print("A1 · 断言「容量不决定同调」——找同维不同调的一对")
print("="*78)
for name,V,E in [("路径 a-b-c-d (树)",['a','b','c','d'],[('a','b'),('b','c'),('c','d')]),
                 ("三角形 abc + 孤立点 d",['a','b','c','d'],[('a','b'),('b','c'),('a','c')])]:
    r=rank_F2(graph_bnd(V,E))
    b0=len(V)-r; b1=len(E)-r
    print("  %-22s dim C₀=%d dim C₁=%d | rank∂₁=%d ⟹ β=(%d,%d)  χ=%d"%(name,len(V),len(E),r,b0,b1,len(V)-len(E)))
print("  ⟹ 容量 (4,3) 完全相同，β 不同，χ 相同 ⟹ **容量决定 χ，不决定 H。断言成立**")

print()
print("="*78)
print("A2 · 自查断言「作用自由 ⟹ 轨道即轴」——主动找反例")
print("="*78)
print("  反例：对径映射 ℤ/2 作用在 S² 上（x↦−x）")
print("    · 自由？ 是（S² 上无不动点）")
print("    · 轨道？ 每个轨道 = 两个对径点 = 离散两点集，**不是线，不是轴**")
print("  ⟹ ❌ 我 turn2 的框内判据缺条件。正确版需要『连通一维群』：")
print("     连通 1-参数群自由作用 ⟹ 轨道是 1 维子流形（线/轴）✓")
print("     离散群自由作用      ⟹ 轨道是有限点集，无『轴』可言 ✗")

print()
print("="*78)
print("A3 · 断言「1D 无挠是定理」——随机图穷举验证 ℤ 系数 SNF")
print("="*78)
random.seed(7); bad=0; tested=0
for trial in range(300):
    n=random.randint(2,7); V=list(range(n))
    alle=list(itertools.combinations(V,2))
    k=random.randint(1,len(alle)); E=random.sample(alle,k)
    d=smith(graph_bnd(V,E,signed=True))
    tested+=1
    if any(x>1 for x in d): bad+=1; print("   反例!",V,E,d)
print("  随机图 %d 个，SNF(∂₁) 出现 >1 不变因子的次数 = %d"%(tested,bad))
print("  ⟹ %s"%("✅ 零反例，与定理一致（图的 H₁ 自由）" if bad==0 else "❌ 出现反例"))

print()
print("="*78)
print("A4 · 断言「𝔽₂ 侧 σ−id 幂零 ⟹ 它是一个微分，两种『核』合流」")
print("="*78)
vecs=[tuple(v) for v in itertools.product([0,1],repeat=3)]
def det2(M):
    M=[r[:] for r in M]
    for c in range(3):
        p=next((r for r in range(c,3) if M[r][c]&1),None)
        if p is None: return 0
        M[c],M[p]=M[p],M[c]
        for r in range(3):
            if r!=c and M[r][c]&1: M[r]=[(a+b)&1 for a,b in zip(M[r],M[c])]
    return 1
mats=[[list(m[0:3]),list(m[3:6]),list(m[6:9])] for m in itertools.product([0,1],repeat=9)]
G=[M for M in mats if det2(M)]
I=[[1,0,0],[0,1,0],[0,0,1]]
def mul(A,B): return [[sum(A[i][k]*B[k][j] for k in range(3))&1 for j in range(3)] for i in range(3)]
def sub(A,B): return [[(A[i][j]-B[i][j])&1 for j in range(3)] for i in range(3)]
inv=[M for M in G if mul(M,M)==I and M!=I]
ok=0; dims=set()
for M in inv:
    N=sub(M,I)
    assert all(x==0 for row in mul(N,N) for x in row)
    rk=rank_F2(N); ker=3-rk; H=ker-rk
    dims.add((ker,rk,H)); ok+=1
print("  非平凡对合 %d 个 · (dim ker, dim im, dim H=ker−im) 取值集合 = %s"%(ok,dims))
print("  ⟹ N=σ−id 满足 N²=0 ⟹ 它是链复形微分 ⟹ ker N 既是『不动点集』又是『闭链』")
print("  ⟹ ✅ 桥存在，**但只在 char 2**。ℝ 侧 (σ−I)²≠0（实测 turn3：对角 [2,-2,0]）⟹ 不是微分 ⟹ 两种核不合流")

print()
print("="*78)
print("A5 · ln2 超越性 · 与 S⁰ 的关系（引理核对，非计算）")
print("="*78)
print("  Lindemann–Weierstrass 推论：α 代数且 α∉{0,1} ⟹ ln α 超越")
print("  2 是代数数(有理)且 ≠1 ⟹ **ln2 超越** ✅  V 的措辞成立")
print("  数值 ln2 = %.15f"%math.log(2))
print("  ⟹ 界面汇率本身不在两侧任一边的代数里：S⁰ 侧是 |S⁰|=2（代数/有限），e 侧是超越刻度")

print()
print("="*78)
print("A6 · 断言「真缝 B_n 大小恒为 0」——措辞自查")
print("="*78)
print("  B_n = im ∂_{n+1} 作为子群 dim 一般 ≠ 0（立方体实测 dim im∂₂ = 5）")
print("  ⟹ ❌ 『大小恒为 0』字面为假。正确表述：**B_n 的元素在 H_n 里的类是 0**（零可协边）")
print("  ⟹ 落盘须改措辞，否则读者会读成 im∂=0")
