import sys; sys.stdout.reconfigure(encoding='utf-8')
import itertools, math
from fractions import Fraction

# ---------- 线性代数：F2 秩 ----------
def rank_F2(M):
    if not M or not M[0]: return 0
    M=[row[:] for row in M]; rows=len(M); cols=len(M[0]); r=0
    for c in range(cols):
        piv=None
        for i in range(r,rows):
            if M[i][c]&1: piv=i; break
        if piv is None: continue
        M[r],M[piv]=M[piv],M[r]
        for i in range(rows):
            if i!=r and M[i][c]&1:
                M[i]=[(a+b)&1 for a,b in zip(M[i],M[r])]
        r+=1
    return r

# ---------- Smith 标准形（ℤ）----------
def smith_diag(M):
    M=[row[:] for row in M]
    if not M or not M[0]: return []
    rows=len(M); cols=len(M[0]); d=[]; r=0; c=0
    while r<rows and c<cols:
        # 找最小非零主元
        piv=None; best=None
        for i in range(r,rows):
            for j in range(c,cols):
                if M[i][j]!=0 and (best is None or abs(M[i][j])<best):
                    best=abs(M[i][j]); piv=(i,j)
        if piv is None: break
        i,j=piv
        M[r],M[i]=M[i],M[r]
        for row in M: row[c],row[j]=row[j],row[c]
        done=False
        while not done:
            done=True
            for i in range(r+1,rows):
                if M[i][c]%M[r][c]!=0: done=False
                q=M[i][c]//M[r][c]
                if q: M[i]=[a-q*b for a,b in zip(M[i],M[r])]
            for i in range(r+1,rows):
                if M[i][c]!=0:
                    M[r],M[i]=M[i],M[r]; done=False; break
            if not done: continue
            for j in range(c+1,cols):
                q=M[r][j]//M[r][c]
                if q:
                    for row in M: row[j]-=q*row[c]
            for j in range(c+1,cols):
                if M[r][j]!=0:
                    for row in M: row[c],row[j]=row[j],row[c]
                    done=False; break
        d.append(abs(M[r][c])); r+=1; c+=1
    return d

# ---------- 复形工具 ----------
def boundary_matrix(hi, lo, signed=False):
    """hi: list of tuples (n-simplices/cells 顶点集), lo: (n-1)-cells. 返回 |lo| x |hi| 矩阵"""
    idx={f:k for k,f in enumerate(lo)}
    M=[[0]*len(hi) for _ in lo]
    for j,s in enumerate(hi):
        for k in range(len(s)):
            face=s[:k]+s[k+1:]
            if face in idx:
                M[idx[face]][j]= (-1)**k if signed else 1
    return M

def betti_F2(Cs, bnds):
    ranks=[rank_F2(B) for B in bnds]           # bnds[n] = ∂_n : C_n -> C_{n-1}
    beta=[]; info=[]
    for n in range(len(Cs)):
        dim=len(Cs[n])
        r_n   = ranks[n] if n<len(ranks) else 0      # rank ∂_n
        r_np1 = ranks[n+1] if n+1<len(ranks) else 0  # rank ∂_{n+1}
        ker=dim-r_n
        beta.append(ker-r_np1)
        info.append((dim,ker,r_np1))
    return beta, info

# ================= 对象 1 · 立方体 =================
V=[(v,) for v in itertools.product([0,1],repeat=3)]
verts=[v[0] for v in V]
E=[]
for a,b in itertools.combinations(verts,2):
    if sum(x!=y for x,y in zip(a,b))==1: E.append(tuple(sorted([a,b])))
# 6 个面：固定一个坐标
F=[]
for axis in range(3):
    for val in [0,1]:
        f=tuple(sorted([v for v in verts if v[axis]==val]))
        F.append(f)
print("立方体: V=%d  E=%d  F=%d   χ=%d"%(len(verts),len(E),len(F),len(verts)-len(E)+len(F)))

# ∂1: E -> V  (方形面不是单纯形，手工建 ∂2: F -> E)
C0=[(v,) for v in verts]; C1=[tuple(e) for e in E]
d1=[[0]*len(C1) for _ in C0]
vi={v:i for i,v in enumerate(verts)}; ei={e:i for i,e in enumerate(C1)}
for j,e in enumerate(C1):
    d1[vi[e[0]]][j]=1; d1[vi[e[1]]][j]=1
d2=[[0]*len(F) for _ in C1]
for j,f in enumerate(F):
    for a,b in itertools.combinations(f,2):
        ed=tuple(sorted([a,b]))
        if ed in ei: d2[ei[ed]][j]=1

for name,bnds,Cs in [("1-骨架(无面)",[[],d1],[C0,C1]),
                     ("全复形(含6面)",[[],d1,d2],[C0,C1,F])]:
    beta,info=betti_F2(Cs,bnds)
    print("\n--- 立方体 %s ---"%name)
    for n,(dim,ker,imnp1) in enumerate(info):
        cap = len(Cs[n+1]) if n+1<len(Cs) else 0
        forced = cap < ker
        print("  n=%d: dim C_n=%2d  dim ker∂_n=%2d  dim im∂_{n+1}=%2d  β_%d=%d | 上层容量 dim C_{n+1}=%2d  ⟹ 容量强迫有洞? %s"
              %(n,dim,ker,imnp1,n,beta[n],cap,"是" if forced else "否"))
    print("  β =",beta,"  χ=",sum((-1)**n*len(Cs[n]) for n in range(len(Cs))))

# ================= 对象 2 · ℝP² 最小三角剖分 =================
faces=[(1,2,3),(1,3,4),(1,4,5),(1,5,6),(1,2,6),(2,3,5),(3,4,6),(2,4,5),(3,5,6),(2,4,6)]
faces=[tuple(sorted(f)) for f in faces]
edges=sorted({tuple(sorted(p)) for f in faces for p in itertools.combinations(f,2)})
vs=sorted({v for f in faces for v in f})
print("\n\nℝP² 三角剖分: V=%d E=%d F=%d  χ=%d"%(len(vs),len(edges),len(faces),len(vs)-len(edges)+len(faces)))
cnt={e:0 for e in edges}
for f in faces:
    for p in itertools.combinations(f,2): cnt[tuple(sorted(p))]+=1
print("  每边所属三角形数集合 =",sorted(set(cnt.values())),"(闭曲面应恒为 2)")

C0=[(v,) for v in vs]; C1=list(edges); C2=list(faces)
d1u=boundary_matrix(C1,C0,signed=False); d2u=boundary_matrix(C2,C1,signed=False)
d1s=boundary_matrix(C1,C0,signed=True);  d2s=boundary_matrix(C2,C1,signed=True)

beta,info=betti_F2([C0,C1,C2],[[],d1u,d2u])
print("  F₂ 侧 β =",beta)
for n,(dim,ker,imnp1) in enumerate(info):
    cap=len([C0,C1,C2][n+1]) if n+1<3 else 0
    print("    n=%d: dim C=%2d ker=%2d im∂_{n+1}=%2d β=%d | 上层容量=%2d 容量强迫? %s"%(n,dim,ker,imnp1,beta[n],cap,"是" if cap<ker else "否"))

# ℤ 侧
r1=len([x for x in smith_diag(d1s) if x!=0]); dg1=[x for x in smith_diag(d1s) if x!=0]
dg2=[x for x in smith_diag(d2s) if x!=0]; r2=len(dg2)
b0=len(C0)-r1; b1=len(C1)-r1-r2; b2=len(C2)-r2
tor1=[x for x in dg2 if x>1]; tor0=[x for x in dg1 if x>1]
print("  ℤ 侧: rank∂₁=%d rank∂₂=%d ⟹ β=(%d,%d,%d)"%(r1,r2,b0,b1,b2))
print("       SNF(∂₂) 不变因子 =",dg2,"⟹ H₁ 挠部 =",["ℤ/%d"%x for x in tor1] or "无")
print("       SNF(∂₁) 不变因子 =",dg1[:6],"... ⟹ H₀ 挠部 =",["ℤ/%d"%x for x in tor0] or "无")

# ================= 关系账 & ln2 账 =================
print("\n\n=== 关系账：元素 vs 关系 ===")
print(" n 个元素两两关系数 C(n,2)，与该层容量比：")
for n in [2,3,4,5,6,7,8,12]:
    print("   n=%2d  元素=%2d  关系 C(n,2)=%3d  比值=%.2f"%(n,n,n*(n-1)//2,(n*(n-1)/2)/n))

print("\n=== ln2 账：无零点集合上『指定一个原点』的代价 ===")
for name,g in [("S⁰ = ∂(1) = {±1}",2),("Fano 平移 torsor ℤ₂³",8),("48 条对径哈密顿路 (O_h)",48),("ℤ/7 Singer",7)]:
    print("   %-28s |Aut/群| = %2d  ⟹ 指定原点代价 = ln %d = %.6f nat = %.4f bit"%(name,g,g,math.log(g),math.log2(g)))
print("\n   最小非平凡情形 = S⁰ ⟹ ln 2 = %.10f"%math.log(2))
