import sys; sys.stdout.reconfigure(encoding='utf-8')
import itertools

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

verts=[v for v in itertools.product([0,1],repeat=3)]
def face(axis,val): return tuple(sorted(v for v in verts if v[axis]==val))
FACES={ (a,v):face(a,v) for a in range(3) for v in (0,1) }

def edges_of(f):
    return sorted({tuple(sorted([a,b])) for a,b in itertools.combinations(f,2)
                   if sum(x!=y for x,y in zip(a,b))==1})

def complex_of(face_keys):
    F=[FACES[k] for k in face_keys]
    E=sorted({e for f in F for e in edges_of(f)})
    V=sorted({v for f in F for v in f})
    return V,E,F

def homology(V,E,F):
    vi={v:i for i,v in enumerate(V)}; ei={e:i for i,e in enumerate(E)}
    d1=[[0]*len(E) for _ in V]
    for j,(a,b) in enumerate(E): d1[vi[a]][j]^=1; d1[vi[b]][j]^=1
    d2=[[0]*len(F) for _ in E]
    for j,f in enumerate(F):
        for e in edges_of(f): d2[ei[e]][j]^=1
    r1,r2=rank_F2(d1),rank_F2(d2)
    return (len(V)-r1, len(E)-r1-r2, len(F)-r2)   # b0,b1,b2

# 立方体表面劈成两片：U = 三个面(共顶点 000 的那三个), V = 另三个
U_keys=[(0,0),(1,0),(2,0)]
V_keys=[(0,1),(1,1),(2,1)]
Uv,Ue,Uf=complex_of(U_keys); Vv,Ve,Vf=complex_of(V_keys)
Xv,Xe,Xf=complex_of(U_keys+V_keys)
Iv=sorted(set(Uv)&set(Vv)); Ie=sorted(set(Ue)&set(Ve))

print("=== 立方体表面 X 劈成两片 U,V（各 3 个面）===")
print("  U: V=%d E=%d F=%d  ⟹ b=(%d,%d,%d)"%(len(Uv),len(Ue),len(Uf),*homology(Uv,Ue,Uf)))
print("  V: V=%d E=%d F=%d  ⟹ b=(%d,%d,%d)"%(len(Vv),len(Ve),len(Vf),*homology(Vv,Ve,Vf)))
print("  X: V=%d E=%d F=%d  ⟹ b=(%d,%d,%d)"%(len(Xv),len(Xe),len(Xf),*homology(Xv,Xe,Xf)))
bi=homology(Iv,Ie,[])
print("  U∩V (交叠, 纯图): V=%d E=%d      ⟹ b=(%d,%d,-)"%(len(Iv),len(Ie),bi[0],bi[1]))
print()
bU=homology(Uv,Ue,Uf); bV=homology(Vv,Ve,Vf); bX=homology(Xv,Xe,Xf)
print("=== 读数 ===")
print("  片内 b₂:  U=%d  V=%d  ⟹ 两片各自 **没有** 2 维洞"%(bU[2],bV[2]))
print("  总体 b₂:  X=%d          ⟹ 总体 **有** 一个 2 维洞"%bX[2])
print("  交叠 b₁:  U∩V=%d        ⟹ 交叠有一个 1 维洞"%bi[1])
print()
print("  ⟹ b₂(X)=%d  ==  b₁(U∩V)=%d   ✅ Mayer–Vietoris 连接同态"%(bX[2],bi[1]))
print("     0 → H₂(U)⊕H₂(V)=0 → H₂(X) --δ--> H₁(U∩V) → H₁(U)⊕H₁(V)=%d"%(bU[1]+bV[1]))
print()
print("=== 结论（可数）===")
print("  · 那个 2 维洞 **不在 U 里，也不在 V 里** —— 它只在『两片的关系』里")
print("  · 单链复形逐片算，b₂ 恒为 0，永远看不见它")
print("  · 看得见它的是连接同态 δ：把交叠的 n−1 维洞抬成总体的 n 维洞")
print()
print("=== 容量判据在这里回来了吗？逐片 vs 合并 ===")
for nm,(V_,E_,F_) in [("U 单片",(Uv,Ue,Uf)),("V 单片",(Vv,Ve,Vf)),("X 合并",(Xv,Xe,Xf))]:
    vi={v:i for i,v in enumerate(V_)}; ei={e:i for i,e in enumerate(E_)}
    d1=[[0]*len(E_) for _ in V_]
    for j,(a,b) in enumerate(E_): d1[vi[a]][j]^=1; d1[vi[b]][j]^=1
    d2=[[0]*len(F_) for _ in E_]
    for j,f in enumerate(F_):
        for e in edges_of(f): d2[ei[e]][j]^=1
    r1,r2=rank_F2(d1),rank_F2(d2)
    ker1=len(E_)-r1
    print("  %-6s dim ker∂₁=%d  上层容量 dim C₂=%d  ⟹ 容量强迫 H₁≠0? %s   (实际 b₁=%d)"
          %(nm,ker1,len(F_),"是" if len(F_)<ker1 else "否",len(E_)-r1-r2))
print("  ⟹ 单片与合并体均**不触发**容量强迫，实际 b₁ 也确为 0 ⟹ 容量判据在此例仍零非平凡命中")
