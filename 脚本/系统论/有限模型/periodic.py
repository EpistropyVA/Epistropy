"""已知母题预测，非盲。仅取整数 1,2,3,6。三顶协议从全零出发。
F 从真实层±1的每个中心生一个三角和三条腿。T_r 有 n=7r² 个顶点，
  2n个三角、3n条棱、6n条腿。Dᵀ像是全体偶字，双图连通。
L 每源从平面共同邻点出发，穷举两步路，双齐唯一。回投虚边须等于 DDᵀ。
K 有联合实腿时，核恰由方向差子格等价类的发令组成，维数 1 或 3。
  对 (z,L) 取核，维数降 1。检验全部小核字，不能用相位公式生成实际 L。
N 三顶最小骨架的两色交替字同读；有 L 的最坏附位 0,1,2,3。
  从真实消元解构造全部最坏纤维见证，显式比对各自三骨架与所选固定指令位。
  对照：r=2 若断言无需额外位预计 FAIL；另查三个固定原位的奇偶例外。
B 三相位可降到商恰在 3|r；直接判相邻两面共第三色的三角染色是否可传播。
"""
from collections import defaultdict,deque
from itertools import combinations,product
from functools import reduce
from operator import xor
from pathlib import Path
import sys
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
from experiment import Experiment

E=((1,0,0),(0,1,0),(0,0,1))
R=(1,2,3,6)
def add(p,q,k=1):return tuple(u+k*v for u,v in zip(p,q))
def sub(p,q):return add(p,q,-1)
def xyz(i,j):return (-i-j,i,j)
def xcoord(p,r):return ((p[1]+3*p[2])%(7*r))*r+p[2]%r
def point(c,r):
    s,j=divmod(c,r)
    return xyz(s-3*j,j)
def psi(p):return (p[0]+2*p[1]+4*p[2])%7
def bits(p):return tuple(t%2 for t in p)
def chi(p):return (p[1]+2*p[2])%3
def edge(a,b):return tuple(sorted((a,b)))
def get(x,i):return x>>i&1
def mask(v):return reduce(xor,(1<<t for t in v),0)
def solve(columns):
    pivots={};kernel=[]
    for i,col in enumerate(columns):
        u=1<<i
        while col:
            k=col.bit_length()
            if k not in pivots:
                pivots[k]=(col,u)
                break
            b,z=pivots[k]
            col^=b
            u^=z
        if not col:kernel.append(u)
    def preimage(x):
        z=0
        while x:
            k=x.bit_length()
            if k not in pivots:return None
            b,u=pivots[k]
            x^=b;z^=u
        return z
    return kernel,preimage
def apply(M,s):return reduce(xor,(x for i,x in enumerate(M) if get(s,i)),0)
def span(xs):
    out={0}
    for x in xs:out|={v^x for v in out}
    return out
def stars(r):
    n=7*r*r
    faces=[];incident=defaultdict(set);legs={}
    for level in (-1,1):
        for c in range(n):
            actual=add(point(c,r),E[0],level)
            f=tuple(xcoord(add(actual,e,-level),r) for e in E)
            for u in f:legs[level,c,u]=len(legs)
            for a,b in combinations(f,2):incident[edge(a,b)].add(len(faces))
            faces.append(f)
    edges=sorted(incident)
    where={p:i for i,p in enumerate(edges)}
    D=[mask(incident[e]) for e in edges]
    K=[mask(i for i,d in enumerate(D) if (d&v).bit_count()%2) for v in D]
    return faces,edges,legs,where,D,K

def adjacent(p):
    return {add(p,t,d) for d in (-1,1) for t in E}
directions={sub(i,j) for i in E for j in E if i!=j}
def neigh(p):
    return {add(p,q) for q in directions}
def real(r,where,legs):
    images={};source={};raw=0;fail=0
    for i in range(7*r*r):
        p=point(i,r)
        for d in directions:
            v=add(p,d)
            f=where[edge(i,xcoord(v,r))]
            source[f]=(p,v) if (psi(v)-psi(p))%7 in (1,2,4) else (v,p)
            across=sorted(neigh(p)&neigh(v))
            assert len(across)==2
            corners=[p,across[0],v,across[1]]
            sides=list(zip(corners,corners[1:]+corners[:1]))
            first=mask(where[edge(xcoord(a,r),xcoord(b,r))] for a,b in sides)
            options=[adjacent(a)&adjacent(b) for a,b in sides]
            valid=[]
            for mids in product(*options):
                raw+=1
                z=corners+list(mids)
                if len(set(map(bits,z)))==8 and len(set(map(psi,z)))==7:
                    use=[]
                    for (a,b),m in zip(sides,mids):
                        for u in (a,b):
                            use.append(legs[sum(m),xcoord(m,r),xcoord(u,r)])
                    valid.append(mask(use))
            if len(valid)!=1 or valid[0].bit_count()!=8:fail+=1;continue
            pair=(first,valid[0])
            if f in images and images[f]!=pair:fail+=1
            images[f]=pair
    return raw,fail,[images[i] for i in range(len(where))],source
def coloring(faces):
    # 固定首三角，按相邻面共享两点补第三色。每个下一步若必然冲突即返回。
    pairs=defaultdict(list)
    for i,f in enumerate(faces):
        for a,b in combinations(f,2):pairs[edge(a,b)].append(i)
    seen=set()
    queue=deque([0])
    col=dict(zip(faces[0],range(3)))
    conflict=None
    while queue:
        i=queue.popleft()
        if i in seen:continue
        seen.add(i)
        for a,b in combinations(faces[i],2):
            for j in pairs[edge(a,b)]:
                c,=set(faces[j])-{a,b}
                v=3-col[a]-col[b]
                if c in col and col[c]!=v and conflict is None:conflict=[a,b,c,col[c],v]
                col.setdefault(c,v)
                if j not in seen:queue.append(j)
    return len(seen),conflict
def skeleton(z,n,faces,edges,D):
    # 实建最小四单形，取全部四顶子集即可决定其整个三骨架。
    p,q,t=n,n+1,n+2
    cells=[f+(q,t) for f in faces]+[f+(p,q if get(z,i) else t) for i,f in enumerate(faces)]
    cells.extend(s+(p,q,t) for s,d in zip(edges,D) if (d&z).bit_count()%2)
    return {tuple(sorted(w)) for f in cells for w in combinations(f,4)}
def main():
    with Experiment(__file__,goal='周期三角格的联合核、逐源支路与三骨架补读，非盲',
        scope='r=1,2,3,6。每源取全部两步路，非实体同时通行。整星与方程均模二。全零起态、固定最小下闭包',
        method='从整格构造实腿，独立由面关联造虚棱算子。位串消元得小核与见证，再实际造最坏同读三骨架') as e:
        for name,title in [('F','面数棱数腿数，双图连通，Dᵀ像为偶字'),('L','双齐唯一，回投符合 K'),
            ('K','联合核与三相位，核上 z 常值'),('N','最坏原像数、上下同骨架与固定附位可辨'),('B','三角三色可传恰当三整除')]:
            e.register(name,title,keys=R)
        e.register('wide','r=2 下三骨架与实腿可读回全部棱字',expect=False)
        for r in R:
            n=7*r*r
            faces,edges,legs,where,D,K=stars(r)
            zero,inv=solve(D)
            count,bad=coloring(faces)
            e.observe('F',len({frozenset(f) for f in faces})==2*n and len(edges)==3*n and len(legs)==6*n
                     and count==2*n and all(d.bit_count()==2 for d in D) and len(D)-len(zero)==2*n-1,
                     key=r,evidence={'n':n,'faces':len(faces),'edges':len(edges),'legs':len(legs),'connected':count,'rank_Dt':len(D)-len(zero)})
            raw,errors,results,source=real(r,where,legs)
            first,L=map(list,zip(*results))
            e.observe('L',raw==96*n and not errors and first==K,key=r,
                      evidence={'lifts':raw,'errors':errors,'K_diff':sum(k!=g for k,g in zip(K,first))})
            A=(1<<n)-1
            B=A<<n
            full=(1<<(3*n))-1
            kl=solve([l<<len(edges)|k for k,l in zip(K,L)])[0]
            zl=solve([l<<len(faces)|d for d,l in zip(D,L)])[0]
            kernels=span(kl)
            phases=[mask(i for i,(p,v) in source.items() if chi(p)==c) for c in range(3)]
            m=3 if r%3==0 else 1
            expected=span(phases if m==3 else [full])
            words={u:apply(D,u) for u in kernels}
            ok=(len(kl)==m and len(zl)==m-1 and kernels==expected and set(words.values())=={0,A|B} and
                all(apply(K,u)==apply(L,u)==0 for u in kernels) and all(apply(D,u)==0 for u in span(zl)))
            e.observe('K',ok,key=r,evidence={'K_L_nullity':len(kl),'z_L_nullity':len(zl),
                 'L_rank':len(L)-len(solve(L)[0]),'K_rank':len(K)-len(solve(K)[0]),
                 'kernel_weights_s_z':sorted((s.bit_count(),z.bit_count()) for s,z in words.items())})
            alpha=inv(A)
            beta=inv(B)
            b=m-1+(r%2==0)
            anchors=[where[edge(xcoord(xyz(i,0),r),xcoord(xyz(i+1,0),r))] for i in range(b)]
            target=0 if alpha is None else alpha
            word=apply(D,target)
            wanted=skeleton(word,n,faces,edges,D)
            witness=[]
            for k in kernels:
                t=target^k
                z=apply(D,t)
                if skeleton(z,n,faces,edges,D)==wanted and apply(L,t)==apply(L,target):
                    witness.append([t.bit_count(),z.bit_count(),[get(t,j) for j in anchors]])
            distinct=len({tuple(v[-1]) for v in witness})
            match=((alpha is None)==(beta is None)==bool(r%2) and len(witness)==distinct==2**b
                   and skeleton(A,n,faces,edges,D)==skeleton(B,n,faces,edges,D))
            e.observe('N',match,key=r,evidence={'reachable_A':alpha is not None,'bits':b,'anchors':[edges[i] for i in anchors],
                  'witness_weight_s_z_record':witness,'skeleton_tetrahedra':len(wanted)})
            e.observe('B',(bad is None)==(r%3==0),key=r,evidence={'seen':count,'conflict':bad})
            if r==2:e.observe('wide',len(witness)==1,evidence={'same_N_L_records':witness})
    return e.exit_code
if __name__=='__main__':
    raise SystemExit(main())
