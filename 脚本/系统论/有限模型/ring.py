"""四胞环先行关系。非盲，先登记以下判据。
1. 本地8角全排列筛棱路144条，共面同序2080，逐档私有互斥960。
2. 校准四份13204675。真子集均可合验，相邻两胞和三胞均唯一串走，
   对角两胞 400 个线序且不可串走。四胞不能合验。反测所有真子集都可串走。
3. 所有相邻同序四元组按共享面分组全遍。无环应等价于四缝各一端
   的16个环全被打断。六对全串走预计无解。全体三胞可串走若整体仍无环，
   应可唯一串走。另记各类计数。
4. 独立从整图18点枚举实体满棱路，逐条投影，计数与以上串走总数相符。
"""
from collections import Counter,defaultdict
from itertools import combinations,permutations,pairwise,product
from functools import cache
from pathlib import Path
import sys
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root))
from experiment import Experiment

# 0 和 9 为 o 和 o'，1..4 表示 a_i，5..8 表示 b_i，顶层统一加 9。
S=range(4)
corners=[(0,1+i,1+(i+1)%4,5+i) for i in S]
cells=[c+tuple(t+9 for t in c) for c in corners]
pos=[(0,0),(1,0),(0,1),(-1,0),(0,-1),(1,1),(-1,1),(-1,-1),(1,-1)]
xyz=[(*v,z) for z in range(2) for v in pos]
adj=[{j for j,y in enumerate(xyz) if sum(abs(a-b) for a,b in zip(x,y))==1} for x in xyz]
local=[p for p in permutations(range(8)) if all((u^v).bit_count()==1 for u,v in pairwise(p))]
paths=[[tuple(c[x] for x in p) for p in local] for c in cells]
def txt(p):return ''.join(map(str,p))
def face(p,k):
    # 局部轴1为左侧，2为右侧。面内 0,1,2,3 = o,a,o',a'。
    f=[]; used=0
    for z in p:
        if z&3 in (0,k):
            f.append((z>>2)*2+bool(z&3))
        else:
            used|=1<<len(f)
    return tuple(f),used

def constraints(route):
    prev=0
    out=[]
    for x in route:
        out.append((x,prev))
        prev=1<<x
    return out
arcs=[[constraints(p) for p in ps] for ps in paths]
def kahn(indices,ids):
    pred={}
    for i,t in zip(indices,ids):
        for x,m in arcs[i][t]:
            pred[x]=pred.get(x,0)|m
    todo=sum(1<<x for x in pred)
    result=2
    while todo:
        batch=0
        for x,m in pred.items():
            if (1<<x)&todo and not (m&todo):
                batch|=1<<x
        if not batch:return 0
        if batch&(batch-1):result=1
        todo^=batch
    return result

def schedules(indices,ids):
    # 独立枚举任一当前可接受点。它须同时在每条含它的链首。串走另验几何相邻。
    routes=tuple(paths[i][t] for i,t in zip(indices,ids))
    @cache
    def go(left,last):
        if not any(left):return 1,1,()
        ways=walks=0; witness=()
        for v in {p[0] for p in left if p}:
            if any(v in p[1:] for p in left):continue
            sub=tuple(p[1:] if p and p[0]==v else p for p in left)
            a,b,w=go(sub,v)
            ways+=a
            if last<0 or v in adj[last]:
                walks+=b
                if b:witness=(v,)+w
        return ways,walks,witness
    return go(routes,-1)

def relation():
    by=defaultdict(list)
    for i,p in enumerate(local):
        f,m=face(p,1)
        by[f].append((i,m))
    near=[];serial=[]
    for i,p in enumerate(local):
        f,m=face(p,2)
        near.append({j for j,n in by[f]})
        serial.append({j for j,n in by[f] if m&n==0})
    return near,serial
def use(p):
    i=0;used=0
    for x in p:
        if x in (0,4):i+=1
        else:used|=1<<i
    return used

N,M=relation()
gaps=list(map(use,local))
# 每格都选当前面的一端与下一面的一端，四位选择依同一环号排列。
flags=list(product((0,4),repeat=4))
def oriented(p,i):
    return sum(1<<j for j,b in enumerate(flags) if p.index(1+b[i])<p.index(2+b[(i+1)%4]))
signs=[[oriented(p,i) for p in local] for i in S]
def loops(group):
    a,b,c,d=[signs[i][t] for i,t in enumerate(group)]
    return (a&b&c&d)|((2**16-1)^(a|b|c|d))
def candidates():
    prev=[set() for _ in local]
    for i,ns in enumerate(N):
        for j in ns:prev[j].add(i)
    for a,n in enumerate(N):
        for b in n:
            for c in N[b]:
                for d in N[c]&prev[a]:
                    yield a,b,c,d

@cache
def triple(x,y,z):return kahn((0,1,2),(x,y,z))
def scan():
    totals=Counter();cases=Counter();examples={};bad=[]
    for v in candidates():
        q=kahn(S,v)
        l=loops(v)
        a=all(v[(i+1)%4] in M[v[i]] for i in S)
        b=all(gaps[v[i]]&gaps[v[i+2]]==0 for i in range(2))
        u=min(triple(v[i],v[(i+1)%4],v[(i+2)%4]) for i in S)
        totals[q]+=1
        cases[(a,b,u,q)]+=1
        examples.setdefault((a,b,u,q),[txt(local[i]) for i in v])
        if bool(l)!=(q==0):bad.append(list(v))
    return totals,cases,examples,bad
def global_paths():
    # 直接枚举全局18点的棱路。核每个胞的投影是否也是一条棱路。
    all_paths=valid=0
    def grow(p,seen):
        nonlocal all_paths,valid
        if len(p)==18:
            all_paths+=1
            for c in cells:
                if any(y not in adj[x] for x,y in pairwise(v for v in p if v in c)):return
            valid+=1
            return
        for x in adj[p[-1]]:
            if not (seen>>x)&1:
                grow(p+(x,),seen|(1<<x))
    for x in range(18):grow((x,),1<<x)
    return all_paths,valid

def main():
    with Experiment(__file__,goal='四胞环先行与实体棱路，手算见证非盲，计数探索',
         scope='2×2×1 共竖棱，顶点合并，有向满路，所有起点，局部按固定几何编号',
         method='全排列局部路按共享面序连接。消源、弦环检验、首点递推和整图棱路枚举') as e:
        e.register('two','与双胞既有读数及独立消源一致')
        e.register('test','真子集可合验，相邻二及三胞唯一串走，四胞双环失效',keys=[list(t) for k in range(1,5) for t in combinations(S,k)])
        e.register('weak','手算见证所有非空真子集均能串走',expect=False)
        e.register('closed','所有相邻同序四胞上的环检测等价于消源')
        e.register('pairs','存在六对全串走的四元组',expect=False)
        e.register('triple','三胞各自可串及整体无环足以串走')
        e.register('graph','全局棱路投影通过数恰为串走数')
        p=sum(map(len,N));s=sum(map(len,M))
        witness=local.index((1,3,2,0,4,6,7,5))
        fail=sum(kahn((0,1),(i,j))!=int(j in N[i])+int(j in M[i])
                 for i in range(len(local)) for j in range(len(local)))
        e.observe('two',(len(local),p,s,fail)==(144,2080,960,0),
                  evidence={'local':len(local),'same':p,'serial':s,'conflicts':fail})
        serial=[]
        for k in range(1,5):
            for inds in combinations(S,k):
                ids=(witness,)*k
                ways,paths_total,example=schedules(inds,ids)
                if k<4:serial.append(paths_total)
                opposite=k==2 and inds[1]-inds[0]==2
                target=(0,0) if k==4 else (400,0) if opposite else (1,1)
                ring=[flags[i] for i in range(16) if k==4 and loops(ids)&(1<<i)]
                e.observe('test',(ways,paths_total)==target and (k<4 or len(ring)==2),key=inds,
                      evidence={'ways':ways,'serial':paths_total,'example':example,'cycles':ring})
        e.observe('weak',all(serial),evidence={'serial':serial})
        totals,cases,examples,bad=scan()
        table=[{'adjacent_serial':a,'opposite_serial':b,'min_triple':u,'status':q,'n':c,
                'sample':examples[a,b,u,q]} for (a,b,u,q),c in sorted(cases.items())]
        e.observe('closed',not bad,evidence={'total':sum(totals.values()),'statuses':dict(totals),'errors':bad[:2],'table':table})
        total_pairs=sum(c for (a,b,u,q),c in cases.items() if a and b)
        e.observe('pairs',bool(total_pairs),evidence={'n':total_pairs})
        scores=[sum(c for (a,b,u,q),c in cases.items() if u==2 and q==k) for k in range(3)]
        e.observe('triple',not scores[1],evidence={'cycle_ambiguous_serial':scores})
        m,n=global_paths()
        e.observe('graph',n==totals[2],evidence={'all':m,'projections_pass':n})
    return e.exit_code
if __name__=='__main__':
    raise SystemExit(main())
