import itertools, sys
from fractions import Fraction
from collections import defaultdict, deque
OUT=[]
def P(*a):
    s=' '.join(str(x) for x in a); print(s); OUT.append(s)

def perm_sign_sort(seq):
    seq=list(seq); s=1
    for i in range(len(seq)):
        for j in range(i+1,len(seq)):
            if seq[i]>seq[j]: s=-s
    return s

def ridges_of(F):
    for k in range(len(F)):
        yield F[:k]+F[k+1:], (-1)**k

def alg_nullspace(facets):
    idx={F:i for i,F in enumerate(facets)}
    rid={}
    for F in facets:
        for R,_ in ridges_of(F): rid.setdefault(R,len(rid))
    M=[[Fraction(0)]*len(facets) for _ in rid]
    for F in facets:
        for R,s in ridges_of(F): M[rid[R]][idx[F]]=Fraction(s)
    n=len(facets); piv=[]; r=0
    for c in range(n):
        p=None
        for i in range(r,len(M)):
            if M[i][c]!=0: p=i;break
        if p is None: continue
        M[r],M[p]=M[p],M[r]
        pv=M[r][c]; M[r]=[x/pv for x in M[r]]
        for i in range(len(M)):
            if i!=r and M[i][c]!=0:
                f=M[i][c]; M[i]=[a-f*b for a,b in zip(M[i],M[r])]
        piv.append(c); r+=1
    free=[c for c in range(n) if c not in piv]
    basis=[]
    for fc in free:
        v=[Fraction(0)]*n; v[fc]=Fraction(1)
        for i,pc in enumerate(piv): v[pc]=-M[i][fc]
        basis.append(v)
    return basis

def alg_propagate(facets):
    by=defaultdict(list)
    for F in facets:
        for R,s in ridges_of(F): by[R].append((F,s))
    if any(len(v)!=2 for v in by.values()): return None
    c={facets[0]:1}; dq=deque([facets[0]])
    while dq:
        F=dq.popleft()
        for R,s in ridges_of(F):
            (A,sa),(B,sb)=by[R]
            G,sg=(B,sb) if A==F else (A,sa)
            val=-c[F]*s*sg  # c_F s + c_G sg=0, sg=±1
            if G in c:
                if c[G]!=val: return 'INCONSISTENT'
            else: c[G]=val; dq.append(G)
    return c if len(c)==len(facets) else 'DISCONNECTED'

def orient(facets):
    facets=sorted(facets)
    basis=alg_nullspace(facets)
    rank=len(basis)
    z1=None
    if rank==1:
        v=basis[0]; f=next(x for x in v if x!=0); v=[x/f for x in v]
        if all(abs(x)==1 for x in v): z1={F:int(x) for F,x in zip(facets,v)}
    z2=alg_propagate(facets)
    agree = (z1 is not None and isinstance(z2,dict) and z1==z2)
    return facets,rank,z1,z2,agree

def auts(verts,facets):
    fs=set(facets); verts=list(verts); k=len(facets[0])
    # DFS with pruning: map vertices in order, check all faces fully mapped are facets-subsets
    # use lower faces: set of all subsets of facets
    allf=set()
    for F in facets:
        for r in range(1,k+1):
            for S in itertools.combinations(F,r): allf.add(S)
    nonf_pairs=None
    res=[]
    img={}; used=set()
    # faces by max vertex position
    pos={v:i for i,v in enumerate(verts)}
    subs=defaultdict(list)
    for S in allf: subs[max(pos[v] for v in S)].append(S)
    nonsubs=defaultdict(list)
    for r in range(1,k+1):
        for S in itertools.combinations(verts,r):
            if S not in allf: nonsubs[max(pos[v] for v in S)].append(S)
    def rec(i):
        if i==len(verts): res.append(dict(img)); return
        v=verts[i]
        for w in verts:
            if w in used: continue
            img[v]=w; used.add(w); ok=True
            for S in subs[i]:
                if tuple(sorted(img[x] for x in S)) not in allf: ok=False;break
            if ok:
                for S in nonsubs[i]:
                    if tuple(sorted(img[x] for x in S)) in allf: ok=False;break
            if ok: rec(i+1)
            used.discard(w); del img[v]
    rec(0)
    return res

def act(g,z):
    out={}
    for F,c in z.items():
        im=tuple(g[x] for x in F)
        out[tuple(sorted(im))]=c*perm_sign_sort(im)
    return out
def sign_of(g,z):
    a=act(g,z)
    if a==z: return +1
    if a=={F:-c for F,c in z.items()}: return -1
    return 0

def analyze(name,verts,facets):
    facets=sorted(tuple(sorted(F)) for F in facets)
    fs,rank,z1,z2,agree=orient(facets)
    P(f'== {name}: |V|={len(verts)} facets={len(fs)} rank={rank} nullspace_z_ok={z1 is not None} propagate_ok={isinstance(z2,dict)} agree={agree}')
    if not agree: P('   !!! ALGORITHMS DISAGREE / FAIL', z2 if not isinstance(z2,dict) else ''); return None
    G=auts(verts,fs)
    sg=[sign_of(g,z1) for g in G]
    assert 0 not in sg
    rev=sum(1 for s in sg if s==-1)
    P(f'   #Aut={len(G)} #rev={rev} orbits={1 if rev>0 else 2}')
    return dict(z=z1,G=G,sg=sg,rev=rev,agree=agree,facets=fs,name=name,verts=verts)

res=[]
def cross(n):
    V=[(i,s) for i in range(n) for s in (1,-1)]
    return V,[tuple(sorted(c)) for c in itertools.product(*[[(i,1),(i,-1)] for i in range(n)])]
def encode(V,F):  # relabel to ints
    m={v:i for i,v in enumerate(V)}
    return list(range(len(V))),[tuple(sorted(m[x] for x in f)) for f in F],m
for n in (2,3):
    V,F=cross(n); Vi,Fi,_=encode(V,F)
    r=analyze(f'Cross n={n}',Vi,Fi); res.append(r)
    if n==2: calib = (r['G'] and len(r['G'])==8 and r['rev']==4 and r['agree'])
P('CALIBRATION square:', 'PASS' if calib else 'FAIL')
if not calib: open(__file__.replace('.py','_results.txt'),'w',encoding='utf-8').write('\n'.join(OUT)); sys.exit()

def cyc(n,d):
    F=[]
    for S in itertools.combinations(range(n),d):
        ok=True
        for i in range(n):
            for j in range(i+1,n):
                if i in S or j in S: continue
                if sum(1 for x in S if i<x<j)%2: ok=False
        if ok: F.append(S)
    return list(range(n)),F
for n,d in [(7,2),(7,4),(8,4),(9,4),(9,6),(6,4)]:
    V,F=cyc(n,d); res.append(analyze(f'C({n},{d})',V,F))

Tf=[]
for i in range(7):
    Tf.append(tuple(sorted(((i)%7,(i+1)%7,(i+3)%7)))); Tf.append(tuple(sorted(((i)%7,(i+2)%7,(i+3)%7))))
rT=analyze('T',list(range(7)),Tf); res.append(rT)
Nv,Sv=7,8
STf=[tuple(sorted(F+(x,))) for F in Tf for x in (Nv,Sv)]
rST=analyze('S0*T',list(range(9)),STf); res.append(rST)
Df=list(itertools.combinations(range(7),6))
rD=analyze('dDelta6',list(range(7)),Df); res.append(rD)

neg={k:(-k)%7 for k in range(7)}
P('SPECIAL1: k->-k mod 7  on dDelta6:', '+z' if sign_of(neg,rD['z'])==1 else '-z', '| on T:', '+z' if sign_of(neg,rT['z'])==1 else '-z', '| T-facet check:', set(act(neg,rT['z']).keys())==set(rT['z'].keys()))
cnt=defaultdict(int); bad=0
for g,s in zip(rST['G'],rST['sg']):
    swap = g[Nv]==Sv
    if set(g[x] for x in range(7))!=set(range(7)): bad+=1; continue
    st=sign_of({x:g[x] for x in range(7)},rT['z'])
    cnt[(('swapNS' if swap else 'fixNS'),('T:+' if st==1 else 'T:-'), ('total:+' if s==1 else 'total:-'))]+=1
P('SPECIAL2: S0*T (swapNS, sign on T, sign on whole z) counts:',dict(cnt),'| g not preserving T:',bad)
open(__file__.replace('.py','_results.txt'),'w',encoding='utf-8').write('\n'.join(OUT))
k=sum(1 for r in res if r and r['agree'])
P(f'RECOMPUTE: 校准 PASS · 两算法一致 {k}/{len(res)}')
open(__file__.replace('.py','_results.txt'),'w',encoding='utf-8').write('\n'.join(OUT))
