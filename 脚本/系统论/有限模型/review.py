"""Independent record/decoder checks from extension rows, no path search."""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import sys
_scripts = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_scripts))
from experiment import Experiment
from inspect_rows import source, rows, E, P, Y, C, R

def parity(x):
    return int(x).bit_count() % 2

def adjacent(a,b):
    return int(a)^int(b) in (1,2,4)

def direction(v,y):
    return str(sum(int(x)^int(y) for x in v if adjacent(x,y)))

U = '01234567'
def at(x):
    return ''.join(sorted(set(x)))

def prev(v):
    k = len(v)
    if k==1:
        return '-'
    if k==2:
        return '0'
    return ''.join(x for x in v if x!='0' and parity(x)==k%2)

def remaining(v):
    a, = [x for x in U if x not in v and parity(x)==len(v)%2]
    return a

def endpoints(v,r):
    k = len(v)
    if k==1:
        return '0'
    if k<=5:
        return ''.join(x for x in v if x!='0' and parity(x)!=k%2)
    if k<=7:
        y = remaining(v)
        return ''.join(x for x in U if adjacent(y,x) and adjacent(r,x))
    return ''

# A state is (visited, distinct I, endpoint or '', integer code).
# For C alone one bit through length 5. For R and CR, one of six labels
# encodes (previous rank, current rank). P+ supplies current externally.
def pack(v,d,x,r,plus,query):
    a = prev(v).index(r) if 'R' in query else 0
    if plus:
        return (v,d,x,a)
    b = 0
    if len(v)<=5 or 'R' in query:
        choices = endpoints(v,r)
        if x in choices:
            b = choices.index(x)
    assert a < 3 and b < 2
    return (v,d,'',2*a+b)

def unpack(s,plus,query):
    v,d,x,z = s
    r = prev(v)[z if plus else z//2] if 'R' in query else None
    if not plus and len(v)<8 and (len(v)<=5 or 'R' in query):
        x = endpoints(v,r)[z%2]
    return x,r

def answer(s,plus,query):
    v,d,_,_ = s
    x,r = unpack(s,plus,query)
    c = None
    if 'C' in query:
        if len(v)==8 or len(d)!=len(v):
            c = ''
        elif len(v)>=6:
            c = remaining(v)
        else:
            c = ''.join(y for y in U if y not in v and adjacent(x,y) and direction(v,y) not in d)
    return (c,r)

def update(s,y,plus,query):
    v,d,_,_ = s
    x,_ = unpack(s,plus,query)
    return pack(at(v+y),at(d+direction(v,y)),y,x,plus,query)

def target(h,q):
    return (C[h] if 'C' in q else None,R[h] if 'R' in q else None)

def static_both(v,d,x,r):
    # Carrier under P for the joint query. Up to length 5 save only E's
    # rank, then save only R's rank. Reconstruct the other answer locally.
    return endpoints(v,None).index(x) if len(v)<=5 else prev(v).index(r)

def static_read(v,d,z):
    k=len(v)
    c,_=answer((v,d,'',z if k<=5 else 0),False,'C')
    if k!=5:
        return c,prev(v)[0 if k<=4 else z]
    x=endpoints(v,None)[z]
    a,b=prev(v)
    r,=[q for p,q in [(a,b),(b,a)] if adjacent('0',p) and adjacent(q,x)]
    return c,r

def check(plus,q):
    groups=defaultdict(list)
    for h,p in P.items():
        groups[p+(h[-1] if plus else '',)].append(h)
    stat={p: len({target(h,q) for h in hs}) for p,hs in groups.items()}
    # Adversarial lower bound. Within the same group compare outputs now,
    # then all common legal next letters. Every clique needs distinct states.
    witness=[]
    for hs in groups.values():
        conflict = {(a,b) for a,b in combinations(hs,2)
                    if target(a,q)!=target(b,q) or any(target(a+y,q)!=target(b+y,q)
                    for y in set(Y[a])&set(Y[b]))}
        for n in range(len(witness)+1, len(hs)+1):
            clique = next((c for c in combinations(hs,n)
                           if all(pair in conflict for pair in combinations(c,2))),None)
            if not clique:
                break
            witness=list(clique)
    states={'0': pack('0','0','0','-',plus,q)}
    errors=[]
    for h in sorted(P,key=len):
        if len(h)>1:
            states[h]=update(states[h[:-1]],h[-1],plus,q)
        s=states[h]
        if s[:2]!=P[h] or (plus and s[2]!=h[-1]) or answer(s,plus,q)!=target(h,q):
            errors.append([h,s,answer(s,plus,q),target(h,q)])
    peak=max(s[-1] for s in states.values())+1
    return {'static':max(stat.values()), 'dynamic_lb':len(witness),'witness':witness,
            'dynamic_ub':peak,'groups':len(groups),'max_fiber':max(map(len,groups.values())),
            'static_peak_count':list(stat.values()).count(max(stat.values())),
            'static_example':groups[max(stat,key=stat.get)],'updates':len(states)-1,'errors':errors}

def main():
    with Experiment(__file__,goal='检验立方体前缀的静态码与更新码，已知预期',
        scope='只取前缀路径、方向集与可延性三字段。更新保证输入合法，覆盖死路前缀，不重建生成器',
        method='同观测下现问与共同后继冲突团给下界，独立无表编码从初态逐步回放给上界',
        inputs=[source, source.parent.parent / 'inspect_rows.py']) as exp:
        keys=[(p,q) for p in [False,True] for q in ['C','R','CR']]
        exp.register('data','112 前缀依赖齐备，校准与方向集判据一致')
        exp.register('bounds','三项预期位宽成立，直编逐条可更新',keys=keys)
        exp.register('mutation','只留原有上一端，不另存当前端，在输入7后仍可答R',expect=False)
        exp.register('joint_static','联合查询分段静态编码三个码字，逐条复核')
        failures=[h for h in E if (len(P[h][1])==len(h))!=E[h] or (len(h)>1 and h[:-1] not in E)]
        calibration=[target(h,'CR') for h in ('0132','0231')]
        exp.observe('data',len(rows)==len(E)==112 and not failures and calibration==[('6','3'),('5','3')],
                    evidence={'rows':len(rows),'distinct':len(E),'failures':failures,'calibration':calibration})
        for p,q in keys:
            z=check(p,q)
            a,b = (1 if p else 2,1 if p else 2) if q=='C' else (3,3 if p else 6)
            exp.observe('bounds',z['static']==a and z['dynamic_lb']==z['dynamic_ub']==b
                        and z['updates']==111 and not z['errors'],key=(p,q),evidence=z)
        a,b='0132645','0231546'
        assert P[a]==P[b] and R[a]==R[b] and C[a]==C[b]=='7'
        exp.observe('mutation',R[a+'7']==R[b+'7'],evidence=[(h,C[h],R[h],R[h+'7']) for h in (a,b)])
        labels={h:static_both(*P[h],h[-1],R[h]) for h in E}
        bad=[h for h in E if static_read(*P[h],labels[h])!=target(h,'CR')]
        exp.observe('joint_static',not bad and set(labels.values())=={0,1,2},
                    evidence={'inputs':len(labels),'labels':sorted(set(labels.values())),'errors':bad})
    return exp.exit_code

if __name__=='__main__':
    raise SystemExit(main())
