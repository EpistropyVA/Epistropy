"""equal_weight_requires_the_eighth_point.py

What it computes
    Orbit counts: GL(3,2) on F_2^3 (two orbits 1+7), AGL(3,2) (one orbit of 8, order 1344),
    and in PG(3,2) the 7 planes through a point with every other point in exactly 3 of them.

Scope
    F_2^3 and PG(3,2) only; groups enumerated by brute force.

Basis
    Cited by product/math/F₂³射影几何与Clifford-八元数分叉的Fano机制.md §6b (moved from S⁰串联 §1b.34).
    Code body recovered verbatim from the original run (Bash heredoc, 2026-08-29; the
    original was run from stdin and never saved as a .py file). Only three edits to that
    body: a FALSIFY switch at one line, the output path routed through OUTFILE, and the
    reconciliation gate appended.

Rebuild note
    重建件：v543 按 `equal_weight_requires_the_eighth_point_results_old.txt` 复现，同方法、见过旧值
    (transcript recovery of the same code: a re-run of one reading, not an independent source).

Reconciliation gate
    Every output line and every numeric token is compared with equal_weight_requires_the_eighth_point_results_old.txt;
    a normal run asserts full identity and writes equal_weight_requires_the_eighth_point_results.txt.

Falsification arm (python equal_weight_requires_the_eighth_point.py --falsify ; writes no file)
    --falsify keeps only 4 of the 8 translations. The |AGL(3,2)| line and gate E2 must differ;
    the E1 line and the PG(3,2) lines must stay identical.
    Predicted-FAIL line prefixes: ['  |AGL(3,2)|', '  E2 ']
    Predicted-SAME line prefixes: ['  |GL(3,2)|', '  points 15', '  planes through', '  E1 ']
"""
import io, os, sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
NAME = "equal_weight_requires_the_eighth_point"
FALSIFY = "--falsify" in sys.argv
OUTFILE = os.devnull if FALSIFY else NAME + "_results.txt"
EXPECT_FAIL = ['  |AGL(3,2)|', '  E2 ']
EXPECT_SAME = ['  |GL(3,2)|', '  points 15', '  planes through', '  E1 ']
# ---- recovered body begins ----
import sys; sys.stdout.reconfigure(encoding='utf-8')
from itertools import product
from collections import Counter
out=[]; w=out.append
w("Equal weight requires the eighth point: orbit counts")
w("")
w("pre-registered: E1 GL(3,2) has TWO orbits on F_2^3, sizes 1 and 7.")
w("                E2 AGL(3,2) has ONE orbit, size 8, and |AGL| = 1344.")
w("                E3 in PG(3,2) the number of planes through a point is 7.")
w("                E4 each other point of PG(3,2) lies in 3 of those 7 planes.")
w("")
V3=list(product((0,1),repeat=3))
def gl3():
    G=[]
    for cols in product(V3,repeat=3):
        span=set()
        for c in product((0,1),repeat=3):
            span.add(tuple(sum(c[j]*cols[j][r] for j in range(3))%2 for r in range(3)))
        if len(span)==8: G.append(cols)
    return G
GL=gl3()
def act(cols,v): return tuple(sum(v[j]*cols[j][r] for j in range(3))%2 for r in range(3))

w("== E1: GL(3,2) acting on the eight points of F_2^3 ==")
seen=set(); orb=[]
for v in V3:
    if v in seen: continue
    o={act(g,v) for g in GL}; orb.append(len(o)); seen|=o
w("  |GL(3,2)| = %d    orbit sizes = %s    number of orbits = %d"
  %(len(GL),sorted(orb),len(orb)))
E1 = sorted(orb)==[1,7]

w("")
w("== E2: AGL(3,2) = GL translated ==")
AGL=[(g,t) for g in GL for t in (V3 if not FALSIFY else V3[:4])]
def acta(gt,v):
    g,t=gt; u=act(g,v); return tuple((u[i]+t[i])%2 for i in range(3))
seen=set(); orba=[]
for v in V3:
    if v in seen: continue
    o={acta(gt,v) for gt in AGL}; orba.append(len(o)); seen|=o
w("  |AGL(3,2)| = %d    orbit sizes = %s    number of orbits = %d"
  %(len(AGL),sorted(orba),len(orba)))
E2 = (len(AGL)==1344 and sorted(orba)==[8])

w("")
w("== E3/E4: PG(3,2) -- planes through a fixed point ==")
V4=[v for v in product((0,1),repeat=4) if any(v)]
planes=[]
for a in V4:
    P=frozenset(p for p in V4 if sum(x*y for x,y in zip(a,p))%2==0)
    if P not in planes: planes.append(P)
w("  points %d   planes %d   points per plane %s"
  %(len(V4),len(planes),sorted({len(P) for P in planes})))
p0=V4[0]
through=[P for P in planes if p0 in P]
w("  planes through the fixed point %s : %d"%(str(p0),len(through)))
cnt=Counter()
for P in through:
    for q in P:
        if q!=p0: cnt[q]+=1
w("  each other point lies in how many of those planes : %s"
  %sorted(set(cnt.values())))
w("  number of other points covered : %d"%len(cnt))
E3 = len(through)==7
E4 = set(cnt.values())=={3} and len(cnt)==14

w("")
w("== gates ==")
for n,v in (("E1 GL: two orbits, 1 + 7 (the origin is fixed)",E1),
            ("E2 AGL: one orbit of 8, order 1344",E2),
            ("E3 seven Fano planes through each point of PG(3,2)",E3),
            ("E4 every other point lies in exactly 3 of the seven",E4)):
    w("  %-52s : %s"%(n,"PASS" if v else "FAIL"))
w("")
if E1 and E2:
    w("  reading (hangs on E1 and E2): with seven points the acting group that")
    w("  preserves the structure fixes the origin, so the origin is not on equal")
    w("  footing with them -- the orbit spectrum is 7 + 1. Admitting the eighth")
    w("  point replaces GL by AGL, translations act, and all eight fall into a")
    w("  single orbit. Equal weight is exactly the passage from two orbits to one.")
txt="\n".join(out); print(txt)
open(OUTFILE,"w",encoding="utf-8").write(txt+"\n")
# ---- recovered body ends ----

# ---------------------------------------------------------------------------
# reconciliation gate (rebuild v543): compare against the pre-rebuild reading
# ---------------------------------------------------------------------------
def _reconcile(txt):
    import re
    oldp = NAME + "_results_old.txt"
    if not os.path.exists(oldp):
        raise SystemExit("reconciliation gate: %s missing (old reading must be kept beside this script)" % oldp)
    old = io.open(oldp, encoding="utf-8").read().rstrip("\n").split("\n")
    new = txt.rstrip("\n").split("\n")
    num = lambda s: re.findall(r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?", s)
    on = [x for l in old for x in num(l)]; nn = [x for l in new for x in num(l)]
    N = max(len(old), len(new))
    get = lambda a, i: a[i] if i < len(a) else "<absent>"
    diff = [i for i in range(N) if get(old, i) != get(new, i)]
    nok = sum(1 for a, b in zip(on, nn) if a == b)
    print("")
    print("== reconciliation vs %s ==" % oldp)
    print("  lines identical   : %d/%d   (old %d lines, new %d lines)" % (N - len(diff), N, len(old), len(new)))
    print("  numeric tokens    : %d/%d identical   (old %d tokens, new %d tokens)" % (nok, max(len(on), len(nn)), len(on), len(nn)))
    for i in diff[:40]:
        print("  line %d  old: %s" % (i + 1, get(old, i)))
        print("  line %d  new: %s" % (i + 1, get(new, i)))
    if not FALSIFY:
        assert not diff and on == nn, "reconciliation gate FAILED"
        print("  gate: PASS (every line and every numeric token identical)")
    else:
        dl = [get(old, i) for i in diff]
        miss = [p for p in EXPECT_FAIL if not any(l.startswith(p) for l in dl)]
        leak = [p for p in EXPECT_SAME if any(l.startswith(p) for l in dl)]
        print("  falsification arm: predicted-FAIL prefixes hit %d/%d ; predicted-SAME prefixes leaked %d/%d"
              % (len(EXPECT_FAIL) - len(miss), len(EXPECT_FAIL), len(leak), len(EXPECT_SAME)))
        if miss: print("    not hit :", miss)
        if leak: print("    leaked  :", leak)
        assert diff and not miss and not leak, "falsification arm did not fire as predicted"
        print("  arm: FIRED as predicted")

_reconcile(txt)
