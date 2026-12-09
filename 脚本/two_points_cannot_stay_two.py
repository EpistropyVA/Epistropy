"""two_points_cannot_stay_two.py

What it computes
    Collinearity forcing: in PG(2,q), q=2,3,5,7, the number of non-collinear point pairs (0);
    in F_2^3 minus 0 every pair forces a distinct third point; uncovered cross pairs for two Fano
    planes glued disjointly (49) or at one point (36).

Scope
    prime q only (normalisation uses Fermat inverse); two-plane gluing counts are closed-form lines.

Basis
    Cited by product/math/F₂³射影几何与Clifford-八元数分叉的Fano机制.md §6b (moved from S⁰串联 §1b.34).
    Code body recovered verbatim from the original run (Bash heredoc, 2026-08-29; the
    original was run from stdin and never saved as a .py file). Only three edits to that
    body: a FALSIFY switch at one line, the output path routed through OUTFILE, and the
    reconciliation gate appended.

Rebuild note
    重建件：v543 按 `two_points_cannot_stay_two_results_old.txt` 复现，同方法、见过旧值
    (transcript recovery of the same code: a re-run of one reading, not an independent source).

Reconciliation gate
    Every output line and every numeric token is compared with two_points_cannot_stay_two_results_old.txt;
    a normal run asserts full identity and writes two_points_cannot_stay_two_results.txt.

Falsification arm (python two_points_cannot_stay_two.py --falsify ; writes no file)
    --falsify replaces XOR by OR in V2. Only the V2 line must differ (predicted 9/21: comparable
    pairs fail); V1 table, V3/V4 counts must stay identical.
    Predicted-FAIL line prefixes: ['  pairs 21 ;']
    Predicted-SAME line prefixes: ['   2       7', '   7      57', '  model I ', '  model II']
"""
import io, os, sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
NAME = "two_points_cannot_stay_two"
FALSIFY = "--falsify" in sys.argv
OUTFILE = os.devnull if FALSIFY else NAME + "_results.txt"
EXPECT_FAIL = ['  pairs 21 ;']
EXPECT_SAME = ['   2       7', '   7      57', '  model I ', '  model II']
# ---- recovered body begins ----
import sys; sys.stdout.reconfigure(encoding='utf-8')
from itertools import combinations, product

out=[]
w=out.append
w("Two points cannot stay two: the collinearity forcing, counted")
w("")

def pg2(q):
    """points and lines of PG(2,q) for prime q, as index sets."""
    pts=[]
    for v in product(range(q),repeat=3):
        if v==(0,0,0): continue
        # normalise: first nonzero coordinate = 1
        for i in range(3):
            if v[i]%q: 
                inv=pow(v[i],q-2,q) if q>2 else 1
                nv=tuple((c*inv)%q for c in v); break
        if nv not in pts: pts.append(nv)
    idx={p:i for i,p in enumerate(pts)}
    lines=[]
    for a in product(range(q),repeat=3):
        if a==(0,0,0): continue
        L=frozenset(idx[p] for p in pts if sum(x*y for x,y in zip(a,p))%q==0)
        if L not in lines: lines.append(L)
    return pts,lines

w("== V1: in one projective plane, are there two non-collinear points? ==")
w("   q   points  lines   pairs  covered  NON-collinear pairs")
for q in (2,3,5,7):
    pts,lines=pg2(q)
    n=len(pts); pairs=set(combinations(range(n),2))
    cov=set()
    for L in lines:
        for pr in combinations(sorted(L),2): cov.add(pr)
    w("  %2d %7d %6d %7d %8d   %d"%(q,n,len(lines),len(pairs),len(cov),len(pairs-cov)))
w("  => zero in every case: the projective axiom leaves no pair uncombined.")

w("")
w("== V2: in F2^3 minus 0, does every pair force a distinct third point? ==")
V=[v for v in product((0,1),repeat=3) if any(v)]
ok=0; tot=0
for a,b in combinations(V,2):
    tot+=1
    c=tuple(((x|y) if FALSIFY else (x^y)) for x,y in zip(a,b))
    if c!=(0,0,0) and c!=a and c!=b and c in V: ok+=1
w("  pairs %d ; every pair generates a third distinct nonzero point : %d/%d"%(tot,ok,tot))

w("")
w("== V3/V4: two Fano planes, two gluing models ==")
pts,lines=pg2(2); n=len(pts)
# model I: disjoint, 14 points
tot1=14*13//2; cov1=2*21
w("  model I  disjoint (14 pts) : pairs %d, covered by the 14 lines %d, uncovered %d"
  %(tot1,cov1,tot1-cov1))
w("           uncovered = 7^2 = %d  (matches the registered 49 in S0串联:1412)"%(7**2))
# model II: share one point, 13 points
tot2=13*12//2; cov2=2*21
w("  model II share one pt (13 pts): pairs %d, covered %d, uncovered %d"
  %(tot2,cov2,tot2-cov2))

w("")
w("== V5: minimum number of planes for two non-interfering vertices ==")
w("  with 1 plane : impossible (V1 gives 0 non-collinear pairs, every q)")
w("  with 2 planes: possible   (V3 gives %d cross pairs on no line)"%(tot1-cov1))
w("  => the lower bound 'at least two planes' follows from the projective")
w("     axiom alone. No Clifford algebra, no dimension 8, no n appears.")

w("")
w("== what each axis supplies ==")
w("  axis 1 (projective axiom) : there must be at least TWO planes.")
w("                              says nothing about q, nothing about 8.")
w("  axis 2 (Cl(0,8) module)   : capacity is exactly TWO, each 8-dimensional.")
w("                              says nothing about planes.")
w("  joint                      : two planes, each on 8-1 = 7 points => q=2 => Fano.")

txt="\n".join(out)
print(txt)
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
