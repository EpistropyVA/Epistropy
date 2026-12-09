"""Ray shooting for the amoeba-complement component C of G(-3;z) (log|z| coords) containing the real torus.
G = exact integer Laurent polynomial (exps in [-2,2]^3, from G_int_coeffs_s55.json).
t*(v) = first t where min_theta |G(exp(t v + i theta))| = 0.  h(u)=sup_{L in C} u.L  is the support function."""
import numpy as np, json, os, sys
from scipy.optimize import least_squares
HERE=os.path.dirname(os.path.abspath(__file__))
c=json.load(open(os.path.join(HERE,'G_int_coeffs_s55.json')))
E=np.array([eval(k) for k in c]); CO=np.array([c[k] for k in c],float)
def Gz(w):  # w (...,3) complex logs; G(exp(w))
    return np.tensordot(np.exp(w@E.T),CO,axes=(-1,0)) if False else (np.exp(w@E.T)*CO).sum(-1)
NG=36
_th=2*np.pi*np.arange(NG)/NG
TH=np.stack(np.meshgrid(_th,_th,_th,indexing='ij'),-1).reshape(-1,3)
def mmin(t,v,ncand=12):
    w=t*np.asarray(v)[None,:]+1j*TH
    a=np.abs(Gz(w))
    idx=np.argpartition(a,ncand)[:ncand]
    best=1e300; scl=max(a.min(),1e-300)*0+np.abs(a).max()**0*1.0
    scl=max(np.sort(a)[len(a)//2],1.0)
    for i in idx:
        def f(th):
            g=Gz(t*np.asarray(v)+1j*th); return [g.real/scl,g.imag/scl]
        r=least_squares(f,TH[i],xtol=1e-15,ftol=1e-15,gtol=1e-15)
        best=min(best,np.hypot(*r.fun)*scl)
    return best
def tstar(v,tmax=6.0,tol=1e-7):
    v=np.asarray(v,float)
    sc=abs(Gz(1j*np.zeros(3)))
    lo,hi=0.0,None
    ts=np.linspace(0.05,tmax,60)
    for t in ts:
        if mmin(t,v)<1e-6:
            hi=t;break
        lo=t
    if hi is None: return np.inf
    while hi-lo>tol:
        mid=(lo+hi)/2
        if mmin(mid,v)<1e-6: hi=mid
        else: lo=mid
    return (lo+hi)/2
if __name__=='__main__':
    print('G(1,1,1)=',Gz(np.zeros(3,complex)))
    for name,v in [('111',(1,1,1)),('110',(1,1,0)),('100',(1,0,0))]:
        v=np.array(v,float);v/=np.linalg.norm(v)
        t=tstar(v); print(name,'t*',t,'point L=',t*v,'e^L=',np.exp(t*v),flush=True)
