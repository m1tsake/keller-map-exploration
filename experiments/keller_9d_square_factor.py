from sympy.polys.rings import ring
from sympy.polys.domains import GF, QQ
from itertools import product, combinations_with_replacement
from collections import Counter
import sympy as s
# Triangular auxiliary coordinates and output shears preserve determinant and collisions.
def setup(domain):
 R,x,y,z,a,b,h,k,c,p=ring('x,y,z,a,b,h,k,c,p',domain)
 t=x*y; U=(1+t)**2*z+y*y*(4+3*t)
 f=[(1+t)*U,y+3*x*U,2*x-3*x*x*y-x**3*z]
 return R,(x,y,z,a,b,h,k,c,p),f,t*z+3*y*y+3*z,3*x*z+9*y
idx=[i for d in (2,3) for i in combinations_with_replacement(range(6),d)]
def scan(domain,params):
 R,(x,y,z,a,b,h,k,c,p),f,A0,B0=setup(domain)
 i,j,u,v,w=params
 H=h+x*x; Y=k+y*y
 K=c-h*y*y-k*x*x-h*k+i*h*x*y+j*k*x*y
 A=a+A0; B=b+B0
 P=p+u*a*y*y+v*b*x*x+w*(h*y*z+k*x*z)+7*x*y+6*y*z
 aux=[A,B,H,Y,K,P]
 assert all(max(map(sum,g.monoms()))<=3 for g in aux)
 def high(g): return {m:r for m,r in g.items() if sum(m)>3 and r}
 piv={}
 def reduce(r):
  while r:
   m=max(r,key=lambda m:(sum(m),m))
   if m not in piv: break
   q=r[m]
   for k,v in piv[m].items():
    a=r.get(k,domain.zero)-q*v
    if a:r[k]=a
    else:r.pop(k,None)
  return r
 for ind in idx:
  g=R.one
  for l in ind:g*=aux[l]
  r=reduce(high(g))
  if r:
   m=max(r,key=lambda m:(sum(m),m));q=domain.one/r[m];piv[m]={k:v*q for k,v in r.items()}
 flags=tuple(not reduce(high(g)) for g in f)
 return flags,len(piv)
if __name__=='__main__':
 R,vs,f,*_=setup(QQ); v=tuple(s.Symbol(str(x)) for x in vs[:3]); fs=[g.as_expr() for g in f]
 assert s.factor(s.Matrix(fs).jacobian(v).det())==-2
 pts=[(0,0,-s.Rational(1,4)),(1,-s.Rational(3,2),s.Rational(13,2)),(-1,s.Rational(3,2),s.Rational(13,2))]
 assert len({tuple(g.subs(dict(zip(v,q))) for g in fs) for q in pts})==1
 hist=Counter(); ranks=Counter(); best=-1
 for params in product((0,1,-1),repeat=5):
  flags,r=scan(GF(1009),params)
  # If modular rank is deficient or a candidate is found, check over Q.
  if r!=len(idx) or any(flags[:2]):flags,r=scan(QQ,params)
  hist[flags]+=1;ranks[r]+=1
  if sum(flags)>best:best=sum(flags);print('best',params,flags,r,flush=True)
  if all(flags): print('candidate',params,scan(QQ,params),flush=True)
 print('tested',sum(hist.values()),'flags',hist,'ranks',ranks,'columns',len(idx),flush=True)
