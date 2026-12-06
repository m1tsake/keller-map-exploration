from sympy.polys.rings import ring
from sympy.polys.domains import GF
from itertools import combinations_with_replacement,product
R,x,y,z,a,b,c,d,p,q=ring('x,y,z,a,b,c,d,p,q',GF(1009)); t=x*y
U=(1+t)**2*z+y*y*(4+3*t)
f=[(1+t)*U,y+3*x*U,2*x-3*x*x*y-x**3*z]
B0=3*x*z+9*y; A0=t*z+3*y*y+3*z
A=a+A0; B=b+B0; K=c-d*d-2*d*t; D=d+t; P=p+a*(d-t)-c*z+7*y*y; Q=q+b*(d-t)+6*x*z
assert 3*A0==y*B0+9*z
prime=1009
idx=list(combinations_with_replacement(range(6),2))+list(combinations_with_replacement(range(6),3))
def vec(poly): return {m:int(v)%prime for m,v in poly.items() if sum(m)>3 and v}
def reduce(v,piv):
 v=v.copy()
 while v:
  m=max(v)
  if m not in piv:break
  k=v[m]
  for j,w in piv[m].items():
   u=(v.get(j,0)-k*w)%prime
   if u:v[j]=u
   else:v.pop(j,None)
 return v

def run(aux):
 piv={}
 for ind in idx:
  pp=aux[ind[0]]*aux[ind[1]]
  if len(ind)==3:pp*=aux[ind[2]]
  v=reduce(vec(pp),piv)
  if v:
   m=max(v);k=pow(v[m],-1,prime);piv[m]={j:(k*w)%prime for j,w in v.items()}
 return tuple(not reduce(vec(g),piv) for g in f),len(piv)

if __name__=='__main__':
 best=0; tested=0; hist={}; ranks={}
 for aa,kk,qq,rr,pp in product([0,1,-1],[0,1,-1],[0,1,-1,2,-2],[0,1,-1],[0,1,-1]):
  aux=[A+aa*y*b,B,K+kk*x*x,D,P+pp*y*x*x,Q+qq*d*B0+rr*b*t]
  flags,rk=run(aux); tested+=1;hist[flags]=hist.get(flags,0)+1; ranks[rk]=ranks.get(rk,0)+1
  n=sum(flags)
  if n>best:
   best=n;print('best',n,flags,'params',aa,kk,qq,rr,pp,'rank',rk,flush=True)
  if n==3:print('FOUND',aa,kk,qq,rr,pp,flush=True);break
 print('tested',tested,'hist',hist,'ranks',ranks,flush=True)
