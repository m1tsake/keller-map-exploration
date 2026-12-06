import sympy as s
from collections import defaultdict
x,y,z,a,b,c,d,h,p,q=s.symbols('x y z a b c d h p q'); V=[x,y,z,a,b,c,d,p,q]; t=x*y; U=(1+t)**2*z+y*y*(4+3*t); f1=(1+t)*U; f2=y+3*x*U; f3=2*x-3*x*x*y-x**3*z
A=a+t*z+3*y*y+3*z; B=b+3*x*z+9*y; C=c+t*t; D=d+t; P=p-a*(t-d)-c*z+7*y*y; Q=q-b*(t-d)+6*x*z
T=s.Matrix([x,y,z,A,B,C-D**2,D,P,Q]); Jt=T.jacobian(V); f=s.Matrix([f1,f2,f3]); jf=f.jacobian(V[:3]); assert s.factor(jf.det())==-2
# polynomial cofactor vector in source coordinates; w*gradient(f3)=1
w=(Jt.inv(method='DM')*s.Matrix([*list(-jf.adjugate()[:,2]/2),0,0,0,0,0,0])).applyfunc(s.expand)
assert s.expand(sum(wi*s.diff(f3,vi) for wi,vi in zip(w,V)))==1
# multiply by 2 to use integer coefficients
w=[s.Poly(2*wi,*V).as_dict() for wi in w]
from itertools import combinations_with_replacement
mons=[(0,)*9]
for k in range(1,4):
 for inds in combinations_with_replacement(range(9),k):
  e=[0]*9
  for j in inds:e[j]+=1
  mons.append(tuple(e))
rows=defaultdict(dict)
for j,e in enumerate(mons):
 col=defaultdict(int)
 for i,ei in enumerate(e):
  if not ei:continue
  u=list(e);u[i]-=1
  for k,v in w[i].items():col[tuple(a+b for a,b in zip(k,u))]+=int(v)*ei
 for m,v in col.items():
  if v:rows[m][j]=v
rows[(0,)*9][len(mons)]=2
print('equations',len(rows),'unknowns',len(mons),flush=True)
# modular inconsistent rank cert; exact rational if consistent
prime=1009
piv={};inconsistent=False
for row in rows.values():
 r={i:v%prime for i,v in row.items() if v%prime}
 while r:
  i=min(r)
  if i not in piv:
   inv=pow(r[i],-1,prime);piv[i]={j:v*inv%prime for j,v in r.items()};break
  a0=r[i]
  for j,v in piv[i].items():
   z0=(r.get(j,0)-a0*v)%prime
   if z0:r[j]=z0
   else:r.pop(j,None)
print('modular ranks',sum(i<len(mons) for i in piv),len(piv),flush=True)
# exact sparse rational elimination (modular inconsistency alone not enough for rational system)
piv={}
for row in rows.values():
 r={i:s.Rational(v) for i,v in row.items() if v}
 while r:
  i=min(r)
  if i not in piv:
   inv=1/r[i];piv[i]={j:v*inv for j,v in r.items()};break
  a0=r[i]
  for j,v in piv[i].items():
   z0=r.get(j,0)-a0*v
   if z0:r[j]=z0
   else:r.pop(j,None)
print('rational ranks',sum(i<len(mons) for i in piv),len(piv),flush=True)
assert len(rows)==4191 and len(mons)==220
assert sum(i<len(mons) for i in piv)==211 and len(piv)==212
if len(mons) not in piv:
 sol=[s.S(0)]*len(mons)
 for i in sorted(piv,reverse=True):sol[i]=piv[i].get(len(mons),0)-sum(v*sol[j] for j,v in piv[i].items() if i<j<len(mons))
 print('solution',s.expand(sum(c*s.prod(v**k for v,k in zip(V,e)) for c,e in zip(sol,mons))))
