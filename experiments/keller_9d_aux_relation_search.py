import sympy as s
x,y,z,a,b,c,d,h,p,q=s.symbols('x y z a b c d h p q')
V=[x,y,z,a,b,c,d,h,p,q]; t=x*y
U=(1+t)**2*z+y*y*(4+3*t)
f1=(1+t)*U; f2=y+3*x*U; f3=2*x-3*x*x*y-x**3*z
A=a+t*z+3*y*y+3*z; B=b+3*x*z+9*y; C=c+t*t; D=d+t; H=h+x*x; P=p-a*(t-d)-c*z+7*y*y; Q=q-b*(t-d)+6*x*z
G=s.Matrix([f1-A*C-D*P,f2-B*C-D*Q,f3+H*B/3,A,B,C-D**2,D,H,P,Q]).applyfunc(s.expand)
assert [s.total_degree(g) for g in G]==[3,3,3,3,2,3,2,2,3,3]
assert s.factor(s.Matrix([f1,f2,f3]).jacobian(V[:3]).det())==-2
for i in range(3,10):
 var=V[i]; others=[j for j in range(3,10) if j!=i and not G[j].has(var)]
 params=s.symbols('r:'+str(len(others)+1)); k=params[0]
 relation=k+sum(v*G[j] for v,j in zip(params[1:],others)); sub=s.expand(var-G[i]+relation)
 assert not sub.has(var)
 vv=[v for v in V if v!=var]
 gg=[s.expand(g.subs(var,sub)) for j,g in enumerate(G) if j!=i]
 eqs=set()
 for g in gg:
  for m,co in s.Poly(g,*vv).terms():
   if sum(m)>3 and co:
    poly=s.Poly(co,*params); eqs.add(poly.monic().as_expr())
 print('eliminate',var,'other outputs',[j+1 for j in others],'parameters',len(params),'high-degree coefficient equations',len(eqs),flush=True)
 if not eqs: print('all choices work');continue
 gro=s.groebner(list(eqs),*params)
 print('Groebner basis:',list(gro),flush=True)
 if list(gro)==[1]: print('no solution over any characteristic-zero field',flush=True)
from itertools import combinations_with_replacement
from collections import defaultdict
for i in [3,4,5,7,8,9]:
 var=V[i]; others=[j for j in range(3,10) if j!=i and not G[j].has(var)]; vv=[v for v in V if v!=var]
 base=s.expand(var-G[i]); assert not base.has(var)
 outs=[g for j,g in enumerate(G) if j!=i]; assert all(s.diff(g,var,2)==0 for g in outs)
 monoms=[s.S(1)]+[s.prod(G[j] for j in indices) for deg in range(1,4) for indices in combinations_with_replacement(others,deg)]
 rows=defaultdict(dict)
 for k,g in enumerate(outs):
  for m,co in s.Poly(g.subs(var,base),*vv).terms():
   if sum(m)>3 and co: rows[(k,m)][len(monoms)]=-co
  dg=s.diff(g,var)
  if not dg:continue
  for j,mon in enumerate(monoms):
   for m,co in s.Poly(dg*mon,*vv).terms():
    if sum(m)>3 and co:rows[(k,m)][j]=co
 piv={}
 for row in rows.values():
  r={j:s.Rational(v) for j,v in row.items() if v}
  while r:
   j=min(r)
   if j not in piv:
    coeff=r[j];piv[j]={k:v/coeff for k,v in r.items()};break
   coeff=r[j]
   for k,v in piv[j].items():
    w=r.get(k,0)-coeff*v
    if w:r[k]=w
    else:r.pop(k,None)
 print('cubic relations',var,'unknowns',len(monoms),'equations',len(rows),'ranks',sum(j<len(monoms) for j in piv),len(piv),flush=True)
