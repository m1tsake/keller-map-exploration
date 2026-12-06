import sympy as s
from itertools import combinations_with_replacement,product
from sympy.polys.rings import ring
from sympy.polys.domains import QQ,GF
x,y,z,a,b,c,d,h,p,q=s.symbols('x y z a b c d h p q'); V=[x,y,z,a,b,c,d,h,p,q]; t=x*y; U=(1+t)**2*z+y*y*(4+3*t)
f1=(1+t)*U; f2=y+3*x*U; f3=2*x-3*x*x*y-x**3*z
A=a+t*z+3*y*y+3*z; B=b+3*x*z+9*y; C=c+t*t; D=d+t; H=h+x*x; P=p-a*(t-d)-c*z+7*y*y; Q=q-b*(t-d)+6*x*z
G=s.Matrix([f1-A*C-D*P,f2-B*C-D*Q,f3+H*B/3,A,B,C-D**2,D,H,P,Q]).applyfunc(s.expand)
T=s.Matrix([x,y,z,A,B,C-D**2,D,H,P,Q]); assert s.factor(s.Matrix([f1,f2,f3]).jacobian(V[:3]).det())==-2; assert T.jacobian(V).det()==1
vv=[v for v in V if v!=b]; base=[s.expand(g.subs(y,y-x*z/3).subs(b,-9*y)) for j,g in enumerate(G) if j!=4]
print('base degrees', [s.total_degree(g) for g in base],flush=True)
# source changes c,p,q triangularly; force K,P,Q to prescribed cubic values by solving linear equations
R,*v=ring(','.join(map(str,vv)),QQ); X,Y,Z,AA,CC,DD,HH,PP,QQQ=v
base=[R.from_expr(g) for g in base]
def high(g):return {m:co for m,co in g.items() if sum(m)>3}
def low(g):return R.from_dict({m:co for m,co in g.items() if sum(m)<=3})
idx=[ind for deg in (2,3) for ind in combinations_with_replacement(range(7),deg)]
def mod(v):return int(v.numerator)*pow(int(v.denominator),-1,1009)%1009
def reduce(v,piv,prime=None):
 v=v.copy()
 while v:
  m=max(v)
  if m not in piv:break
  k=v[m]
  for j,w in piv[m].items():
   u=v.get(j,0)-k*w
   if prime:u%=prime
   if u:v[j]=u
   else:v.pop(j,None)
 return v
def scan(g,prime=None):
 aux=g[2:];piv={};
 def vec(p):return {m:mod(co) for m,co in high(p).items() if mod(co)} if prime else high(p)
 for ind in idx:
  pol=R.one
  for i in ind:pol*=aux[i]
  v=reduce(vec(pol),piv,prime)
  if v:
   m=max(v);k=pow(v[m],-1,prime) if prime else 1/v[m];piv[m]={j:(k*w%prime if prime else k*w) for j,w in v.items()}
 return tuple(not reduce(vec(p),piv,prime) for p in g[:2]),len(piv)
# degree-five terms in source-shifted map have factor x^2. Use low-degree replacements by h for that factor.
# Sequential solve ensures substitutions are source triangular shears with determinant one.
def make(k,l,m):
 g=base[:]
 dc=low(g[4])-g[4]-k*2*DD*HH*Z/3
 g=[p.compose(CC,CC+dc) for p in g]
 dp=low(g[7])-g[7]-l*(AA*HH*Z/3+7*HH*Z**2/9)
 g=[p.compose(PP,PP+dp) for p in g]
 dq=low(g[8])-g[8]+m*3*HH*Y*Z
 g=[p.compose(QQQ,QQQ+dq) for p in g]
 assert all(not high(p) for p in g[2:]);return g
best=-1;hist={};ranks={};n=0
for k,l,m in product(range(-2,3),repeat=3):
 g=make(k,l,m);flags,rk=scan(g,1009);n+=1;hist[flags]=hist.get(flags,0)+1;ranks[rk]=ranks.get(rk,0)+1
 if sum(flags)>best:
  best=sum(flags);print('best',flags,'parameters',k,l,m,'rank',rk,flush=True)
 if all(flags):print('candidate',k,l,m,'exact',scan(g),flush=True);break
print('tested',n,'histogram',hist,'ranks',ranks,flush=True)
# exact rational rank and residuals for the three symmetric choices
for k in [-1,0,1]:print('exact',k,scan(make(k,k,k)),flush=True)
# Explicit collision certificate after all triangular shears, for one representative.
g=make(1,1,1); expr=[p.as_expr() for p in g]; print('representative degrees',[max(map(sum,p.monoms())) for p in g],flush=True)
points=[]
for xx,yy,zz in [(0,0,-s.Rational(1,4)),(1,-s.Rational(3,2),s.Rational(13,2)),(-1,s.Rational(3,2),s.Rational(13,2))]:
 sub={x:xx,y:yy+xx*zz/3,z:zz}
 # A, D, H, K, P, Q, in triangular order.
 for i,var in [(3,a),(5,d),(6,h),(4,c),(7,p),(8,q)]:
  eq=expr[i].subs(sub); assert s.diff(eq,var)==1 and eq.free_symbols<={var}; sub[var]=-eq.subs(var,0)
 points.append(tuple(sub[i] for i in vv)); print('collision point',points[-1],flush=True)
images=[tuple(e.subs(dict(zip(vv,pt))) for e in expr) for pt in points]; assert len(set(points))==3 and len(set(images))==1;print('common image',images[0],flush=True)
# The output B is fixed to zero after a volume-preserving y shift, and B=b+9y. The restriction has determinant -2 up to coordinate ordering sign; b is deleted at the same index. Subsequent triangular source shears have determinant 1.
