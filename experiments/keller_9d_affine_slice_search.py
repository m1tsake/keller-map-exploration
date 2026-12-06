import sympy as s
x,y,z,a,b,c,d,h,p,q=s.symbols('x y z a b c d h p q'); V=[x,y,z,a,b,c,d,h,p,q]; t=x*y; U=(1+t)**2*z+y*y*(4+3*t); f1=(1+t)*U; f2=y+3*x*U; f3=2*x-3*x*x*y-x**3*z
A=a+t*z+3*y*y+3*z; B=b+3*x*z+9*y; C=c+t*t; D=d+t; H=h+x*x; P=p-a*(t-d)-c*z+7*y*y; Q=q-b*(t-d)+6*x*z
G=s.Matrix([f1-A*C-D*P,f2-B*C-D*Q,f3+H*B/3,A,B,C-D**2,D,H,P,Q]).applyfunc(s.expand)
print('degrees:',[s.total_degree(g) for g in G], flush=True)
# Exact determinant by triangular coordinates: invert stable source coordinates in terms of original x,y,z and outputs
f=s.Matrix([f1,f2,f3]); print('base determinant',s.factor(f.jacobian(V[:3]).det()),flush=True)
# source coordinate map T=(x,y,z, A,B,K,D,H,P,Q), output shear S=(F1-A(K+D²)-DP,F2-B(K+D²)-DQ,F3+HB/3,A,...)
# inverse differential: JG^-1= JT^-1 (block diag Jf^-1,I) JS^-1; evaluate polynomial via direct matrix
T=s.Matrix(V[:3]+[A,B,C-D**2,D,H,P,Q]); Jt=T.jacobian(V); invt=Jt.inv(method='DM').applyfunc(s.expand); print('invt done',flush=True)
Jf=f.jacobian(V[:3]); invf=Jf.adjugate().applyfunc(lambda z:s.expand(-z/2)); Jmid=s.diag(invf,s.eye(7));
u,v,w,aa,bb,kk,dd,hh,pp,qq=s.symbols('u v w aa bb kk dd hh pp qq'); Y=[u,v,w,aa,bb,kk,dd,hh,pp,qq]; Sinv=s.Matrix([u+aa*(kk+dd**2)+dd*pp,v+bb*(kk+dd**2)+dd*qq,w-hh*bb/3,*Y[3:]]); Js=Sinv.jacobian(Y).subs(dict(zip(Y[3:],T[3:])), simultaneous=True); I=(invt*Jmid*Js).applyfunc(s.expand); print('inverse done',flush=True)
# constant entry nonzero implies coordinate slice Jacobian constant globally
print('constant nonzero entries:',[(str(V[i]),j+1,I[i,j]) for i in range(10) for j in range(10) if not I[i,j].free_symbols and I[i,j]!=0],flush=True)
# test 10 source coordinate cuts at 0, plus collision compatible c chosen (on 3 preimages common? x=0 etc only first two from +/- have equal a,c,d,h,p)
for i in range(10):
 for val in [0, s.Rational(-33,2),s.Rational(-9,4),s.Rational(3,2),-1,s.Rational(153,8)]:
  if val!=0 and (i,val) not in [(3,s.Rational(-33,2)),(5,s.Rational(-9,4)),(6,s.Rational(3,2)),(7,-1),(8,s.Rational(153,8))]: continue
  for j in range(10):
   g=s.expand(I[i,j].subs(V[i],val))
   if not g.free_symbols and g!=0:print('cut',V[i],val,'drop',j+1,'inverse entry',g,flush=True)
# Search affine hyperplanes through the two +/- collision points, with <=2 nonzero integer normal coordinates.
import itertools,random,math,time
R=s.Rational
U=[1,R(-3,2),R(13,2),R(-33,2),-6,R(-9,4),R(3,2),-1,R(153,8),-21]
W=[-1,R(3,2),R(13,2),R(-33,2),6,R(-9,4),R(3,2),-1,R(153,8),21]
assert G.subs(dict(zip(V,U)))==G.subs(dict(zip(V,W)))
II=(6*I).applyfunc(s.expand); assert all(c.is_Integer for z0 in II for c in s.Poly(z0,*V).coeffs())
# row output with 6*I flattened, avoid numpy lambdify's float ops
ff=s.lambdify(V,list(II),modules='math',cse=True)
prime=1009
rng=random.Random(8671)
def modrat(q):
 q=R(q); return int(q.p)*pow(int(q.q),-1,prime)%prime
# compute nullspace of differences of sampled rows, using modular Gaussian elimination

def nullspace_mod(rows,n):
 a=[list(map(lambda x:int(x)%prime,r)) for r in rows]; piv=[]; k=0
 for j in range(n):
  idx=next((i for i in range(k,len(a)) if a[i][j]),None)
  if idx is None:continue
  a[k],a[idx]=a[idx],a[k]; inv=pow(a[k][j],-1,prime); a[k]=[(v*inv)%prime for v in a[k]]
  for i in range(len(a)):
   if i!=k and a[i][j]:
    c=a[i][j]; a[i]=[(v-c*w)%prime for v,w in zip(a[i],a[k])]
  piv.append(j); k+=1
  if k==len(a): break
 out=[]
 for j in range(n):
  if j in piv:continue
  v=[0]*n;v[j]=1
  for k,i in enumerate(piv):v[i]=-a[k][j]%prime
  out.append(v)
 return out
normals=set()
for i in range(10):
 for j in range(i+1,10):
  for ai in range(1,5):
   for aj in range(-4,5):
    if not aj or math.gcd(ai,aj)>1:continue
    n=[0]*10;n[i]=ai;n[j]=aj
    if sum(n[k]*(U[k]-W[k]) for k in range(10))==0:normals.add(tuple(n))
for i in range(10):
 if U[i]==W[i]:n=[0]*10;n[i]=1;normals.add(tuple(n))
# also all exact primitive two-support ratios, irrespective of coefficient size
for i,j in itertools.combinations(range(10),2):
 du,dw=R(U[i]-W[i]),R(U[j]-W[j]);
 if du and dw:
  rat=-du/dw;n=[0]*10;n[i]=int(rat.q);n[j]=int(rat.p);normals.add(tuple(n))
print('normals',len(normals),flush=True)
count=0; candidates=[]; nullcount=0
for n in sorted(normals):
 k=next(i for i in range(10) if n[i]); const=modrat(sum(n[i]*U[i] for i in range(10))); inv=pow(n[k],-1,prime)
 rr=[]
 for _ in range(15):
  point=[rng.randrange(prime) for _ in range(10)]; point[k]=(const-sum(n[i]*point[i] for i in range(10) if i!=k))*inv%prime
  m=ff(*point); rr.append([sum(n[i]*m[10*i+j] for i in range(10))%prime for j in range(10)])
 ns=nullspace_mod([[r[j]-rr[0][j] for j in range(10)] for r in rr[1:]],10)
 if ns:nullcount+=1
 good=[v for v in ns if sum(v[j]*rr[0][j] for j in range(10))%prime]
 if good: candidates.append(n);print('candidate',n,good,flush=True)
 count+=1
print('done',count,'nontrivial nullspace',nullcount,'nonzero constant candidates',len(candidates),flush=True)
# Wider normals, exactly orthogonal to collision difference, through same two preimages.
more=set(); rng=random.Random(8671)
# differences are supported on x,y,b,q; set x via 2*u_x -3*u_y -12*u_b -42*u_q=0
for _ in range(1800):
 n=[rng.randint(-3,3) for j in range(10)]; n[0]=0
 # enforce sparse normals with at least three nonzero entries
 for j in range(1,10):
  if rng.random()<.55:n[j]=0
 n[0]=3*n[1]+12*n[4]+42*n[9]; n[1:]=[2*x for x in n[1:]]
 divisor=math.gcd(*n)
 if not divisor:continue
 n=[x//divisor for x in n];
 if next(x for x in n if x)!=abs(next(x for x in n if x)):n=[-x for x in n]
 if sum(x!=0 for x in n)<3:continue
 assert sum(n[k]*(U[k]-W[k]) for k in range(10))==0
 more.add(tuple(n))
print('additional normals',len(more),flush=True)
nullcount=0; goodcount=0
for n in sorted(more):
 k=next(i for i in range(10) if n[i]); const=modrat(sum(n[i]*U[i] for i in range(10))); inv=pow(n[k],-1,prime)
 rr=[]
 for _ in range(15):
  point=[rng.randrange(prime) for _ in range(10)]; point[k]=(const-sum(n[i]*point[i] for i in range(10) if i!=k))*inv%prime
  m=ff(*point); rr.append([sum(n[i]*m[10*i+j] for i in range(10))%prime for j in range(10)])
 ns=nullspace_mod([[r[j]-rr[0][j] for j in range(10)] for r in rr[1:]],10)
 if ns:nullcount+=1
 good=[v for v in ns if sum(v[j]*rr[0][j] for j in range(10))%prime]
 if good:goodcount+=1;print('candidate',n,good,flush=True)
print('more done',len(more),'nontrivial nullspace',nullcount,'nonzero constant candidates',goodcount,flush=True)
