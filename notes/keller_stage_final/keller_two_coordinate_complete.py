"""Complete exclusion of two-coordinate linear slices of this particular 18D map.
No 17D counterexample is claimed. Requires SymPy and NumPy.

For a normal l and projection vector v with l*v=1, the necessary and
sufficient determinant condition is l*JF(X)^(-1)*v=1 on l*X=0.
Constant-sample pencils have entries in Z_(1009)[t] of degree <=1.
A full-size minor of degree 18 mod 1009 has unit leading coefficient,
and the gcd of the selected minors mod 1009 is 1. Hence their common
zero set over C is empty: a common monic factor would have integral
coefficients at 1009 and reduce to a monic nonconstant common factor.
For the exceptional four pairs, use homogeneous scaling: the coefficient
of r^(2k) in l*JF(rX)^(-1)*v is (-1)^k*l*(JH(X))^k*v.
All these coefficients must vanish for k>=1. Exact rational polynomial
minors have gcd a power of t, excluding every nonzero complex t.
"""
"""Sparse hyperplane and torus-symmetry obstruction for the 18D map.
Requires NumPy and SymPy. No counterexample below dimension 18 is claimed.
A full 18-column augmented rank modulo 1009 is an exact inconsistency
certificate over characteristic zero. The torus argument extends 121
representative obstructions to every nonzero complex coefficient ratio.
"""
import itertools
import numpy as np
import sympy as S
"""Exact rational certificate for an 18-dimensional cubic-homogeneous Keller map.
Run with Python and SymPy. The underlying 10-dimensional cubic map is
obtained from Alpoge's counterexample. The homogenization uses the standard
stabilization by cubic components; no novelty or minimality is claimed.
"""
import sympy as sp
from sympy.polys.matrices import DomainMatrix

x,y,z,a,b,c,d,h,p,q = X = sp.symbols('x y z a b c d h p q')
u1,u2,u3,u4,u5,u6,u7 = U = sp.symbols('u1:8')
s = sp.symbols('s')
V = (*X,*U,s)
A = s*(-a*c-3*c*z-d*p+4*y**2)+s**2*u1
B = s*(-b*c-9*c*y-d*q+3*x*z)+s**2*u2
C = sp.Matrix([
    -a*d**2+c*d*z-3*c*y**2-7*d*y**2-p*x*y+3*x*y*z,
    -b*d**2-3*c*x*z-6*d*x*z-q*x*y+12*x*y**2,
    b*x**2/3+h*x*z,
    x*y*z,
    -2*d*x*y,
    -a*x*y,
    -b*x*y,
])
F = sp.Matrix([
    x+s*(b*h/6+3*h*y/2)+s**2*u3/2,
    y+B,
    z+A,
    a-3*A+3*s*y**2+s**2*u4,
    b-9*B+3*s*x*z,
    c-s*d**2+s**2*u5,
    d+s*x*y,
    h+s*x**2,
    p+s*(a*d-c*z+7*y**2)+s**2*u6,
    q+s*(b*d+6*x*z)+s**2*u7,
    *(sp.Matrix(U)-C), s,
])
H = F-sp.Matrix(V)
assert len(F)==18
assert all(sum(e)==3 for g in H for e,k in sp.Poly(g,*V).terms() if k)

# Exact Schur-complement determinant, with the two identity diagonal blocks
# for the seven auxiliary variables and the final scaling variable.
J=F.jacobian(V)
assert J[17,:]==sp.eye(18)[17,:]
assert J[10:17,10:17]==sp.eye(7)
E=(J[:10,:10]-J[:10,10:17]*J[10:17,:10]).applyfunc(sp.expand)
assert not (set(U)&set().union(*(e.free_symbols for e in E)))
K=E.subs(s,1)
assert E==K.subs({v:s*v for v in X}, simultaneous=True).applyfunc(sp.expand)
det=DomainMatrix.from_Matrix(K).convert_to(sp.QQ.poly_ring(*X)).det()
assert det==1

# Explicit three-way collision over the rationals.
R=sp.Rational
P=(0,0,-R(1,4),R(3,4),0,0,0,0,0,0,0,0,0,0,0,0,0,1)
Q=(1,-R(3,2),R(13,2),-R(33,2),-6,-R(9,4),R(3,2),-1,R(153,8),-21,R(99,16),-R(45,8),-R(17,2),-R(39,4),R(9,2),-R(99,4),-9,1)
T=(-1,R(3,2),R(13,2),-R(33,2),6,-R(9,4),R(3,2),-1,R(153,8),21,R(99,16),R(45,8),R(17,2),-R(39,4),R(9,2),-R(99,4),9,1)
Y=(0,0,-R(1,4),R(3,4),*(0,)*13,1)
assert len(set((P,Q,T)))==3
for point in (P,Q,T):
    assert tuple(F.subs(dict(zip(V,point)), simultaneous=True))==Y
print('Dimension:', len(V))
print('Nonlinear monomials:',sum(1 for g in H for e,k in sp.Poly(g,*V).terms() if k))
print('Every nonzero nonlinear monomial has total degree 3.')
print('Exact Jacobian determinant:', det)
print('Three distinct rational inputs with common image:',Y)

# End of original 18D certificate.
p=1009;n=18;rng=np.random.default_rng(8671)
terms=[]
for i in range(n):
 for j in range(n):
  for exp,c in S.Poly(6*J[i,j],*V).terms():
   assert c.is_Integer
   terms.append((i,j,int(c)%p,tuple(k for k,e in enumerate(exp) for _ in range(e))))
def inv_batch(A):
 A=A.copy()%p;b=len(A);I=np.broadcast_to(np.eye(n,dtype=np.int64),(b,n,n)).copy();ix=np.arange(b)
 for k in range(n):
  piv=k+np.argmax(A[:,k:,k]!=0,axis=1);assert np.all(A[ix,piv,k]!=0)
  A[:,k],A[ix,piv]=A[ix,piv].copy(),A[:,k].copy();I[:,k],I[ix,piv]=I[ix,piv].copy(),I[:,k].copy()
  a=np.array([pow(int(z),-1,p) for z in A[:,k,k]])
  A[:,k]=A[:,k]*a[:,None]%p;I[:,k]=I[:,k]*a[:,None]%p
  c=A[:,:,k].copy();c[:,k]=0
  A=(A-c[:,:,None]*A[:,None,k,:])%p;I=(I-c[:,:,None]*I[:,None,k,:])%p
 return I
def rank(A):
 A=A.copy()%p;r=0
 for j in range(A.shape[1]):
  k=next((k for k in range(r,len(A)) if A[k,j]),None)
  if k is None:continue
  A[[r,k]]=A[[k,r]];A[r]=A[r]*pow(int(A[r,j]),-1,p)%p
  A[r+1:]=(A[r+1:]-A[r+1:,j,None]*A[r])%p;r+=1
  if r==len(A):break
 return r
def canon(v):
 v=[S.Rational(z) for z in v];d=S.ilcm(*[z.q for z in v]);v=[int(z*d) for z in v];g=S.igcd(*v);v=[int(z/g) for z in v]
 if next(z for z in v if z)<0:v=[-z for z in v]
 return tuple(v)
def test(normal):
 l=np.array(normal,dtype=np.int64)%p;k=int(np.flatnonzero(l)[0]);idx=[i for i in range(n) if i!=k]
 X=rng.integers(0,p,(24,n),dtype=np.int64);X[:,k]=0;X[:,k]=(-X@l*pow(int(l[k]),-1,p))%p
 assert np.all(X@l%p==0)
 A=np.zeros((len(X),n,n),dtype=np.int64)
 for i,j,c,ex in terms:
  val=np.ones(len(X),dtype=np.int64)*c
  for h in ex:val=val*X[:,h]%p
  A[:,i,j]=(A[:,i,j]+val)%p
 B=inv_batch(A)*6%p;row=np.einsum('i,bij->bj',l,B)%p;row0=row[:,k]*pow(int(l[k]),-1,p)%p
 eq=(row[:,idx]-row0[:,None]*l[idx])%p;rhs=(1-row0)%p
 return rank(np.column_stack([eq,rhs])),rank(eq)

# Diagonal C* symmetry: F(D(t)X) = D(t) F(X), t != 0.
w=(1,-1,-2,-2,-1,0,0,2,-2,-1,-2,-1,1,-2,0,-2,-1,0)
for i,g in enumerate(F):
    assert all(sum(a*b for a,b in zip(m,w))==w[i] for m,c in S.Poly(g,*V).terms() if c)
# For w[i] != w[j], the hyperplane X_i + r X_j = 0 for any r != 0
# is carried to X_i + X_j = 0 by some D(t), since C is algebraically closed.
# Projection vectors transform under D(t) as well, so existence of a
# constant-determinant slice is invariant under this equivalence.

# Exact treatment of the two coordinate slices that survive the rank tests.
# On s=0, F restricts to (X,U-C(X),0), a polynomial automorphism.
assert F.subs(s,0)==S.Matrix.vstack(S.Matrix(X),S.Matrix(U)-C,S.Matrix([0]))
# On x=0, the x-row of JF^{-1} is the following polynomial row.
row=S.zeros(1,18); row[0,0]=1
row[0,1]=-3*s*h/2; row[0,4]=-s*h/6
row[0,7]=-s*(b+9*y)/6; row[0,12]=-s*s/2
row[0,17]=-h*(b+9*y)/6-s*U[2]
assert (row*J.subs(x,0)).applyfunc(S.expand)==S.eye(18)[0,:]
v=S.Matrix(S.symbols('v0:18')); e=(row*v)[0]-1
coeffs=[cc for _,cc in S.Poly(e,*[z for z in V if z!=x]).terms()]
sol=S.linsolve(coeffs,tuple(v)); print('x=0 projection directions:',sol)
# Thus v_x=1, v_s=v_h=v_u3=0, v_b+9v_y=0.
vv=next(iter(sol)); assert vv[0]==1 and vv[17]==vv[7]==vv[12]==0 and S.expand(vv[4]+9*vv[1])==0
# F_x on x=0 is determined by the output coordinates F_s,F_h,F_b+9F_y,F_u3,
# all invariant under shifts in an admissible projection direction.
f0=F.subs(x,0)
assert S.expand(f0[0]-f0[17]*f0[7]*(f0[4]+9*f0[1])/6-f0[17]**2*f0[12]/2)==0
# Explicit left inverse of F on x=0. Here Y denotes full output.
Y=S.symbols('Y1:19'); yy=dict(zip(V,Y)); I=dict(zip(V,Y)); I[x]=S.Integer(0)
u1,u2,u3,u4,u5,u6,u7=U; c=X[5]
I[c]=Y[5]+s*d*d-s*s*u5
I[y]=Y[1]+s*(Y[4]+9*Y[1])*I[c]+s*d*Y[9]-s**3*d*u7-s*s*Y[11]
I[b]=Y[4]+9*Y[1]-9*I[y]
I[q]=Y[9]-s*I[b]*d-s*s*u7
az=Y[3]+3*Y[2]-3*s*I[y]**2-s*s*u4
I[z]=Y[2]+s*I[c]*az+s*d*Y[8]-s**3*d*u6-4*s*I[y]**2-s*s*Y[10]+3*s*s*I[c]*I[y]**2
I[a]=az-3*I[z]
I[X[8]]=Y[8]-s*(I[a]*d-I[c]*I[z]+7*I[y]**2)-s*s*u6
I[u1]=Y[10]-I[a]*d*d+I[c]*d*I[z]-3*I[c]*I[y]**2-7*d*I[y]**2
I[u2]=Y[11]-I[b]*d*d
inv=S.Matrix([I[z] for z in V]).subs({z:yy[z] for z in V if z not in [x,y,z,a,b,c,X[8],q,u1,u2]},simultaneous=True)
diff=(inv.subs(dict(zip(Y,f0)),simultaneous=True)-S.Matrix([0,*V[1:]])).applyfunc(S.expand); assert diff==S.zeros(18,1)
# If projections agree, full outputs differ by t*v. The formula for F_x
# and invariance of its arguments imply t=0, so the left inverse proves
# injectivity of every admissible x=0 slice, not just the original fibers.



def verify_torus_and_coordinates():
    E=np.eye(n,dtype=np.int64)
    count=0
    for i in range(n):
        ar,cr=test(E[i]); assert (ar==18)==(i not in (0,17))
    for i,j in itertools.combinations(range(n),2):
        if w[i]!=w[j]:
            ar,cr=test(E[i]+E[j]); assert ar==18
            count+=1
    assert count==121
    print('121 distinct-weight pairs excluded for all nonzero parameters.')

def verify_constant_pencils():
    import numpy as np
    import sympy as S
    from itertools import combinations
    rng=np.random.default_rng(8671)
    T=S.symbols('t');I=np.eye(n,dtype=np.int64)
    # Vandermonde inverse
    vals=np.arange(19,dtype=np.int64)
    VV=S.Matrix([[pow(int(k),i,p) for i in range(19)] for k in vals]); vi=np.array(VV.inv_mod(p)).astype(np.int64)
    def determinant(A):
     A=A.copy()%p;d=1
     for k in range(n):
      nz=np.flatnonzero(A[k:,k]);
      if not len(nz):return 0
      j=k+int(nz[0]);
      if j!=k:A[[j,k]]=A[[k,j]];d=-d
      a=int(A[k,k]);d=d*a%p; A[k+1:]=(A[k+1:]-A[k+1:,k,None]*pow(a,-1,p)%p*A[k])%p
     return d%p
    def choose(A):
     A=A.copy()%p;idx=list(range(len(A)));r=0
     for k in range(n):
      nz=np.flatnonzero(A[r:,k]);
      if not len(nz):continue
      j=r+int(nz[0]);A[[r,j]]=A[[j,r]];idx[r],idx[j]=idx[j],idx[r]
      A[r+1:]=(A[r+1:]-A[r+1:,k,None]*pow(int(A[r,k]),-1,p)%p*A[r])%p;r+=1
     return idx[:r]
    def sample(X):
     A=np.zeros((len(X),n,n),dtype=np.int64)
     for a,c,k,ex in terms:
      val=np.ones(len(X),dtype=np.int64)*k
      for h in ex:val=val*X[:,h]%p
      A[:,a,c]=(A[:,a,c]+val)%p
     return (inv_batch(A)*6-I)%p
    passed=0
    for i,j in combinations(range(n),2):
     if w[i]!=w[j] or (i,j) in [(0,12),(5,17),(6,17),(14,17)]:continue
     X=rng.integers(0,p,(60,n),dtype=np.int64);X[:,[i,j]]=0
     M=sample(X);L,R=M[:,i],M[:,j]
     g=None;maxd=-1;cnt=0
     for k in range(8):
      order=rng.permutation(len(X));ix=order[choose((L[order]+R[order])%p)]
      if len(ix)<18:break
      ds=np.array([determinant(L[ix]+t*R[ix]) for t in vals]);cs=vi@ds%p
      poly=S.Poly.from_list(list(map(int,cs[::-1])),T,modulus=p)
      maxd=max(maxd,poly.degree());g=poly.monic() if g is None else S.gcd(g,poly).monic();cnt+=1
      if g.degree()==0 and maxd==18:break
     assert g is not None and g.degree()==0 and maxd==18
     passed+=1
     print("Pencil",i,j,"gcd mod p = 1; a minor has degree 18",flush=True)
    assert passed==28
    print("All 28 constant-sample pencils excluded.")

def verify_exceptional_pencils():
    import numpy as np, sympy as S
    from sympy.polys.rings import ring
    from sympy.polys.domains import ZZ
    from sympy.polys.matrices import DomainMatrix
    R,t=ring('t',ZZ);K=ZZ.poly_ring('t');rng=np.random.default_rng(8671)
    # actual coefficients not reduced
    terms=[(i,j,int(c),tuple(k for k,e in enumerate(exp) for _ in range(e))) for i in range(n) for j in range(n) for exp,c in S.Poly(6*(J[i,j]-int(i==j)),*V).terms() if c]

    def rowdata(i,j,count=15):
     rows=[]
     for l in range(count):
      X=list(map(R, map(int,rng.integers(-2,3,n))));X[j]=R.one if not X[j] else X[j];X[i]=-t*X[j]
      mat=[{} for _ in range(n)]
      for a,c,k,ex in terms:
       val=k*X[ex[0]]*X[ex[1]]
       if val:mat[a][c]=mat[a].get(c,R.zero)+val
      v=[R.zero]*n;v[i]=R.one;v[j]=t
      for k in range(1,n):
       u=[R.zero]*n
       for a,va in enumerate(v):
        if va:
         for c,val in mat[a].items():u[c]+=va*val
       if not any(u):break
       rows.append((max(v.degree() for v in u),l,k,u));v=u
     return rows

    def pick(rows,at=1,shuffle=False):
     basis={};sel=[]
     if shuffle:rng.shuffle(rows)
     for degree,l,k,row in sorted(rows,key=lambda x:x[0]):
      v=np.array([int(z.evaluate(t,at))%p for z in row],dtype=np.int64)
      for pivot,bv in sorted(basis.items()):v=(v-v[pivot]*bv)%p
      nz=np.flatnonzero(v)
      if len(nz):
       pivot=int(nz[0]);basis[pivot]=v*pow(int(v[pivot]),-1,p)%p;sel.append(row)
      if len(sel)==n:return sel
     return sel

    def det(rows):
     # K element ring different instance? via from_sympy
     mat=[[K.from_sympy(v.as_expr()) for v in row] for row in rows]
     d=DomainMatrix(mat,(n,n),K).det()
     return S.Poly(K.to_sympy(d),S.Symbol('t'),domain=S.QQ)
    for i,j in [(0,12),(5,17),(6,17),(14,17)]:
     rows=rowdata(i,j,20);print('pair',i,j,'rows',len(rows),'maxdeg',max(x[0] for x in rows),flush=True)
     g=None
     for z in range(5):
      selected=pick(rows,at=1+z,shuffle=z>0);print('sel',len(selected),[max(v.degree() for v in r) for r in selected],flush=True)
      if len(selected)!=n:break
      d=det(selected);print('det degree',d.degree(),flush=True)
      g=d.monic() if g is None else S.gcd(g,d).monic();print('gcd',g.as_expr(),flush=True)
      if g.degree()==0 or len(g.terms())==1:break
     assert g is not None and not g.is_zero and len(g.terms())==1
     print("All nonzero parameters excluded for pair",i,j,"by gcd",g.as_expr(),flush=True)

if __name__=='__main__':
    verify_torus_and_coordinates()
    verify_constant_pencils()
    verify_exceptional_pencils()
    print('All 153 two-coordinate parameter families excluded; all coordinate slices excluded or injective.')
