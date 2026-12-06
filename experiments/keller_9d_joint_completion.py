import sympy as s
import numpy as np
from itertools import combinations_with_replacement,product
from random import Random
x,y,z,a,b,c,d,h,p,q,w=s.symbols('x y z a b c d h p q w'); V=[x,y,z,a,c,d,p,q,w];t=x*y;U=(1+t)**2*z+y*y*(4+3*t)
f=s.Matrix([(1+t)*U,y+3*x*U,2*x-3*x*x*y-x**3*z]);assert s.factor(f.jacobian([x,y,z]).det())==-2
A=a+t*z+3*y*y+3*z;B=b+3*x*z+9*y;C=c+t*t;D=d+t;H=h+x*x;P=p-a*(t-d)-c*z+7*y*y;Q=q-b*(t-d)+6*x*z
G=[f[0]-A*C-D*P,f[1]-B*C-D*Q,f[2]+H*B/3,A,B,C-D**2,D,H,P,Q]
base=[s.expand(g.subs({b:-3*x*z-9*y,h:-x*x})) for j,g in enumerate(G) if j not in [4,7]]
# All fourth-degree terms have xz as a factor. Replace each by w times its quotient.
# Also optionally replace the lower-degree xz terms in each component.
hi=[];lo=[];opt=[]
for g in base:
    h0=l0=o0=s.S(0)
    for m,co in s.Poly(g,*V).terms():
        term=co*s.prod(v**e for v,e in zip(V,m))
        if sum(m)>3:
            assert m[0] and m[2] and sum(m)==4
            h0+=term*w/(x*z)
        else:
            l0+=term
            if m[0] and m[2]:o0+=term*(w/(x*z)-1)
    hi.append(s.expand(h0));lo.append(l0);opt.append(s.expand(o0))
active=[i for i,g in enumerate(opt) if g!=0]
print('optional component replacements:',active,flush=True)
prime=1009;n=9; rng=Random(8671)
mons=[(0,)*n]
for k in (1,2,3):
    for ind in combinations_with_replacement(range(n),k):
        e=[0]*n
        for j in ind:e[j]+=1
        mons.append(tuple(e))
N=len(mons); assert N==220
# precompute monomial gradients at common exact finite-field sample points
pts=np.array([[rng.randrange(prime) for _ in range(n)] for _ in range(255)],dtype=np.int64)
grads=np.zeros((len(pts),n,N),dtype=np.int64)
for j,e in enumerate(mons):
    for i,k in enumerate(e):
        if k:
            val=np.full(len(pts),k,dtype=np.int64)
            for l,m in enumerate(e):
                for _ in range(m-(i==l)):val=val*pts[:,l]%prime
            grads[:,i,j]=val
# Invert sampled Jacobians over GF(p). Rows of cofactor matrix = det * columns of inverse.
def cof(M):
    A=np.concatenate((M.copy()%prime,np.eye(n,dtype=np.int64)),axis=1);det=1
    for j in range(n):
        ix=np.flatnonzero(A[j:,j]);
        if not len(ix):return None
        i=int(ix[0])+j
        if i!=j:A[[i,j]]=A[[j,i]];det=-det
        v=int(A[j,j]);det=det*v%prime;A[j]=A[j]*pow(v,-1,prime)%prime
        fac=A[:,j].copy();fac[j]=0;A=(A-fac[:,None]*A[j])%prime
    return A[:,n:].T*det%prime

def ranks(M):
    A=M.copy()%prime;k=0
    for j in range(A.shape[1]):
        ix=np.flatnonzero(A[k:,j])
        if not len(ix):continue
        i=int(ix[0])+k;A[[i,k]]=A[[k,i]]
        A[k]=A[k]*pow(int(A[k,j]),-1,prime)%prime
        A[k+1:]=(A[k+1:]-A[k+1:,j,None]*A[k])%prime
        k+=1
        if j==A.shape[1]-1:return k-1,k
        if k==len(A):return k,k
    return k,k
# Evaluate Jacobians from coefficients and precomputed gradients (no floats).
def jac_samples(g):
    coef=np.zeros((n,N),dtype=np.int64); idx={e:j for j,e in enumerate(mons)}
    for i,gi in enumerate(g):
        for e,c in s.Poly(gi,*V).terms():
            c=s.Rational(c);coef[i,idx[e]]=int(c.p)*pow(int(c.q),-1,prime)%prime
    return np.einsum('pij,kj->pki',grads,coef)%prime

def check(g):
    J=jac_samples(g); rows=[[] for _ in range(n)]
    for k,M in enumerate(J):
        C=cof(M)
        if C is None:continue
        vals=C@grads[k]%prime
        for i in range(n):rows[i].append(vals[i])
    out=[]
    for i in range(n):
        m=np.array(rows[i]);r,ra=ranks(np.column_stack((m,np.ones(len(m),dtype=np.int64))))
        # For each completion, constant and the other eight outputs are in the kernel.
        # Verify their linear independence over Q by coefficient rank in monomial basis modulo p.
        other=[s.S(1)]+[gi for k,gi in enumerate(g) if k!=i]
        assert s.Matrix([[pp.get(e,0) for e in mons] for pp in [s.Poly(gi,*V).as_dict() for gi in other]]).rank()==9
        out.append((r,ra))
    return out
if __name__=='__main__':
    # Lift three base collision points by setting A,K,D,P,Q,B,H to zero.
    points=[]
    for xx,yy,zz in [(0,0,-s.Rational(1,4)),(1,-s.Rational(3,2),s.Rational(13,2)),(-1,s.Rational(3,2),s.Rational(13,2))]:
        sub={x:xx,y:yy,z:zz,w:xx*zz}
        for i,var in [(3,a),(5,d),(4,c),(6,p),(7,q)]:
            e=base[i].subs(sub);assert s.diff(e,var)==1 and e.free_symbols<={var};sub[var]=-e.subs(var,0)
        points.append(tuple(sub[v] for v in V))
    assert len(set(points))==3
    print('collision points',points,flush=True)
    for bits in product((0,1),repeat=len(active)):
        g=[s.expand(l+h0+(o if i in active and bits[active.index(i)] else 0)) for i,(l,h0,o) in enumerate(zip(lo,hi,opt))]+[w-x*z]
        assert max(s.total_degree(gi) for gi in g)==3
        assert all(s.expand(gi.subs(w,x*z)-bi)==0 for gi,bi in zip(g,base))
        images=[tuple(gi.subs(dict(zip(V,pt))) for gi in g) for pt in points]
        assert len(set(images))==1
        rr=check(g); print('variant',bits,'ranks',rr,flush=True)
        if any(r!=211 or ra!=212 for r,ra in rr):print('NOT EXCLUDED',bits,flush=True)
