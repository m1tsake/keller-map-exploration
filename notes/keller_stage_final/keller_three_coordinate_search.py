"""Exact finite-field obstructions for three-coordinate slices of the 18D map.
Requires keller_two_coordinate_complete.py, NumPy and SymPy.
Full augmented rank excludes the chosen rational normal over C.
For unequal weights normalize two coefficients to 1 by the torus action.
Samples with X_k=0 and X_i+X_j=0 give a linear pencil l*(JF^-1-I).
Gcd 1 mod p and a minor of degree 18 exclude every complex parameter:
a common monic factor must be integral at p, since the leading coefficient
of that degree-18 minor is a unit, and must reduce to a nonconstant factor.
"""
from keller_two_coordinate_complete import *
from collections import Counter
T=S.Symbol('t'); vals=np.arange(19,dtype=np.int64)
vi=np.array(S.Matrix([[pow(int(k),i,p) for i in range(19)] for k in vals]).inv_mod(p)).astype(np.int64)
I=np.eye(n,dtype=np.int64)
def sample(points):
 A=np.zeros((len(points),n,n),dtype=np.int64)
 for a,b,c,ex in terms:
  v=np.full(len(points),c,dtype=np.int64)
  for k in ex:v=v*points[:,k]%p
  A[:,a,b]=(A[:,a,b]+v)%p
 return (inv_batch(A)*6-I)%p

def select(A):
 A=A.copy()%p;ix=np.arange(len(A));r=0
 for j in range(n):
  nz=np.flatnonzero(A[r:,j]);
  if not len(nz):continue
  k=r+int(nz[0]);A[[r,k]]=A[[k,r]];ix[[r,k]]=ix[[k,r]]
  A[r+1:]=(A[r+1:]-A[r+1:,j,None]*pow(int(A[r,j]),-1,p)*A[r])%p;r+=1
 return ix[:r]

def batch_det(A):
 A=A.copy()%p;B=len(A);ix=np.arange(B);d=np.ones(B,dtype=np.int64)
 for k in range(n):
  piv=k+np.argmax(A[:,k:,k]!=0,axis=1);d=d*np.where(piv==k,1,-1)%p
  A[:,k],A[ix,piv]=A[ix,piv].copy(),A[:,k].copy()
  a=A[:,k,k];d=d*a%p;ai=np.array([pow(int(z),-1,p) if z else 0 for z in a])
  A[:,k+1:]=(A[:,k+1:]-A[:,k+1:,k,None]*ai[:,None,None]*A[:,None,k,:])%p
 return d

def pencil(triple):
 pairs=[(i,j,k) for k in triple for i,j in [tuple(t for t in triple if t!=k)] if w[i]!=w[j]]
 if not pairs:return 'same-weight'
 full=False
 for i,j,k in pairs:
  pts=rng.integers(0,p,(48,n),dtype=np.int64);pts[:,k]=0;pts[:,i]=-pts[:,j]%p
  assert np.all((pts[:,i]+pts[:,j])%p==0) and np.all(pts[:,k]==0)
  M=sample(pts);L=(M[:,i]+M[:,j])%p;R=M[:,k]
  g=None;degree=-1
  for _ in range(4):
   order=rng.permutation(len(pts));ix=order[select((L[order]+R[order])%p)]
   if len(ix)!=n:break
   full=True
   ds=batch_det(L[ix][None,:,:]+vals[:,None,None]*R[ix][None,:,:])
   poly=S.Poly.from_list([int(t) for t in (vi@ds%p)[::-1]],T,modulus=p)
   degree=max(degree,poly.degree());g=poly.monic() if g is None else S.gcd(g,poly).monic()
   if g.degree()==0 and degree==18:return 'all-parameters-excluded'
 return 'inconclusive' if full else 'rank-deficient'
if __name__=='__main__':
 rng=np.random.default_rng(8671)
 counts=Counter();exceptions=[];done=[];undone=[]
 for idx,tri in enumerate(itertools.combinations(range(n),3),1):
  l=I[list(tri)].sum(axis=0);ar,cr=test(l)
  counts['representatives-excluded' if ar==18 else 'representatives-inconclusive']+=1
  if ar!=18:exceptions.append(tri)
  status=pencil(tri);counts[status]+=1
  if status=='all-parameters-excluded':done.append(tri)
  else:undone.append((tri,status))
  if idx%100==0:print(idx,dict(counts),flush=True)
 print('FINAL',dict(counts),flush=True)
 print('Representatives inconclusive:',exceptions,flush=True)
 print('Fully excluded triples:',done,flush=True)
 print('Unresolved triples:',undone,flush=True)

 assert counts==Counter({"representatives-excluded":816,"all-parameters-excluded":782,"same-weight":34})
 assert not exceptions
 assert set(t for t,status in undone)=={t for t in itertools.combinations(range(n),3) if len({w[i] for i in t})==1}
