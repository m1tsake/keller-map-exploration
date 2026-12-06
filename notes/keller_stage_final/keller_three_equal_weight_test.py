"""Tensor obstruction for the equal-weight triples; exact mod 1009.
Requires keller_three_coordinate_search.py and its dependencies.
If column rank is 54, l tensor v = 0, impossible.
For (y,b,u7), the u7 inverse row minus identity is identically zero on
this constant sample space: F_u7=u7+b*x*y, so its Jacobian row is e_u7.
The other two blocks have full rank 36. This excludes full support.
"""
from keller_three_coordinate_search import *
rng=np.random.default_rng(8671)
full=[];unresolved=[]
for tri in itertools.combinations(range(n),3):
 if len(set(w[i] for i in tri))!=1:continue
 pts=rng.integers(0,p,(128,n),dtype=np.int64);pts[:,list(tri)]=0
 M=sample(pts);A=np.concatenate([M[:,i] for i in tri],axis=1)
 r=rank(A)
 if r==54:full.append(tri)
 elif tri==(1,4,16):
  assert (J[16,:].subs({V[1]:0,V[4]:0})-S.eye(n)[16,:]).applyfunc(S.expand)==S.zeros(1,n)
  assert rank(A[:,:36])==36 and np.all(A[:,36:]==0)
  full.append(tri)
 else:unresolved.append((tri,r))
print('Excluded equal-weight triples:',len(full),flush=True)
print('Unresolved triples:',unresolved,flush=True)
assert len(full)==29 and len(unresolved)==5

assert {tri for tri,r in unresolved}=={(1,4,9),(5,6,14),(5,6,17),(5,14,17),(6,14,17)}
