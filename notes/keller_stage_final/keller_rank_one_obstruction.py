"""Projective rank-one obstruction for two equal-weight triples.
If the modular linear kernel contains no nonzero rank-one matrix even over
an algebraic closure of F_1009, then neither does the rational kernel over C.
Indeed any solution over C gives one over algebraic numbers by the
Nullstellensatz; choose a place over 1009 and separately scale the two
projective vectors to integral coordinates with at least one unit each.
Reduction would give a nonzero rank-one matrix in the modular kernel.
"""
from keller_three_coordinate_search import *
from sympy.polys.matrices import DomainMatrix
rng=np.random.default_rng(8671)
for tri in [(1,4,9),(5,6,14)]:
 pts=rng.integers(0,p,(128,n),dtype=np.int64);pts[:,list(tri)]=0
 M=sample(pts);A=np.concatenate([M[:,i] for i in tri],axis=1)
 N=DomainMatrix.from_Matrix(S.Matrix(A)).convert_to(S.GF(p)).nullspace().to_Matrix()
 print('kernel shape',N.shape,flush=True)
 L=S.symbols('l0:'+str(N.rows));B=S.Matrix(1,N.rows,L)*N
 Z=S.Matrix(3,n,list(B))
 minors=[S.expand(Z[i,k]*Z[j,m]-Z[i,m]*Z[j,k]) for i,j in itertools.combinations(range(3),2) for k,m in itertools.combinations(range(n),2)]
 for k in range(len(L)):
  eq=[f.subs(L[k],1) for f in minors if f!=0]
  G=S.groebner(eq,*[l for l in L if l!=L[k]],modulus=p)
  print('chart',k,'basis',G,flush=True)
  assert list(G)==[1]
 print('Projective rank-one obstruction verified.')
