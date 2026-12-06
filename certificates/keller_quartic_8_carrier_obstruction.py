"""Eight-dimensional quartic Keller map and exact obstruction to a single
quadratic carrier for its common quartic factor x*z. This does not rule out
other nine-dimensional cubic Keller maps. Requires SymPy.
"""
import sympy as S
from sympy.polys.matrices import DomainMatrix
import random
x,y,z,a,c,d,p,q = X = S.symbols('x y z a c d p q'); t=x*y
f=S.Matrix([(1+t)**3*z+y**2*(1+t)*(4+3*t), y+3*x*((1+t)**2*z+y**2*(4+3*t)),2*x-3*x*t-x**3*z])
A=a+t*z+3*y**2+3*z; D=d+t; K=c+t*t
P=p-a*(t-d)-c*z+7*y*y
Q=q+(3*x*z+9*y)*(t-d)+6*x*z
G=S.Matrix([f[0]-A*K-D*P,f[1]-D*Q,f[2],A,K-D*D,D,P,Q]).applyfunc(S.expand)
J=G.jacobian(X)
assert DomainMatrix.from_Matrix(J).convert_to(S.QQ.poly_ring(*X)).det()==-2
V=S.Matrix([0,3*d*d,-x*x,0,0,0,0,3*x*y]); B=x*z
assert max(S.Poly(g,*X).total_degree() for g in G-B*V)==3
R=S.Rational
base=[(0,0,-R(1,4)),(1,-R(3,2),R(13,2)),(-1,R(3,2),R(13,2))]
pts=[]
for xyz in base:
    sub=dict(zip(X[:3],xyz))
    for v,g in [(a,A),(d,D),(c,K),(p,P),(q,Q)]: sub[v]=-g.subs(sub).subs(v,0)
    pt=tuple(sub[v] for v in X); pts.append(pt)
    assert tuple(G.subs(sub))==(-R(1,4),)+(0,)*7
assert len(set(pts))==3
print('8D quartic map: det = -2; three rational collision points:',pts)
# Any cubic top T with T(X,B)=G(X) differs from G-B*V+r*V
# by (r-B) times a polynomial of degree <=1, since r-B has degree 2.
# Thus T=G-B*V+r*V+(r-B)*(W*X+r*w+k), with W,w,k constant.
# For bottom r-B, fixing the last output to lambda gives
# T(X,B+lambda)=G+lambda*(V+W*X+B*w+k)+lambda**2*w.
# Constant determinant forces tr(J^-1*(JV+W+w*grad B))=0.
JV=V.jacobian(X); grad=S.Matrix([B]).jacobian(X)
rng=random.Random(8671); rows=[]
for _ in range(110):
    sub=dict(zip(X,[rng.randrange(-5,6) for v in X])); jj=J.subs(sub); ji=jj.inv()
    assert jj.det()==-2
    rows.append(list(ji.T)+list(grad.subs(sub)*ji)+[-S.trace(ji*JV.subs(sub))])
AA=DomainMatrix.from_Matrix(S.Matrix([row[:-1] for row in rows])).convert_to(S.QQ)
BB=DomainMatrix.from_Matrix(S.Matrix(rows)).convert_to(S.QQ)
assert AA.rank()==70 and BB.rank()==71
print('Exact rational ranks: coefficient 70, augmented 71; inconsistent.')
print('No cubic extension of this specific form exists, over C as well as Q.')
