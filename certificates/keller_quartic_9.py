"""Exact 9D quartic certificate obtained by fixing H=0 in the 10D map."""
import sympy as S
from sympy.polys.matrices import DomainMatrix
x,y,z,a,b,c,d,p,q=X=S.symbols('x y z a b c d p q')
t=x*y; U=(1+t)**2*z+y*y*(4+3*t)
f=S.Matrix([(1+t)*U,y+3*x*U,2*x-3*x*x*y-x**3*z])
A=a+t*z+3*y*y+3*z; B=b+3*x*z+9*y; C=c+t*t; D=d+t
P=p-a*(t-d)-c*z+7*y*y; Q=q-b*(t-d)+6*x*z
G=S.Matrix([f[0]-A*C-D*P,f[1]-B*C-D*Q,f[2],A,B,C-D**2,D,P,Q]).applyfunc(S.expand)
assert max(S.Poly(g,*X).total_degree() for g in G)==4
assert DomainMatrix.from_Matrix(G.jacobian(X)).convert_to(S.QQ.poly_ring(*X)).det()==-2
R=S.Rational
points=[(0,0,-R(1,4),R(3,4),0,0,0,0,0),(1,-R(3,2),R(13,2),-R(33,2),-6,-R(9,4),R(3,2),R(153,8),-21),(-1,R(3,2),R(13,2),-R(33,2),6,-R(9,4),R(3,2),R(153,8),21)]
assert len(set(points))==3
assert all(tuple(G.subs(dict(zip(X,p)),simultaneous=True))==(-R(1,4),)+(0,)*8 for p in points)
print('9D quartic: det=-2; three rational collisions verified.')
