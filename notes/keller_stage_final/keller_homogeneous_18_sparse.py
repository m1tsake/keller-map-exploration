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

# Reduce the number of monomials by an invertible linear conjugation.
L=sp.eye(18); L[3,2]=3; L[4,1]=9; L[15,13]=-3
assert L.det()==1
F_sparse=(L*F.subs(dict(zip(V,L.inv()*sp.Matrix(V))),simultaneous=True)).applyfunc(sp.expand)
H_sparse=F_sparse-sp.Matrix(V)
assert all(sum(e)==3 for g in H_sparse for e,k in sp.Poly(g,*V).terms() if k)
assert sum(1 for g in H_sparse for e,k in sp.Poly(g,*V).terms() if k)==48
# det JF_sparse = det(L) det(JF(L^-1 X)) det(L^-1) = 1.
# Verify the three conjugated points directly.
for point in (P,Q,T):
    pt=L*sp.Matrix(point)
    assert F_sparse.subs(dict(zip(V,pt)),simultaneous=True)==L*sp.Matrix(Y)
print('Sparse conjugate: dimension 18; 48 nonlinear monomials; det = 1.')
for i,f in enumerate(F_sparse,1): print(f'F_sparse[{i}] = {f}')
