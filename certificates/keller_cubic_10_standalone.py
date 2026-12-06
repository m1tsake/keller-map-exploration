"""Self-contained exact certificate for a ten-dimensional cubic Keller map.
No external map or formula is required. Run with Python and SymPy.
Derived by degree reduction of Levent Alpoge's 2026 counterexample;
publication priority is not claimed.
"""
import sympy as sp
from sympy.polys.matrices import DomainMatrix

x,y,z,a,b,c,d,h,p,q = V = sp.symbols('x y z a b c d h p q')
G = (
    -a*c-a*d**2+c*d*z-3*c*y**2-3*c*z-d*p-7*d*y**2-p*x*y+3*x*y*z+4*y**2+z,
    -b*c-b*d**2-3*c*x*z-9*c*y-d*q-6*d*x*z-q*x*y+12*x*y**2+3*x*z+y,
    b*h/3+b*x**2/3+h*x*z+3*h*y+2*x,
    a+x*y*z+3*y**2+3*z,
    b+3*x*z+9*y,
    c-d**2-2*d*x*y,
    d+x*y,
    h+x**2,
    a*d-a*x*y-c*z+p+7*y**2,
    b*d-b*x*y+q+6*x*z,
)

# Check the degree and exact determinant (not sampled values).
degrees = [sp.Poly(g,*V).total_degree() for g in G]
assert max(degrees)==3
J = sp.Matrix(G).jacobian(V)
det = DomainMatrix.from_Matrix(J).convert_to(sp.QQ.poly_ring(*V)).det()
assert det == -2

R=sp.Rational
points = [
    (0,0,-R(1,4),R(3,4),0,0,0,0,0,0),
    (1,-R(3,2),R(13,2),-R(33,2),-6,-R(9,4),R(3,2),-1,R(153,8),-21),
    (-1,R(3,2),R(13,2),-R(33,2),6,-R(9,4),R(3,2),-1,R(153,8),21),
]
image=(-R(1,4),)+(0,)*9
assert len(set(points))==3
for point in points:
    assert tuple(g.subs(dict(zip(V,point)), simultaneous=True) for g in G)==image
print('Dimension:',len(V))
print('Component degrees:',degrees)
print('Exact Jacobian determinant:',det)
print('Monomial count:',sum(len(sp.Poly(g,*V).terms()) for g in G))
print('Three distinct inputs with common image:',image)
for i,g in enumerate(G,1): print(f'G{i} = {g}')
