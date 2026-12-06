"""Exact linear-reduction obstruction for the supplied 18D homogeneous map.
Does not exclude nonlinear reductions or different 17D examples.
Requires SymPy. This file contains the full map, no imported project files.
"""
import sympy as S
x,y,z,a,b,c,d,h,p,q = X = S.symbols('x y z a b c d h p q')
u1,u2,u3,u4,u5,u6,u7 = U = S.symbols('u1:8')
s = S.symbols('s')
V = (*X,*U,s)
C = S.Matrix([
    -a*d**2+c*d*z-3*c*y**2-7*d*y**2-p*x*y+3*x*y*z,
    -b*d**2-3*c*x*z-6*d*x*z-q*x*y+12*x*y**2,
    b*x**2/3+h*x*z, x*y*z, -2*d*x*y, -a*x*y, -b*x*y,
])
A=s*(-a*c-3*c*z-d*p+4*y**2)+s**2*u1
B=s*(-b*c-9*c*y-d*q+3*x*z)+s**2*u2
H=S.Matrix([s*(b*h/6+3*h*y/2)+s**2*u3/2, B,A,
    -3*A+3*s*y**2+s**2*u4, -9*B+3*s*x*z,
    -s*d**2+s**2*u5, s*x*y,s*x**2,
    s*(a*d-c*z+7*y**2)+s**2*u6,
    s*(b*d+6*x*z)+s**2*u7, *(-C), 0])
F=S.Matrix(V)+H
assert all(sum(m)==3 for f in H for m,k in S.Poly(f,*V).terms() if k)
def coeffmat(polys):
    ps=[S.Poly(f,*V) for f in polys]
    mons=sorted({m for p in ps for m,k in p.terms() if k})
    return S.Matrix([[p.coeff_monomial(m) for m in mons] for p in ps])
M=coeffmat(H)
assert M.rank()==17
assert M.T.nullspace()==[S.eye(18)[:,17]]
J=H.jacobian(V)
D=S.Matrix.vstack(*(coeffmat(list(J[i,:])).T for i in range(18) if i!=17))
assert D.rank()==18
# An explicit nonzero minor certificate: choose independent rows exactly.
rows=list(D.T.rref()[1]); minor=D[rows,:]
assert len(rows)==18 and minor.det()!=0
print('Component rank of H:',M.rank())
print('Constant directional derivative coefficient rank:',D.rank())
print('Independent row indices (zero-based):',rows)
print('Determinant of 18x18 minor:',minor.det())
# Write H=(s*Q(X)+s**2*M*U, -C(X), 0).
M0=H[:10,:].jacobian(U).applyfunc(lambda p:S.cancel(p/s**2))
Q=H[:10,:].subs(dict.fromkeys(U,0)).applyfunc(lambda p:S.cancel(p/s))
assert M0.rank()==7 and coeffmat(C).rank()==7 and coeffmat(Q).rank()==10
K=S.Matrix([[0,9,0,0,1,0,0,0,0,0],
            [0,0,0,0,0,0,1,0,0,0],
            [0,0,0,0,0,0,0,1,0,0]])
assert K.rank()==3 and K*M0==S.zeros(3,7)
assert K*Q==S.Matrix([3*x*z,x*y,x**2])
assert K*S.Matrix(X)==S.Matrix([b+9*y,d,h])
# These identities certify uniqueness of invariant linear hyperplane:
# If l=alpha*X+beta*U+gamma*s divides l(H), compare coefficients in U.
# For beta != 0, degree in U forces quotient independent of U, and hence
# l(H)=k*s**2*l. At s=0, beta*C=0, contradicting rank C=7.
# For beta=0 and alpha!=0, comparing U terms forces alpha*M0=0;
# then alpha lies in row space K and alpha*Q depends only on x,y,z,
# whereas alpha*X+gamma*s has a nonzero b,d,or h coefficient. Impossible.
assert H[:10,:].subs(s,0)==S.zeros(10,1)
assert H[10:17,:].subs(s,0)==-C
print('Only invariant linear hyperplane: s=0, with triangular inverse.')
# For a linear quotient by a line, the Jacobian is block triangular in
# adapted coordinates. Since det JF=1, the line derivative is constant 1;
# JH times that line vanishes, contradicting rank D=18.
