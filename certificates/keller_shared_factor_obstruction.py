"""Exact obstruction to one shared quadratic carrier for the 10D cubic map.
No claim about all possible 17-dimensional homogeneous Keller maps.
Requires SymPy. All computations are rational or in a prime field.
"""
import random
import sympy as S
from sympy.polys.matrices import DomainMatrix

x,y,z,a,b,c,d,h,p,q=V=S.symbols('x y z a b c d h p q')
G=S.Matrix([
-a*c-a*d**2+c*d*z-3*c*y**2-3*c*z-d*p-7*d*y**2-p*x*y+3*x*y*z+4*y**2+z,
-b*c-b*d**2-3*c*x*z-9*c*y-d*q-6*d*x*z-q*x*y+12*x*y**2+3*x*z+y,
b*h/3+b*x**2/3+h*x*z+3*h*y+2*x,
a+x*y*z+3*y**2+3*z,
b+3*x*z+9*y,
c-d**2-2*d*x*y,
d+x*y,
h+x**2,
a*d-a*x*y-c*z+p+7*y**2,
b*d-b*x*y+q+6*x*z])
J=G.jacobian(V)
L=J.subs(dict.fromkeys(V,0))
assert L.det()==-2
# Verify the original determinant via the triangular input/output shears.
t=x*y
seed=S.Matrix([(1+t)**3*z+y**2*(1+t)*(4+3*t),
               y+3*x*(1+t)**2*z+3*x*y**2*(4+3*t),
               2*x-3*x**2*y-x**3*z])
assert S.expand(seed.applyfunc(S.expand).jacobian([x,y,z]).det(method='domain-ge'))==-2
A=a+t*z+3*y**2+3*z; B=b+3*x*z+9*y; K=c+t**2; D=d+t; H=h+x**2
E=p-a*(t-d)-c*z+7*y**2; T=q-b*(t-d)+6*x*z
assert (G-S.Matrix([seed[0]-A*K-D*E,seed[1]-B*K-D*T,seed[2]+H*B/3,A,B,K-D**2,D,H,E,T])).applyfunc(S.expand)==S.zeros(10,1)

# If det(J+lambda W) == -2, differentiating forces tr(J^-1 W)=0.
# W is expressed in unnormalized G coordinates (W=L times the normalized perturbation).
W1=S.zeros(10); W2=S.zeros(10)
W1[0,6]=-S.Rational(1,2); W1[1,0]=1
W2[8,6]=-S.Rational(1,2); W2[9,0]=1
rng=random.Random(8671); rows=[]
for _ in range(140):
    Jp=J.subs(dict(zip(V,[rng.randrange(-3,4) for _ in V])))
    assert Jp.det()==-2
    rows.append(list(Jp.inv().T))
M=S.Matrix(rows)
assert M*S.Matrix(list(W1))==S.zeros(140,1)
assert M*S.Matrix(list(W2))==S.zeros(140,1)
# Modular rank is a rigorous lower bound on rational rank; all denominators invertible.
prime=1000003
assert S.isprime(prime)
mod_rows=[[int(v.p)*pow(int(v.q),-1,prime)%prime for v in row] for row in rows]
rank=DomainMatrix.from_list(mod_rows,S.GF(prime)).rank()
assert rank==98
print('Exact rational evaluation matrix rank: 98/100')
print('Every admissible constant W lies in span(W1,W2).')

# Let C be the cubic part of G and S3 its 7D component span.
C=[sum(coef*S.prod(v**e for v,e in zip(V,m)) for m,coef in S.Poly(f,*V).terms() if sum(m)==3) for f in G]
C=[f for f in C if f!=0]
assert len(C)==7

def coeff_matrix(polys):
    ps=[S.Poly(f,*V) for f in polys]
    mons=sorted({m for pp in ps for m,k in pp.terms() if k})
    return S.Matrix([[pp.coeff_monomial(m) for m in mons] for pp in ps])
assert coeff_matrix(C).rank()==7
# The subspace of S3 divisible by d is exactly Q*d*x*y.
Cd=[S.expand(f.subs(d,0)) for f in C]
null=coeff_matrix(Cd).T.nullspace()
assert len(null)==1
assert S.expand(sum(k*f for k,f in zip(null[0],C))) in (2*d*x*y,-2*d*x*y)
# x^2*y is not in S3.
assert coeff_matrix(C+[x*x*y]).rank()==8
print('dim S3 = 7; S3 intersect (d) = span(d*x*y); x^2*y not in S3.')
# For one carrier r=s*B(v), F top can use s*r*Wv in place of
# s^2*B(v)*Wv, and remaining cubic parts use separate auxiliary variables.
# The Schur complement requires det(J+lambda W)=-2 (after s=1).
# Hence W belongs to span(W1,W2); every component of Wv belongs to span(x,d).
# If rank(C-B*Wv) <= 5, two independent combinations of C would lie in
# B*span(x,d), thus both x*B and d*B would lie in S3. This forces B proportional
# to x*y, contradicting x^2*y not in S3. Thus rank >=6, total dimension >=18.
print('Conclusion: one shared quadratic carrier cannot give dimension <=17 in this ansatz.')
# Stronger: multiple shared carriers reduce to B1*W1+B2*W2. In any relation
# among residual cubic components, coefficient of C1 is zero (c*y^2),
# because the correction lies in ideal (x,d) and no other C contains c*y^2.
# Relations are then injected into the three coordinates (r2,r9,r10).
# If dimension >=3, there is one with r2=r10=0,r9=1. Its cubic C9+combination
# of C3,C4,C6 must be divisible by d, but its a*x*y term cannot cancel.
# Hence dimension <=2, so two shared carriers cannot lower dimension either.
# Check the exact monomial premises of the preceding argument.
assert S.Poly(C[0],*V).coeff_monomial(c*y*y)==-3
assert all(S.Poly(f,*V).coeff_monomial(c*y*y)==0 for f in C[1:])
assert S.Poly(C[-2],*V).coeff_monomial(a*x*y)==-1
assert all(S.Poly(C[i],*V).coeff_monomial(a*x*y)==0 for i in [2,3,4])
print('Two or more shared quadratic carriers likewise cannot improve dimension in this ansatz.')
