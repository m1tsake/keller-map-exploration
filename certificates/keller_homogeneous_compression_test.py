"""Exact obstruction to partial direct homogenization of a particular cubic Keller map.
Run with Python 3 and SymPy. This is NOT a proof that no 17-dimensional
homogeneous cubic counterexample exists. All ranks use rational arithmetic.
"""
import random
import sympy as S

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
L=G.jacobian(V).subs(dict.fromkeys(V,0))
g=L.inv()*G
J=g.jacobian(V)
assert L.det()==-2
# Verify the exact Keller identity by factorization into triangular maps.
t=x*y
print("checking seed",flush=True)
seed=S.Matrix([(1+t)**3*z+y**2*(1+t)*(4+3*t),
               y+3*x*(1+t)**2*z+3*x*y**2*(4+3*t),
               2*x-3*x**2*y-x**3*z])
assert S.expand(seed.applyfunc(S.expand).jacobian([x,y,z]).det(method="domain-ge"))==-2
print("seed verified",flush=True)
A=a+t*z+3*y**2+3*z; B=b+3*x*z+9*y
K=c+t**2; D=d+t; H=h+x**2
E=p-a*(t-d)-c*z+7*y**2; T=q-b*(t-d)+6*x*z
assert (G-S.Matrix([seed[0]-A*K-D*E,seed[1]-B*K-D*T,
    seed[2]+H*B/3,A,B,K-D**2,D,H,E,T])).applyfunc(S.expand)==S.zeros(10,1)
# The auxiliary extension is triangular with diagonal 1. The output
# shear is triangular with diagonal 1 in the order (auxiliaries,seed).
# Hence det JG=-2, and normalization gives det Jg=1.

def homogeneous(F,degree):
    return F.applyfunc(lambda f: sum(coef*S.prod(v**e for v,e in zip(V,m))
        for m,coef in S.Poly(f,*V).terms() if sum(m)==degree))

def coefficient_rank(F):
    polys=[S.Poly(f,*V) for f in F]
    monomials=sorted(set(m for p in polys for m,c in p.terms() if c))
    return S.Matrix([[p.coeff_monomial(m) for m in monomials] for p in polys]).rank()

print("checking ranks",flush=True)
Q=homogeneous(g,2)
C=homogeneous(g,3)
assert (g-S.Matrix(V)-Q-C).applyfunc(S.expand)==S.zeros(10,1)
assert coefficient_rank(Q)==10
assert coefficient_rank(C)==7
# C=U P with U constant, injective, and P having independent cubic components.
idx=[0,1,2,3,5,8,9]
P=C[idx,:]
U=S.zeros(10,7)
for j,i in enumerate(idx): U[i,j]=1
U[4,1]=-9
assert U*P==C
JP=P.jacobian(V)
# For the family det(Jg(X)+lambda U R JP(X))=1, differentiating at
# lambda=0 gives tr(R JP(X) Jg(X)^(-1) U)=0 for all X.
# If the evaluation matrices span Mat_7(Q), this forces R=0.
rng=random.Random(8671)
rows=[]
for _ in range(64):
    point=dict(zip(V,[rng.randrange(-2,3) for _ in V]))
    A=JP.subs(point)*J.subs(point).inv()*U
    rows.append(list(A))
M=S.Matrix(rows)
rank=len(M.rref()[1])
assert rank==49
print('Exact det Jg:',1)
print('Quadratic coefficient rank:',coefficient_rank(Q))
print('Cubic coefficient rank:',coefficient_rank(C))
print('Evaluation matrix shape:',M.shape)
print('Exact evaluation matrix rank:',rank)
print('Conclusion: only R=0 in this partial direct homogenization ansatz.')
