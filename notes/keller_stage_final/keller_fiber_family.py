"""Exact certificate: a rational family of three-point fibers of the 3D seed,
and its lift to the 18D cubic-homogeneous Keller map. Requires SymPy.
No reduction below 18 dimensions is claimed.
"""
import sympy as S
from sympy.polys.matrices import DomainMatrix
x,y,z,a,b,c,d,h,p,q = X = S.symbols('x y z a b c d h p q')
U=S.symbols('u1:8'); s=S.symbols('s'); V=(*X,*U,s)
t=x*y
f=S.Matrix([(1+t)**3*z+y**2*(1+t)*(4+3*t), y+3*x*((1+t)**2*z+y**2*(4+3*t)),2*x-3*x*t-x**3*z])
assert S.expand(f.jacobian(X[:3]).det(method='domain-ge'))==-2
A=a+t*z+3*y**2+3*z; B=b+3*x*z+9*y; K=c+t*t; D=d+t; H=h+x*x
P=p-a*(t-d)-c*z+7*y*y; Q=q-b*(t-d)+6*x*z
G=S.Matrix([f[0]-A*K-D*P,f[1]-B*K-D*Q,f[2]+H*B/3,A,B,K-D*D,D,H,P,Q]).applyfunc(S.expand)
L=G.jacobian(X).subs(dict.fromkeys(X,0)); g=(L.inv()*G).applyfunc(S.expand)
assert DomainMatrix.from_Matrix(g.jacobian(X)).convert_to(S.QQ.poly_ring(*X)).det()==1
C=S.Matrix([sum(k*S.prod(v**e for v,e in zip(X,m)) for m,k in S.Poly(gg,*X).terms() if sum(m)==3) for gg in G]); rows=[0,1,2,3,5,8,9]
M=L.inv()[:,rows]; C=C[rows,:]; Q2=(g-S.Matrix(X)-M*C).applyfunc(S.expand)
F=S.Matrix.vstack(S.Matrix(X)+s*Q2+s*s*M*S.Matrix(U),S.Matrix(U)-C,S.Matrix([s]))
assert all(sum(m)==3 for gg in F-S.Matrix(V) for m,k in S.Poly(gg,*V).terms() if k)
# The Schur complement of the U block is Jg(sX), and s is invariant.
J=F.jacobian(V); E=(J[:10,:10]-J[:10,10:17]*J[10:17,:10]).applyfunc(S.expand)
assert J[10:17,10:17]==S.eye(7) and J[17,:]==S.eye(18)[17,:]
assert E==g.jacobian(X).subs(dict(zip(X,[s*v for v in X])),simultaneous=True).applyfunc(S.expand)
# Parameterized collision family.
r, beta, sigma=S.symbols('r beta sigma', nonzero=True)
alpha=beta**2/16-1/(4*r*r)
base=[(0,beta,alpha-4*beta**2)]
for xx in (r,-r):
    yy=beta/4-3/(2*xx); zz=(2-3*xx*yy)/xx**2
    base.append((xx,yy,zz))
for xyz in base:
    target=S.Matrix([alpha,beta,0]); sub=dict(zip(X[:3],xyz))
    assert (f.subs(sub,simultaneous=True)-target).applyfunc(S.cancel)==S.zeros(3,1)
    # Unique auxiliary coordinates making all seven auxiliary outputs zero.
    for var,expr in [(a,A),(b,B),(c,K),(d,D),(h,H),(p,P),(q,Q)]:
        sub[var]=S.cancel(-expr.subs(sub,simultaneous=True).subs(var,0))
    v=S.Matrix([sub[w]/sigma for w in X]); u=C.subs(dict(zip(X,v)),simultaneous=True).applyfunc(S.cancel)
    pt=S.Matrix.vstack(v,u,S.Matrix([sigma]))
    image=S.Matrix.vstack(L.inv()*S.Matrix([alpha,beta,0,0,0,0,0,0,0,0])/sigma,S.zeros(7,1),S.Matrix([sigma]))
    assert (F.subs(dict(zip(V,pt)),simultaneous=True)-image).applyfunc(S.cancel)==S.zeros(18,1)
# For f3=0, x != 0, set T=xy. The resulting equations are exact.
T=S.symbols('T'); sub={y:T/x,z:(2-3*T)/x**2}
assert S.cancel(x*f[1].subs(sub,simultaneous=True)-(6+4*T))==0
assert S.cancel(f[0].subs(sub,simultaneous=True).subs(T,(beta*x-6)/4)-(beta**2/16-1/(4*x*x)))==0
print('3D determinant: -2; 18D determinant: 1; all nonlinear terms cubic.')
print('All three parameterized 18D preimages verified symbolically for nonzero r and sigma.')
print('For seed output (alpha,beta,0), alpha != beta^2/16 gives exactly 3 complex preimages; equality gives exactly 1.')
