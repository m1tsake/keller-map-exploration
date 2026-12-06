"""Exact characteristic-zero certificate for the last three supports.
No numerical sampling: coefficient extraction from l*(JH)^k on l*X=0.
Every eliminated projection component has a nonzero monomial pivot in t,m.
"""
from keller_homogeneous_18 import V,F,J,sp

t,m=sp.symbols('t m'); n=len(V)
for tri, maxpower in [((5,6,17),2),((5,14,17),2),((6,14,17),3)]:
    i,j,k=tri
    l=sp.zeros(1,n); l[i]=1; l[j]=t; l[k]=m
    N=(J-sp.eye(n)).subs(V[i],-t*V[j]-m*V[k]).applyfunc(sp.expand)
    r=l; eq=[]; variables=[z for a,z in enumerate(V) if a!=i]
    remaining=set(range(n)); print('\nSupport:',[str(V[a]) for a in tri],flush=True)
    for power in range(1,maxpower+1):
        r=(r*N).applyfunc(sp.expand)
        rows={}
        for a,z in enumerate(r):
            for mon,co in sp.Poly(z,*variables).terms():
                if co: rows.setdefault(mon,[sp.S.Zero]*n)[a]=co
        eq.extend((power,mon,row) for mon,row in rows.items())
        while True:
            candidate=None
            for exponent,mon,row in eq:
                nz=[a for a in sorted(remaining) if row[a]!=0]
                if len(nz)==1 and len(sp.Poly(row[nz[0]],t,m).terms())==1:
                    candidate=(nz[0],row[nz[0]],exponent,mon); break
            if candidate is None:break
            a,coef,exponent,mon=candidate
            remaining.remove(a)
            source=sp.prod(z**e for z,e in zip(variables,mon))
            print(f'  k={exponent}, coefficient of {source}: ({coef}) v_{V[a]}=0',flush=True)
        if not set(tri)&remaining:break
    assert not set(tri)&remaining, 'Normalization contradiction not certified'
    print('All three supported projection components vanish; l*v=0 contradicts l*v=1.',flush=True)
print('\nAll three exceptional supports excluded for every t*m != 0.',flush=True)
