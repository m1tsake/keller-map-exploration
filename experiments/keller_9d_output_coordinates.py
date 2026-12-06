from sympy.polys.rings import ring
from sympy.polys.domains import GF
from itertools import combinations_with_replacement
P=1009
R,x,y,z,a,b,c,d,h,p,q=ring('x,y,z,a,b,c,d,h,p,q',GF(P))
t=x*y
G=[-a*c-a*d*d+c*d*z-3*c*y*y-3*c*z-d*p-7*d*y*y-p*t+3*t*z+4*y*y+z,
   -b*c-b*d*d-3*c*x*z-9*c*y-d*q-6*d*x*z-q*t+12*x*y*y+3*x*z+y,
   b*h/3+b*x*x/3+h*x*z+3*h*y+2*x,
   a+t*z+3*y*y+3*z,b+3*x*z+9*y,c-d*d-2*d*t,d+t,h+x*x,a*d-a*t-c*z+p+7*y*y,b*d-b*t+q+6*x*z]
# Search for output polynomials which pull back to low-degree input polynomials.
def run(maxdeg, cutoff):
 piv={};deps=[];n=0
 for deg in range(1,maxdeg+1):
  for ind in combinations_with_replacement(range(10),deg):
   pol=R.one
   for i in ind:pol*=G[i]
   v={m:int(co)%P for m,co in pol.items() if sum(m)>cutoff and co}
   n+=1
   while v:
    m=max(v,key=lambda m:(sum(m),m))
    if m not in piv:break
    k=v[m]
    for j,w in piv[m].items():
     u=(v.get(j,0)-k*w)%P
     if u:v[j]=u
     else:v.pop(j,None)
   if v:
    m=max(v,key=lambda m:(sum(m),m));k=pow(v[m],-1,P);piv[m]={j:k*w%P for j,w in v.items()}
   else:deps.append(ind)
  print('degree',deg,'cutoff',cutoff,'columns',n,'rank',len(piv),'nullity',len(deps),'dependent columns',deps[:30],flush=True)
 return deps
if __name__=='__main__':
 run(4,1)
 run(3,2)

def slice_rank(coeff):
    # Set alpha*B+beta*D+gamma*H=0. Remove the corresponding output.
    inds=[4,6,7]; vs=[b,d,h]; k=next(i for i,u in enumerate(coeff) if u)
    relation=sum((int(u)*G[j] for u,j in zip(coeff,inds)),R.zero)
    removed=inds[k]; var=vs[k]
    val=var-relation*pow(coeff[k]%P,-1,P)
    assert all(m[[4,6,7][k]]==0 for m in val.monoms())
    gs=[g.compose(var,val) for j,g in enumerate(G) if j!=removed]
    assert relation.compose(var,val)==0
    piv={};n=0;outs=[]
    for deg in range(1,4):
        for ind in combinations_with_replacement(range(9),deg):
            poly=R.one
            for i in ind:poly*=gs[i]
            v={m:int(co)%P for m,co in poly.items() if sum(m)>3 and co}
            n+=1
            while v:
                m=max(v,key=lambda m:(sum(m),m))
                if m not in piv:break
                k=v[m]
                for j,w in piv[m].items():
                    u=(v.get(j,0)-k*w)%P
                    if u:v[j]=u
                    else:v.pop(j,None)
            if v:
                m=max(v,key=lambda m:(sum(m),m));k=pow(v[m],-1,P);piv[m]={j:k*w%P for j,w in v.items()}
        outs.append(n-len(piv))
    return outs

if __name__=='__main__':
 from itertools import product
 from math import gcd
 from functools import reduce
 hist={}; best=[]
 for coeff in product(range(-2,3),repeat=3):
    if not any(coeff) or next(i for i in coeff if i)<0 or reduce(gcd,coeff)!=1:continue
    rr=slice_rank(coeff);print('slice',coeff,rr,flush=True);hist[tuple(rr)]=hist.get(tuple(rr),0)+1
    if rr[-1]>=9:best.append((coeff,rr))
 print('slice histogram',hist,'not excluded',best,flush=True)
