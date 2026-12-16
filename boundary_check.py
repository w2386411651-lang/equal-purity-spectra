"""Exact rational enclosures for the proof, with floating-point illustrations separated."""
from fractions import Fraction as F
from math import log, log2, sqrt
from pathlib import Path
import json

def ln12(x):
    assert 1 <= x <= 2
    t = (x-1)/(x+1)
    s = 2*sum((t**j)/j for j in range(1,64,2))
    return s, s+2*t**65/(65*(1-t*t))

L,U = ln12(F(2))
def lg(x):
    x=F(x)
    assert x > 0
    b=0
    while x<1:
        x*=2
        b-=1
    while x>2:
        x/=2
        b+=1
    l,u=ln12(x)
    return b+l/U, b+u/L

def z(q): return 1+9*q**4+6*q**6
def a(q): return 6*(q**4+q**6)/z(q)
def h(q,i): return lg(z(q))[i]-6*a(q)*lg(q)[1-i]
def herr(q,i):
    return -sum(x*lg(x)[1-i] for x in [(1+3*q)/4]+[(1-q)/4]*3)

def bracket(func,sign):
    lo,hi=0,10**12
    while hi-lo>1:
        m=(lo+hi)//2
        t=F(m,10**12)
        l,u=func(t,0),func(t,1)
        assert l<=u and (u<1 or l>1)
        if (u<1)==(sign==1):lo=m
        else:hi=m
    return F(lo,10**12),F(hi,10**12)

def certificate():
    lo,hi=bracket(h,1)
    elo,ehi=bracket(herr,-1)
    assert F('0.35022')<lo<hi<F('0.35023')
    assert F('.08839')<a(lo)<a(hi)<F('.08840')
    return dict(q_star=[str(lo),str(hi)],q_H=[str(elo),str(ehi)],
                alpha_star=['.08839','.08840'],proof='Rational log series with explicit remainder and monotonicity.')

def diagnostics(cert):
    q0,qH=[sum(float(F(t)) for t in cert[key])/2 for key in ['q_star','q_H']]
    alpha=a(q0)
    out=[]
    for q in [.1,.2,.25,q0,.4,.5,qH,.8]:
        b=2*q**(-2*alpha) if q<q0 else (16/z(q))**(1/3)
        d=log(q)/(2*log(q0)) if q<q0 else 0.
        bg=2/sqrt(1+3*q**4)
        A=1+3*q*q
        r4=4/(A**4+3*(1-q*q)**4)**.25
        v=max(q0,q)
        J=max(4,int(log(2)/log(4/((16/z(v))**(1/3)*(1+3*v*v))))+1)
        perr=[(1+3*q)/4]+[(1-q)/4]*3
        out.append(dict(q=q,point='q_H' if q==qH else 'q_star' if q==q0 else 'fixed',
                        matched_bounds=0<q<=qH,local_upper_base=b,
                        polynomial_power=d,global_base=bg,base_ratio=b/bg,
                        entropy=1.0 if q==qH else -sum(x*log2(x) for x in perr),uncapped_b_over_R4=b/r4,
                        sufficient_stop_order=J))
    assert out[0]['uncapped_b_over_R4']>1 and out[-1]['entropy']<1
    assert abs(out[2]['base_ratio']-1.28519272)<1e-7
    comparisons=0
    for k in [2,4,8,16,64,128,512,1024]:
        for q in [.001,.01,.1,.125,.2,.25,.35,q0,.5,qH]:
            v=max(q0,q)
            logN=k*log(16/z(q))/3 if q>=q0 else k*(log(2)-2*alpha*log(q))+log(k)*log(q)/(2*log(q0))
            major=log(k)/2+k*log(16/z(v))/3
            for i in range(1,k+1):
                assert min(0.,logN-k*log(2)+2*i*log(q)) <= major-k*log(2)+2*i*log(v)+1e-8
                comparisons+=1
    return dict(q_star=q0,q_H=qH,alpha_star=alpha,majorant_comparisons=comparisons,
                note='Rows q_star and q_H denote symbolic boundaries. Their q entries are rounded interval midpoints.', examples=out)

if __name__=='__main__':
    cert=certificate()
    report=dict(certificate=cert,illustrations=diagnostics(cert))
    txt=json.dumps(report,indent=2,ensure_ascii=False)
    Path(__file__).with_name('boundary.json').write_text(txt+'\n',encoding='utf8')
    print(txt)
