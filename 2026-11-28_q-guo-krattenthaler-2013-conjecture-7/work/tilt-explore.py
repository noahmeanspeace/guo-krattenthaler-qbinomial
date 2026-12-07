import numpy as np
from math import *
M=305
def test(g, dg=.01,hunits=3.8,A=.75, nb=120, dy=.04):
    y0=np.arange(nb)*6/nb; y1=y0+6/nb
    D0=np.maximum(0,y0-1/M);D1=y1
    def odds(t): return expm1(t)/(-expm1(-5*t))
    p0=1/(1+np.exp((g+dg)*D1+ (g+dg)/M)/odds(g));p1=1/(1+np.exp(g*D0)/odds(g+dg))
    vl=np.minimum(p0*(1-p0),p1*(1-p1));vu=np.where((p0<=.5)&(p1>=.5),.25,np.maximum(p0*(1-p0),p1*(1-p1)))
    vL=6*vl.mean();vU=6*vu.mean()
    cL=6*(vl*D0).mean()/vU;cU=6*(vu*D1).mean()/vL
    D=np.maximum(abs(D1-cL),abs(D0-cU))
    dl=np.maximum(0,np.maximum(D0-cU,cL-D1))
    wL=6*(vl*dl**2).mean();wU=6*(vu*D**2).mean()
    M3=6*(vu*D**3).mean()
    H=hunits/sqrt(M*wL)
    q=np.minimum(.5,(A+H*D)**2/24)
    # use difference of signed upper/lower sums in off diag; simpler trace
    c=.5-6*(q*vu*(1/vL+D**2/wL)).mean()
    B0=exp(-2/(M*wL*g*g))
    K=1+(H/g)**2
    b=1/vL+D**2/wL
    if c<.02: return (c,)
    tel=K*exp(.5)*(1.6*6*(vu*(1-2*vl)*b**1.5).mean()/(6*sqrt(M)*(2*c)**2.5)+3*6*(vu**2*b**2).mean()/(8*M*(2*c)**3))
    kernel=K*2/(M*wL*g*g)
    gau=exp(-M*vL*A*A/2)+exp(-M*wL*H*H/2)
    rho=vL-wU*H**2/2
    if rho<=0:return (c,rho)
    delta=M3*H**3/(6*rho); l=A-delta
    if l<=0:return (c,rho,l)
    ctail=2/pi**2
    # 2 sided normal tail over alpha (divided by 2pi) times 2H m sqrt(aw)
    lat=2*H*sqrt(vU*wU)*K/pi*exp(-ctail*M*rho*l*l)/(2*ctail*rho*l)
    # medium E bound
    corr=np.correlate(vl,vl,'full')[nb:]*((6/nb)**2)/vU
    sep=np.arange(1,nb)*6/nb; sl=np.maximum(0,sep-6/nb-1/M);su=sep+6/nb+1/M
    med=0; ymin=H; Y=4/vL
    minL=100
    while ymin<Y:
        ymax=min(Y,ymin+dy)
        z=(ymin*sl+ymax*su)/2;spread=(ymax*su-ymin*sl)/2
        dist=np.maximum(0,abs((z+pi)%(2*pi)-pi)-spread)
        u=np.minimum(dist,2)
        L=corr @ (u*u/2-u**4/24)
        minL=min(minL,L)
        med+=(ymax-ymin)*(1+(ymax/g)**2)*exp(-M*L)
        ymin=ymax
    med*=2*.887*sqrt(M*wU)
    med+=2*M*sqrt(vU*wU)*Y*(1+(Y/g)**2)*exp(-M*vL/2)
    far=2*pi*M*M*sqrt(vU*wU)*(1+(pi*M/g)**2)*exp(-.8*M*vL)
    return tuple(round(x,5) for x in (B0-tel-kernel-gau-lat-med-far,c,tel,lat,med,far,H,minL,vL,wL))
if __name__=='__main__':
 for g in [1,1.25,1.5,2,2.5,3,4,5,6,8]:
    print(g,test(g))
