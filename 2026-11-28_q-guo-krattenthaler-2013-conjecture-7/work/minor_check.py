"""Integer enclosures for the rescaled Bernoulli saddle and its arc integrals."""
from fractions import Fraction as F
from functools import lru_cache
from math import factorial, isqrt


G = 10**15  # probability and exponential grid
X = 65536  # scaled position grid
H = 512  # position cells per unit length
S = 128  # tilt cells per unit length


def ceildiv(a, b):
    return -(-a // b)


def floorq(q):
    return q.numerator // q.denominator


def ceilq(q):
    return -floorq(-q)


@lru_cache(None)
def exp_bounds(q):
    """Outward integer multiples of 1/G. Taylor at |q|/256, then square."""
    if q < 0:
        lo, hi = exp_bounds(-q)
        return G*G//hi, ceildiv(G*G, lo)
    assert q <= 256
    u = q / 256
    term = total = F(1)
    for j in range(1, 19):
        term *= u/j
        total += term
    lo = floorq(G*total)
    hi = ceilq(G*(total + 2*u**19/factorial(19)))
    for _ in range(8):
        lo, hi = lo*lo//G, ceildiv(hi*hi, G)
    return lo, hi


@lru_cache(None)
def fugacity(b, y):
    if not b:
        return floorq(G*y/(6-y)), ceilq(G*y/(6-y))
    el, eh = exp_bounds(b*y)
    fl, fh = exp_bounds(-b*(6-y))
    return G*(el-G)//(G-fl), ceildiv(G*(eh-G), G-fh)


def saddle_cell(m0, m1, index):
    b, B = F(index, S), F(index+1, S)
    ol = fugacity(b, F(m0-1, m0))[0]
    oh = fugacity(B, F(1))[1]
    dl = exp_bounds(-B/H)[0]
    dh = exp_bounds(-b/H)[1]
    ol = ol*dl//G
    oh = ceildiv(oh*exp_bounds(b/m0)[1], G)
    bins = []
    vl_sum = vh_sum = energy = weighted = 0
    for i in range(6*H):
        l = max(0, i*(X//H)-ceildiv(X,m0))
        h = (i+1)*(X//H)
        pl, ph = G*ol//(G+ol), ceildiv(G*oh, G+oh)
        v1, v2 = pl*(G-pl), ph*(G-ph)
        vl = min(v1,v2)//G
        vh = G//4 if 2*pl <= G <= 2*ph else ceildiv(max(v1,v2),G)
        bins.append((l,h,vl,vh,25*ph>=2*G and 25*(G-pl)>=2*G))
        vl_sum += vl
        vh_sum += vh
        weighted += (vl+vh)*(l+h)
        energy += max(0,h-X)*ph + max(0,X-l)*(G-pl)
        ol, oh = ol*dl//G, ceildiv(oh*dh,G)
    band = max(F(1,100), F(11,m1) if m1 else F(0))
    if F(energy,H*G*X) <= band:
        return None
    seed = weighted//(2*(vl_sum+vh_sum))
    l1 = sum(min(vl*(l-seed),vh*(l-seed)) for l,h,vl,vh,active in bins)
    h1 = sum(max(vl*(h-seed),vh*(h-seed)) for l,h,vl,vh,active in bins)
    center_lo = seed + l1//(vl_sum if l1<0 else vh_sum)
    center_hi = seed + ceildiv(h1,vl_sum if h1>0 else vh_sum)
    wl = wh = third_lo = third_hi = fourth = active_radius = 0
    for l,h,vl,vh,active in bins:
        d, D = l-center_hi, h-center_lo
        radius = max(-d,D)
        wl += vl*max(0,d,-D)**2
        wh += vh*radius**2
        third_lo += min(vl*d**3,vh*d**3)
        third_hi += max(vl*D**3,vh*D**3)
        fourth += vh*radius**4
        if active:
            active_radius = max(active_radius,radius)
    v = F(vl_sum,H*G)
    sigma2_lo = F(wl,vh_sum*X**2)
    sigma2_hi = F(wh,vl_sum*X**2)
    return dict(V=m0*v, v=v, sig2=sigma2_lo, ratio2=sigma2_hi/v**2,
                skew2=(F(max(-third_lo,third_hi),vl_sum*X**3))**2/sigma2_lo**3,
                kurt=F(fourth,vl_sum*X**4)/sigma2_lo**2,
                active2=F(active_radius,X)**2/sigma2_lo,
                tilt2=1/(b*b*sigma2_lo) if b else F(0))


def shape_ranges():
    slabs=[(305,339),(340,399),(400,499),(500,649),(650,849),(850,1099),(1100,None)]
    groups=[{}, {}, {}]
    for m0, m1 in slabs:
        last = 0
        for i in range(25*S):
            cell = saddle_cell(m0,m1,i)
            if cell is None:
                # At the entire left endpoint of the next cell energy is
                # already below the band. The saddle mean decreases with b.
                break
            last = i
            group=groups[0 if i<S else 1 if i<4*S else 2]
            for k,q in cell.items():
                if k in ('V','v','sig2'):
                    group[k]=min(q,group.get(k,q))
                else:
                    group[k]=max(q,group.get(k,q))
        print('slab',m0,m1,'last included upper tilt',F(last+1,S),flush=True)
    return groups


def sqrt_lo(q):
    return F(isqrt(floorq(q*G*G)),G)


def sqrt_hi(q):
    return sqrt_lo(q)+F(1,G)


@lru_cache(None)
def em(q):
    """Upper bound for exp(-q), rounded up on a 10^-50 grid."""
    assert q>=0
    q=min(q,F(120))
    scale=1
    while q>scale:
        scale*=2
    u=q/scale
    term=total=F(1)
    for j in range(1,15):
        term*=u/j
        total+=term
    base=floorq(total*G)
    precision=10**50
    return F(ceildiv(precision*G**scale,base**scale),precision)


def tail(c,z):
    return em(c*z*z)/(2*c*z)


def budget(row,weak):
    V,v,l,r,g,k,d,t=row
    a,y=F(1,2),F('2.65')
    p=y/sqrt_lo(V)
    assert p<F(1,2) and l*305>39
    if weak:
        assert y/(l*sqrt_lo(V))<=F(1,5) and F(1,2)/l<=F(52,100)
        eta=F('1.8')/(l*l*V)
        drift=F('3.125')/(l*l*V)
    else:
        eta=drift=2*t*t/V
    c=F(1,2)-eta-(a*a+6*a*a*p*p/(a*a+p*p)+(2*g+k)*p*p)/24
    assert 0<c<F(1,2)
    den=min(F('.84'),1-(a+d*p)**2/8)
    assert den>0
    near=F('1.596')*sqrt_hi(2*(3+k))/(6*den**3*(2*c)**2*sqrt_lo(2*c)*sqrt_lo(V))+eta/(2*c)**2
    gaussian=em(V*a*a/2)+em(y*y/2)
    frac=1-p*p/2
    delta=sqrt_hi(k)*p**3/(6*frac)
    assert delta<a
    kernel=2 if weak else 1+t*t*p*p
    lateral=2*y*kernel*(tail(F('.4'),(a-delta)*sqrt_lo(frac*V))/
                          (F('3.14')*sqrt_lo(frac))+sqrt_hi(V)*em(F('.9')*frac*V))
    close=F('1.774')*(2 if weak else 1+t*t/4)*tail(F(1,2)-(k+3)/96,y)
    middle=F(0)
    for i in range(50,1000):
        L,U=F(i,100),F(i+1,100)
        e=max(F(0), L*L/2-(k+3)*U**4/24, 1-F('.503')*r/L)
        assert e*V>F(1,2)
        P=50 if weak else 1+t*t*U*U
        middle+=F('1.774')*sqrt_hi(V)*P*em(V*e)/100
    small_R=20*(50 if weak else 1+100*t*t)*V*em(V/2)
    if weak:
        assert v-F('.503')/F('1.5')>=F('.28')
        far=331*305**6*em(F('.28')*305)
    else:
        assert r<=F('2.5') and t<=1 and 8*F('3.142')*r*(t*r+1/V)**2<350
        far=350*V**4*em(F('.8')*V)
    errors=(near,gaussian,lateral,close,middle,small_R,far)
    margin=1-drift-sum(errors)
    print('errors (upper, 1e-6 units)',*[ceilq(e*10**6) for e in errors],
          'margin (lower, 1e-6 units)',floorq(margin*10**6),flush=True)
    return margin


def main():
    # V, V/m, sigma/m, sigma/V, abs(standardized signed skew),
    # standardized fourth moment, radius for q_j>=.08, s/sigma.
    rows=[list(map(F,parts.split())) for parts in (
        '190 .62 1.13 2.19 1.19 4.41 2.19 0',
        '73 .24 .40 1.91 1.25 5.18 1.88 .89',
        '41 .069 .13 1.96 .57 6 1.60 .615')]
    groups=shape_ranges()
    for i,(cell,row) in enumerate(zip(groups,rows)):
        V,v,l,r,g,k,d,t=row
        assert cell['V']>=V and cell['v']>=v and cell['sig2']>=l*l
        assert cell['ratio2']<=r*r and cell['skew2']<=g*g
        assert cell['kurt']<=k and cell['active2']<=d*d
        assert i==0 or cell['tilt2']<=t*t
        assert budget(row,i==0)>0
    print('PASS')


if __name__=='__main__':
    main()
