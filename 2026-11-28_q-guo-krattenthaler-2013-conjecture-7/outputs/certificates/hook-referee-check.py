"""Independent check of the hook witness. Run with standard Python 3."""
from math import comb, gcd, isqrt
from decimal import Decimal, localcontext
from hashlib import sha256

def run():
    first, last = 2501, 122500
    loss = [0] * (last + 1)
    pair = [1] + [0] * (last - 1)
    for e in range(1, isqrt(last)//5 + 1):
        # Update in place using (1-q**e)**2 * B_e = B_{e-1}.
        for r in range(e, 2*e):
            pair[r] += 2 * pair[r-e]
        for r in range(2*e, last):
            pair[r] += 2 * pair[r-e] - pair[r-2*e]
        for k in range(max(first, 25*e*e), last+1):
            loss[k] += 2 * pair[k-e*e-1]
    worst = None
    mingap = None
    integer_min = None
    digest = sha256()
    for k in range(first,last+1):
        d = isqrt(4*k)//5
        v = isqrt(81*k)//25
        wa = 9*d//2
        i = d*wa//2
        r = k-d*d-v*(v+1)-i
        wh = 2*r//v
        ca, ch = comb(d+wa,d), comb(v+wh,v)
        num = ca * ch
        gap = (ca//(1+d*wa))*(ch//(1+v*wh)) - loss[k]
        if integer_min is None or (gap,k) < integer_min:
            integer_min = gap,k
        den = (1+d*wa)*(1+v*wh)
        scaled = den*loss[k]
        assert num > scaled and wh >= 5*v, k
        if worst is None or num*worst[1] < scaled*worst[0]:
            worst = num, scaled, k
        if mingap is None or (num-scaled)*mingap[1] < den*mingap[0]:
            mingap = num-scaled, den, k
        digest.update(f'{k} {num} {den} {loss[k]}\n'.encode('ascii'))
        if k in (2501,122499,122500):
            print('endpoint:', k,d,v,wa,i,r,wh,isqrt(k)//5,len(str(num)),len(str(scaled)))
    for name,(a,b,k) in [('minimum ratio',worst),('minimum gap',mingap)]:
        g = gcd(a,b)
        with localcontext() as ctx:
            ctx.prec=20
            print(name,k,a//g,b//g,Decimal(a)/Decimal(b))
    assert integer_min == (447734091046152708529547811354081844,2505)
    print('separately floored witness minimum', *integer_min)
    print('count',last-first+1,'sha256',digest.hexdigest())
if __name__ == '__main__':
    run()
