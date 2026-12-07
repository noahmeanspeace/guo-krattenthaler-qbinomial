"""Check the full polynomial family at m=5 and all admissible 9<=m<=304."""
from math import comb
from pathlib import Path
import json
from verify import grow_rectangle, require


def main():
    gaussian = [1]
    rows = []
    for m in range(1,305):
        for width in range(5*m-4,5*m+1):
            gaussian = grow_rectangle(gaussian,width,m-1)
        gaussian = grow_rectangle(gaussian,m,5*m)
        if (m < 9 and m != 5) or m % 5 in (2,3):
            continue
        a,b = 2*m-1,3*m-1
        degree = 5*m*m-5*m+4
        p = gaussian + [0,0]
        for k in range(len(p)-1,1,-1):
            p[k] += p[k-2]-2*p[k-1]
        p[1] -= 2*p[0]
        for step in (a,b):
            for k in range(step,len(p)):
                p[k] += p[k-step]
        require(not any(p[degree+1:]),f"tail m={m}")
        del p[degree+1:]
        require(p[0] == p[-1] == 1 and p == p[::-1], f"symmetry m={m}")
        require(sum(p)*a*b == comb(6*m,m),f"value at one m={m}")
        neg = [(k,x) for k,x in enumerate(p) if x<0]
        zeros = [k for k,x in enumerate(p) if x==0]
        require(neg == [(1,-1),(degree-1,-1)],f"negative indices m={m}")
        require(zeros == [3,5,7,degree-7,degree-5,degree-3],f"zero indices m={m}")
        rows.append({"m":m,"degree":degree,"negative":neg,"zero":zeros})
    Path(__file__).with_name("family.json").write_text(
        json.dumps(rows,separators=(",",":"))+"\n",encoding="ascii")
    print("All-family finite check PASS",len(rows),"polynomials",
          sum(row["degree"]+1 for row in rows),"coefficients")


if __name__ == "__main__":
    main()
