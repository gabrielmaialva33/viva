"""Independent audit. No dependency on the experiment's analysis code."""
from collections import Counter, defaultdict
from csv import reader
from datetime import datetime
from hashlib import sha256
from math import exp, fsum, isfinite, log1p, sqrt
from pathlib import Path
from statistics import fmean, stdev

D = Path(__file__).resolve().parent.parent/"confirmatory"
blocks = (110000, 210000, 310000)
seeds = [b+i for b in blocks for i in range(960)]
worlds = ("same", "swapped")
arms = ("empty", "own", "other", "shuffled", "places")
primary = "early_hostile_share"
common = [primary, "early_harms_per_hour", "hostile_share", "late_hostile_share",
          "harms_per_hour", "deaths_per_hour", "mood", "early_deaths", "liberated",
          "inherited_memories"]
keys = {(w,a,m) for w in worlds for a in arms for m in common + (["moved_memories"] if a=="shuffled" else [])}
margin = .005


def validate():
    order = (D/"ORDER.txt").read_text().splitlines()
    for path, row in zip([D.parent/"prereg.md", D/"plan.csv"], order[1:3]):
        assert sha256(path.read_bytes()).hexdigest() == row.split()[-1]
    fixed = datetime.fromisoformat(order[0].split()[0]).timestamp()
    planned = list(reader((D/"plan.csv").read_text().splitlines()))[1:]
    logged = list(reader((D/"shards.csv").read_text().splitlines()))[1:]
    assert sorted(planned) == sorted(r[:4] for r in logged)
    assert Counter((node,role) for _,_,node,role in planned) == {
        ("gato","main"):72, ("acer","main"):18, ("gato","repeat"):3, ("acer","repeat"):1}
    assert sorted(s for lo,hi,_,role in planned if role=="main"
                  for s in range(int(lo),int(hi)+1)) == seeds
    data = defaultdict(dict)
    raw = defaultdict(bytearray)
    with (D/"seeds.csv").open("rb") as f:
        header = next(f)
        assert header.strip() == b"seed,world,arm,metric,value"
        for line in f:
            s,w,a,m,v = line.decode().strip().split(",")
            s,v = int(s),float(v)
            assert isfinite(v) and (w,a,m) not in data[s]
            data[s][w,a,m] = v
            raw[s].extend(line)
    assert sorted(data)==seeds and all(d.keys()==keys for d in data.values())
    print("Complete:",len(data), "seeds,",len(keys),"keys,",sum(map(len,data.values())),"rows")
    main = {lo:node for lo,_,node,role in planned if role=="main"}
    for lo,hi,node,role,t0,t1,digest,manifest in logged:
        assert int(hi)-int(lo) == 31 and int(t1)>int(t0)>fixed
        assert manifest=="044735d0ee8c12ab6bf3a9d1522c54bd9e891257fb75b43c6ac333ea30b94e5e"
        if role=="repeat":
            assert main[lo]!=node
        buf = header + b"".join(raw[s] for s in range(int(lo),int(hi)+1))
        assert sha256(buf).hexdigest()==digest, (lo,node,sha256(buf).hexdigest(),digest)
    print("Shard hashes OK:",len(logged),"first start after freeze (seconds)",min(int(r[4]) for r in logged)-fixed)
    return data


def integrate(x,df,n=1024):
    # Composite Simpson rule on the unnormalized Student density.
    h=x/n
    def density(t):
        return exp(-.5*(df+1)*log1p(t*t/df))
    return h/3*(1+density(x)+fsum((4 if k%2 else 2)*density(k*h) for k in range(1,n)))


def critical(df,level):
    # At df=2879 the two tails past +/-16 are negligible.
    target=level*integrate(16,df,8192)
    lo,hi=0,4
    for _ in range(50):
        mid=(lo+hi)/2
        if integrate(mid,df)<target:
            lo=mid
        else:
            hi=mid
    return (lo+hi)/2


def vector(data,w,label,m=primary):
    a,_,b=label.partition("-")
    return [data[s][w,a,m]-(data[s][w,b,m] if b else 0) for s in seeds]


def decide(data):
    df=len(seeds)-1
    c90,c95=(critical(df,q) for q in (.90,.95))
    print("t critical values",df,c90,c95)
    results={}
    for w in worlds:
        for label in ("own-empty","other-own"):
            x=vector(data,w,label)
            u,se=fmean(x),stdev(x)/sqrt(len(x))
            lo,hi=u-c90*se,u+c90*se
            print(w,label,"mean",u,"SE",se,"CI90",lo,hi,"CI95",u-c95*se,u+c95*se)
            if label=="other-own":
                p=.5*(1-integrate((margin-abs(u))/se,df)/integrate(16,df,8192))
                results[w]=(u,se,lo,hi,p,-margin<lo and hi<margin)
                print("TOST",p,"pass",results[w][-1])
    print("EQUIVALENT" if all(r[-1] for r in results.values()) else "INCONCLUSIVE")
    return results


if __name__ == "__main__":
    decide(validate())
