"""Post-verdict comparisons and sensitivity checks."""
from csv import reader
from random import Random
from statistics import NormalDist, correlation, fmean, quantiles, stdev
from math import sqrt

from audit import D, arms, blocks, common, decide, keys, margin, primary, seeds, validate, vector, worlds

data = validate()
out = decide(data)
n = len(seeds)
rows = list(reader((D/"summary.csv").read_text().splitlines()))
contrasts = ("own-empty","other-empty","shuffled-empty","places-empty","other-own",
             "shuffled-places","own-shuffled","own-places")
expected = keys | {(w,a,m) for w in worlds for a in contrasts for m in common}
diffs=[]
for w,a,m,mean,se in rows[1:-3]:
    expected.remove((w,a,m))
    x=vector(data,w,a,m)
    diffs.extend([abs(fmean(x)-float(mean)),abs(stdev(x)/sqrt(n)-float(se))])
assert not expected
print("Max errors for",len(diffs)//2,"summary rows",max(diffs), "above rounding", sum(d>5.00001e-6 for d in diffs))
for w,a,m,b,count,*nums,verdict in rows[-2:]:
    assert (a,m,float(b),int(count),verdict)==("other-own",primary,margin,n,"equivalent")
    print(w,"abs difference from summary (mean, se, low, high, p)",[abs(float(y)-x) for y,x in zip(nums,out[w])])

print("Max liberated, deaths per 1800s, max early deaths, min shuffled memories",
      max(d[w,a,"liberated"] for d in data.values() for w in worlds for a in arms),
      max(d[w,a,"deaths_per_hour"]*4 for d in data.values() for w in worlds for a in arms),
      max(d[w,a,"early_deaths"] for d in data.values() for w in worlds for a in arms),
      min(d[w,"shuffled","inherited_memories"] for d in data.values() for w in worlds))
for w in worlds:
    for a in arms:
        deaths=vector(data,w,a,"early_deaths")
        print(w,a,"mean share",fmean(vector(data,w,a)), "mean early deaths", fmean(deaths),
              "groups w/early death",sum(z>0 for z in deaths), "harms per soul", fmean(vector(data,w,a,"early_harms_per_hour"))/6)
    for label in ("other-own","own","other","empty"):
        x=vector(data,w,label)
        y=dict(zip(seeds,x))
        for lag in (1,100000):
            pairs=[(y[s],y[s+lag]) for s in seeds if s+lag in y]
            print(w,label,"lag",lag,len(pairs),correlation(*zip(*pairs)))
    x=vector(data,w,"other-own")
    print(w,"sd",stdev(x),"mean abs",fmean(map(abs,x)),">24/4800",sum(abs(round(v*4800))>24 for v in x),
          "positive",sum(v>0 for v in x),"negative",sum(v<0 for v in x))
    print("block means", [fmean(x[i:i+960]) for i in range(0,n,960)])
    print("SE by 32-seed shard means",stdev(fmean(x[i:i+32]) for i in range(0,n,32))/sqrt(90))
    print("SE by 3-block aligned means",stdev(fmean(t) for t in zip(x,x[960:],x[1920:]))/sqrt(960))
    u=fmean(x)
    sd=sqrt(fmean((z-u)**2 for z in x))
    print("skew, excess kurtosis", fmean(((z-u)/sd)**3 for z in x),fmean(((z-u)/sd)**4 for z in x)-3)
print("between worlds", correlation(*(vector(data,w,"other-own") for w in worlds)))
pilot={}
for s,w,a,m,v in list(reader((D.parent/"exploratory/seeds.csv").read_text().splitlines()))[1:]:
    if m==primary:
        pilot[int(s),w,a]=float(v)
for w in worlds:
    x=[pilot[s,w,"other"]-pilot[s,w,"own"] for s in range(9500,9660)]
    print(w,"pilot mean, SD",fmean(x),stdev(x))
for d in (0,.00125,.0025,.005):
    probs=[]
    for sigma in (.0328,.0679):
        se=sigma/sqrt(n)
        reach=margin-1.645383*se
        dist=NormalDist(d,se)
        probs.append(dist.cdf(reach)-dist.cdf(-reach))
    print("approx power",d,probs,"joint bounds",sum(probs)-1,min(probs))
for w in worlds:
    x=vector(data,w,"other-own")
    rng=Random(20261231)
    qs=quantiles((sum(rng.choices(x,k=n))/n for _ in range(30000)),n=100,method="inclusive")
    print(w,"bootstrap 90%",qs[4],qs[94])
