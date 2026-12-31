import glob,re,collections
rd=lambda p:[t for l in open(p) for t in l.split()]
ref={r:rd(f"ffn/f16.-1.{r}") for r in "AB"}; D=collections.defaultdict(dict)
for p in glob.glob("ffn/*.err"):
    c,r=p[4:-4].rsplit(".",1); x=rd(p[:-4]); D[c][r]=(sum(a==b for a,b in zip(x,ref[r])),len(ref[r]),float(re.search(r"median ([\d.]+)",open(p).read())[1])); assert len(x)==len(ref[r])
for c,v in sorted(D.items(),key=lambda z:sum(a[2] for a in z[1].values())/len(z[1])):
    n=sum(a[1] for a in v.values()); print(f"{c:12s} agree {sum(a[0] for a in v.values())/n:.3f} (n {n})  ms {' '.join(f'{r}:{v[r][2]:.1f}' for r in sorted(v))}")
