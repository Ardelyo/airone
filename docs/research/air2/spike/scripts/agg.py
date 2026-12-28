import json,sys,collections,statistics as st
S=sys.argv[1]
def L(n): 
    try: return {(r:=json.loads(l))['f']:r for l in open(f'{S}/res/{n}.jsonl')}
    except FileNotFoundError: return {}
b3,b19,bx,ba,a1=[L(x) for x in('b3','b19','b100','base','air1')]
print('ok all', all(r['ok'] for d in(b3,b19,bx) for r in d.values()), len(b19))
g=collections.defaultdict(list)
for f in b19: g[f.split('/')[1]].append(f)
sm=lambda d,fs,k: sum(d[f][k] for f in fs if f in d)
print(f"{'cat':16}{'n':>4}{'MB':>7} | ratio: orig=100% -> zip9 zstd19 xz9 br11 AIRv1 | X-fast X-19 X-xz | median19")
for c,fs in list(g.items())+[('ALL',list(b19))]:
    n=sm(b19,fs,'n'); p=lambda d,k: f"{100*sm(d,fs,k)/n:6.1f}" if all(f in d and k in d[f] for f in fs) else '   -  '
    print(f"{c:16}{len(fs):4}{n/1e6:7.1f} | ",*[p(ba,k) for k in('zip9','zstd19','xz9','brotli11')],p(a1,'air1'),' | ',p(b3,'airx'),p(b19,'airx'),p(bx,'airx'),' | %.1f'%(100*st.median(b19[f]['airx']/b19[f]['n'] for f in fs)))
    if len(sys.argv)>2: print('      MB/s pack %s | exact %s | view %s | inflate %s'%(*[ '/'.join(f"{n/1e6/max(1e-9,sm(d,fs,k)):.0f}" for d in(b3,b19,bx)) for k in('pack','exact','view')], f"{n/1e6/max(1e-9,sm(b19,fs,'inflate')):.0f}"))
