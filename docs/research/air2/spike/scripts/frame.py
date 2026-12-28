import sys,subprocess,zstandard as z,os
from concurrent.futures import ProcessPoolExecutor
def f(p):
    t='dumps/'+str(os.getpid());subprocess.run(['airx/target/release/airx','dump',p,t]);d=open(t,'rb').read();os.unlink(t);r=[]
    for b in(128<<10,512<<10,1<<20,4<<20,1<<30):
        c=z.ZstdCompressor(compression_params=z.ZstdCompressionParameters.from_level(12,window_log=27 if b>1<<27 else 23))
        r.append(sum(len(c.compress(d[i:i+b])) for i in range(0,len(d),b)))
    return r
F=[l.strip() for l in open('files.txt')]; F=[x for x in F if os.path.getsize(x)>1_000_000 and ('pdf_web' in x or 'whl' in x or 'jar' in x or 'nap_' in x)][:36]
with ProcessPoolExecutor(4) as e: R=list(e.map(f,F))
T=[sum(r[i] for r in R) for i in range(5)];print(len(F),'files; frame 128K,512K,1M,4M vs whole:',['%+.1f%%'%(100*t/T[-1]-100) for t in T[:4]])
