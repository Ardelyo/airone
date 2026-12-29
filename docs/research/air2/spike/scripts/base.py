# baselines on the raw file; one JSON line per file
import sys,json,time,zlib,lzma,zstandard,brotli,hashlib
from concurrent.futures import ProcessPoolExecutor
def f(p):
    d=open(p,'rb').read(); r={'f':p,'n':len(d)}
    t=time.perf_counter();c=zlib.compress(d,9);r['zip9']=len(c)+120+2*len(p.rsplit('/',1)[-1]);r['zip9_t']=time.perf_counter()-t
    t=time.perf_counter();r['zstd19']=len(zstandard.ZstdCompressor(level=19).compress(d));r['zstd19_t']=time.perf_counter()-t
    t=time.perf_counter();r['xz9']=len(lzma.compress(d,preset=9));r['xz9_t']=time.perf_counter()-t
    r['brotli11']=len(brotli.compress(d,quality=11))
    return r
if __name__=='__main__':
    with ProcessPoolExecutor(4) as e:
        for r in e.map(f,sys.argv[1:]): print(json.dumps(r),flush=True)
