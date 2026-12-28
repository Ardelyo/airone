import sys,json,time,os,tempfile
sys.path.insert(0,'/home/user/airone')
from airone.orchestrator.orchestrator import CompressionOrchestrator
from concurrent.futures import ProcessPoolExecutor
def f(p):
    o=tempfile.mktemp(suffix='.air')
    try:
        t=time.perf_counter();r=CompressionOrchestrator().compress_file(p,o);t=time.perf_counter()-t
        return {'f':p,'n':os.path.getsize(p),'air1':os.path.getsize(o),'strategy':r.strategy_name,'t':t}
    except Exception as e: return {'f':p,'err':repr(e)[:200]}
    finally:
        if os.path.exists(o): os.unlink(o)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as e:
        for r in e.map(f,sys.argv[1:]): print(json.dumps(r),flush=True)
