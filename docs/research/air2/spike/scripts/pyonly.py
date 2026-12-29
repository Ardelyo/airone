# Option B: pure-Python zlib parameter guessing. What share of DEFLATE bytes reproduces exactly?
import sys,re,zlib,struct,random,json
from concurrent.futures import ProcessPoolExecutor
def streams(d):
    if d[:1024].find(b'%PDF-')>=0:
        for m in re.finditer(rb'stream\r?\n',d):
            s=m.end()
            if s+2<len(d) and d[s]&15==8 and (d[s]*256+d[s+1])%31==0: yield s+2
    elif d[:2]==b'PK':
        p=0
        while (p:=d.find(b'PK\3\4',p))>=0:
            if d[p+8:p+10]==b'\x08\0': n,x=struct.unpack('<HH',d[p+26:p+30]); yield p+30+n+x
            p+=30
def f(p):
    d=open(p,'rb').read();r=[p.split('/')[1],0,0,0,0]; S=list(streams(d)); random.Random(1).shuffle(S)
    for s in S[:40]:
        o=zlib.decompressobj(-15)
        try: t=o.decompress(d[s:],8<<20)
        except zlib.error: continue
        if not o.eof: continue
        c=d[s:len(d)-len(o.unused_data)]; r[1]+=1;r[2]+=len(c)
        for l in(6,9,1,5,8,7,4,3,2):
            hit=False
            for w,m in((15,8),(15,9)):
                k=zlib.compressobj(l,8,-w,m)
                if k.compress(t)+k.flush()==c: hit=True;break
            if hit: r[3]+=1;r[4]+=len(c);break
    return r
if __name__=='__main__':
    F=[l.strip() for l in open('files.txt') if any(k in l for k in('pdf_web','nap_','zip_wheels','arxiv'))]
    import collections;A=collections.defaultdict(lambda:[0]*4)
    with ProcessPoolExecutor(4) as e:
        for r in e.map(f,F): 
            for i in range(4):A[r[0]][i]+=r[i+1]
    for k,v in A.items(): print(k,'streams',v[0],'exact %.0f%%'%(100*v[2]/max(1,v[0])),'bytes exact %.0f%%'%(100*v[3]/max(1,v[1])))
