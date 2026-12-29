# How many bytes must travel when the receiver already has an older version?
import sys,subprocess,zstandard,json,hashlib,random,tempfile,os
X=sys.argv[1]
random.seed(1); G=[random.getrandbits(64) for _ in range(256)]
def cdc(d,avg_bits=13,mn=2048,mx=65536):
    out=[];s=0;n=len(d);mask=((1<<avg_bits)-1)<<(64-avg_bits);M=(1<<64)-1
    while s<n:
        h=0;i=s+mn;e=min(s+mx,n)
        while i<e:
            h=((h<<1)+G[d[i]])&M;i+=1
            if not h&mask: break
        i=min(i,n);out.append(d[s:i]);s=i
    return out
def need(a,b,bits):
    H={hashlib.sha256(c).digest() for c in cdc(a,bits,1<<(bits-2),1<<(bits+3))}
    seen=set();m=[];nc=0
    for c in cdc(b,bits,1<<(bits-2),1<<(bits+3)):
        nc+=1;h=hashlib.sha256(c).digest()
        if h not in H and h not in seen: seen.add(h);m.append(c)
    return len(zstandard.ZstdCompressor(level=19).compress(b''.join(m)))+nc*4   # 4B per chunk for recipe refs (optimistic index)
def patch(a,b):  # every patch is applied back and compared
    p=zstandard.ZstdCompressionParameters.from_level(19,window_log=27,enable_ldm=True)
    D=zstandard.ZstdCompressionDict(a,dict_type=zstandard.DICT_TYPE_RAWCONTENT);c=zstandard.ZstdCompressor(compression_params=p,dict_data=D).compress(b)
    assert zstandard.ZstdDecompressor(dict_data=D,max_window_size=1<<27).decompress(c,max_output_size=len(b))==b
    return len(c)
def dump(p):
    t=tempfile.mktemp();subprocess.run([X,'dump',p,t],check=True);d=open(t,'rb').read();os.unlink(t);return d
a,b=sys.argv[2:4];A,B=open(a,'rb').read(),open(b,'rb').read();ua,ub=dump(a),dump(b)
r={'a':os.path.basename(a),'b':os.path.basename(b),'n':len(B),'raw_cdc8k':need(A,B,13),'raw_cdc1k':need(A,B,10),'raw_patch':patch(A,B),'unw_cdc8k':need(ua,ub,13),'unw_cdc1k':need(ua,ub,10),'unw_patch':patch(ua,ub),'unw_size':len(ub)}
print(json.dumps(r))
