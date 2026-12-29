# Shared dictionary for small Office docs: k-fold, train docs never tested.
import zipfile,glob,zstandard as z,random,sys,json
P=z.ZstdCompressionParameters.from_level(19,window_log=23)
def xml(p):
    q=zipfile.ZipFile(p); return b''.join(q.read(i) for i in q.infolist() if i.filename.endswith(('.xml','.rels')))
def deflated(p): return sum(i.compress_size for i in zipfile.ZipFile(p).infolist() if i.filename.endswith(('.xml','.rels')))
for k in('docx','xlsx','pptx'):
    F=sorted(glob.glob(f'corpus/nap_{k}/*')); random.seed(7); random.shuffle(F); X={f:xml(f) for f in F}; D={f:deflated(f) for f in F}
    tot=[0,0,0,0];rs=[]
    for i in range(5):
        te=F[i::5]; tr=[f for f in F if f not in te]
        raw=b''.join(X[f][:65536] for f in tr)[-1_000_000:]
        d=z.ZstdCompressionDict(raw,dict_type=z.DICT_TYPE_RAWCONTENT)
        for f in te:
            a=len(z.ZstdCompressor(compression_params=P).compress(X[f]));b=len(z.ZstdCompressor(compression_params=P,dict_data=d).compress(X[f]))
            tot[0]+=D[f];tot[1]+=a;tot[2]+=b
            if D[f]<100_000: rs.append((D[f],a,b))
    s=[sum(x[j] for x in rs) for j in range(3)]
    print(k,'all xml: deflate',tot[0],'solid zstd19',tot[1],'+1MB dict',tot[2],'| small docs n=',len(rs),s,'%.1f%% -> %.1f%%'%(100*s[1]/s[0],100*s[2]/s[0]))
