import random,sys,os,collections
from remotezip import RemoteZip
base=sys.argv[1]
u="https://digitalcorpora.s3.amazonaws.com/corpora/files/govdocs1/zipfiles/000.zip"
random.seed(2026)
with RemoteZip(u) as z:
    L=z.infolist(); print(collections.Counter(i.filename.rsplit('.',1)[-1] for i in L).most_common(20))
    for ext,n in (('jpg',25),('png',20),('gz',10)):
        d=f"{base}/gov_{ext}"; os.makedirs(d,exist_ok=True)
        c=[i for i in L if i.filename.lower().endswith('.'+ext) and 5000<i.file_size<8_000_000]
        for i in random.sample(c,min(n,len(c))): open(os.path.join(d,os.path.basename(i.filename)),'wb').write(z.read(i))
