import random,sys,os
from remotezip import RemoteZip
out=sys.argv[1]; os.makedirs(out,exist_ok=True)
u="https://digitalcorpora.s3.amazonaws.com/corpora/files/CC-MAIN-2021-31-PDF-UNTRUNCATED/zipfiles/0000-0999/0000.zip"
random.seed(2026)
with RemoteZip(u) as z:
    L=[i for i in z.infolist() if i.filename.lower().endswith('.pdf') and 20_000<i.file_size<8_000_000]
    print(len(L), sum(i.file_size for i in L)/len(L))
    for i in random.sample(L,60):
        open(os.path.join(out,os.path.basename(i.filename)),'wb').write(z.read(i))
