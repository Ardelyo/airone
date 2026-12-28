import random,sys,os
from remotezip import RemoteZip
base,k=sys.argv[1:3]; random.seed(2026)
with RemoteZip(f"https://s3.eu-north-1.amazonaws.com/napierone.com/NapierOne/Data/{k}/{k}-tiny.zip") as z:
    L=[i for i in z.infolist() if 8000<i.file_size<4_000_000 and i.filename.lower().endswith(k.lower())]
    d=f"{base}/nap_{k.lower()}"; os.makedirs(d,exist_ok=True)
    s=random.sample(L,min(25,len(L)))
    for i in s: open(os.path.join(d,os.path.basename(i.filename)),'wb').write(z.read(i))
    print(k,len(L),sum(i.file_size for i in s))
