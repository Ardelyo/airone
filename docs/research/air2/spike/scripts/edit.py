import zipfile,sys,re
src,dst=sys.argv[1:3]
zi=zipfile.ZipFile(src);zo=zipfile.ZipFile(dst,'w',zipfile.ZIP_DEFLATED)
for i in zi.infolist():
    d=zi.read(i)
    if i.filename in('word/document.xml','ppt/slides/slide1.xml'):
        k=d.find(b'</w:t>') if b'</w:t>' in d else d.find(b'</a:t>'); d=d[:k]+b' (revisi 28 Desember)'+d[k:]
    zo.writestr(zipfile.ZipInfo(i.filename,(2026,12,28,1,2,4)),d,zipfile.ZIP_DEFLATED)
