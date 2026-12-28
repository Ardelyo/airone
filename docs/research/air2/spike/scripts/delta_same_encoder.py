# Office edit where BOTH versions come from the same encoder (re-save in the same app), and every patch is applied back.
import sys,zipfile,subprocess,tempfile,os,json,io,zstandard as z
X=sys.argv[1]
def rez(src,edit):
    zi=zipfile.ZipFile(src);b=io.BytesIO();zo=zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED)
    for i in zi.infolist():
        d=zi.read(i)
        if edit and i.filename in('word/document.xml','ppt/slides/slide1.xml'):
            t=b'</w:t>' if b'</w:t>' in d else b'</a:t>';k=d.find(t);d=d[:k]+b' (revisi 28 Desember)'+d[k:]
        zo.writestr(zipfile.ZipInfo(i.filename,(2026,12,28,1,2,4)),d,zipfile.ZIP_DEFLATED)
    zo.close();return b.getvalue()
def dump(b):
    f=tempfile.mktemp();t=tempfile.mktemp();open(f,'wb').write(b);subprocess.run([X,'dump',f,t],check=True);d=open(t,'rb').read();os.unlink(f);os.unlink(t);return d
def patch(a,b):
    p=z.ZstdCompressionParameters.from_level(19,window_log=27,enable_ldm=True);D=z.ZstdCompressionDict(a,dict_type=z.DICT_TYPE_RAWCONTENT)
    c=z.ZstdCompressor(compression_params=p,dict_data=D).compress(b)
    assert z.ZstdDecompressor(dict_data=D,max_window_size=1<<27).decompress(c,max_output_size=len(b))==b
    return len(c)
for f in sys.argv[2:]:
    a,b=rez(f,0),rez(f,1);print(json.dumps({'f':os.path.basename(f),'n':len(b),'raw_patch':patch(a,b),'unw_patch':patch(dump(a),dump(b)),'patch_applied_ok':True}),flush=True)
