# Flip one bit in a packed file 200 times; a wrong output with exit code 0 is a silent failure. usage: bitflip.py AIRX FILE
import subprocess,random,os,sys,tempfile
X,f=sys.argv[1:3];t=tempfile.mkdtemp();c,e,out=(os.path.join(t,n) for n in('c','e','o'))
subprocess.run([X,'pack','3',f,c],check=True);d=open(c,'rb').read();o=open(f,'rb').read();random.seed(1);sil=0
for i in range(200):
    b=bytearray(d);b[random.randrange(len(b))]^=1<<random.randrange(8);open(e,'wb').write(b)
    if os.path.exists(out):os.unlink(out)
    r=subprocess.run([X,'unpack',e,out],capture_output=True);sil+=r.returncode==0 and open(out,'rb').read()!=o
print(d[:4],'silent wrong outputs:',sil,'/ 200')
