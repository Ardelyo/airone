// THROWAWAY research spike: bit-exact "unwrap" of DEFLATE/JPEG inside PDF/ZIP/OOXML/PNG/GZIP.
use rayon::prelude::*; use sha2::{Digest,Sha256}; use std::io::{Cursor,Read,Write}; use std::time::Instant;
const NC:usize=8; // 0 raw,1 content-stream/text,2 font/binary,3 pixels,4 xml,5 corrections,6 lepton(stored),7 zipbin
fn pv(o:&mut Vec<u8>,mut v:u64){loop{let b=(v&127) as u8;v>>=7;if v==0{o.push(b);return}o.push(b|128)}}
fn gv(d:&[u8],p:&mut usize)->u64{let mut r=0;let mut s=0;loop{let b=d[*p];*p+=1;r|=((b&127) as u64)<<s;if b<128{return r}s+=7}}
struct Node{ // decoded candidate
  start:usize,end:usize,kind:Kind}
enum Kind{Def{cls:usize,plain:Vec<u8>,corr:Vec<u8>,adler:bool,png:Option<Vec<usize>>,kids:Vec<Node>,deflen:usize},Jpg(Vec<u8>)}
fn jpeg_len(d:&[u8])->Option<usize>{let mut p=2;loop{ if p+2>d.len()||d[p]!=0xff{return None} let m=d[p+1];
  if m==0xd9{return Some(p+2)} if p+4>d.len(){return None} if m==0xff{p+=1;continue} if (0xd0..=0xd8).contains(&m)||m==1{p+=2;continue}
  let l=u16::from_be_bytes([d[p+2],d[p+3]]) as usize; if l<2{return None} p+=2+l;
  if m==0xda{ loop{ if p+2>d.len(){return None} if d[p]==0xff&&d[p+1]!=0&&!(0xd0..=0xd7).contains(&d[p+1]){break} p+=1 } } } }
#[derive(Clone)] enum Cand{Zlib(usize),Raw(usize,bool),Png(usize,Vec<(usize,usize)>),Jpg(usize,usize)}
fn find(d:&[u8],pdfish:bool)->Vec<Cand>{ let mut v=vec![];let mut p=0;let n=d.len();
  while p+8<n{ let b=&d[p..];
    if b[0]==b'P'&&b[1]==b'K'&&b[2]==3&&b[3]==4&&p+30<n&&b[8]==8&&b[9]==0{ let nl=u16::from_le_bytes([b[26],b[27]]) as usize;let xl=u16::from_le_bytes([b[28],b[29]]) as usize;
      let s=p+30+nl+xl; if s<n{let nm=&d[p+30..(p+30+nl).min(n)];let x=nm.ends_with(b".xml")||nm.ends_with(b".rels");v.push(Cand::Raw(s,x));
        let cs=u32::from_le_bytes([b[18],b[19],b[20],b[21]]) as usize; p=if cs>0&&cs<n-s{s+cs}else{s}; continue} }
    if b[0]==0x1f&&b[1]==0x8b&&b[2]==8&&(b[3]&0xe6)==0{ let mut s=p+10; if b[3]&8!=0{while s<n&&d[s]!=0{s+=1}s+=1} if b[3]&16!=0{while s<n&&d[s]!=0{s+=1}s+=1} if s<n{v.push(Cand::Raw(s,false));} p+=10;continue}
    if pdfish&&b.starts_with(b"stream"){ let mut s=p+6; if d[s]==13{s+=1} if d[s]==10{s+=1}
      if s+2<n&&(d[s]&15)==8&&(d[s]>>4)<=7&&((d[s] as u32)*256+d[s+1] as u32)%31==0&&d[s+1]&32==0{v.push(Cand::Zlib(s));p=s+2;continue} }
    if b[0]==0xff&&b[1]==0xd8&&b[2]==0xff{ if let Some(l)=jpeg_len(b){ if l>500{v.push(Cand::Jpg(p,p+l));p+=l;continue} } }
    if b[0]==0x89&&b.starts_with(b"\x89PNG\r\n\x1a\n"){ let mut q=p+8;let mut c=vec![];let mut ok=true;
      while q+12<=n{let l=u32::from_be_bytes([d[q],d[q+1],d[q+2],d[q+3]]) as usize; if q+12+l>n{break}
        let t=&d[q+4..q+8]; if t==b"IDAT"{ if crc32fast::hash(&d[q+4..q+8+l]).to_be_bytes()!=d[q+8+l..q+12+l]{ok=false} c.push((q+8,l)) } else if !c.is_empty(){break} q+=12+l}
      if ok&&!c.is_empty(){v.push(Cand::Png(p,c));p=q;continue} }
    p+=1 } v}
fn unwrap(d:&[u8])->Option<(Vec<u8>,Vec<u8>,usize)>{ let cfg=preflate_rs::PreflateConfig{max_chain_length:4096,plain_text_limit:256<<20,verify_compression:true};
  let r=std::panic::catch_unwind(||{let mut s=preflate_rs::PreflateStreamProcessor::new(&cfg);let r=s.decompress(d).ok()?; if !s.is_done(){return None}
    let used=r.compressed_size; Some((s.detach_plain_text().text().to_vec(),r.corrections,used))}); r.ok().flatten()}
fn classify(p:&[u8],pdf:bool,xml:bool)->usize{ if xml||p.starts_with(b"<?xml"){return 4} if !pdf{return 7}
  let h=&p[..p.len().min(4096)]; let t=h.iter().filter(|&&c|c==9||c==10||c==13||(32..127).contains(&c)).count(); if t*100>=h.len()*92{return 1}
  if p.starts_with(b"%!")||p.starts_with(&[0,1,0,0])||p.starts_with(b"true")||p.starts_with(b"OTTO")||(p.len()>4&&p[0]==1&&p[1]==0&&p[2]==4){return 2} 3}
fn worth(p:&[u8],c:&[u8],orig:usize)->bool{ if orig<65536&&c.len()*12<orig&&p.len()*10>orig*13{return true} // small+compressible: solid grouping wins
 zstd::bulk::compress(p,6).unwrap().len()+c.len() < orig+orig/50 }
fn lep(j:&[u8])->Option<Vec<u8>>{ std::panic::catch_unwind(||{let f=lepton_jpeg::EnabledFeatures::compat_lepton_vector_write();
   lepton_jpeg::encode_lepton_verify(j,&f,&lepton_jpeg::DEFAULT_THREAD_POOL).ok().map(|x|x.0)}).ok().flatten()}
fn analyze(d:&[u8],depth:u32)->Vec<Node>{ let pdf=d.len()>1024&&d[..1024].windows(5).any(|w|w==b"%PDF-");
  let c=find(d,pdf); let mut v:Vec<Node>=c.par_iter().filter_map(|c|{ match c{
    Cand::Jpg(s,e)=>{let l=lep(&d[*s..*e])?; if l.len()>=e-s{return None} Some(Node{start:*s,end:*e,kind:Kind::Jpg(l)})}
    Cand::Zlib(s)|Cand::Raw(s,_)=>{ let z=matches!(c,Cand::Zlib(_)); let b=if z{s+2}else{*s}; let (p,cr,u)=unwrap(&d[b..])?; if u<32||!worth(&p,&cr,u){return None}
      let ad=z&&b+u+4<=d.len()&&adler2::adler32_slice(&p).to_be_bytes()==d[b+u..b+u+4]; let cls=classify(&p,pdf,matches!(c,Cand::Raw(_,true)));
      let kids=if depth<3{analyze(&p,depth+1)}else{vec![]};
      Some(Node{start:b,end:b+u+if ad{4}else{0},kind:Kind::Def{cls,plain:p,corr:cr,adler:ad,png:None,kids,deflen:u}})}
    Cand::Png(_,ch)=>{ let mut z=vec![]; for (o,l) in ch{z.extend_from_slice(&d[*o..*o+*l])} if z.len()<6{return None} let (p,cr,u)=unwrap(&z[2..])?; if u+6!=z.len()||!worth(&p,&cr,u){return None}
      if adler2::adler32_slice(&p).to_be_bytes()!=z[2+u..]{return None} let mut g=vec![z[0] as usize,z[1] as usize];g.extend(ch.iter().map(|x|x.1));
      let last=ch.last().unwrap(); Some(Node{start:ch[0].0-8,end:last.0+last.1+4,kind:Kind::Def{cls:3,plain:p,corr:cr,adler:true,png:Some(g),kids:vec![],deflen:u}})}
  }}).collect(); v.sort_by_key(|n|n.start); let mut e=0; v.retain(|n|{if n.start>=e{e=n.end;true}else{false}}); v}
#[derive(Default)] struct St{def:usize,defb:usize,plain:usize,corr:usize,jpg:usize,jpgb:usize,lep:usize}
fn emit(d:&[u8],ns:&[Node],cls:usize,ops:&mut Vec<u8>,s:&mut [Vec<u8>],st:&mut St){ pv(ops,ns.len() as u64); let mut p=0;
  for n in ns{ pv(ops,(n.start-p) as u64); s[cls].extend_from_slice(&d[p..n.start]);
    match &n.kind{ Kind::Jpg(l)=>{ops.push(1);pv(ops,l.len() as u64);s[6].extend_from_slice(l);st.jpg+=1;st.jpgb+=n.end-n.start;st.lep+=l.len()}
      Kind::Def{cls:c,plain,corr,adler,png,kids,deflen}=>{ops.push(2|((*adler as u8)<<2)|((png.is_some() as u8)<<3)|((*c as u8)<<4)); pv(ops,corr.len() as u64); s[5].extend_from_slice(corr);
        if let Some(g)=png{pv(ops,g.len() as u64);for x in g{pv(ops,*x as u64)}} st.def+=1;st.defb+=deflen;st.plain+=plain.len();st.corr+=corr.len(); emit(plain,kids,*c,ops,s,st)} } p=n.end }
  pv(ops,(d.len()-p) as u64); s[cls].extend_from_slice(&d[p..]); }
fn comp(b:&[u8],l:i32)->Vec<u8>{ if l==100{let mut e=liblzma::read::XzEncoder::new(b,9);let mut o=vec![];e.read_to_end(&mut o).unwrap();o}else{
  let mut c=zstd::bulk::Compressor::new(l).unwrap(); if l>=9{c.set_parameter(zstd::zstd_safe::CParameter::WindowLog(27)).unwrap();c.set_parameter(zstd::zstd_safe::CParameter::EnableLongDistanceMatching(true)).unwrap();} c.compress(b).unwrap()}}
fn pack(d:&[u8],l:i32)->(Vec<u8>,St){ let ns=analyze(d,0); let mut ops=vec![];let mut s=vec![vec![];NC];let mut st=St::default(); emit(d,&ns,0,&mut ops,&mut s,&mut st); s.push(ops);
  let z:Vec<(u8,Vec<u8>)>=s.par_iter().map(|b|{let c=comp(b,l); if c.len()<b.len(){(if l==100{2}else{1},c)}else{(0,b.clone())}}).collect();
  let mut o=b"AIRX".to_vec(); o.extend_from_slice(&Sha256::digest(d)[..]); for (i,(m,c)) in z.iter().enumerate(){o.push(*m);pv(&mut o,s[i].len() as u64);pv(&mut o,c.len() as u64)} for (_,c) in &z{o.extend_from_slice(c)}
  if o.len()>=d.len()+5{let mut r=b"AIR0".to_vec();r.extend_from_slice(d);return (r,st)} (o,st)}
fn streams(a:&[u8])->Vec<Vec<u8>>{let mut p=36;let mut t=vec![];for _ in 0..=NC{let m=a[p];p+=1;let u=gv(a,&mut p) as usize;let c=gv(a,&mut p) as usize;t.push((m,u,c))}
  let mut j=vec![];for (m,u,c) in t{j.push((m,u,&a[p..p+c]));p+=c}
  j.par_iter().map(|(m,u,b)|match m{0=>b.to_vec(),1=>{let mut d=zstd::bulk::Decompressor::new().unwrap();d.set_parameter(zstd::zstd_safe::DParameter::WindowLogMax(27)).unwrap();d.decompress(b,*u).unwrap()},_=>{let mut o=vec![];liblzma::read::XzDecoder::new(*b).read_to_end(&mut o).unwrap();o}}).collect()}
enum Pt<'a>{Raw(&'a[u8]),Jpg(&'a[u8]),Def(Vec<Pt<'a>>,&'a[u8],bool,Option<Vec<u64>>)}
fn plan<'a>(ops:&[u8],p:&mut usize,cls:usize,s:&'a[Vec<u8>],q:&mut [usize])->Vec<Pt<'a>>{ let n=gv(ops,p);let mut v=vec![]; let mut tk=|c:usize,l:usize,q:&mut [usize]|{let r=&s[c][q[c]..q[c]+l];q[c]+=l;r};
  for _ in 0..n{let g=gv(ops,p) as usize; v.push(Pt::Raw(tk(cls,g,q))); let t=ops[*p];*p+=1; let l=gv(ops,p) as usize;
    if t&3==1{v.push(Pt::Jpg(tk(6,l,q)))}else{let c=tk(5,l,q);let png=if t&8!=0{let k=gv(ops,p);Some((0..k).map(|_|gv(ops,p)).collect())}else{None}; let kids=plan(ops,p,(t>>4) as usize,s,q); v.push(Pt::Def(kids,c,t&4!=0,png))}}
  let g=gv(ops,p) as usize; v.push(Pt::Raw(tk(cls,g,q))); v}
fn build(v:&[Pt])->Vec<u8>{ let parts:Vec<Vec<u8>>=v.par_iter().map(|x|match x{Pt::Raw(r)=>r.to_vec(),
   Pt::Jpg(l)=>{let mut o=vec![];lepton_jpeg::decode_lepton(&mut Cursor::new(l),&mut o,&lepton_jpeg::EnabledFeatures::compat_lepton_vector_read(),&lepton_jpeg::DEFAULT_THREAD_POOL).unwrap();o}
   Pt::Def(k,c,ad,png)=>{let pl=build(k);let mut r=preflate_rs::recreate_whole_deflate_stream(&pl,c).unwrap(); if *ad{r.extend_from_slice(&adler2::adler32_slice(&pl).to_be_bytes())}
     if let Some(g)=png{let mut z=vec![g[0] as u8,g[1] as u8];z.extend_from_slice(&r);let mut o=vec![];let mut p=0;for l in &g[2..]{let l=*l as usize;o.extend_from_slice(&(l as u32).to_be_bytes());let k=o.len();o.extend_from_slice(b"IDAT");o.extend_from_slice(&z[p..p+l]);let c=crc32fast::hash(&o[k..]);o.extend_from_slice(&c.to_be_bytes());p+=l} o}else{r}}
  }).collect(); parts.concat()}
fn unpack(a:&[u8])->Vec<u8>{ if &a[..4]==b"AIR0"{return a[4..].to_vec()} let s=streams(a);let mut q=vec![0;NC];let mut p=0;let pl=plan(&s[NC],&mut p,0,&s,&mut q);let o=build(&pl);assert_eq!(&Sha256::digest(&o)[..],&a[4..36],"sha mismatch");o}
fn best<T>(n:usize,mut f:impl FnMut()->T)->(f64,T){let mut b=f64::MAX;let mut r=None;for _ in 0..n{let t=Instant::now();r=Some(f());b=b.min(t.elapsed().as_secs_f64())}(b,r.unwrap())}
fn main(){ std::panic::set_hook(Box::new(|_|{})); let a:Vec<String>=std::env::args().collect();
  match a[1].as_str(){
   "bench"=>{ let l:i32=a[2].parse().unwrap(); for f in &a[3..]{let d=std::fs::read(f).unwrap(); let (tp,(o,st))=best(1,||pack(&d,l)); let (te,r)=best(3,||std::panic::catch_unwind(||unpack(&o)).unwrap_or_default());
      let tv=if &o[..4]==b"AIRX"{best(3,||streams(&o).len()).0}else{0.0};
      // what an ordinary reader pays today: inflate each stream once, single pass, same thread pool
      let pdf=d[..d.len().min(1024)].windows(5).any(|w|w==b"%PDF-"); let cs=find(&d,pdf);
      let (ti,_)=best(3,||cs.par_iter().map(|c|{let s=match c{Cand::Zlib(s)=>s+2,Cand::Raw(s,_)=>*s,_=>return 0};let mut o=vec![];let _=flate2::read::DeflateDecoder::new(&d[s..]).read_to_end(&mut o);o.len()}).sum::<usize>());
      println!("{{\"f\":{:?},\"n\":{},\"airx\":{},\"ok\":{},\"pack\":{:.5},\"exact\":{:.5},\"view\":{:.5},\"inflate\":{:.5},\"cand\":{},\"def\":{},\"defb\":{},\"plain\":{},\"corr\":{},\"jpg\":{},\"jpgb\":{},\"lep\":{}}}",f,d.len(),o.len(),r==d,tp,te,tv,ti,cs.len(),st.def,st.defb,st.plain,st.corr,st.jpg,st.jpgb,st.lep);} }
   "dump"=>{ let d=std::fs::read(&a[2]).unwrap(); let ns=analyze(&d,0);let mut ops=vec![];let mut s=vec![vec![];NC];let mut st=St::default();emit(&d,&ns,0,&mut ops,&mut s,&mut st);s.push(ops); let mut f=std::fs::File::create(&a[3]).unwrap();for x in s{f.write_all(&x).unwrap()} }
   "pack"=>{let d=std::fs::read(&a[3]).unwrap();std::fs::write(&a[4],pack(&d,a[2].parse().unwrap()).0).unwrap()}
   "unpack"=>{let d=std::fs::read(&a[2]).unwrap();std::fs::write(&a[3],unpack(&d)).unwrap()}
   _=>{} } }
