// Run from D:/Research with node analysis/coverage_reanalysis.cjs
const fs=require('fs'),root='results/icml_v2/',sum=a=>a.reduce((x,y)=>x+y,0),mean=a=>sum(a)/a.length,fmt=n=>+n.toFixed(3)
let cache={}
function read(p,ds='gsm8k'){
 if(!cache[p])cache[p]=fs.readFileSync(root+p+'.jsonl','utf8').trim().split('\n').map(l=>{let {ds,id,question,answer,correct,finish,n_tokens}=JSON.parse(l);return {ds,id,question,answer,correct,finish,n_tokens}})
 let rows=cache[p].filter(x=>x.ds==ds).sort((a,b)=>String(a.id).localeCompare(String(b.id)))
 if(rows.length!=(ds=='gsm8k'?1319:238)||new Set(rows.map(x=>x.id)).size!=rows.length)throw Error(p)
 return rows
}
function match(a,b){if(a.some((x,i)=>x.id!==b[i].id||String(x.answer)!==String(b[i].answer)||x.question&&b[i].question&&x.question!==b[i].question))throw Error('mismatch '+a[0].id+' '+b[0].id)}
let base=read('../baselines/results/qwen3-0.6b')
function arm(c,s,ds){return read((parseInt(c)>50?'E21_upper_coverage/e21_s0':s?'E20_coverage_replication/e20_s'+s:'E15B_E17_coverage/c006_s0')+'/students/c006_cov_'+c+'pct_s'+s,ds)}
function report(b,a,label){
 match(b,a)
 let r=0,g=0
 a.forEach((x,i)=>{if(x.correct&&!b[i].correct)r++;if(!x.correct&&b[i].correct)g++})
 console.log(label,a.filter(x=>x.correct).length,r,g,a.filter(x=>x.finish=='length').length,fmt(mean(a.map(x=>x.n_tokens))))
}
console.log('arm correct repairs regressions length meanTokens')
for(let s of [0,1,2])for(let c of s?[0,'12_5',25,50]:[0,'12_5',25,50,75,'87_5',100])report(base,arm(c,s),s+'_'+c)
for(let a of ['aligned_teacher','aligned_parent','middle_nll_rank','random_posmatched'])report(base,read('E22_selection_vs_target/e22_s0/students/e22_'+a+'_s0'),a)
let seed=97231,rand=()=>((seed=Math.imul(1664525,seed)+1013904223>>>0)/4294967296)
function ci(v){
 let a=Array.from({length:5000},()=>{let t=0;for(let i=0;i<v.length;i++)t+=v[Math.floor(rand()*v.length)];return t/v.length*100}).sort((a,b)=>a-b)
 return [100*mean(v),a[125],a[4874]].map(fmt)
}
for(let ds of ['gsm8k','math500_l1-3'])for(let [lo,hi] of [[0,25],[0,50],[25,50]]){
 let a=[0,1,2].map(s=>arm(lo,s,ds)),b=[0,1,2].map(s=>arm(hi,s,ds))
 for(let x of [...a,...b])match(a[0],x)
 let d=a[0].map((_,i)=>a.map((m,s)=>+b[s][i].correct-m[i].correct))
 console.log(ds,lo,hi,'pp CI',ci(d.map(mean)),'ever win/loss/both, unanimous win/loss', [v=>v.includes(1),v=>v.includes(-1),v=>v.includes(1)&&v.includes(-1),v=>sum(v)==3,v=>sum(v)==-3].map(f=>d.filter(f).length))
 if(ds!='gsm8k')continue
 for(let k of [true,false]){
 let t=d.filter((_,i)=>!!base[i].correct==k)
 console.log(k,t.length,ci(t.map(mean)), 'net', [0,1,2].map(s=>sum(t.map(v=>v[s]))))
 }
 for(let group of [a,b])console.log('correct in 0..3 seeds', [0,1,2,3].map(k=>base.filter((_,i)=>group.filter(x=>x[i].correct).length==k).length))
}
for(let m of ['q17b','llama32']){
 let p='E25_generalization/e25_'+m+'_s0/students/',b=read(m=='q17b'?'../baselines/results/qwen3-1.7b':p+'llama32_1b_base')
 for(let c of [0,50])report(b,read(p+'e25_'+m+'_cov_'+c+'pct_s0'),m+c)
}

for(let [lo,hi] of [[0,25],[0,50],[25,50],[75,100],[50,100]]){
 let pairs=(hi>50?[0]:[0,1,2]).map(s=>[arm(lo,s),arm(hi,s)])
 let d=base.map((_,i)=>pairs.map(([a,b])=>+b[i].correct-a[i].correct))
 let f=base.map((_,i)=>pairs.map(([a,b])=>a[i].finish=='stop'&&b[i].finish=='stop'?+b[i].correct-a[i].correct:0))
 console.log(lo,hi,'net, both stop net and pp CI',sum(d.flat()),sum(f.flat()),ci(f.map(mean)))
 if(hi>50)continue
 let v=d.map(mean)
 let A=v.filter((_,i)=>base[i].correct),B=v.filter((_,i)=>!base[i].correct)
 let res=Array.from({length:5000},()=>mean(A.map(()=>A[Math.floor(rand()*A.length)]))-mean(B.map(()=>B[Math.floor(rand()*B.length)]))).sort((a,b)=>a-b)
 console.log('retention minus repair rate pp',[mean(A)-mean(B),res[125],res[4874]].map(x=>fmt(100*x)))
 for(let s of [0,1,2])console.log('held seed',s,'other seeds agree win/loss, test net',[1,-1].map(k=>{let z=d.filter(t=>sum(t)-t[s]==2*k);return [z.length,sum(z.map(t=>t[s]))]}))
}
for(let [key,armStats] of Object.entries(JSON.parse(fs.readFileSync(root+'E24_gradient_conflict/e24_s0/e24_verified_stats.json'))))
 if(armStats.trajectory)console.log(key,'step, -dot with frozen parent, -dot/corr norm squared',armStats.trajectory.map(x=>[x.step,fmt(-x.cos_corr_pres_cp*x.norm_corr*x.norm_pres_cp),fmt(-x.cos_corr_pres_cp*x.norm_pres_cp/x.norm_corr)]))

// Read selected arrays from local numpy zip archives (uncompressed or deflate).
for(let dir of ['results/scoring/rollouts/','kaggle/e4b_ds/pkg/q17b_']){
console.log(dir)
function npz(name,key){
 let b=fs.readFileSync(dir+name+'_lp.npz')
 let pos=b.readUInt32LE(b.lastIndexOf(Buffer.from('504b0506','hex'))+16)
 while(b.readUInt32LE(pos)==0x02014b50){
 let n=b.readUInt16LE(pos+28),x=b.readUInt16LE(pos+30),c=b.readUInt16LE(pos+32)
 if(b.toString('ascii',pos+46,pos+46+n)==key+'.npy'){
 let p=b.readUInt32LE(pos+42),start=p+30+b.readUInt16LE(p+26)+b.readUInt16LE(p+28)
 let raw=b.subarray(start,start+b.readUInt32LE(pos+20))
 if(b.readUInt16LE(pos+10)==8)raw=require('zlib').inflateRawSync(raw)
 let h=10+raw.readUInt16LE(8),desc=raw.toString('ascii',10,h)
 if(desc.includes('<i8'))return i=>Number(raw.readBigInt64LE(h+i*8))
 if(desc.includes('<f2')){let view=new DataView(raw.buffer,raw.byteOffset);return i=>view.getFloat16(h+i*2,true)}
 throw Error(desc)
 }
 pos+=46+n+x+c
 }throw Error(key)
}
let off=npz('student','offsets'),lp=npz('teacher','tok_lp')
let unique=new Set(),ids=new Map(),lost=Array(7).fill(0),alignedOnly=Array(7).fill(0);let masks=[0,8,16,32,48,56,64].map(()=>[])
fs.readFileSync(dir+'student.jsonl','utf8').trim().split('\n').forEach((l,i)=>{
 let r=JSON.parse(l);if((r.split??'A')!='A'||r.correct)return
 let p=off(i),end=off(i+1)
 while(p<end&&lp(p)>=Math.log(.1))p++
 if(p+256>end)return
 let pos=Array.from({length:256},(_,j)=>j),ord=pos.filter(j=>lp(p+j)>=Math.log(.5)),rank=[...pos].sort((a,b)=>lp(p+a)-lp(p+b))
 unique.add(r.id);ids.set(r.id,r.question);let prev
 ;[0,8,16,32,48,56,64].forEach((k,t)=>{
 let set=new Set()
 for(let u=0;u<k;u++)set.add(ord[Math.round(u*(ord.length-1)/(k-1))])
 for(let j of rank){if(set.size==64)break;set.add(j)}
 if(!t)prev=set
 let a=pos.filter(j=>set.has(j)),gaps=[-1,...a,256].slice(1).map((j,h)=>j-(a[h-1]??-1)-1)
 lost[t]+=[...prev].filter(j=>!set.has(j)&&lp(p+j)<Math.log(.1)).length
 alignedOnly[t]+=+[...prev].every(j=>set.has(j)||ord.includes(j))
 masks[t].push([a.filter(j=>ord.includes(j)).length/64,a.filter(j=>lp(p+j)<Math.log(.1)).length,a.filter(j=>!prev.has(j)).length,Math.max(...gaps),+rank.slice(0,16).every(j=>set.has(j)),+a.includes(0),a.filter(j=>!set.has(j-1)).length,a.filter(j=>lp(p+j)>=Math.log(.1)&&lp(p+j)<Math.log(.5)).length, +a.some(j=>lp(p+j)>=Math.log(.1)&&lp(p+j)<Math.log(.5))])
 })
})
console.log('N,aligned share,strong count,swapped vs zero,max gap,top16 intact,p0 selected,runs,moderate count,any moderate')
for(let m of masks)console.log(m.length,m[0].map((_,i)=>fmt(mean(m.map(x=>x[i])))).join(' '))

if(dir.startsWith('results'))globalThis.small=ids
else console.log('shared question IDs and text',[...ids].filter(([k,v])=>small.has(k)&&small.get(k)==v).length)
console.log('unique',unique.size,'strong labels removed vs 0',lost,'only aligned removed',alignedOnly)
}
let large=[0,50].map(c=>read('E25_generalization/e25_q17b_s0/students/e25_q17b_cov_'+c+'pct_s0'))
for(let m of large)match(base,m)
let armCached=[arm(0,0),arm(50,0)];let delta=base.map((_,i)=>large[1][i].correct-large[0][i].correct-(armCached[1][i].correct-armCached[0][i].correct))
console.log('q17 minus q06 seed0 pp interaction',ci(delta))
