// Run via TEXT_HEAVY=1 scripts/mmproj-borrow-control.sh; one image per eight text prompts.
import fs from 'node:fs';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
const [url,out,ns] = process.argv.slice(2), n=Number(ns);
const base=JSON.parse(fs.readFileSync(`${out}/image-request.json`));
const prompts=['Explain why binary search needs sorted input.', 'Write a short medieval market scene.', 'Estimate the area of a circular garden and show the arithmetic.', 'Compare soil drainage in sand and clay.', 'Translate a greeting into French, Spanish and German.', 'Explain how to read an orchestral score.', 'Explain the difference between HTTP caching and compression.', 'Draft a checklist for proof-reading a scientific abstract.'];
const rows=[];
async function post(cycle,i) {
    const image=i<0;
    const body={...base,cache_prompt:false,max_tokens:image?8:96,messages:image?base.messages:[{role:'user',content:prompts[i]}]};
    const t=performance.now();
    const res=await fetch(url+'/v1/chat/completions',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(body),signal:AbortSignal.timeout(90000)});
    const j=await res.json();assert(res.ok && j.choices[0].finish_reason && j.usage.completion_tokens>0, JSON.stringify(j));
    rows.push({cycle,i,ms:performance.now()-t,n:j.timings.predicted_n,decode:j.timings.predicted_ms,hash:createHash('sha256').update(JSON.stringify(j.choices[0].message)).digest('hex')});
}
const cycles=[];
for(let cycle=0;cycle<6;cycle++) {
    const start=performance.now();
    // First two sweeps warm the cache. Sweep 2 is a text-only warm baseline.
    if(cycle>=3) await post(cycle,-1);
    for(let i=0;i<8;i+=n) await Promise.all(Array.from({length:n},(_,k)=>post(cycle,i+k)));
    cycles.push(performance.now()-start);
    fs.writeFileSync(`${out}/text-heavy.json`,JSON.stringify({cycles,rows})+'\n');
}
const rate=rs=>1000*rs.reduce((s,r)=>s+r.n,0)/rs.reduce((s,r)=>s+r.decode,0);
console.log(JSON.stringify({cycles_ms:cycles,warm_per_stream_tps:rate(rows.filter(r=>r.cycle===2)),after_images_per_stream_tps:rate(rows.filter(r=>r.cycle>=3&&r.i>=0)),image_ms:rows.filter(r=>r.i<0).map(r=>r.ms)}));
