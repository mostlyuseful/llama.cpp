// Driven by MIXED_LOAD=1 bash scripts/mmproj-borrow-control.sh; uses only Node built-ins.
import fs from 'node:fs';
import { execFileSync, spawn } from 'node:child_process';
import { createHash } from 'node:crypto';
import assert from 'node:assert/strict';
import { createInterface } from 'node:readline';

const [url, out, pid, slots, mode] = process.argv.slice(2);
assert(['1', '2'].includes(slots) && ['borrow', 'resident', 'control'].includes(mode));
const endpoint = `${url}/v1/chat/completions`;
const base = JSON.parse(fs.readFileSync(`${out}/image-request.json`));
const original = base.messages[0].content[1];
const high = {type:'image_url', image_url:{url:`data:image/jpeg;base64,${fs.readFileSync(`${out}/high.jpg`).toString('base64')}`}};
const shapes = {original:[original], high:[high], multi:[original, high]};
const clock = () => performance.now();
const digest = value => createHash('sha256').update(value).digest('hex');
const rows = [];
const samples = [];
const rss = () => Number(/^VmRSS:\s+(\d+)/m.exec(fs.readFileSync(`/proc/${pid}/status`, 'utf8'))[1]) / 1024;
const idleVram = () => Number(execFileSync('nvidia-smi', ['--query-gpu=memory.used','--format=csv,noheader,nounits'], {timeout:3000, encoding:'utf8'}).trim());
const monitor = spawn('nvidia-smi', ['--query-gpu=memory.used','--format=csv,noheader,nounits','-lms','200'], {stdio:['ignore','pipe','inherit']});
const input = createInterface({input:monitor.stdout});
input.on('line', line => {
    if (/^\d+$/.test(line.trim())) {
        const sample = {ms:clock(), vram_mib:Number(line), rss_mib:rss()};
        samples.push(sample);
        fs.appendFileSync(`${out}/mixed-memory.jsonl`, JSON.stringify(sample)+'\n');
    }
});
const logStart = fs.statSync(`${out}/server.log`).size;
async function post(content, options) {
    const response = await fetch(endpoint, {method:'POST', headers:{'content-type':'application/json'},
        body: JSON.stringify({...base, cache_prompt:false, messages:[{role:'user', content}], ...options}), signal:AbortSignal.timeout(90000)});
    if (!response.ok) throw Error(`${response.status}: ${await response.text()}`);
    return response;
}
async function textStream(onFirst) {
    const start = clock(), times = [];
    const res = await post('Explain long division in detail.', {max_tokens:96, stream:true, stream_options:{include_usage:true}});
    let buffer='', output='', usage, done=false, finish;
    const decoder = new TextDecoder();
    for await (const chunk of res.body) {
        buffer += decoder.decode(chunk, {stream:true});
        let nl;
        while ((nl=buffer.indexOf('\n')) >= 0) {
            const line=buffer.slice(0,nl).trimEnd(); buffer=buffer.slice(nl+1);
            if (!line.startsWith('data:')) continue;
            const data=line.slice(5).trim();
            if (data==='[DONE]') { done=true; continue; }
            const event=JSON.parse(data), choice=event.choices?.[0];
            if (event.usage) usage=event.usage;
            if (choice?.finish_reason) finish=choice.finish_reason;
            const delta=choice?.delta?.reasoning_content || choice?.delta?.content;
            if (delta) {
                times.push(clock()); output+=delta;
                if (times.length===1) onFirst();
            }
        }
    }
    assert(done && finish && usage?.completion_tokens>0 && times.length>1, 'incomplete SSE stream');
    return {tokens:usage.completion_tokens, chunks:times.length, ttft:times[0]-start, ms:clock()-start,
        hash:digest(output), gaps:times.slice(1).map((t,i)=>t-times[i])};
}
function percentile(values, p) {
    const sorted=values.toSorted ? values.toSorted((a,b)=>a-b) : [...values].sort((a,b)=>a-b);
    return sorted[Math.ceil(sorted.length*p)-1];
}
try {
    const t0 = clock();
    // Cycle zero warms up every shape. Repeat the identical ordering for comparable allocator snapshots.
    for (let cycle=0; cycle<6; cycle++) {
        for (const [shape, images] of Object.entries(shapes)) {
            let first;
            const ready=new Promise(r=>{first=r;});
            const stream=textStream(first);
            // Fail rather than wait forever if the text request fails before its first chunk.
            await Promise.race([ready, stream.then(()=>{throw Error('empty stream');})]);
            const start=clock();
            const image=(async()=>{
                const result=await (await post([{type:'text',text:'Describe the image(s).'},...images],{max_tokens:8})).json();
                assert(result.usage?.completion_tokens===8 && result.choices[0].finish_reason, JSON.stringify(result));
                const msg=result.choices[0].message;
                return {ms:clock()-start, prompt:result.usage.prompt_tokens, tokens:result.usage.completion_tokens,
                    hash:digest(JSON.stringify([msg.reasoning_content || '',msg.content || '']))};
            })();
            const [text, vision]=await Promise.all([stream,image]);
            const row={cycle,shape,text,vision,idle_vram:idleVram(),idle_rss:rss()};
            rows.push(row); fs.appendFileSync(`${out}/mixed-pairs.jsonl`,JSON.stringify(row)+'\n');
        }
    }
    const measured=rows.filter(r=>r.cycle>0), gaps=measured.flatMap(r=>r.text.gaps);
    const log=fs.readFileSync(`${out}/server.log`).subarray(logStart).toString();
    const changes=[...log.matchAll(/bank capacity (\d+) -> (\d+) bytes/g)], restores=[...log.matchAll(/restored (\d+) bytes of bank capacity/g)];
    assert.equal(changes.length,restores.length);
    assert(changes.every((c,i)=>c[1]===restores[i][1] && +c[2]<+c[1]));
    if (mode==='borrow') assert(changes.length>0 && (log.match(/graph_allocated=/g)||[]).length>=rows.length);
    assert(samples.length>0);
    const summary={mode, slots:+slots, pairs:rows.length, measured_pairs:measured.length, elapsed_s:(clock()-t0)/1000,
        shrinks:changes.length,restores:restores.length, max_sampled_vram:Math.max(...samples.map(s=>s.vram_mib)),
        max_sampled_rss:Math.max(...samples.map(s=>s.rss_mib)), cycle_end_vram:rows.filter(r=>r.shape==='multi').map(r=>r.idle_vram),
        cycle_end_rss:rows.filter(r=>r.shape==='multi').map(r=>r.idle_rss), chunks:gaps.length,
        gap_p50_p95_p99_max_ms:[.5,.95,.99,1].map(p=>percentile(gaps,p)),
        median_stream_max_gap_ms:percentile(measured.map(r=>Math.max(...r.text.gaps)),.5),
        by_shape:Object.fromEntries(Object.keys(shapes).map(s=>{
            const rs=measured.filter(r=>r.shape===s);
            return [s,{prompt_tokens:rs[0].vision.prompt, median_image_e2e_ms:percentile(rs.map(r=>r.vision.ms),.5),
                image_hashes:[...new Set(rs.map(r=>r.vision.hash))],text_hashes:[...new Set(rs.map(r=>r.text.hash))]}];
        }))};
    fs.writeFileSync(`${out}/mixed-summary.json`,JSON.stringify(summary,null,2)+'\n');
    console.log(JSON.stringify(summary));
} finally { monitor.kill(); input.close(); }
