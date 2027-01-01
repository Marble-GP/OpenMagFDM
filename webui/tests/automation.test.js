'use strict';
const test=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs/promises');
const path=require('node:path');
const os=require('node:os');
const {EventEmitter}=require('node:events');
const {Client,StreamableHTTPClientTransport}=require('@modelcontextprotocol/client');
const {StdioClientTransport}=require('@modelcontextprotocol/client/stdio');
const {Workspace,noLinks}=require('../automation/workspace');
const {AutomationRuntime}=require('../automation/runtime');
const {execute}=require('../automation/tools');
const {localRequest}=require('../automation/access');
const {Jimp}=require('jimp');
async function fixture(t) {
    const temp=await fs.mkdtemp(path.join(await fs.realpath(os.tmpdir()),'omfdm-mcp-'));
    const base=path.join(temp,'workspace'),directory=path.join(temp,'private');
    await fs.mkdir(base);let starts=0;
    const backend={jobs:new Map(),concurrency:()=>({total:2,perWorkspace:1}),isChildRunning:p=>p.running,terminateChildProcess:async p=>{p.running=false;},mergeLibraryIntoConfig:(a)=>a,
        async submitAnalysisJob(input,options){
            starts++;const process=new EventEmitter();process.running=true;
            const job={jobId:options.jobId,userId:input.userId,status:'running',process,progress:0,log:[],...options.prepared};
            backend.jobs.set(job.jobId,job);return {jobId:job.jobId};
        }};
    const runtime=new AutomationRuntime(base,backend,{directory});await runtime.init();assert.equal(runtime.ready,true,runtime.error);
    await runtime.access.change(s=>{s.enabled=true;});
    const a=await runtime.access.create({name:'Agent A',user:'user_a',permissions:['read','edit','images','replace','delete','run','cancel']});
    const b=await runtime.access.create({name:'Agent B',user:'user_b',permissions:['read']});
    const actor=runtime.access.actor(a.id),other=runtime.access.actor(b.id);
    const wa=new Workspace(base,actor.user,{guard:actor.guard,busy:id=>runtime.jobs.busy(actor.user,id)}),wb=new Workspace(base,other.user);
    await wa.init();await wb.init();
    t.after(async()=>{await runtime.close();await noLinks(temp);assert.ok(path.basename(temp).startsWith('omfdm-mcp-'));await fs.rm(temp,{recursive:true,force:true,maxRetries:10,retryDelay:100});});
    return {temp,base,runtime,actor,other,wa,wb,a,b,backend,starts:()=>starts};
}
test('Windows security utilities always use System32, never Git Bash PATH',()=>{
    const {windowsSystemCommand}=require('../automation/access');
    assert.equal(windowsSystemCommand('whoami.exe','C:\\Windows'),'C:\\Windows\\System32\\whoami.exe');
    assert.equal(windowsSystemCommand('icacls.exe','D:/Windows'),'D:\\Windows\\System32\\icacls.exe');
    assert.equal(windowsSystemCommand('WindowsPowerShell\\v1.0\\powershell.exe','C:\\Windows'),'C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe');
    for(const root of ['', 'relative', '\\\\server\\Windows'])assert.throws(()=>windowsSystemCommand('whoami.exe',root),{code:'PRIVATE_STORAGE'});
    assert.throws(()=>windowsSystemCommand('../whoami.exe','C:\\Windows'),{code:'PRIVATE_STORAGE'});
});

test('trusted browsers persist with hashed tokens, expire, and can be forgotten without revoking agents',async t=>{
    const f=await fixture(t);
    const {Access,hash}=require('../automation/access');
    const a=f.runtime.access;
    const temporary=a.pair(a.pairingCode);
    const remembered=a.pair(a.pairingCode,true);
    await a.saveBrowsers();await a.flush();
    const raw=await fs.readFile(a.filename,'utf8');
    assert.ok(!raw.includes(remembered.token));
    const restored=new Access(f.base,{directory:a.directory});await restored.init();
    const request=token=>({socket:{remoteAddress:'127.0.0.1'},headers:{host:'localhost:3000',cookie:`omfdm_admin=${token}`,'x-omfdm-csrf':remembered.csrf}});
    assert.throws(()=>restored.admin(request(temporary.token)),{code:'ADMIN_REQUIRED'});
    assert.equal(restored.admin(request(remembered.token),true).remember,true);
    assert.throws(()=>restored.admin({...request(remembered.token),headers:{...request(remembered.token).headers,'x-omfdm-csrf':'wrong'}},true),{code:'CSRF'});
    assert.equal(restored.state.enabled,true);
    await restored.forgetBrowser(request(remembered.token));
    assert.throws(()=>restored.admin(request(remembered.token)),{code:'ADMIN_REQUIRED'});
    assert.equal(restored.state.connections.find(c=>c.id===f.a.id).revoked,false);
    const expired=restored.pair(restored.pairingCode,true);
    restored.sessions.get(hash(expired.token)).expires=Date.now()-1;
    assert.throws(()=>restored.admin(request(expired.token)),{code:'ADMIN_REQUIRED'});
    await restored.saveBrowsers();await restored.flush();
    assert.equal(restored.state.trustedBrowsers.length,0);
});

test('management cookies, solver settings and logout require paired CSRF-protected access',async t=>{
    const f=await fixture(t),express=require('express'),app=express();app.use(express.json());f.runtime.install(app);
    const server=await new Promise(resolve=>{const s=app.listen(0,'127.0.0.1',()=>resolve(s));});
    t.after(()=>new Promise(resolve=>server.close(resolve)));
    const url=`http://127.0.0.1:${server.address().port}`;
    const pair=await fetch(url+'/api/mcp/pair',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({code:f.runtime.access.pairingCode,remember:true})});
    const cookie=pair.headers.get('set-cookie');
    assert.match(cookie,/HttpOnly/);assert.match(cookie,/SameSite=Strict/);assert.match(cookie,/Max-Age=2592000/);
    const {csrf}=await pair.json();const headers={'Content-Type':'application/json',Cookie:cookie.split(';')[0],'X-Omfdm-Csrf':csrf};
    assert.equal((await fetch(url+'/api/mcp/solver',{method:'PUT',headers:{...headers,'X-Omfdm-Csrf':'wrong'},body:JSON.stringify({path:process.execPath})})).status,403);
    const saved=await fetch(url+'/api/mcp/solver',{method:'PUT',headers,body:JSON.stringify({path:process.execPath})});
    assert.equal(saved.status,200);assert.equal((await saved.json()).restartRequired,true);
    assert.equal(f.runtime.access.state.solverPath,process.execPath);
    assert.equal((await fetch(url+'/api/mcp/forget-browser',{method:'POST',headers,body:'{}'})).status,200);
    assert.equal((await fetch(url+'/api/mcp/status',{headers})).status,401);
});

test('MCP listener and saved solver setting restore on runtime restart',async t=>{
    const f=await fixture(t);
    f.runtime.access.state.port=0;await f.runtime.reconfigure();
    const port=f.runtime.listener.address().port;
    await f.runtime.access.change(s=>{s.port=port;s.solverPath=process.execPath;});
    await f.runtime.close();
    let configured;
    const restored=new AutomationRuntime(f.base,{...f.backend,configureSolver:p=>{configured=p;}},{directory:f.runtime.access.directory});
    try {await restored.init();assert.equal(restored.status().listening,true);assert.equal(configured,process.execPath);assert.equal(restored.access.state.connections.length,2);}
    finally {await restored.close();}
});

test('workspace IDs reject traversal, absolute paths, aliases, device names and links',async t=>{
    const f=await fixture(t);
    for(const id of ['../user_b/x','configs/../user_b/x','configs/C:/x','configs/\\server\\x','configs/a:secret','configs/%2e%2e/x','configs/NUL.txt','configs/a.','configs/.hidden','configs//x'])await assert.rejects(f.wa.resolve(id,{create:true}));
    await fs.symlink(path.join(f.base,'configs','user_b'),path.join(f.base,'configs','user_a','escape'),'junction');
    await assert.rejects(f.wa.resolve('configs/escape/secret.yaml',{create:true}),{code:'UNSAFE_PATH'});
    await assert.rejects(f.wa.list(),{code:'UNSAFE_PATH'});
});
test('workspace writes use compare-and-swap and never overwrite another revision',async t=>{
    const f=await fixture(t);
    const first=await f.wa.write('configs/a.yaml',Buffer.from('a: 1'),null);
    await assert.rejects(f.wa.write('configs/a.yaml',Buffer.from('a: 2'),null),{code:'REVISION_CONFLICT'});
    const second=await f.wa.write(first.id,Buffer.from('a: 2'),first.revision);
    await assert.rejects(f.wa.remove(first.id,first.revision),{code:'REVISION_CONFLICT'});
    assert.equal((await f.wa.read(first.id,{text:true})).content,'a: 2');
    await f.wa.remove(second.id,second.revision);
    assert.equal((await f.wa.list()).total,0);
    const source=await f.wa.write('configs/read.yaml',Buffer.from('old'),null);
    let unlock,entered;const gate=new Promise(resolve=>{unlock=resolve;}),ready=new Promise(resolve=>{entered=resolve;});
    const reader=new Workspace(f.base,f.actor.user),describe=reader.describe.bind(reader);
    reader.describe=async id=>{const meta=await describe(id);entered();await gate;return meta;};
    const reading=reader.read(source.id,{text:true});await ready;
    const writing=f.wa.write(source.id,Buffer.from('new'),source.revision);unlock();
    const data=await reading;await writing;
    assert.equal(data.content,'old');assert.equal(data.revision,source.revision);
});
test('user B sees neither files nor jobs of user A',async t=>{
    const f=await fixture(t);await f.wa.write('configs/private.yaml',Buffer.from('secret: yes'),null);
    assert.equal((await f.wb.list()).total,0);
    await assert.rejects(execute('files_read',{id:'configs/private.yaml',text:true},f.other,f.runtime),{code:'ENOENT'});
    assert.throws(()=>f.runtime.jobs.get(f.other.user,'unknown'),{code:'NOT_FOUND'});
});
test('revocation and OFF are checked again at mutation time',async t=>{
    const f=await fixture(t);const stale=f.actor;
    await f.runtime.access.change(s=>{s.enabled=false;});
    await assert.rejects(f.wa.write('configs/a.yaml',Buffer.from('a: 1'),null),{code:'UNAUTHORIZED'});
    await f.runtime.access.change(s=>{s.enabled=true;});
    await f.runtime.access.update(stale.id,{revoked:true});
    assert.throws(()=>stale.guard('read'),{code:'UNAUTHORIZED'});
});
test('read-only tokens cannot edit, start, cancel, delete or replace',async t=>{
    const f=await fixture(t);for(const p of ['edit','run','cancel','delete','replace','images'])assert.throws(()=>f.other.guard(p),{code:'FORBIDDEN'});
});
test('request guard rejects remote peers, forged hosts and cross-site browser requests',()=>{
    const req={socket:{remoteAddress:'127.0.0.1'},headers:{host:'127.0.0.1:3001'}};
    localRequest(req);
    for(const patch of [{socket:{remoteAddress:'10.0.0.1'}},{headers:{host:'evil.example'}},{headers:{...req.headers,origin:'https://evil.example'}},{headers:{...req.headers,'sec-fetch-site':'cross-site'}}])assert.throws(()=>localRequest({...req,...patch}));
});
test('pairing is one-use and management requires CSRF',async t=>{
    const f=await fixture(t),code=f.runtime.access.pairingCode;
    const session=f.runtime.access.pair(code);assert.throws(()=>f.runtime.access.pair(code),{code:'UNAUTHORIZED'});
    const req={socket:{remoteAddress:'127.0.0.1'},headers:{host:'localhost:3000',cookie:`omfdm_admin=${session.token}`}};
    assert.throws(()=>f.runtime.access.admin(req,true),{code:'CSRF'});
    req.headers['x-omfdm-csrf']=session.csrf;f.runtime.access.admin(req,true);
});
test('job input snapshot, idempotency, output protection and OFF preserve running jobs',async t=>{
    const f=await fixture(t);
    const config=await f.wa.write('configs/model.yaml',Buffer.from('coordinate_system: cartesian'),null);
    const img=await new Jimp({width:4,height:4,color:0xffffffff}).getBuffer('image/png');
    const image=await f.wa.write('images/model.png',img,null,{permission:'images'});
    const input={config:{id:config.id,revision:config.revision},image:{id:image.id,revision:image.revision},idempotencyKey:'one'};
    const first=await f.runtime.jobs.start(f.actor,input);const second=await f.runtime.jobs.start(f.actor,input);
    assert.equal(first.jobId,second.jobId);assert.equal(f.starts(),1);
    await assert.rejects(f.runtime.jobs.start(f.actor,{...input,image:{...input.image,revision:'a'.repeat(64)}}),{code:'IDEMPOTENCY_CONFLICT'});
    const meta=await f.wa.describe(first.resultId);await assert.rejects(f.wa.remove(first.resultId,meta.revision),{code:'BUSY'});
    assert.throws(()=>f.runtime.jobs.get(f.other.user,first.jobId),{code:'NOT_FOUND'});
    const snapshot=f.backend.jobs.get(first.jobId).configPath;
    await f.wa.write(config.id,Buffer.from('coordinate_system: polar'),config.revision);
    assert.match(await fs.readFile(snapshot,'utf8'),/cartesian/);
    await f.runtime.access.change(s=>{s.enabled=false;});await f.runtime.reconfigure();
    assert.equal(f.backend.jobs.get(first.jobId).process.running,true);
    await f.runtime.jobs.cancel(f.actor.user,first.jobId,()=>{});assert.equal(f.backend.jobs.get(first.jobId).process.running,false);
});
test('YAML references outside the workspace are rejected before solver spawn',async t=>{
    const f=await fixture(t);const image=await f.wa.write('images/m.png',await new Jimp({width:2,height:2,color:0xffffffff}).getBuffer('image/png'),null,{permission:'images'});
    for(const reference of ['../user_b/x.bin','C:/Windows/a.bin','results/../../secret']){
        const config=await f.wa.write(`configs/${Math.random().toString(36).slice(2)}.yaml`,Buffer.from(`nonlinear_solver:\n  initial_az_path: ${JSON.stringify(reference)}`),null);
        await assert.rejects(f.runtime.jobs.start(f.actor,{config:{id:config.id,revision:config.revision},image:{id:image.id,revision:image.revision},idempotencyKey:reference}));
    }assert.equal(f.starts(),0);
});
test('Streamable HTTP serves modern and legacy SDK clients; tokens and strict arguments enforced',async t=>{
    const f=await fixture(t);f.runtime.access.state.port=0;await f.runtime.reconfigure();const port=f.runtime.listener.address().port;
    f.runtime.access.state.port=port;
    const url=new URL(`http://127.0.0.1:${port}/mcp`);
    assert.equal((await fetch(url,{method:'POST',body:'{}'})).status,401);
    for(const mode of ['auto','legacy']) {
        const client=new Client({name:'test',version:'1'},{versionNegotiation:{mode}});
        await client.connect(new StreamableHTTPClientTransport(url,{requestInit:{headers:{Authorization:`Bearer ${f.a.token}`}}}));
        try {
            const tools=await client.listTools();assert.ok(tools.tools.some(t=>t.name==='analysis_start'));
            const result=await client.callTool({name:'workspace_status',arguments:{}});
            assert.equal(result.isError,undefined);assert.equal(result.structuredContent.workspace,'user_a');
            const template=await client.callTool({name:'yaml_template',arguments:{kind:'cartesian'}});
            assert.notEqual(template.isError,true);
            const inspection=await client.callTool({name:'yaml_inspect',arguments:{content:template.structuredContent.content}});
            assert.notEqual(inspection.isError,true);assert.equal(inspection.structuredContent.valid,true);
            const written=await client.callTool({name:'yaml_write',arguments:{id:`configs/${mode}.yaml`,content:template.structuredContent.content,expectedRevision:null}});
            assert.notEqual(written.isError,true);assert.match(written.structuredContent.revision,/^[a-f0-9]{64}$/);
            const denied=await client.callTool({name:'files_list',arguments:{userId:'user_b'}});assert.equal(denied.isError,true);
        }finally{await client.close();}
    }
});
test('archive roundtrip is scoped and bounded; uploads cannot be taken over by another connection',async t=>{
    const f=await fixture(t);const meta=await f.wa.write('configs/a.yaml',Buffer.from('coordinate_system: cartesian'),null);
    const exported=await f.runtime.transfers.export(f.actor,f.wa,{files:[{id:meta.id,revision:meta.revision}]});
    assert.throws(()=>f.runtime.transfers.get(f.other,exported.transferId),{code:'NOT_FOUND'});
    const bytes=await f.runtime.transfers.read(f.actor,{transferId:exported.transferId,offset:0});
    const upload=await f.runtime.transfers.begin(f.actor,f.wa,'backup',Buffer.from(bytes.base64,'base64').length);
    await f.runtime.transfers.append(f.actor,{transferId:upload.transferId,offset:0,base64:bytes.base64});
    const preview=await f.runtime.transfers.preview(f.actor,f.wa,{transferId:upload.transferId});assert.equal(preview.files[0].id,meta.id);
    const result=await f.runtime.transfers.import(f.actor,f.wa,{transferId:upload.transferId,files:[{id:meta.id,revision:meta.revision}]});assert.deepEqual(result.applied,[meta.id]);
});
test('stdio bridge uses the same server and exits without cancelling a running analysis',async t=>{
    const f=await fixture(t);f.runtime.access.state.port=0;await f.runtime.reconfigure();
    const config=await f.wa.write('configs/model.yaml',Buffer.from('coordinate_system: cartesian'),null);
    const image=await f.wa.write('images/model.png',await new Jimp({width:2,height:2,color:0xffffffff}).getBuffer('image/png'),null,{permission:'images'});
    const job=await f.runtime.jobs.start(f.actor,{config:{id:config.id,revision:config.revision},image:{id:image.id,revision:image.revision},idempotencyKey:'stdio-job'});
    f.runtime.access.state.port=f.runtime.listener.address().port;await f.runtime.access.change(()=>{});
    const bridge=require.resolve('../automation/bridge');
    const script=`require(${JSON.stringify(bridge)}).start(${JSON.stringify(f.base)},['--connection',${JSON.stringify(f.a.id)}],{directory:${JSON.stringify(f.runtime.access.directory)}}).catch(()=>process.exit(1))`;
    const client=new Client({name:'stdio-test',version:'1'});
    const transport=new StdioClientTransport({command:process.execPath,args:['-e',script],stderr:'pipe'});
    await client.connect(transport);
    try {
        const result=await client.callTool({name:'workspace_status',arguments:{}});assert.equal(result.structuredContent.workspace,'user_a');
        await f.runtime.access.update(f.a.id,{revoked:true});
        const refused=await client.callTool({name:'files_list',arguments:{}});assert.equal(refused.isError,true);
        assert.match(refused.content?.[0]?.text,/authorization was refused/i,'revocation is not reported as a transport outage');
    }finally{await client.close();}
    assert.equal(f.runtime.listener.listening,true);
    assert.equal(f.starts(),1);assert.equal(f.backend.jobs.get(job.jobId).process.running,true);
});

async function zipBytes(name,mode=0o100644) {
    const zip=new (require('yazl').ZipFile)();zip.addBuffer(Buffer.from('value: 1'),name,{mode});
    const chunks=[];const reading=(async()=>{for await(const b of zip.outputStream)chunks.push(b);return Buffer.concat(chunks);})();
    zip.end();return reading;
}
async function uploadZip(f,bytes) {
    const transfer=await f.runtime.transfers.begin(f.actor,f.wa,'backup',bytes.length);
    await f.runtime.transfers.append(f.actor,{transferId:transfer.transferId,offset:0,base64:bytes.toString('base64')});
    return transfer;
}
test('ZIP links, traversal directories, ADS and foreign roots are rejected without writes',async t=>{
    const f=await fixture(t);
    const traversal=await zipBytes('configs/xx/secret.yaml');
    for(let at=traversal.indexOf('configs/xx/');at>=0;at=traversal.indexOf('configs/xx/',at+1))traversal.write('configs/../',at);
    for(const bytes of [traversal,await zipBytes('configs/link.yaml',0o120777),await zipBytes('user_b/secret.yaml'),await zipBytes('configs/a:ads.yaml')]) {
        const transfer=await uploadZip(f,bytes);
        await assert.rejects(f.runtime.transfers.preview(f.actor,f.wa,transfer));
        await f.runtime.transfers.release(f.actor,transfer.transferId);
    }
    assert.equal((await f.wa.list()).total,0);
});
test('GUI and MCP share revisions and block active-output deletion',async t=>{
    const f=await fixture(t),express=require('express');const app=express();app.use(express.json());
    let busy=false;require('../automation/gui-files').installFileRoutes(app,f.base,()=>busy);
    const server=await new Promise(resolve=>{const s=app.listen(0,'127.0.0.1',()=>resolve(s));});
    t.after(()=>new Promise(resolve=>server.close(resolve)));
    const url=`http://127.0.0.1:${server.address().port}`;
    const meta=await f.wa.write('configs/a.yaml',Buffer.from('a: 1'),null);
    const remove=revision=>fetch(url+'/api/user-files',{method:'DELETE',headers:{'Content-Type':'application/json'},body:JSON.stringify({userId:'user_a',category:'configs',name:'a.yaml',revision})});
    assert.equal((await remove()).status,428);
    const updated=await f.wa.write(meta.id,Buffer.from('a: 2'),meta.revision);
    assert.equal((await remove(meta.revision)).status,409);
    busy=true;assert.equal((await remove(updated.revision)).status,409);
    busy=false;assert.equal((await remove(updated.revision)).status,200);
});
test('connected MCP read and another running job do not prevent GUI deletion of a completed result',async t=>{
    const f=await fixture(t),express=require('express'),app=express();app.use(express.json());
    f.backend.userHasActiveSolver=()=>true;
    f.runtime.jobs.records.push({jobId:'running',user:'user_a',status:'running',resultId:'results/live'});
    await f.wa.write('results/done/Az/step.csv',Buffer.from('1,2'),null);
    require('../automation/gui-files').installFileRoutes(app,f.base,(user,id)=>f.runtime.jobs.busy(user,id));
    const server=await new Promise(resolve=>{const s=app.listen(0,'127.0.0.1',()=>resolve(s));});t.after(()=>new Promise(resolve=>server.close(resolve)));
    f.runtime.access.state.port=0;await f.runtime.reconfigure();
    const client=new Client({name:'connected-delete-test',version:'1'});
    await client.connect(new StreamableHTTPClientTransport(new URL(`http://127.0.0.1:${f.runtime.listener.address().port}/mcp`),{requestInit:{headers:{Authorization:`Bearer ${f.a.token}`}}}));
    try {
        const read=await client.callTool({name:'files_read',arguments:{id:'results/done/Az/step.csv',text:true}});assert.notEqual(read.isError,true);
        const result=await f.wa.describe('results/done');
        const archive=await client.callTool({name:'backup_export',arguments:{files:[{id:result.id,revision:result.revision}]}});assert.notEqual(archive.isError,true);
        const response=await fetch(`http://127.0.0.1:${server.address().port}/api/user-files`,{method:'DELETE',headers:{'Content-Type':'application/json'},body:JSON.stringify({userId:'user_a',category:'results',name:'done',revision:result.revision})});
        assert.equal(response.status,200,await response.text());
        await assert.rejects(f.wa.resolve('results/done'),{code:'ENOENT'});
        assert.equal(f.runtime.jobs.busy('user_a','results/live/Az/step.csv'),true);
        assert.notEqual((await client.callTool({name:'transfer_release',arguments:{transferId:archive.structuredContent.transferId}})).isError,true);
        assert.notEqual((await client.callTool({name:'workspace_status',arguments:{}})).isError,true,'MCP stays connected after deletion');
    }finally {await client.close();}
});

test('GUI ZIP inspection is non-mutating and stale import commits conflict',async t=>{
    const f=await fixture(t),express=require('express'),multer=require('multer');const app=express();app.use(express.json());
    require('../automation/gui-backup').installBackupRoutes(app,f.base,()=>f.runtime,multer({dest:f.temp,limits:{fileSize:1024*1024}}));
    const server=await new Promise(resolve=>{const s=app.listen(0,'127.0.0.1',()=>resolve(s));});
    t.after(()=>new Promise(resolve=>server.close(resolve)));
    const url=`http://127.0.0.1:${server.address().port}`;
    const old=await f.wa.write('configs/a.yaml',Buffer.from('a: 1'),null);
    const form=new FormData();form.set('backup',new Blob([await zipBytes(old.id)]),'backup.zip');form.set('userId','user_a');
    const preview=await (await fetch(url+'/api/import',{method:'POST',body:form})).json();assert.equal(preview.success,true);
    assert.equal((await f.wa.read(old.id,{text:true})).content,'a: 1');
    await f.wa.write(old.id,Buffer.from('a: 2'),old.revision);
    const result=await fetch(url+'/api/import/commit',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({userId:'user_a',transferId:preview.transferId,files:preview.files.map(file=>({id:file.id,revision:file.expectedRevision}))})});
    assert.equal(result.status,409);assert.equal((await f.wa.read(old.id,{text:true})).content,'a: 2');
    assert.equal(f.runtime.transfers.records.has(preview.transferId),false,'failed GUI commit releases its uploaded ZIP');
    require('../automation/storage').configure(f.base,{fileLimits:{defaults:{'result-mib':0}}});
    const denied=await fetch(url+'/api/import/check',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({userId:'user_a',size:100})});
    assert.equal(denied.status,409);assert.equal((await denied.json()).code,'QUOTA_EXCEEDED');
});
test('durable records mark interrupted jobs without spawning on restart',async t=>{
    const f=await fixture(t);f.runtime.jobs.records.push({jobId:'test',user:'user_a',status:'running'});await f.runtime.jobs.save();
    const {AnalysisJobs}=require('../automation/jobs');const restarted=new AnalysisJobs(f.base,f.runtime.access,{jobs:new Map()});
    await restarted.init();assert.equal(restarted.list('user_a')[0].status,'interrupted');assert.equal(f.starts(),0);
});
test('bind conflict does not disable the GUI runtime and shutdown cannot resurrect the listener',async t=>{
    const f=await fixture(t);const http=require('node:http');
    const occupied=await new Promise(resolve=>{const s=http.createServer().listen(0,'127.0.0.1',()=>resolve(s));});
    t.after(()=>new Promise(resolve=>occupied.close(resolve)));
    f.runtime.access.state.port=occupied.address().port;await f.runtime.reconfigure();
    assert.equal(f.runtime.ready,true);assert.equal(f.runtime.status().listening,false);assert.match(f.runtime.error,/EADDRINUSE/);
    await f.runtime.close();await f.runtime.reconfigure();assert.equal(f.runtime.status().listening,false);
});
test('CSV row windows have a pre-allocation line bound and no full-table buffering',async t=>{
    const f=await fixture(t);await f.wa.write('results/a/data.csv',Buffer.from('a,b,c\n1,2,3\n4,5,6\n'),null);
    const r=await execute('results_table',{id:'results/a/data.csv',row:1,rows:1,column:1,columns:2},f.actor,f.runtime);
    assert.deepEqual(r.rows,[['2','3']]);
    await f.wa.write('results/a/large.csv',Buffer.alloc(4*1024*1024+1,97),null);
    await assert.rejects(execute('results_table',{id:'results/a/large.csv',row:0,rows:1,column:0,columns:1},f.actor,f.runtime),{code:'LIMIT_EXCEEDED'});
});
test('hidden descendants cannot bypass recursive link rejection',async t=>{
    const f=await fixture(t);await fs.mkdir(await f.wa.resolve('results/a/.inputs',{create:true,internal:true}),{recursive:true});
    await fs.symlink(path.join(f.base,'configs','user_b'),path.join(f.base,'outputs','user_a','a','.inputs','escape'),'junction');
    await assert.rejects(f.wa.describe('results/a'),{code:'UNSAFE_PATH'});
});

test('connected HTTP clients recover after a runtime restart without a new token',async t=>{
    const f=await fixture(t);f.runtime.access.state.port=0;await f.runtime.reconfigure();
    const port=f.runtime.listener.address().port;await f.runtime.access.change(s=>{s.port=port;});
    const url=new URL(`http://127.0.0.1:${port}/mcp`);
    const client=new Client({name:'restart-client',version:'1'});
    await client.connect(new StreamableHTTPClientTransport(url,{requestInit:{headers:{Authorization:`Bearer ${f.a.token}`}}}),{timeout:5000});
    let restored;
    try {
        await client.callTool({name:'workspace_status',arguments:{}});
        await f.runtime.close();
        await assert.rejects(client.callTool({name:'workspace_status',arguments:{}}),undefined,'calls fail while the server is down');
        restored=new AutomationRuntime(f.base,f.backend,{directory:f.runtime.access.directory});
        await restored.init();
        assert.equal(restored.status().listening,true);
        assert.equal(restored.access.authenticate(`Bearer ${f.a.token}`).id,f.a.id,'the original token still authenticates');
        const result=await client.callTool({name:'workspace_status',arguments:{}});
        assert.equal(result.structuredContent.workspace,'user_a');
    }finally{await client.close();await restored?.close();}
});
test('MCP listener retries binding and recovers automatically when the port is released',async t=>{
    const f=await fixture(t);
    const http=require('node:http');
    const directory=path.join(f.temp,'private-retry');
    const runtime=new AutomationRuntime(f.base,f.backend,{directory,listenerRetryBaseMs:25});
    await runtime.init();
    t.after(()=>runtime.close());
    await runtime.access.change(s=>{s.enabled=true;});
    const a=await runtime.access.create({name:'Retry probe',user:'user_a',permissions:['read']});
    const occupied=await new Promise(resolve=>{const s=http.createServer().listen(0,'127.0.0.1',()=>resolve(s));});
    t.after(()=>new Promise(resolve=>occupied.close(resolve)));
    await runtime.access.change(s=>{s.port=occupied.address().port;});await runtime.reconfigure();
    assert.equal(runtime.status().listening,false);assert.match(runtime.error,/EADDRINUSE/);
    assert.equal(runtime.status().retrying,true,'a bounded automatic retry is scheduled');
    await assert.rejects(runtime.testConnection(a.id),{code:'MCP_UNAVAILABLE'});
    await new Promise(resolve=>occupied.close(resolve));
    await new Promise((resolve,reject)=>{const started=Date.now();const poll=setInterval(()=>{
        if(runtime.status().listening){clearInterval(poll);resolve();}
        else if(Date.now()-started>5000){clearInterval(poll);reject(new Error(`listener did not recover: ${runtime.error}`));}
    },20);});
    assert.equal(runtime.status().retrying,false);
    const client=new Client({name:'retry-client',version:'1'});
    try {
        await client.connect(new StreamableHTTPClientTransport(new URL(runtime.status().url),{requestInit:{headers:{Authorization:`Bearer ${a.token}`}}}),{timeout:5000});
        const result=await client.callTool({name:'workspace_status',arguments:{}});assert.equal(result.structuredContent.workspace,'user_a');
    }finally{await client.close();}
});
test('stdio bridge reconnects to a changed server port without restarting and reports the interrupted call',async t=>{
    const f=await fixture(t);f.runtime.access.state.port=0;await f.runtime.reconfigure();
    await f.runtime.access.change(s=>{s.port=f.runtime.listener.address().port;});
    const bridge=require.resolve('../automation/bridge');
    const script=`require(${JSON.stringify(bridge)}).start(${JSON.stringify(f.base)},['--connection',${JSON.stringify(f.a.id)}],{directory:${JSON.stringify(f.runtime.access.directory)}})`;
    const client=new Client({name:'stdio-port-change',version:'1'});
    await client.connect(new StdioClientTransport({command:process.execPath,args:['-e',script]}),{timeout:10000});
    try {
        assert.notEqual((await client.callTool({name:'workspace_status',arguments:{}})).isError,true);
        f.runtime.access.state.port=0;await f.runtime.reconfigure();
        await f.runtime.access.change(s=>{s.port=f.runtime.listener.address().port;});
        const interrupted=await client.callTool({name:'workspace_status',arguments:{}});
        assert.equal(interrupted.isError,true,'a call lost to the outage is not silently replayed');
        assert.match(interrupted.content?.[0]?.text,/reconnected/i);
        const recovered=await client.callTool({name:'workspace_status',arguments:{}});
        assert.equal(recovered.isError,undefined);assert.equal(recovered.structuredContent.workspace,'user_a');
    }finally{await client.close();}
});
test('stdio bridge waits for a server that starts after the bridge',async t=>{
    const f=await fixture(t);
    const http=require('node:http');
    const {Access}=require('../automation/access');
    const directory=path.join(f.temp,'private-late');
    const blocker=await new Promise(resolve=>{const s=http.createServer().listen(0,'127.0.0.1',()=>resolve(s));});
    t.after(()=>new Promise(resolve=>blocker.close(resolve)));
    const seed=new Access(f.base,{directory});await seed.init();
    await seed.change(s=>{s.enabled=true;s.port=blocker.address().port;});
    const a=await seed.create({name:'Late server probe',user:'user_a',permissions:['read']});
    const bridge=require.resolve('../automation/bridge');
    const script=`require(${JSON.stringify(bridge)}).start(${JSON.stringify(f.base)},['--connection',${JSON.stringify(a.id)}],{directory:${JSON.stringify(directory)}})`;
    const client=new Client({name:'stdio-late-server',version:'1'});
    const connecting=client.connect(new StdioClientTransport({command:process.execPath,args:['-e',script]}),{timeout:20000}).catch(e=>({failure:e}));
    const runtime=new AutomationRuntime(f.base,f.backend,{directory,listenerRetryBaseMs:25});
    await runtime.init();t.after(()=>runtime.close());
    assert.equal(runtime.status().listening,false,'startup while the port is occupied must not disable the runtime');
    await new Promise(resolve=>setTimeout(resolve,300));
    await new Promise(resolve=>blocker.close(resolve));
    const outcome=await connecting;
    if(outcome?.failure)throw outcome.failure;
    try {
        const result=await client.callTool({name:'workspace_status',arguments:{}},undefined,{timeout:10000});
        assert.equal(result.structuredContent.workspace,'user_a');
    }finally{await client.close();}
});
test('bridge transport errors are separated from authorization refusals',async t=>{
    const {authorizationRefused,mcpDisabled,transportInterrupted}=require('../automation/bridge');
    assert.equal(authorizationRefused(Object.assign(new Error('x'),{name:'UnauthorizedError'})),true);
    assert.equal(authorizationRefused({status:401}),true);assert.equal(authorizationRefused({status:403}),true);
    assert.equal(authorizationRefused({status:500}),false);
    assert.equal(mcpDisabled({status:503}),true);assert.equal(mcpDisabled({code:'MCP_DISABLED'}),true);assert.equal(mcpDisabled({status:500}),false);
    assert.equal(transportInterrupted({code:'NOT_CONNECTED'}),true);
    assert.equal(transportInterrupted(Object.assign(new TypeError('fetch failed'),{cause:{code:'ECONNREFUSED'}})),true);
    assert.equal(transportInterrupted({code:-32602,message:'Invalid params'}),false,'JSON-RPC protocol errors are surfaced, not treated as outages');
});
test('private settings corruption fails loudly instead of resetting credentials',async t=>{
    const f=await fixture(t);
    const {Access}=require('../automation/access');
    const directory=f.runtime.access.directory,filename=path.join(directory,'settings.json');
    await fs.writeFile(filename,'{"version":1,"enabled":',null);
    await assert.rejects(new Access(f.base,{directory}).init(),{code:'MCP_SETTINGS_INVALID'});
    await fs.rm(filename);
    await assert.rejects(new Access(f.base,{directory}).init(),{code:'MCP_SETTINGS_MISSING'},'profiles without settings must not be silently reset');
});
test('result_summary reports FEM run reports and mesh checks without claiming convergence for mesh-only runs',async t=>{
    const f=await fixture(t);
    const report={engine:'fem',status:'mesh_only',exit_code:0,error:'',mesh:{nodes:10,triangles:12,quality_passed:true,min_angle_deg:26,details:'Mesh/mesh.json'}};
    await f.wa.write('results/fem/fem_report.json',Buffer.from(JSON.stringify(report)),null);
    await f.wa.write('results/fem/Mesh/mesh.json',Buffer.from(JSON.stringify({nodes:10,triangles:12,quality:{passed:true},issues:['2 output pixels are outside every triangle']})),null);
    f.runtime.jobs.records.push({jobId:'j',user:'user_a',status:'completed',converged:true,resultId:'results/fem'});
    const r=await execute('result_summary',{id:'results/fem',offset:0,limit:10},f.actor,f.runtime);
    assert.equal(r.converged,null);assert.equal(r.totalSteps,0);
    assert.equal(r.fem.report.status,'mesh_only');assert.equal(r.fem.mesh.nodes,10);
    assert.ok(r.warnings.some(w=>/mesh-only run: no fields were solved/.test(w)));
    assert.ok(r.warnings.includes('FEM mesh: 2 output pixels are outside every triangle'));
    assert.ok(!r.warnings.some(w=>/not certified/.test(w)));
    await f.wa.write('results/fem/fem_report.json',Buffer.from(JSON.stringify({...report,status:'mesh_failed',exit_code:1,error:'FEM_MESH_FAILED: min angle below configured gate'})),(await f.wa.describe('results/fem/fem_report.json')).revision);
    const failed=await execute('result_summary',{id:'results/fem',offset:0,limit:10},f.actor,f.runtime);
    assert.ok(failed.warnings.includes('FEM run status mesh_failed: FEM_MESH_FAILED: min angle below configured gate'));
    await f.wa.write('results/fdm/conditions.json',Buffer.from('{}'),null);
    const fdm=await execute('result_summary',{id:'results/fdm',offset:0,limit:10},f.actor,f.runtime);
    assert.equal(fdm.fem,null);assert.equal(fdm.converged,null);assert.equal(fdm.iron_loss,null);
    // The iron loss of a 2D result, with its own warnings; a broken file counts as none.
    const loss={period_s:.02,unit:'W/m',materials:[{material:'core',hysteresis:1,eddy:2,total:3}],total:{total:3},warnings:['iron loss: the field does not repeat after the period']};
    await f.wa.write('results/fdm/IronLoss/iron_loss.json',Buffer.from(JSON.stringify(loss)),null);
    const lossy=await execute('result_summary',{id:'results/fdm',offset:0,limit:10},f.actor,f.runtime);
    assert.deepEqual(lossy.iron_loss,{file:'results/fdm/IronLoss/iron_loss.json',...loss});assert.ok(lossy.warnings.includes(loss.warnings[0]));
    await f.wa.write('results/fdm/IronLoss/iron_loss.json',Buffer.from('{"materials":'),(await f.wa.describe('results/fdm/IronLoss/iron_loss.json')).revision);
    assert.equal((await execute('result_summary',{id:'results/fdm',offset:0,limit:10},f.actor,f.runtime)).iron_loss,null);
    const {outputs}=require('../automation/tools');
    for(const value of [r,failed,fdm])assert.equal(outputs.result_summary.safeParse(value).success,true);
    const template=require('../automation/tools').template('fem');
    const core=require('../public/workspace-core'),inspection=core.inspect(template,require('../public/yaml-schema.json'),require('js-yaml'));
    assert.equal(inspection.valid,true);assert.deepEqual(inspection.diagnostics,[]);assert.equal(inspection.summary.engine,'fem');assert.equal(inspection.summary.femMesh.meshOnly,true);
    // The starter names the element-size controls, and yaml_inspect checks them.
    assert.match(template,/max_growth_ratio/);assert.match(template,/fem_max_spacing/);
    const sized=await execute('yaml_inspect',{content:template.replace('materials:\n','materials:\n  air2: {rgb: [9,9,9], mu_r: 1, fem_max_spacing: -1}\n')},f.actor,f.runtime);
    assert.equal(sized.valid,false);assert.ok(sized.diagnostics.some(d=>/fem_max_spacing|positive length/.test(d.text)));
    // The polar FEM starter is a polar model on the FEM engine.
    const polar=require('../automation/tools').template('fem_polar');
    const polarInspection=core.inspect(polar,require('../public/yaml-schema.json'),require('js-yaml'));
    assert.equal(polarInspection.valid,true);assert.deepEqual(polarInspection.diagnostics,[]);
    assert.equal(polarInspection.summary.engine,'fem');assert.equal(require('js-yaml').load(polar).coordinate_system,'polar');
    assert.ok(require('../automation/tools').definitions.find(d=>d[0]==='yaml_template')[3].kind.options.includes('fem_polar'));
});
test('result_summary survives FEM report files that are too large or not JSON',async t=>{
    const f=await fixture(t);
    const {femSummary,outputs}=require('../automation/tools');
    const report={engine:'fem',status:'completed',exit_code:0,error:'',mesh:{step:1,nodes:10,triangles:12},
        solver:{converged:true,force_not_converged_steps:1},transient:{total_steps:2000,details:'fem_steps.csv'}};
    await f.wa.write('results/big/fem_report.json',Buffer.from(JSON.stringify(report)),null);
    await f.wa.write('results/big/Mesh/mesh.json',Buffer.from(JSON.stringify({nodes:10,pad:'x'.repeat(4096)})),null);
    const small=await femSummary(f.wa,'results/big',1024);
    assert.equal(small.report.status,'completed');assert.equal(small.mesh,null);
    assert.deepEqual(small.problems,['Mesh/mesh.json exceeds 1 KiB and was not read']);
    await f.wa.write('results/big/Mesh/mesh.json',Buffer.from('{"nodes":'),(await f.wa.describe('results/big/Mesh/mesh.json')).revision);
    f.runtime.jobs.records.push({jobId:'k',user:'user_a',status:'completed',converged:true,resultId:'results/big'});
    const r=await execute('result_summary',{id:'results/big',offset:0,limit:10},f.actor,f.runtime);
    assert.equal(outputs.result_summary.safeParse(r).success,true);
    assert.equal(r.fem.report.status,'completed');
    assert.ok(r.warnings.includes('FEM: Mesh/mesh.json is not valid JSON'));
    assert.ok(!r.warnings.some(w=>/mesh checks \(Mesh\/mesh\.json\) are missing/.test(w)));
    assert.ok(r.warnings.some(w=>/forces did not converge to force_tolerance in 1 step/.test(w)));
});
test('the MCP server reports the package version',()=>{
    const src=require('node:fs').readFileSync(require.resolve('../automation/tools'),'utf8');
    assert.match(src,/new McpServer\(\{name:'OpenMagFDM',version:PACKAGE_VERSION\}/);
    assert.match(src,/return require\('\.\.\/package\.json'\)\.version/);
});
