'use strict';
// Headless Chrome and Edge through the DevTools protocol, for the browser smoke tests.
const fs = require('node:fs/promises');
const path = require('node:path');
const net = require('node:net');
const { spawn } = require('node:child_process');
const { once } = require('node:events');
const delay = ms => new Promise(resolve => setTimeout(resolve, ms));
async function until(fn, label, timeout = 30000) {
    const end = Date.now() + timeout;
    while (Date.now() < end) { const value = await fn(); if (value) return value; await delay(100); }
    throw Error(`Timed out: ${label}`);
}
async function connect(url) {
    const socket = new WebSocket(url);
    await new Promise((resolve, reject) => { socket.addEventListener('open', resolve, {once:true}); socket.addEventListener('error', reject, {once:true}); });
    let id = 0; const pending = new Map(), errors = [], events = new Map();
    socket.addEventListener('message', event => {
        const data = JSON.parse(event.data);
        if(events.has(data.method)){events.get(data.method)(data.params);events.delete(data.method);}
        if (data.method === 'Runtime.exceptionThrown') errors.push(data.params.exceptionDetails);
        const entry = pending.get(data.id);
        if (entry) { clearTimeout(entry.timer); pending.delete(data.id); data.error ? entry.reject(Error(JSON.stringify(data.error))) : entry.resolve(data.result); }
    });
    const send = (method, params = {}) => new Promise((resolve, reject) => {
        const key = ++id; const timer = setTimeout(() => { pending.delete(key); reject(Error(`CDP timeout: ${method}`)); }, 30000);
        pending.set(key, {resolve,reject,timer}); socket.send(JSON.stringify({id:key,method,params}));
    });
    const evaluate = async expression => {
        const r = await send('Runtime.evaluate', {expression,awaitPromise:true,returnByValue:true});
        if (r.exceptionDetails) throw Error(r.exceptionDetails.exception?.description || r.exceptionDetails.text);
        return r.result.value;
    };
    const event = name => new Promise((resolve,reject)=>{const timer=setTimeout(()=>{events.delete(name);reject(Error(`CDP event timeout: ${name}`));},30000);events.set(name,value=>{clearTimeout(timer);resolve(value);});});
    return {send,evaluate,event,errors,close:()=>socket.close()};
}
// A browser with its own new profile in `profile`: {child, cdp}
async function launch(exe, profile, extra = []) {
    await fs.mkdir(profile);
    const child = spawn(exe, ['--headless=new','--no-first-run','--no-default-browser-check','--disable-background-networking',`--user-data-dir=${profile}`,'--remote-debugging-port=0',...extra,'about:blank'], {windowsHide:true,stdio:'ignore'});
    try {
        const port = await until(async()=>{try{return (await fs.readFile(path.join(profile,'DevToolsActivePort'),'utf8')).split('\n')[0];}catch{return false;}}, `debugger of ${path.basename(profile)}`);
        const pages = await (await fetch(`http://127.0.0.1:${port}/json/list`)).json();
        const cdp = await connect(pages.find(p=>p.type==='page').webSocketDebuggerUrl);
        await cdp.send('Runtime.enable'); await cdp.send('Page.enable');
        await cdp.send('Emulation.setDeviceMetricsOverride',{width:1600,height:1200,deviceScaleFactor:1,mobile:false});
        return {child,cdp};
    } catch(error) { child.kill(); throw error; }
}
async function stop(child) { if(child.exitCode===null && child.signalCode===null){const closed=once(child,'close');child.kill();await closed;} }
// The server of a copy of the application in root/app: {url, base, close}
async function application(repo, root, env) {
    const base=path.join(root,'app');await fs.mkdir(path.join(base,'webui'),{recursive:true});
    for(const file of ['server.js','launcher.js'])await fs.copyFile(path.join(repo,'webui',file),path.join(base,'webui',file));
    for(const directory of ['automation','helper','icon','public'])await fs.cp(path.join(repo,'webui',directory),path.join(base,'webui',directory),{recursive:true});
    for(const file of ['sample_config.yaml','general_materials.yaml'])await fs.copyFile(path.join(repo,file),path.join(base,file));
    const probe=net.createServer().listen(0,'127.0.0.1');await once(probe,'listening');const port=probe.address().port;await new Promise(resolve=>probe.close(resolve));
    const child=spawn(process.execPath,[path.join(base,'webui/launcher.js')],{cwd:base,windowsHide:true,env:{...process.env,PORT:String(port),LOCALAPPDATA:path.join(root,'private'),NODE_PATH:path.join(repo,'webui/node_modules'),...env},stdio:['ignore','pipe','pipe']});
    let log='';child.stdout.on('data',b=>{log+=b;});child.stderr.on('data',b=>{log+=b;});
    const close=async()=>{await fs.writeFile(path.join(root,'server.log'),log);await stop(child);};
    const url=`http://127.0.0.1:${port}`;
    try { await until(async()=>{try{return (await fetch(url+'/api/auth/me')).ok;}catch{return false;}},'isolated server'); } catch(error) { await close(); throw error; }
    return {url,base,close};
}
module.exports = {delay, until, connect, launch, stop, application};
