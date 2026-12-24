'use strict';
const fs = require('node:fs/promises');
const path = require('node:path');
const crypto = require('node:crypto');
const {privateDirectory,atomicJSON,ensurePrivateDirectory} = require('./access');
const {passwordHash} = require('./accounts');
const {userKey,noLinks,digest,locked,roots} = require('./workspace');
const storage = require('./storage');
const {readSettings,root,configure} = storage;
const HELP = `OpenMagFDM server CLI
  help | --help | -h                 Show this help (also: <group> --help)
  --runtime-info                    Print embedded Node runtime without starting the server
  users list
  users create <name> [--admin]      Set password through hidden interactive input
  users disable|enable|reset-password <name>
  workspaces list
  workspaces assign <workspace> <account>
  storage show
  storage set-workspace-root <absolute-directory>
  storage migrate-workspaces <absolute-empty-directory>
  storage set-results-root <absolute-directory>
  storage migrate-results <absolute-empty-directory>
  network local
  network shared --cert <path> --key <path> [--host address]
  limits show [workspace]
  limits set-default <configs|images|models|libraries|results|result-mib> <value|unlimited>
  limits set <workspace> <category> <value|unlimited|default>
  solver show                        Show how many analyses run at the same time, and their limits
  solver set-max-processes <1-64|default>
  solver set-max-per-workspace <1-64|default>
  solver set-threads <1-1024|default>  OpenMP threads of each solver process
  solver set-max-memory-gb <1-65536|default>   Memory estimate of a 3D analysis
  solver set-max-elements <count|default>      Mesh elements of a 3D analysis
  view3d show                        Show the limits of the 3D View and what its cache holds
  view3d set-max-elements <1000-67108864|default>
  view3d set-cache-mib <0-1048576|default>     Room for the surfaces of CAD models; 0: none
  view3d clear-cache
  helper show                        Show the settings of the assistant and which models are there
  helper enable|disable              The assistant is off until it is enabled
  helper set-model <id|default>
  helper set-folder <absolute-directory|default>   Where its models are kept
  helper set-runtime <path|default>  A llama-server of your own instead of the downloaded one
  helper set-idle-minutes <1-1440|default>     Unused, its model leaves the memory
  helper set-service <url> <model>   Use a model of another service, by its OpenAI-compatible API
  helper set-service-key             Its API key, through hidden interactive input; empty: forget it
  helper set-place local|service     Go back to the model on this computer, or to the service
  helper set-daily-tokens <10000-1000000000|0|default>   The most a day at the service; 0: no limit
  helper remove-service              Forget the service and its key

With a terminal attached, starting the server opens an interactive console.
Type help at OpenMagFDM> for commands, or use --no-console for service mode.
For source installs, one-shot commands remain available with:
  node webui/launcher.js <command>
For packaged installs, use: webui-server[.exe] <command>
One-shot storage/network/limit/solver/view3d/helper changes require the server to be stopped.
In the interactive console, account/owner/limit/solver/view3d/helper changes apply while running;
storage/network changes use stop, change settings, then start in that console.
Workspace-root settings cover configs/uploads/models/user-libs/outputs; a separate
results-root override takes precedence. migrate-workspaces consolidates all
categories and clears that override after verified copying. Originals stay.
Limits apply per workspace (the existing browser userId), across WebUI and MCP.
Input counts include nested files. results counts result folders; result-mib
limits stored result bytes in MiB. Result limits default to unlimited.
Result storage is checked before admission/import/write and queued starts;
a running solver can exceed it. No result is automatically deleted or cancelled.
solver: default is 2 processes, one per workspace. Once set-max-processes is given,
a local server lets one workspace use all of them. The environment variables
MAX_SOLVER_PROCESSES, MAX_CONCURRENT_JOBS, MAX_CONCURRENT_JOBS_PER_USER and
OMP_NUM_THREADS take precedence.
A 3D analysis above set-max-memory-gb or set-max-elements stops before it solves,
whatever its YAML says (OMFDM_MAX_MEMORY_GB, OMFDM_MAX_ELEMENTS). Without them only
the YAML and the physical memory limit it.
view3d: defaults 8388608 elements, 1024 MiB (OMFDM_VIEW3D_MAX_ELEMENTS,
OMFDM_MODEL_CACHE_MIB). What was not used for the longest time goes first, and
after 30 days.
Defaults: configs 20, images 20, models 20, libraries unlimited. 0 blocks new files.
Existing files are retained; replacement remains possible at/above the limit.
Start again after offline changes. 'default' removes a workspace override.
`;
async function password(prompt) {
    if(!process.stdin.isTTY)throw Error('Password entry requires an interactive terminal');
    process.stdout.write(prompt); process.stdin.setRawMode(true); process.stdin.resume();
    return new Promise((resolve,reject)=>{
        let value='';
        const finish=error=>{process.stdin.removeListener('data',input);process.stdin.setRawMode(false);process.stdin.pause();process.stdout.write('\n');error?reject(error):resolve(value);};
        const input=chunk=>{for(const c of chunk.toString()){if(c==='\u0003')return finish(Error('Cancelled'));if(c==='\r'||c==='\n')return finish();if(c==='\u007f'||c==='\b')value=value.slice(0,-1);else if(c>=' ')value+=c;}};
        process.stdin.on('data',input);
    });
}
async function stopped(directory) {
    try {const {pid}=JSON.parse(await fs.readFile(path.join(directory,'server-lock.json'),'utf8'));try{process.kill(pid,0);}catch(e){if(e.code==='ESRCH')return true;throw e;}throw Error('Stop the server before changing storage or network settings');}
    catch(e){if(e.code!=='ENOENT')throw e;return false;}
}
async function files(directory) {
    const result=[];
    async function walk(dir) {await noLinks(dir);for(const entry of await fs.readdir(dir,{withFileTypes:true})){const item=path.join(dir,entry.name);await noLinks(item);if(entry.isDirectory())await walk(item);else if(entry.isFile())result.push({relative:path.relative(directory,item),hash:await digest(item)});else throw Error('Non-regular entry');}}
    await walk(directory);return result;
}
const within=(parent,child)=>{const relative=path.relative(parent,child);return !relative||(!relative.startsWith(`..${path.sep}`)&&relative!=='..'&&!path.isAbsolute(relative));};
async function copyVerified(source,target) {
    await noLinks(source,{missing:true});
    const exists=await fs.stat(source).then(()=>true,error=>{if(error.code==='ENOENT')return false;throw error;});
    const manifest=exists?await files(source):[];
    await fs.mkdir(target,{recursive:true});
    if((await fs.readdir(target)).length)throw Error('Migration destination must be empty');
    if(exists) {
        for(const name of await fs.readdir(source))await fs.cp(path.join(source,name),path.join(target,name),{recursive:true,force:false,errorOnExist:true});
    }
    const key=items=>JSON.stringify(items.sort((a,b)=>a.relative.localeCompare(b.relative)));
    if(key(await files(target))!==key(manifest))throw Error('Copy verification failed; settings were not changed');
    // External tools may still modify data while the server is stopped.
    const after=await fs.stat(source).then(()=>files(source),error=>{if(error.code==='ENOENT')return [];throw error;});
    if(key(after)!==key(manifest))throw Error('Source changed during migration; settings were not changed');
}
async function command(base,args,{password:askPassword=password,live=false}={}) {
    const [group,command,value,...rest]=args;
    const directory=privateDirectory(base);
    const filename=path.join(directory,'accounts.json');
    const settingsFile=path.join(directory,'server-settings.json');
    if(group==='users'||group==='workspaces')return locked(filename,async()=>{
        let data;try{data=JSON.parse(await fs.readFile(filename,'utf8'));}catch(e){if(e.code!=='ENOENT')throw e;data={version:1,users:[],owners:{}};}
        if(group==='users') {
            if(command==='list'){console.table(data.users.map(({name,role,disabled})=>({name,role,disabled})));return;}
            const name=userKey(value);let account=data.users.find(u=>u.name===name);
            if(command==='create') {
                if(account)throw Error('Account exists');
                const first=await askPassword('Password (12+ characters): '),second=await askPassword('Repeat password: ');if(first!==second)throw Error('Passwords differ');
                account={name,role:rest.includes('--admin')?'admin':'user',disabled:false,password:await passwordHash(first),revision:crypto.randomUUID()};data.users.push(account);
            }else{
                if(!account)throw Error('Unknown account');
                if(command==='disable') {if(account.role==='admin'&&data.users.filter(u=>u.role==='admin'&&!u.disabled).length<=1)throw Error('Cannot disable the last administrator');account.disabled=true;}
                else if(command==='enable')account.disabled=false;
                else if(command==='reset-password'){const first=await askPassword('New password: '),second=await askPassword('Repeat password: ');if(first!==second)throw Error('Passwords differ');account.password=await passwordHash(first);}
                else throw Error('Unknown users command');
                account.revision=crypto.randomUUID();
            }
        } else {
            if(command==='list') {
                const found=new Set(Object.keys(data.owners));configure(base);
                for(const folder of Object.values(roots))try{for(const e of await fs.readdir(root(base,folder),{withFileTypes:true}))if(e.isDirectory())found.add(e.name);}catch(e){if(e.code!=='ENOENT')throw e;}
                console.table([...found].map(workspace=>({workspace,owner:data.owners[workspace]||'(unassigned)'})));return;
            }
            if(command!=='assign')throw Error('Use workspaces assign <workspace> <account>');
            const workspace=userKey(value),owner=userKey(rest[0]);if(!data.users.some(u=>u.name===owner&&!u.disabled))throw Error('Active account required');
            data.owners[workspace]=owner;
        }
        await atomicJSON(filename,data);console.log('Saved. No workspace files were deleted.');
    });
    const settings=readSettings(base);
    if(!['limits','solver','view3d','helper'].includes(group))configure(base,settings);
    // The WebUI writes the same file while the server runs: read and write under one lock.
    if(group==='limits') return locked(settingsFile,async()=>{
        const limits=require('./limits'),settings=readSettings(base);
        if(command==='show') {console.log(JSON.stringify({workspace:value?userKey(value):null,limits:limits.effective(settings,value?userKey(value):undefined),overrides:settings.fileLimits||{}},null,2));return;}
        settings.fileLimits ||= {defaults:{},workspaces:{}};
        settings.fileLimits.defaults ||= {};settings.fileLimits.workspaces ||= {};
        const category=command==='set-default'?value:rest[0];
        if(!Object.hasOwn(limits.defaults,category))throw Error(`Category must be one of ${Object.keys(limits.defaults).join(', ')}`);
        if(command==='set-default')settings.fileLimits.defaults[category]=limits.value(rest[0]);
        else if(command==='set') {
            const workspace=userKey(value);
            if(!Object.hasOwn(settings.fileLimits.workspaces,workspace))Object.defineProperty(settings.fileLimits.workspaces,workspace,{value:{},enumerable:true,writable:true,configurable:true});
            if(rest[1]==='default')delete settings.fileLimits.workspaces[workspace][category];
            else settings.fileLimits.workspaces[workspace][category]=limits.value(rest[1]);
        } else throw Error('Use limits show, set-default or set');
        await atomicJSON(settingsFile,settings);configure(base,settings);
        console.log(live?'Saved and applied to the running server. Existing files were retained.':'Saved. Restart the server. Existing files were retained.');
    });
    if(group==='solver') {
        const concurrency=require('./concurrency');
        const keys={'set-max-processes':'maxProcesses','set-max-per-workspace':'maxPerWorkspace','set-threads':'threads','set-max-memory-gb':'maxMemoryGb','set-max-elements':'maxElements'};
        if(command!=='show') {
            if(!Object.hasOwn(keys,command||'')||value===undefined)throw Error('Use solver show, set-max-processes, set-max-per-workspace, set-threads, set-max-memory-gb or set-max-elements <number|default>');
            await concurrency.save(base,{[keys[command]]:value});
        }
        const {total,perWorkspace,threads,memoryGb,elements,fixed}=concurrency.effective(storage.settings(base));
        console.log(JSON.stringify({maxProcesses:total,maxPerWorkspace:perWorkspace,threads:threads??'solver default',maxMemoryGb:memoryGb??'no limit of the server',maxElements:elements??'no limit of the server',setByEnvironment:Object.values(fixed).filter(Boolean)},null,2));
        if(command!=='show')console.log(live?'Saved and applied. Running analyses go on.':'Saved. Restart the server.');
        return;
    }
    if(group==='view3d') {
        const view3d=require('./view3d-settings'),{ModelCache}=require('./model-cache'),cache=new ModelCache(base);
        const keys={'set-max-elements':'maxElements','set-cache-mib':'cacheMib'};
        if(command==='clear-cache')console.log(`Removed: ${await cache.trim(0)}.`);
        else if(command!=='show') {
            if(!Object.hasOwn(keys,command||'')||value===undefined)throw Error('Use view3d show, set-max-elements <number|default>, set-cache-mib <number|default> or clear-cache');
            await view3d.save(base,keys[command],value);await cache.trim();
        }
        const {maxElements,cacheMib,fixed}=view3d.of(base);
        console.log(JSON.stringify({maxElements,cacheMib,cached:await cache.status(),setByEnvironment:Object.values(fixed).filter(Boolean)},null,2));
        if(Object.hasOwn(keys,command))console.log(live?'Saved and applied.':'Saved. Restart the server.');
        return;
    }
    if(group==='helper') {
        const helper=require('../helper/settings'),{installed}=require('../helper/models'),external=require('../helper/external');
        const keys={'set-model':'model','set-folder':'folder','set-runtime':'runtime','set-idle-minutes':'idleMinutes','set-place':'place','set-daily-tokens':'tokensPerDay'},numbers=['set-idle-minutes','set-daily-tokens'],act=(command||'show')!=='show';
        if(command==='enable'||command==='disable')await helper.save(base,{enabled:command==='enable'});
        else if(command==='set-service') {
            if(value===undefined||rest.length!==1)throw Error('Use helper set-service <url> <model>; the key follows with helper set-service-key');
            await helper.save(base,{service:{url:external.addressOf(value),model:external.modelOf(rest[0])},place:'service'});
        }
        else if(command==='set-service-key') {
            const {service}=helper.of(base);
            if(!service)throw Error('First name the service: helper set-service <url> <model>');
            if(value!==undefined)throw Error('The key is asked for, so that it does not stay in the history: helper set-service-key');
            await external.saveKey(base,service.url,(await askPassword(`API key for ${external.hostOf(service.url)}, empty to forget it: `)).trim()||null);
        }
        else if(command==='remove-service'){await external.saveKey(base,null,null);await helper.save(base,{service:null,place:null});}
        else if(act) {
            if(!Object.hasOwn(keys,command)||value===undefined)throw Error('Use helper show, enable, disable, set-model, set-folder, set-runtime, set-idle-minutes, set-place or set-daily-tokens <value|default>, set-service <url> <model>, set-service-key or remove-service');
            await helper.save(base,{[keys[command]]:value==='default'?null:numbers.includes(command)?Number(value):value});
        }
        const values=helper.of(base),models=[];
        for(const [id,entry] of Object.entries(helper.choices(values)))models.push(`${id} (${(entry.size/1e9).toFixed(1)} GB, ${await installed(path.join(values.folder,'gguf'),entry)?'downloaded':'not downloaded'})`);
        const service=values.service&&{...values.service,key:await external.keyFor(base,values.service.url)===null?'none':'saved'};
        console.log(JSON.stringify({...values,service,models},null,2));
        if(act)console.log(live?'Saved and applied. The WebUI downloads a missing model when asked to.':'Saved. Restart the server.');
        return;
    }
    if(group==='storage') {
        const workspaceRoot=settings.workspaceRoot?path.resolve(settings.workspaceRoot):path.resolve(base);
        if(command==='show'){console.log(JSON.stringify({workspaceRoot,configsRoot:root(base,'configs'),imagesRoot:root(base,'uploads'),modelsRoot:root(base,'models'),librariesRoot:root(base,'user-libs'),resultsRoot:root(base,'outputs'),resultsRootOverride:settings.resultsRoot||null},null,2));return;}
        if(!['set-workspace-root','migrate-workspaces','set-results-root','migrate-results'].includes(command))throw Error('Unknown storage command');
        if(!value||!path.isAbsolute(value))throw Error('An absolute directory is required');
        const target=path.resolve(value),source=root(base,'outputs');await noLinks(target,{missing:true});
        if(within(target,directory)||within(directory,target))throw Error('Workspace storage must not overlap private server state');
        const targets=command.endsWith('workspaces')||command==='set-workspace-root'?Object.values(roots).map(folder=>path.join(target,folder)):[target];
        for(const location of targets)for(const publicDir of [path.join(base,'public'),path.join(base,'webui','public'),path.join(base,'icon'),path.join(base,'webui','icon')]) {
            if(within(location,publicDir)||within(publicDir,location))throw Error('Workspace storage must not overlap public web assets');
        }
        if(command==='migrate-workspaces') {
            const folders=Object.values(roots);
            for(const folder of folders){const original=root(base,folder);if(within(original,target)||within(target,original))throw Error('Source and destination must not overlap');}
            await fs.mkdir(target,{recursive:true});if((await fs.readdir(target)).length)throw Error('Migration destination must be empty');
            for(const folder of folders)await copyVerified(root(base,folder),path.join(target,folder));
            settings.workspaceRoot=target;delete settings.resultsRoot;
        } else if(command==='migrate-results') {
            if(within(source,target)||within(target,source))throw Error('Source and destination must not overlap');
            await copyVerified(source,target);settings.resultsRoot=target;
        } else if(command==='set-workspace-root')settings.workspaceRoot=target;
        else settings.resultsRoot=target;
        await fs.mkdir(target,{recursive:true});await fs.access(target,fs.constants.W_OK);
        await atomicJSON(settingsFile,settings);configure(base,settings);
        console.log('Saved. Restart the server. Original data was retained.');
        if(command==='set-workspace-root'&&settings.resultsRoot)console.log('The separate results-root override is still active; use storage show to inspect all paths.');
        return;
    }
    if(group==='network') {
        if(command==='local')settings.mode='local';
        else if(command==='shared') {
            const data=JSON.parse(await fs.readFile(filename,'utf8'));if(!data.users.some(u=>u.role==='admin'&&!u.disabled))throw Error('Create an administrator first');
            const flags=[value,...rest],get=name=>flags[flags.indexOf(name)+1];
            if(!flags.includes('--cert')||!flags.includes('--key'))throw Error('Use network shared --cert <path> --key <path> [--host address]');
            settings.tlsCert=path.resolve(get('--cert'));settings.tlsKey=path.resolve(get('--key'));
            require('node:tls').createSecureContext({cert:await fs.readFile(settings.tlsCert),key:await fs.readFile(settings.tlsKey)});
            settings.host=flags.includes('--host')?get('--host'):'0.0.0.0';settings.mode='shared';
        }else throw Error('Use network local or network shared');
        await atomicJSON(settingsFile,settings);console.log('Saved. Restart the server.');return;
    }
    throw Error('Commands: users, workspaces, limits, solver, view3d, helper, storage, network');
}
async function run(base,args,options={}) {
    if(args.some(a=>['help','--help','-h'].includes(a))) {console.log(HELP);return;}
    const directory=privateDirectory(base);await ensurePrivateDirectory(directory);
    const maintenance=args[0]==='network'||(['storage','limits','solver','view3d','helper'].includes(args[0])&&args[1]!=='show');
    if(options.live) {
        const lock=JSON.parse(await fs.readFile(path.join(directory,'server-lock.json'),'utf8'));
        if(lock.pid!==process.pid)throw Error('Live commands must run inside the owning server');
        if(maintenance && !['limits','solver','view3d','helper'].includes(args[0]))throw Error('Use stop, change settings here, then start. Running analyses must finish first.');
        return command(base,args,options);
    }
    if(!maintenance)return command(base,args,options);
    // Share the server's exclusive startup lock throughout copy, verification
    // and settings replacement. A second process cannot start during migration.
    const stale=await stopped(directory);
    const lock=path.join(directory,'server-lock.json');await noLinks(lock,{missing:true});
    if(stale)try{await fs.unlink(lock);}catch(error){if(error.code!=='ENOENT')throw error;}
    await fs.writeFile(lock,JSON.stringify({pid:process.pid,maintenance:true}),{flag:'wx',mode:0o600});
    try{return await command(base,args,options);}
    finally{if(JSON.parse(await fs.readFile(lock,'utf8')).pid===process.pid)await fs.unlink(lock);}
}
module.exports={run};
