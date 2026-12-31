'use strict';
// Real installed Chrome/Edge, isolated headless profiles and copied application.
// Does not touch the user's browser sessions, accounts, settings or analysis data.
const fs = require('node:fs/promises');
const path = require('node:path');
const assert = require('node:assert/strict');
const arg = key => process.argv[process.argv.indexOf(key) + 1];
const {delay, until, launch, stop, application} = require('./helpers/browser.cjs');
async function browser(exe, label, url, base, root) {
    const {child,cdp} = await launch(exe,path.join(root,label));
    try {
        await cdp.send('Page.navigate',{url});
        const loadedScripts = () => cdp.evaluate("performance.getEntriesByType('resource').map(e=>new URL(e.name).pathname).filter(p=>p.endsWith('.js'))");
        // One URL per page: links, direct access, reload, back and forward; scripts on demand.
        const checkPages = async () => {
            const shown = () => cdp.evaluate("[location.pathname, document.querySelector('.tab-content.active')?.id, AppState.currentTab, document.title].join(' ')");
            const visit = async (path, tab) => { await until(async()=>(await shown()).startsWith(`${path} tab-${tab} ${tab} `), `${label} page ${path}, now ${await shown()}`); };
            await visit('/config','config');
            const first = await loadedScripts();
            assert.ok(first.includes('/js/pages/config.js'));
            // plot-style.js: the B-H curves of the material library have the look of the plots
            assert.deepEqual(first.filter(p=>p!=='/js/plots/plot-style.js'&&/^\/js\/(plots|files|run)\/|pages\/(run|results|files)|plotly|gridstack|geotiff/.test(p)),[],'the first page loads its own scripts only');
            for(const [tab,path] of [['jobs','/jobs'],['dashboard','/results'],['view3d','/view3d'],['files','/files'],['integrations','/integrations'],['run','/run']]){
                await cdp.evaluate(`document.querySelector('.tab[data-tab=${tab}]').click()`);await visit(path,tab);
            }
            // the worker of the 3D view reads its modules itself
            const all = (await loadedScripts()).filter(p=>!p.startsWith('/js/view3d/'));
            assert.equal(new Set(all.filter(p=>p.startsWith('/js/')||p.startsWith('/vendor/plotly'))).size,all.filter(p=>p.startsWith('/js/')||p.startsWith('/vendor/plotly')).length,'every script is loaded once');
            await cdp.evaluate('history.back()');await visit('/integrations','integrations');
            await cdp.evaluate('history.go(-2)');await visit('/view3d','view3d');
            await cdp.evaluate('history.forward()');await visit('/files','files');
            await reload();await visit('/files','files');
            for(const [path,tab] of [['/run','run'],['/results','dashboard'],['/view3d','view3d'],['/jobs','jobs'],['/integrations','integrations'],['/config','config']]){
                const loaded=cdp.event('Page.loadEventFired');await cdp.send('Page.navigate',{url:url+path});await loaded;await ready();await visit(path,tab);
                const missing=await cdp.evaluate(`[...document.querySelectorAll('#tab-${tab} [onclick],#tab-${tab} [onchange],#tab-${tab} [oninput]')].flatMap(e=>['onclick','onchange','oninput'].map(a=>e.getAttribute(a)).filter(Boolean)).map(c=>c.match(/^\\s*(?:void |return )?([A-Za-z_$][\\w$]*)\\s*[.(]/)?.[1]).filter(n=>n&&!['document','this','event','if'].includes(n)&&typeof window[n]==='undefined')`);
                assert.deepEqual(missing,[],`${label} handlers of ${path}`);
            }
        };
        const ready = () => until(()=>cdp.evaluate("typeof AppState !== 'undefined' && Boolean(AppState.userId) && Boolean(AppState.loadedConfigFile) && document.getElementById('pageNotice').hidden"), `${label} application`);
        const reload = async () => {const loaded=cdp.event('Page.loadEventFired');await cdp.send('Page.reload');await loaded;await ready();};
        await ready();
        await checkPages();
        const user = await cdp.evaluate('AppState.userId'); assert.match(user,/^[a-zA-Z0-9_-]+$/);
        assert.equal(await cdp.evaluate("typeof FieldGPU === 'undefined' && !document.querySelector('#fieldRenderer option[value=gpu]')"),true);
        assert.equal(await cdp.evaluate("switchTab('dashboard').then(()=>document.getElementById('polarAspectLocked').checked)"),true);
        const fixture = await require('../tools/create-mcp-benchmark.cjs').fixture();
        fixture.model.transient = {enabled:true,enable_sliding:false,total_steps:4,parallel_chunks:1,export_fields:['Az','Mu','Forces']};
        fixture.model.materials.body.calc_force = true;
        fixture.model.materials.coil.jz = '1e6*(1.5+cos(pi/2*$step))'; // one period in the four steps
        Object.assign(fixture.model.materials.body,{iron_loss:{c1:180,c2:1.2,k:1.8}});fixture.model.iron_loss={period:'1/50'};
        for (const directory of ['configs','uploads']) await fs.mkdir(path.join(base,directory,user),{recursive:true});
        await fs.writeFile(path.join(base,'configs',user,'browser.yaml'),require('js-yaml').dump(fixture.model));
        await fs.writeFile(path.join(base,'uploads',user,'browser.png'),fixture.png);
        await cdp.evaluate(`JobsPanel.submit({userId:AppState.userId,configFile:'browser.yaml',imageFile:'browser.png'})`);
        await reload();
        const job = await until(async()=>{
            const data = await cdp.evaluate("fetch('/api/jobs?userId='+encodeURIComponent(AppState.userId)).then(r=>r.json())");
            const j=data.jobs?.[0]; if(j && ['failed','interrupted','cancelled'].includes(j.status))throw Error(JSON.stringify(j));return j?.status==='completed'?j:false;
        }, `${label} native job after reload`,60000);
        await cdp.evaluate('JobsPanel.refresh()');
        assert.equal(await cdp.evaluate("document.getElementById('jobsRunning').children.length+document.getElementById('jobsWaiting').children.length"),0,'finished jobs stay out of the active queue');
        await until(()=>cdp.evaluate(`Array.from(document.getElementById('resultSelect').options).some(o=>o.value===${JSON.stringify(job.resultPath)})`),`${label} automatic completed-result discovery`);
        await cdp.evaluate("switchTab('jobs')");
        await until(()=>cdp.evaluate(`Boolean(document.querySelector('#analysisJobs [title="${job.jobId}"]'))`),`${label} finished job on the Jobs page`);
        // One analysis at a time in this workspace: one runs with its live state, the others wait and can be moved.
        await cdp.evaluate("window.confirm=()=>true; JobsPanel.post('/settings',{maxProcesses:4,maxPerWorkspace:1},'PUT')");
        await fs.writeFile(path.join(base,'configs',user,'long.yaml'),require('js-yaml').dump({...fixture.model,transient:{...fixture.model.transient,total_steps:20000,export_fields:['Az']}}));
        for(let i=0;i<3;++i)await cdp.evaluate("JobsPanel.submit({userId:AppState.userId,configFile:'long.yaml',imageFile:'browser.png'}).then(j=>j.jobId)");
        await until(()=>cdp.evaluate("/Step \\d+ of 20000/.test(document.getElementById('jobsRunning').textContent) && document.querySelectorAll('#jobsWaiting li').length===2 && document.getElementById('solverOutput').textContent.includes('Step')"),`${label} running job with its state`);
        assert.match(await cdp.evaluate("document.getElementById('workspaceRun').textContent"),/^Running long\.yaml, step \d+ of 20000, .* 2 waiting$/);
        const order=()=>cdp.evaluate("[...document.querySelectorAll('#jobsWaiting strong')].map(e=>e.title)");
        const before=await order();
        await cdp.evaluate("document.querySelector('#jobsWaiting li:last-child [aria-label^=\"Move up\"]').click()");
        await until(async()=>JSON.stringify(await order())===JSON.stringify([...before].reverse()),`${label} changed order`);
        await fs.writeFile(path.join(root,`${label}-queue.png`),Buffer.from((await cdp.send('Page.captureScreenshot',{format:'png'})).data,'base64'));
        await cdp.evaluate("switchTab('run')");await until(()=>cdp.evaluate("document.getElementById('runJobs').offsetHeight>50"),`${label} state on the run page`);
        await cdp.evaluate("document.getElementById('runJobs').scrollIntoView({block:'center'})");
        await fs.writeFile(path.join(root,`${label}-run.png`),Buffer.from((await cdp.send('Page.captureScreenshot',{format:'png'})).data,'base64'));
        await cdp.evaluate("switchTab('jobs').then(()=>document.getElementById('jobsCancelWaiting').click())");
        await until(()=>cdp.evaluate("document.querySelectorAll('#jobsWaiting li').length===0"),`${label} emptied queue`);
        await cdp.evaluate("[...document.querySelectorAll('#jobsRunning button')].find(b=>b.textContent==='Cancel').click()");
        await until(()=>cdp.evaluate("document.getElementById('jobsRunning').children.length===0"),`${label} cancelled run`);
        const jobScreenshot=await cdp.send('Page.captureScreenshot',{format:'png'});
        await fs.writeFile(path.join(root,`${label}-jobs.png`),Buffer.from(jobScreenshot.data,'base64'));
        const loadJobResult = async () => {
            await cdp.evaluate('refreshResultsList()');
            await until(()=>cdp.evaluate(`Array.from(document.getElementById('resultSelect').options).some(o=>o.value===${JSON.stringify(job.resultPath)})`),`${label} result option`);
            await cdp.evaluate(`document.getElementById('resultSelect').value=${JSON.stringify(job.resultPath)}; document.getElementById('resultSelect').dispatchEvent(new Event('change')); loadSelectedResult()`);
        };
        await cdp.evaluate("switchTab('dashboard')");
        await loadJobResult();
        await until(()=>cdp.evaluate("Boolean(AppState.resultsData.currentResult) && !document.getElementById('resultMemoText').disabled"),`${label} result loaded`);
        await cdp.evaluate("document.getElementById('resultMemoText').value='Browser acceptance description'; ResultImprovements.save()");
        await loadJobResult();
        await until(()=>cdp.evaluate("document.getElementById('resultMemoText').value==='Browser acceptance description'"),`${label} saved description`);
        // The first result brings the standard plots; one more is added.
        const plotTypes = "[...document.querySelectorAll('#dashboard-grid .plot-tile')].map(e=>e.dataset.plotType).join()";
        await until(async()=>/^b_magnitude,az_boundary,(force_[xy]|torque)_time$/.test(await cdp.evaluate(plotTypes)),`${label} standard plots`);
        await cdp.evaluate("switchTab('dashboard').then(()=>addPlotWidget('az_heatmap',0,5,6,3))");
        const shownPlots = await cdp.evaluate(plotTypes); assert.match(shownPlots,/,az_heatmap$/);
        const visiblePlots = "[...document.querySelectorAll('.js-plotly-plot')].filter(p=>p.offsetWidth>100 && p.offsetHeight>100).length>=4";
        await until(()=>cdp.evaluate(visiblePlots),`${label} visible scalar and field-line plots`);
        // The iron loss of the period: per material, per harmonic (1 and 2 of four steps) and its map.
        const losses = ['iron_loss','iron_loss_harmonics','iron_loss_density'], lossPlot = type => `document.querySelector('[data-plot-type=${type}] .js-plotly-plot')`;
        await cdp.evaluate(`${JSON.stringify(losses)}.forEach(t=>addPlotWidget(t))`);
        await until(()=>cdp.evaluate(losses.map(type=>`Boolean(${lossPlot(type)}?._fullLayout)`).join('&&')),`${label} iron loss plots`);
        const drawnLoss = await cdp.evaluate(`(([m,h,d])=>({title:m.layout.title.text,names:m.data.map(t=>t.name),materials:[...m.data[0].x],sum:m.data[0].y[0]+m.data[1].y[0],harmonics:[...h.data[0].x],byHarmonic:h.data.reduce((s,t)=>s+[...t.y].reduce((a,b)=>a+b,0),0),largest:Math.max(...d.data[0].z.flat())}))([${losses.map(lossPlot).join()}])`);
        assert.match(drawnLoss.title,/^Iron loss [\d.e+-]+ W\/m, 50 Hz$/);
        assert.deepEqual([drawnLoss.names,drawnLoss.materials,drawnLoss.harmonics],[['Hysteresis','Eddy currents'],['body'],[1,2]]);
        assert.ok(drawnLoss.sum>0 && drawnLoss.largest>0 && Math.abs(drawnLoss.byHarmonic/drawnLoss.sum-1)<1e-4,`${label} iron loss: ${JSON.stringify(drawnLoss)}`);
        await cdp.evaluate(`${lossPlot('iron_loss')}.scrollIntoView({block:'start'})`);await delay(300);
        await fs.writeFile(path.join(root,`${label}-iron-loss.png`),Buffer.from((await cdp.send('Page.captureScreenshot',{format:'png'})).data,'base64'));
        await cdp.evaluate(`${JSON.stringify(losses)}.forEach(t=>document.querySelector('[data-plot-type='+t+'] .remove-plot-btn').click())`);
        // Tiles with graphs of their own inside: a line of two clicks and its profile. They go again.
        await cdp.evaluate("['line_profile','flux_linkage_interactive'].forEach(t=>addPlotWidget(t))");
        const inTile = type => `document.querySelectorAll('[data-plot-type=${type}] .js-plotly-plot').length`;
        await until(()=>cdp.evaluate(`${inTile('line_profile')}===1 && ${inTile('flux_linkage_interactive')}===1`),`${label} line profile and flux probe`);
        for(const [x,y,title] of [[.3,.4,'Click its end'],[.7,.6,'Click the start of a line']]){
            const [left,top] = await cdp.evaluate(`(e=>{e.scrollIntoView({block:'center'});const b=e.getBoundingClientRect();return [b.left+${x}*b.width,b.top+${y}*b.height];})(document.querySelector('[data-plot-type=line_profile] .nsewdrag'))`);
            for(const type of ['mousePressed','mouseReleased'])await cdp.send('Input.dispatchMouseEvent',{type,x:left,y:top,button:'left',clickCount:1});
            await until(()=>cdp.evaluate(`document.querySelector('[data-plot-type=line_profile] .js-plotly-plot')?.layout?.title?.text===${JSON.stringify(title)}`),`${label} point at ${x}`);
        }
        await until(()=>cdp.evaluate(`${inTile('line_profile')}===2 && document.querySelectorAll('[data-plot-type=line_profile] .js-plotly-plot')[1].data[0].x.length>2`),`${label} profile along the line`);
        // drawn anew (another quantity or step) the plot keeps its mode and its zoom, until all plots are reset
        const profile = "document.querySelector('[data-plot-type=line_profile] .js-plotly-plot')", tile = "document.querySelector('.plot-tile[data-plot-type=line_profile]')";
        await cdp.evaluate(`${tile}.querySelector('.interaction-mode-btn').click()`);
        await until(()=>cdp.evaluate(`${profile}.layout.dragmode==='zoom'`),`${label} zoom mode of the line profile`);
        const zoomed = await cdp.evaluate(`(async p=>{p.dataset.before='1';const [a,b]=p._fullLayout.yaxis.range,y=[a+(b-a)/4,b-(b-a)/4];await Plotly.relayout(p,{'yaxis.range':y});const s=${tile}.querySelector('select');s.value='bn';s.dispatchEvent(new Event('change'));return p._fullLayout.yaxis.range;})(${profile})`);
        await until(()=>cdp.evaluate(`Boolean(${profile}?._fullLayout) && !${profile}.dataset.before`),`${label} line profile drawn anew`);
        const kept = await cdp.evaluate(`({mode:${profile}.layout.dragmode,range:${profile}._fullLayout.yaxis.range})`);
        assert.equal(kept.mode,'zoom',`${label} mode of the line profile`);
        kept.range.forEach((v,k)=>assert.ok(Math.abs(v-zoomed[k])<1e-6*Math.abs(zoomed[1]-zoomed[0]),`${label} zoom of the line profile: ${kept.range} instead of ${zoomed}`));
        await cdp.evaluate('resetAllPlots()');
        await until(()=>cdp.evaluate(`${inTile('line_profile')}===1 && ${profile}.layout.title.text==='Click the start of a line' && ${profile}.layout.dragmode===false && ${profile}._fullLayout.yaxis.range[1]>${zoomed[1]}`),`${label} line profile after the reset of all plots`);
        await cdp.evaluate("document.querySelectorAll('[data-plot-type=line_profile] .remove-plot-btn,[data-plot-type=flux_linkage_interactive] .remove-plot-btn').forEach(b=>b.click())");
        assert.equal(await cdp.evaluate(plotTypes),shownPlots);
        const timings=[];
        for(let i=0;i<16;++i){const started=Date.now();await cdp.evaluate(`setStep(${i%4+1})`);await delay(120);assert.ok(await cdp.evaluate(visiblePlots));timings.push(Date.now()-started);}
        await cdp.evaluate("document.getElementById('polarAspectLocked').click()");
        await reload();
        assert.equal(await cdp.evaluate('location.pathname'),'/results');
        assert.equal(await cdp.evaluate("document.getElementById('polarAspectLocked').checked"),false);
        // The page continues where it was: the same result, the same plots, nothing to press.
        await until(()=>cdp.evaluate(visiblePlots),`${label} visible plots after reload`);
        assert.equal(await cdp.evaluate('AppState.resultsData.currentResult'),job.resultPath);
        assert.deepEqual((await cdp.evaluate(plotTypes)).split(',').sort(),shownPlots.split(',').sort());
        assert.match(await cdp.evaluate("document.getElementById('resultSelect').selectedOptions[0].textContent"),/^browser\.yaml, .*4 steps$/);
        const screenshot = await cdp.send('Page.captureScreenshot',{format:'png'});
        await fs.writeFile(path.join(root,`${label}.png`),Buffer.from(screenshot.data,'base64'));
        // Also in one column a plot that is added is there at the next visit, with a place of its own in the full width.
        const size = width => cdp.send('Emulation.setDeviceMetricsOverride',{width,height:1200,deviceScaleFactor:1,mobile:false}), columns = 'AppState.gridStack.getColumn()';
        const places = "AppState.gridStack.engine.nodes.map(({el,x,y,w,h})=>[el.dataset.plotType,x,y,w,h].join()).sort().join(' ')", widePlaces = await cdp.evaluate(places);
        await size(500);await until(()=>cdp.evaluate(`${columns}===1`),`${label} one column`);
        await cdp.evaluate("addPlotWidget('energy_time')");
        assert.equal(await cdp.evaluate(columns),1);
        await reload();await until(()=>cdp.evaluate(`${plotTypes}.includes('energy_time')`),`${label} the added plot at the next visit`);
        await size(1600);await until(()=>cdp.evaluate(`${columns}===12`),`${label} full width`);
        const nowPlaces = (await cdp.evaluate(places)).split(' ');
        for (const place of widePlaces.split(' ')) assert.ok(nowPlaces.includes(place),`${label} ${place} keeps its place: ${nowPlaces.join(' ')}`);
        assert.match(nowPlaces.find(place=>place.startsWith('energy_time')),/,6,3$/);
        // The run page shows this 2D result beside a 2D configuration, not beside a 3D one.
        const configure = text => cdp.evaluate(`import('/js/shell/workbench.js').then(({Workbench})=>{AppState.aceEditor.setValue(${JSON.stringify(text)},-1);Workbench.refresh();return document.body.dataset.dimension;})`);
        const plane = await cdp.evaluate('AppState.aceEditor.getValue()'), drawn = "document.querySelectorAll('#resultPreview .main-svg').length", height = "document.getElementById('resultPreview').offsetHeight";
        assert.equal(await configure('dimension: 3\n'),'3');
        await cdp.evaluate("switchTab('run')");await delay(1500);
        assert.deepEqual([await cdp.evaluate(height),await cdp.evaluate(drawn)],[0,0],`${label} no 2D result beside a 3D configuration`);
        assert.equal(await configure(plane),'2');
        await until(()=>cdp.evaluate(`${height}>100 && ${drawn}>0`),`${label} preview beside a 2D configuration`);
        // Opened by its URL, the Files page draws a result preview without the Results page.
        const open = async path => {const loaded=cdp.event('Page.loadEventFired');await cdp.send('Page.navigate',{url:url+path});await loaded;await ready();};
        await open('/files');
        await until(()=>cdp.evaluate("Boolean(document.querySelector('.user-file-item[data-category=results]'))"),`${label} file list`);
        assert.equal(await cdp.evaluate("typeof Plotly"),'undefined');
        await cdp.evaluate("fileManagerOpen(document.querySelector('.user-file-item[data-category=results] button'))");
        await until(()=>cdp.evaluate("document.querySelectorAll('#filePreviewPanel .js-plotly-plot').length===1"),`${label} result preview in Files`);
        assert.equal(await cdp.evaluate("performance.getEntriesByType('resource').some(e=>e.name.endsWith('/js/pages/results.js'))"),false);
        // The material library and its B-H curves, opened from Files.
        await cdp.evaluate("fileManagerOpen(document.querySelector('.user-file-item[data-category=libraries] button'))");
        await cdp.evaluate("setActiveLibrary(); switchLibTab('bh')");
        await until(()=>cdp.evaluate("Boolean(document.querySelector('#libBHPlotContainer .js-plotly-plot, #libBHPlotContainer.js-plotly-plot'))"),`${label} B-H curve`);
        assert.equal(await cdp.evaluate('location.pathname'),'/files');
        await cdp.evaluate('closeLibraryManager()');
        await cdp.evaluate("switchTab('config').then(()=>openLibraryManager())");
        await until(()=>cdp.evaluate("document.getElementById('libraryManagerModal').style.display==='flex' && Boolean(document.querySelector('#libraryAceEditor .ace_content'))"),`${label} material library`);
        assert.deepEqual(cdp.errors,[],`${label} uncaught browser errors`);
        const info = await cdp.send('Browser.getVersion');
        return {browser:info.product,passed:true,reconnectedJob:job.jobId,jobsManager:true,automaticResultDiscovery:true,description:true,pageUrls:true,aspectPersistence:true,plotUpdates:timings.length,updateWallMilliseconds:timings};
    } catch(error) {
        {
            const state=await cdp.evaluate("({url:location.href,user:typeof AppState==='undefined'?null:AppState.userId,result:typeof AppState==='undefined'?null:AppState.resultsData.currentResult,memo:document.getElementById('resultMemoStatus')?.textContent,status:document.getElementById('solverStatus')?.textContent,picker:document.getElementById('resultSelect')?.innerHTML})").catch(()=>null);
            await fs.writeFile(path.join(root,`${label}-failure.json`),JSON.stringify({state,errors:cdp.errors},null,2));
            const shot=await cdp.send('Page.captureScreenshot',{format:'png'}).catch(()=>null);if(shot)await fs.writeFile(path.join(root,`${label}-failure.png`),Buffer.from(shot.data,'base64'));
            console.error(JSON.stringify(state));
        }
        throw error;
    } finally {
        try{await cdp.send('Browser.close');}catch{}cdp.close();
        await stop(child);
    }
}
async function main(){
    for(const key of ['--solver','--chrome','--edge','--artifacts'])assert.ok(process.argv.includes(key),`Missing ${key}`);
    const repo=path.resolve(__dirname,'../..');const root=path.resolve(arg('--artifacts'),`browser-${Date.now()}`);
    const {url,base,close}=await application(repo,root,{SOLVER_PATH:path.resolve(arg('--solver'))});
    try{
        const runs=await Promise.allSettled(['chrome','edge'].map(name=>browser(arg('--'+name),name,url,base,root)));
        const failed=runs.find(r=>r.status==='rejected');if(failed)throw failed.reason;
        const results=runs.map(r=>r.value);
        await fs.writeFile(path.join(root,'verification.json'),JSON.stringify(results,null,2));console.log(`PASS: Chrome and Edge browser checks. Artifacts: ${root}`);
    }finally{await close();}
}
main().catch(e=>{console.error(e.stack);process.exitCode=1;});
