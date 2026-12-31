'use strict';
// Explicit integration test: 3D analyses in the WebUI with real browsers, a copy of the application and the real MagFEM3D.
// Not part of npm test.
// node tests/browser_3d_smoke.cjs --solver3d PATH --artifacts FOLDER --chrome PATH [--edge PATH]
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const { until, launch, stop, application } = require('./helpers/browser.cjs');
const argument = key => { const k = process.argv.indexOf(key); return k < 0 ? null : process.argv[k + 1]; };

async function drive(exe, label, { url }, root) {
    const { child, cdp } = await launch(exe, path.join(root, label));
    const { evaluate } = cdp, wait = (expression, what, timeout) => until(() => evaluate(expression), `${label}: ${what}`, timeout);
    const picture = async name => fs.writeFile(path.join(root, `${label}-${name}.png`), Buffer.from((await cdp.send('Page.captureScreenshot', { format: 'png' })).data, 'base64'));
    const click = (scope, text) => evaluate(`[...document.querySelectorAll('${scope} button')].find(b => b.textContent.trim() === '${text}').click()`);
    const text = id => evaluate(`document.getElementById('${id}').textContent`);
    try {
        await cdp.send('Page.navigate', { url: `${url}/config` });
        await wait("typeof AppState !== 'undefined' && Boolean(AppState.loadedConfigFile) && document.getElementById('pageNotice').hidden", 'application');

        // a starter machine, its files, the check
        await evaluate("window.confirm = () => true; window.prompt = () => 'machine.yaml'; newFrom3dTemplate('machine')");
        await wait("AppState.loadedConfigFile === 'machine.yaml' && document.body.dataset.dimension === '3'", 'the starter configuration');
        await evaluate("switchTab('run')");
        await wait("document.querySelectorAll('#model3dFiles button').length > 0 && /^3D solver /.test(document.getElementById('model3dSolver').textContent)", 'the model files');
        assert.equal(await evaluate("document.getElementById('uploadedImage').closest('.panel').offsetHeight + document.getElementById('previewGrid').offsetHeight"), 0, 'no 2D parts');
        assert.equal(await evaluate("[...document.querySelectorAll('#model3dFiles button')].map(b => b.textContent).join()"), 'Parts,Show in 3D');
        await click('#model3dFiles', 'Parts');
        await wait("document.querySelectorAll('#model3dContents tbody tr').length === 10", 'the parts of the section');
        assert.match(await text('model3dContents'), /air-gap band can lie: .*10 to 10\.5 mm/);
        await evaluate('checkModel3d()');
        assert.match(await text('model3dCheck'), /are readable.*3 steps, linear.*coil_C_neg/s);
        await picture('check');

        // the iron loss of the three steps, as if they were a period; saved like an edit by hand
        await evaluate("(e => { e.setValue(e.getValue().replace('mu_r: 1000}', 'mu_r: 1000, iron_loss: {c1: 180, c2: 1.2, k: 1.8}}') + 'iron_loss: {period: 0.02}\\n', -1); return saveConfig(); })(AppState.aceEditor)");

        // mesh only, then the run: jobs without an image
        const run = async action => {
            await evaluate(`${action}()`);
            const job = await until(async () => {
                const { jobs } = await evaluate("fetch('/api/jobs?userId=' + AppState.userId).then(r => r.json())"), job = jobs[0];
                if (['failed', 'interrupted', 'cancelled'].includes(job?.status)) throw Error(JSON.stringify(job));
                return job?.status === 'completed' ? job : null;
            }, `${label}: ${action}`, 120000);
            await evaluate('JobsPanel.refresh()');
            return job;
        };
        const mesh = await run('runMeshOnly');
        assert.deepEqual([mesh.dimension, mesh.meshOnly, mesh.modelName], [3, true, 'example_machine.json']);
        const fields = await run('runSolver');
        assert.deepEqual([fields.dimension, Boolean(fields.meshOnly), fields.converged], [3, false, true]);
        await viewer({ evaluate, wait, picture, click, text, cdp }, mesh, fields);
        assert.deepEqual(cdp.errors, [], `${label}: uncaught errors`);
        return (await cdp.send('Browser.getVersion')).product;
    } catch (error) {
        await picture('failure').catch(() => {});
        console.error(label, JSON.stringify(cdp.errors), await evaluate("['solverStatus', 'model3dStatus', 'configStatus', 'model3dCheck'].map(id => document.getElementById(id).textContent).join(' | ')").catch(() => ''));
        throw error;
    } finally {
        await cdp.send('Browser.close').catch(() => {});
        cdp.close();
        await stop(child);
    }
}

// The 3D view: the mesh of a run without fields, the fields, a model file.
async function viewer({ evaluate, wait, picture, click, text, cdp }, mesh, fields) {
    const ready = what => wait("document.getElementById('view3dHint').hidden && document.getElementById('view3dStatus').textContent === '' && document.querySelectorAll('#view3dParts li').length > 0", what);
    const set = (id, value, event = 'change') => evaluate(`(e => { if (e.type === 'checkbox') e.checked = ${JSON.stringify(value)}; else e.value = ${JSON.stringify(value)}; e.dispatchEvent(new Event('${event}')); })(document.getElementById('view3d${id}'))`);
    // the share of the picture that is not background, and how many colours it has
    const seen = async () => {
        await evaluate("document.getElementById('view3dCanvas').scrollIntoView({ block: 'nearest' })");
        const clip = await evaluate("(b => ({ x: b.left + 4, y: b.top + 4, width: b.width - 260, height: b.height - 120, scale: .25 }))(document.getElementById('view3dCanvas').getBoundingClientRect())");
        const { data } = await cdp.send('Page.captureScreenshot', { format: 'png', clip });
        return evaluate(`(async () => {
            const image = await createImageBitmap(await (await fetch('data:image/png;base64,${data}')).blob()), at = Object.assign(document.createElement('canvas'), { width: image.width, height: image.height }).getContext('2d');
            at.drawImage(image, 0, 0);
            const { data } = at.getImageData(0, 0, image.width, image.height), colours = new Set(); let drawn = 0;
            for (let k = 0; k < data.length; k += 4) if (Math.min(data[k], data[k + 1], data[k + 2]) < 235) { ++drawn; colours.add(data[k] >> 5 << 6 | data[k + 1] >> 5 << 3 | data[k + 2] >> 5); }
            return [drawn / (data.length / 4), colours.size];
        })()`);
    };

    await wait("/^Last run: machine\\.yaml, .*Show in 3D$/.test(document.getElementById('lastRun').textContent)", 'the last run on the run page');
    await evaluate("switchTab('jobs')");
    await wait("document.querySelectorAll('#analysisJobs tr').length === 2", 'the finished jobs');
    await evaluate("[...document.querySelectorAll('#analysisJobs tr')].find(r => /mesh only/.test(r.textContent)).querySelector('button').click()");
    await ready('the mesh');
    assert.equal(await evaluate('location.pathname + location.search'), `/view3d?result=${mesh.resultId.split('/')[1]}`);
    assert.match(await text('view3dMeshText'), /nodes, \d+ prisms/);
    await wait("document.querySelectorAll('#view3dWorst tbody tr').length === 10", 'the worst elements');
    assert.equal(await evaluate("document.querySelectorAll('#view3dHistogram .bar').length"), 20);
    const [share, colours] = await seen();
    assert.ok(share > .1 && colours > 3, `the model is drawn: ${share}, ${colours} colours`);
    await picture('mesh');
    await set('Colour', 'metric:shape'); await set('Filter', true); await set('Limit', '0.7');
    await wait("!document.getElementById('view3dLegend').hidden", 'the legend');
    await wait("/^[1-9]\\d* elements?$/.test(document.getElementById('view3dFilterCount').textContent)", 'only the poor elements');
    await until(async () => (await seen())[0] < share * .92, 'the others are gone');
    await picture('quality');
    await set('Filter', false);
    await evaluate("document.querySelector('#view3dWorst button').click()");
    await wait("!document.getElementById('view3dElement').hidden && /Shape/.test(document.getElementById('view3dElementData').textContent)", 'the worst element');

    // the fields of the run: steps, colours, a cut, an element under the pointer
    await evaluate(`(s => { s.value = 'result:${fields.resultId.split('/')[1]}'; s.dispatchEvent(new Event('change')); })(document.getElementById('view3dSource'))`);
    await wait("!document.getElementById('view3dSteps').hidden && document.getElementById('view3dStatus').textContent === ''", 'the fields');
    await set('Colour', 'field:B');
    await wait("/flux density B \\[T\\]/.test(document.getElementById('view3dLegend').textContent)", 'the flux density');
    // grey, the middle of the colours of a component, is zero
    await set('Component', 'x');
    await wait("(([, , low, high]) => high.textContent !== '' && low.textContent === '-' + high.textContent && /, x \\[T\\]/.test(document.getElementById('view3dLegend').textContent))([...document.getElementById('view3dLegend').children])", 'the x component');
    await set('Component', 'magnitude');
    await set('Cut', 'z');
    await click('.view3d-views', 'Z');
    await click('.view3d-bar', '▶');
    await wait("/^step 1, 5°$/.test(document.getElementById('view3dStepText').textContent) && document.getElementById('view3dStatus').textContent === ''", 'the next step');
    const [x, y] = await evaluate("(b => [b.left + b.width / 2, b.top + b.height / 2])(document.getElementById('view3dCanvas').getBoundingClientRect())");
    for (const type of ['mousePressed', 'mouseReleased']) await cdp.send('Input.dispatchMouseEvent', { type, x, y, button: 'left', clickCount: 1 });
    await wait("/flux density B.* T/.test(document.getElementById('view3dElementData').textContent)", 'the element under the pointer');
    await until(async () => (await seen())[1] > 5, 'field colours');
    assert.equal(await evaluate("document.querySelectorAll('#view3dTorque path').length"), 1);
    // the forces of the step shown, and one of them over the steps
    assert.deepEqual(await evaluate("[document.getElementById('view3dForces').hidden, document.querySelectorAll('#view3dForceTable tbody tr').length > 1, document.querySelectorAll('#view3dForceChart path').length]"), [false, true, 1]);
    assert.match(await text('view3dForceNote'), /^Step 1, rotor at 5°/);
    await set('ForceValue', '0');
    assert.match(await text('view3dForceChart'), /^Force x on .+ \[N\] over the rotor angle/);
    await picture('field');
    // the iron loss of the run: its table, and its density as a field
    assert.equal(await evaluate("document.getElementById('view3dLoss').hidden"), false);
    assert.deepEqual(await evaluate("[...document.querySelectorAll('#view3dLossTable tbody tr')].map(r => r.children[0].textContent)"), ['iron']);
    assert.match(await text('view3dLossNote'), /3 steps, 0 to 2/);
    await set('Colour', 'field:loss_density');
    await wait("/iron loss density \\[W\\/m³\\]/.test(document.getElementById('view3dLegend').textContent) && document.getElementById('view3dStatus').textContent === ''", 'the density of the iron loss');
    await picture('loss-density');
    await evaluate("document.getElementById('view3dLoss').scrollIntoView({ block: 'center' })");
    await picture('loss');
    await evaluate("document.getElementById('view3dForces').scrollIntoView({ block: 'center' })");
    await picture('forces');

    // a model file, from Files; the address leads back to it
    await evaluate("switchTab('files')");
    await wait("[...document.querySelectorAll('.user-file-item[data-category=models] button')].some(b => b.textContent === 'Show in 3D')", 'the model in Files');
    await evaluate("[...document.querySelectorAll('.user-file-item[data-category=models] button')].find(b => b.textContent === 'Show in 3D').click()");
    await ready('the model');
    assert.equal(await evaluate("document.querySelectorAll('#view3dParts li').length"), 11); // ten parts and the air
    assert.equal(await evaluate("document.getElementById('view3dQualityBody').hidden"), true);
    await picture('model');
    // the notice while it is read; Cancel leaves an empty view, choosing the model again shows it
    const choose = "(s => { s.value = [...s.options].find(o => o.value.startsWith('model:')).value; s.dispatchEvent(new Event('change')); })(document.getElementById('view3dSource'))";
    const state = "[document.getElementById('view3dLoading').offsetHeight > 300, document.getElementById('view3dHint').hidden, document.querySelector('#view3dLoading strong').textContent, location.search]";
    await evaluate("window.ended = 0; { const end = Worker.prototype.terminate; Worker.prototype.terminate = function () { ++window.ended; return end.call(this); }; }");
    assert.deepEqual(await evaluate(`${choose}; ${state}`), [true, true, 'Loading example_machine.json', '?model=example_machine.json']);
    await evaluate("document.getElementById('view3dCancel').click()");
    await wait("document.getElementById('view3dLoading').hidden && !document.getElementById('view3dHint').hidden", 'the empty view');
    assert.equal(await evaluate('window.ended'), 1, 'Cancel ends the calculation');
    await evaluate("window.told = []; new MutationObserver(() => told.push(document.querySelector('#view3dLoading span').textContent)).observe(document.querySelector('#view3dLoading span'), { childList: true })");
    // the second choice replaces the first one
    await evaluate(`${choose}; ${choose}`);
    await ready('the model after a cancelled one');
    assert.equal(await evaluate("document.getElementById('view3dLoading').hidden"), true);
    assert.deepEqual(await evaluate("[/^Waiting/, /^Receiving the model: \\d+ kB of \\d+ kB$/, /^Preparing/].map(text => told.some(t => text.test(t)))"), [true, true, true]);
    await cdp.send('Page.reload');
    await wait("typeof AppState !== 'undefined' && document.getElementById('tab-view3d').classList.contains('active')", 'the page again');
    await ready('the model of the address');
}

async function main() {
    for (const key of ['--solver3d', '--artifacts', '--chrome']) assert.ok(argument(key), `Missing ${key}`);
    const root = path.resolve(argument('--artifacts'), `browser3d-${Date.now()}`), solver3d = path.resolve(argument('--solver3d'));
    const server = await application(path.resolve(__dirname, '../..'), root, { SOLVER3D_PATH: solver3d, SOLVER_PATH: solver3d, OMP_NUM_THREADS: '4' });
    try {
        const runs = await Promise.allSettled(['chrome', 'edge'].filter(name => argument(`--${name}`)).map(name => drive(argument(`--${name}`), name, server, root)));
        const failed = runs.find(run => run.status === 'rejected');
        if (failed) throw failed.reason;
        console.log(`PASS: 3D browser checks in ${runs.map(run => run.value).join(', ')}. Artifacts: ${root}`);
    } finally { await server.close(); }
}
main().catch(error => { console.error(error.stack); process.exitCode = 1; });
