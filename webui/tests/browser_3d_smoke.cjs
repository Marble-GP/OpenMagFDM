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
        await evaluate("window.confirm = () => true; window.prompt = () => 'machine.yaml'; (s => { s.value = 'machine'; s.dispatchEvent(new Event('change')); })(document.getElementById('template3dSelect'))");
        await wait("AppState.loadedConfigFile === 'machine.yaml' && document.body.dataset.dimension === '3'", 'the starter configuration');
        await evaluate("switchTab('run')");
        await wait("document.querySelectorAll('#model3dFiles button').length > 0 && /^3D solver /.test(document.getElementById('model3dSolver').textContent)", 'the model files');
        assert.equal(await evaluate("document.getElementById('uploadedImage').closest('.panel').offsetHeight + document.getElementById('previewGrid').offsetHeight"), 0, 'no 2D parts');
        await click('#model3dFiles', 'Parts');
        await wait("document.querySelectorAll('#model3dContents tbody tr').length === 10", 'the parts of the section');
        assert.match(await text('model3dContents'), /air-gap band can lie: .*10 to 10\.5 mm/);
        await evaluate('checkModel3d()');
        assert.match(await text('model3dCheck'), /are readable.*3 steps, linear.*coil_C_neg/s);
        await picture('check');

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
