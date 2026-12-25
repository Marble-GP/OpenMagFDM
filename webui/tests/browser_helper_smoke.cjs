'use strict';
// Explicit integration test: the assistant in real browsers with a copy of the application, connected to a stand-in for a
// language model service. No model is needed and nothing leaves this computer. Not part of npm test.
// node tests/browser_helper_smoke.cjs --artifacts FOLDER --chrome PATH [--edge PATH]
const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const { delay, until, launch, stop, application } = require('./helpers/browser.cjs');
const { KEY, standIn } = require('./helpers/service-stand-in.cjs');
const argument = key => { const k = process.argv.indexOf(key); return k < 0 ? null : process.argv[k + 1]; };
const repository = path.resolve(__dirname, '../..');

const ready = { role: 'assistant', content: null, tool_calls: [{ id: 'c', type: 'function', function: { name: 'ready', arguments: '{"number":7}' } }] };
// What the model does when it is told to: [the words of the message, its task, the tool, its input].
const ORDERS = [
    ['Write a configuration', 'configuration', 'yaml_draft', { start: 'cartesian', edits: [{ path: 'mesh.dx', value: 0.002 }] }],
    ['Make dy smaller', 'configuration', 'yaml_draft', { start: 'draft', edits: [{ path: 'mesh.dy', value: 0.0005 }] }],
    ['Rename the picture', 'operation', 'files_rename', { id: 'images/motor.png', targetId: 'images/rotor.png' }],
    ['Rename the configuration', 'operation', 'files_rename', { id: 'configs/new_config.yaml', targetId: 'configs/coil.yaml' }]
];
const order = text => ORDERS.find(([words]) => text.includes(words));
function act(body) {
    const { role, content } = body.messages.at(-1), found = role === 'user' && order(content);
    if (!found) return role === 'tool' && { parts: ['Done.'] };
    const [, , name, { start, ...input }] = found, offered = body.tools.find(tool => tool.function.name === name).function.parameters.properties;
    return { calls: [{ name, input: offered.start ? { start, ...input } : input }] };
}
const answer = (body, message) => body.stream ? act(body) || { parts: ['Lengths are given in **metres**: ', '`dr` and `r_start` too.'], usage: { prompt_tokens: 5200, completion_tokens: 40 } }
    : { json: body.tools && body.model !== 'no-tools' ? { ...message(''), choices: [{ index: 0, message: ready, finish_reason: 'tool_calls' }] } : message('ready') };

async function drive(exe, label, artifacts) {
    // The settings of the assistant count for the whole server, so each browser has one of its own.
    const root = path.join(artifacts, label), service = await standIn({ refuses: ['max_tokens'], names: ['answer-large', 'answer-mini', 'no-tools'], answer, sort: text => order(text)?.[1] ?? 'question', about: text => /^Make/.test(text) ? 'file' : 'manuals' });
    await fs.cp(path.join(repository, 'docs'), path.join(root, 'app', 'docs'), { recursive: true });
    const server = await application(repository, root, {}), { child, cdp } = await launch(exe, path.join(root, 'profile'));
    const { evaluate } = cdp, wait = (expression, what) => until(() => evaluate(expression), `${label}: ${what}`, 20000);
    const picture = async name => fs.writeFile(path.join(artifacts, `${label}-${name}.png`), Buffer.from((await cdp.send('Page.captureScreenshot', { format: 'png' })).data, 'base64'));
    const size = (width, height) => cdp.send('Emulation.setDeviceMetricsOverride', { width, height, deviceScaleFactor: 1, mobile: false });
    const press = text => evaluate(`(() => { const button = [...document.querySelectorAll('#helperPanel button')].findLast(b => b.textContent.trim() === ${JSON.stringify(text)} && b.getClientRects().length); if (!button) throw Error('There is no button ${text}'); button.click(); })()`);
    const choose = place => evaluate(`(radio => { radio.focus(); radio.click(); })(document.querySelector('input[name=helperPlace][value=${place}]'))`);
    const fill = (index, value) => evaluate(`(input => { input.value = ${JSON.stringify(value)}; input.dispatchEvent(new Event('input', { bubbles: true })); })(document.querySelectorAll('.helper-service .helper-field input')[${index}])`);
    const request = (place, method, body) => evaluate(`fetch('/api/helper/${place}', ${JSON.stringify(method ? { method, headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) } : {})}).then(r => r.json())`);
    const setup = "document.querySelector('.helper-settings').innerText", shown = "!document.querySelector('.helper-settings').hidden", goes = "document.querySelector('.helper-goes').innerText";
    const failure = pattern => `${pattern}.test(document.querySelector('.helper-service .helper-error')?.textContent)`;
    const say = async text => {
        await evaluate(`(() => { document.querySelector('.helper-form textarea').value = ${JSON.stringify(text)}; document.querySelector('.helper-form').requestSubmit(); })()`);
        await delay(150);
        await wait("document.querySelector('.helper-form .btn-primary').textContent === 'Send'", text);
        return evaluate("[...document.querySelectorAll('.helper-answer')].at(-1).innerText");
    };
    const fits = async what => assert.equal(await evaluate("(e => e.scrollWidth - e.clientWidth)(document.querySelector('.helper-settings'))"), 0, `${label}: ${what} is as wide as the panel`);
    try {
        await size(1440, 1000);
        await cdp.send('Page.navigate', { url: `${server.url}/config` });
        await wait("typeof AppState !== 'undefined' && Boolean(AppState.loadedConfigFile) && Boolean(document.querySelector('.helper-setup button'))", 'application');
        await evaluate('window.confirm = () => true');
        await press('Turn on');
        await wait(`${setup}.includes('First, the program')`, 'the way to a model on this computer');

        // ---- connecting ----
        await choose('service');
        await wait("Boolean(document.querySelector('.helper-service'))", 'the form');
        assert.equal(await evaluate('document.activeElement.value'), 'service', 'the focus stays');
        assert.equal((await request('status')).place, 'local', 'looking changes nothing');
        await fits('the form');
        await fill(0, 'api.example.com');
        await press('Check connection');
        await wait(failure('/^Address/'), 'an address that is none');
        await fill(0, service.url);
        await fill(1, 'wrong');
        await press('Check connection');
        await wait(failure('/does not accept the API key/'), 'a wrong key');
        await fill(1, KEY);
        await press('Check connection');
        await wait(`${setup}.includes('offers 3 models')`, 'the list of models');
        assert.equal(await evaluate("[...document.querySelectorAll('#helperServiceModels option')].map(o => o.value).join()"), 'answer-large,answer-mini,no-tools');
        await evaluate("document.querySelector('.helper-check input')?.click()"); // no download in a test
        await fill(2, 'no-tools');
        await press('Use this service');
        await wait(`${setup}.includes('did not use a tool')`, 'a model without tools');
        assert.equal((await request('status')).place, 'local', 'not before the user has read it');
        await picture('service');
        await fill(2, 'answer-mini');
        await press('Use this service');
        await wait(`!(${shown})`, 'the conversation');

        // ---- a conversation ----
        assert.equal(await evaluate(goes), `Messages and what the assistant reads go to ${service.host}`);
        assert.match(await say('Which unit has dr?'), /metres/);
        await picture('answer');
        const status = await request('status');
        assert.deepEqual([status.place, status.service, status.install], ['service', { url: service.url, model: 'answer-mini', key: true }, null]);
        assert.ok(!JSON.stringify(status).includes(KEY) && !(await evaluate('document.documentElement.outerHTML')).includes(KEY));

        // ---- the limit of the day ----
        await press('Settings');
        await wait(`${shown} && ${setup}.includes('of 500,000 tokens')`, 'the settings');
        assert.equal(await evaluate("document.querySelectorAll('.helper-service input')[1].value"), '');
        // the saved key belongs to the address with its protocol
        const promised = "document.querySelector('.helper-service input[type=password]').placeholder";
        assert.match(await evaluate(promised), /^Saved/);
        await fill(0, service.url.replace('http:', 'https:'));
        assert.equal(await evaluate(promised), '');
        await fill(0, service.url);
        assert.match(await evaluate(promised), /^Saved/);
        await evaluate("document.querySelector('.helper-service input[type=number]').value = 10000");
        await press('Save limit');
        await wait(`${setup}.includes('of 10,000 tokens')`, 'the new limit');
        await choose('local');
        await wait(`${setup}.includes('First, the program')`, 'the other place');
        assert.equal((await request('status')).place, 'service');
        await press('Back');
        await say('And lz?');
        assert.match(await say('And r_end?'), /10,000 tokens/);
        assert.equal(await evaluate("document.querySelector('.helper-form textarea').value"), 'And r_end?', 'the text comes back');

        // ---- another administrator changes the service meanwhile ----
        await request('settings', 'PUT', { tokensPerDay: 0 });
        await request('service', 'PUT', { url: service.url.replace('127.0.0.1', 'localhost'), model: 'answer-large', key: KEY });
        const sent = service.requests.length;
        assert.match(await say('Is mu_r a formula?'), /now works with localhost/);
        assert.equal(service.requests.length, sent, 'nothing was sent');
        await wait(`${goes}.includes('localhost')`, 'the new place');
        assert.equal(await evaluate("document.querySelector('.helper-form textarea').value"), 'Is mu_r a formula?');
        assert.match(await say('Is mu_r a formula?'), /metres/);

        // ---- a new configuration, then a change of what the user has made of it ----
        await say('Write a configuration of a coil');
        await press('Save and open');
        await wait("AppState.loadedConfigFile === 'new_config.yaml'", 'the new configuration in the editor');
        await evaluate("AppState.aceEditor.session.insert({ row: 0, column: 0 }, '# by hand\\n')");
        await say('Make dy smaller');
        assert.equal(await evaluate("[...document.querySelectorAll('.helper-request h3')].at(-1).textContent"), 'Change new_config.yaml', 'the change is about the editor');
        await press('Apply and save');
        await wait("[...document.querySelectorAll('.helper-request')].at(-1).innerText.includes('Applied and saved')", 'the change');
        assert.match(await evaluate('AppState.aceEditor.getValue()'), /^# by hand\n[^]*dx: 0\.002[^]*dy: 0\.0005/);

        // ---- the pages go on with what the assistant renames ----
        await evaluate(`(async () => {
            const canvas = Object.assign(document.createElement('canvas'), { width: 8, height: 8 }), files = new DataTransfer(), input = document.getElementById('imageUpload');
            canvas.getContext('2d').fillRect(0, 0, 8, 8);
            files.items.add(new File([await new Promise(done => canvas.toBlob(done))], 'motor.png', { type: 'image/png' }));
            await (await import('/js/router.js')).switchTab('run');
            input.files = files.files;
            input.dispatchEvent(new Event('change', { bubbles: true }));
        })()`);
        await wait("AppState.uploadedImageFilename === 'motor.png'", 'the image');
        for (const [text, there] of [
            ['Rename the picture', "AppState.uploadedImageFilename === 'rotor.png' && document.getElementById('imageSelect').value === 'rotor.png'"],
            ['Rename the configuration', "AppState.loadedConfigFile === 'coil.yaml' && document.getElementById('configFileSelect').value === 'coil.yaml'"]
        ]) {
            await say(text);
            await press('Approve');
            await wait(there, text);
            await wait("document.querySelector('.helper-form .btn-primary').textContent === 'Send'", 'the end of the answer');
        }

        // ---- a narrow window, and the end ----
        await size(390, 844);
        await delay(300);
        await evaluate("document.querySelector('.helper-strip').click()");
        await delay(500);
        await press('Settings');
        await wait(shown, 'the settings in a narrow window');
        assert.equal(await evaluate("document.querySelector('input[name=helperPlace]:checked').value"), 'service', 'they begin with the place in use');
        await fits('the settings in a narrow window');
        await picture('narrow');
        await press('Remove the service');
        await wait(`${setup}.includes('First, the program')`, 'the service is gone');
        const { place, service: left } = await request('status');
        assert.deepEqual([place, left], ['local', null]);
        assert.deepEqual(cdp.errors.map(error => error.exception?.description || error.text), []);
        return (await cdp.send('Browser.getVersion')).product;
    } catch (error) { await picture('failure').catch(() => {}); throw error; }
    finally { cdp.close(); await stop(child); await server.close(); service.close(); }
}

async function main() {
    for (const key of ['--artifacts', '--chrome']) assert.ok(argument(key), `Missing ${key}`);
    const artifacts = path.resolve(argument('--artifacts'), `helper-${Date.now()}`);
    const runs = await Promise.allSettled(['chrome', 'edge'].filter(name => argument(`--${name}`)).map(name => drive(argument(`--${name}`), name, artifacts)));
    const failed = runs.find(run => run.status === 'rejected');
    if (failed) throw failed.reason;
    console.log(`PASS: the assistant with a service in ${runs.map(run => run.value).join(', ')}. Artifacts: ${artifacts}`);
}
main().catch(error => { console.error(error.stack); process.exitCode = 1; });
