'use strict';
// The parts the pages share: names of results, numbers of a configuration, manuals, the look of the plots, what is remembered.
const test = require('node:test'), assert = require('node:assert/strict'), fs = require('node:fs/promises'), path = require('node:path'), os = require('node:os'), vm = require('node:vm');
const yaml = require('js-yaml'), core = require('../public/workspace-core'), schema = require('../public/yaml-schema.json');
const { declarations, evaluate, moduleScript } = require('./helpers/ui-source.cjs');
const { resultOrigin, jobsByResult } = require('../automation/result-origin');
const plain = value => JSON.parse(JSON.stringify(value));

class Element {
    constructor(tag = 'div') { Object.assign(this, { tag, children: [], dataset: {}, style: {}, hidden: false }); }
    get textContent() { return this.children.map(child => typeof child === 'string' ? child : child.textContent).join(''); }
    set textContent(value) { this.children = [String(value)]; }
    append(...nodes) { this.children.push(...nodes); }
    replaceChildren(...nodes) { this.children = nodes; }
    get lastChild() { return this.children.at(-1); }
    outline() { return `<${this.tag}>${this.children.map(child => typeof child === 'string' ? child : child.outline()).join('')}</${this.tag}>`; }
}
const page = (more = {}) => vm.createContext({ AppState: { userId: 'wa', results: [] }, console, document: { createElement: tag => new Element(tag), createTextNode: String }, ...more });

test('the origin of a result is read from its folder: configuration, end of the analysis, notes', async t => {
    const base = await fs.mkdtemp(path.join(await fs.realpath(os.tmpdir()), 'omfdm-origin-'));
    t.after(() => fs.rm(base, { recursive: true, force: true }));
    const folder = async (name, files) => { const at = path.join(base, name); await fs.mkdir(at); for (const [file, text] of Object.entries(files)) await fs.writeFile(path.join(at, file), text); return at; };
    const made = await folder('output_webui_1', { 'run-inputs.json': JSON.stringify({ files: [{ id: 'images/m.png' }, { id: 'configs/motor.yaml' }] }), 'description.txt': ' first run \n', 'conditions.json': '{}' });
    const when = new Date('2026-12-01T10:00:00Z');
    await fs.utimes(path.join(made, 'conditions.json'), when, when);
    assert.deepEqual(await resultOrigin(made), { config: 'motor.yaml', finished: when.toISOString(), description: 'first run' });
    assert.equal((await resultOrigin(made, { finished: '2026-12-02T00:00:00Z' })).finished, '2026-12-02T00:00:00.000Z');
    // of a version before the job service, and with a damaged file
    const old = await folder('output_20250304_050607', { 'run-inputs.json': '{' });
    assert.deepEqual(await resultOrigin(old), { config: null, finished: new Date(2025, 2, 4, 5, 6, 7).toISOString(), description: '' });
    assert.equal(jobsByResult([{ resultPath: 'outputs/wa/a', jobId: 1 }, { jobId: 2 }]).get('outputs/wa/a').jobId, 1);
    assert.equal(jobsByResult(undefined).size, 0);
});

test('results are named by configuration, time and steps', () => {
    const context = page();
    evaluate(context, 'core/names.js');
    const given = 'output_webui_01234567-89ab-cdef-0123-456789abcdef', now = new Date(), today = new Date(now.getFullYear(), now.getMonth(), now.getDate(), 9, 5);
    const name = (result, options) => context.resultName(result, options);
    assert.equal(name({ name: given, config: 'motor.yaml', finished: today.toISOString(), steps: 6 }), 'motor.yaml, 09:05, 6 steps');
    assert.equal(name({ name: given, config: 'motor.yaml', finished: '2020-03-04T05:06:07', steps: 1 }), 'motor.yaml, 4 Mar 2020 05:06, 1 step');
    assert.equal(name({ name: 'skewed rotor', config: 'motor.yaml', finished: today.toISOString(), steps: 0 }), 'skewed rotor, 09:05, no fields');
    assert.equal(name({ name: given, config: null, finished: null, steps: 2 }, { count: false }), given);
    assert.equal(context.when(null), ''); assert.equal(context.when('nonsense'), '');
    context.AppState.results = [{ path: 'outputs/wa/' + given, name: given, config: 'a.yaml', finished: today.toISOString(), steps: 3 }];
    assert.equal(context.resultLabel('outputs/wa/' + given), 'a.yaml, 09:05, 3 steps');
    assert.equal(context.resultLabel('outputs/wa/other'), 'other');
});

test('numbers of a configuration are evaluated without running what the file says', () => {
    const context = page();
    evaluate(context, 'core/formula.js');
    const value = (text, variables) => context.formulaValue(text, variables);
    assert.equal(value(3), 3); assert.equal(value('0.5e-3'), 5e-4); assert.equal(value('2*(1+3)^2'), 32);
    assert.ok(Math.abs(value('2*pi/6') - Math.PI / 3) < 1e-12);
    assert.equal(value('$n*2', { n: '$p + 1', p: 2 }), 6); assert.equal(value('${n}*2', { n: 4 }), 8);
    for (const text of ['$step*2', '$H', 'sin(1)', 'process.exit()', '1;2', '1,2', '', 'pi()', '1 2', 'a'.repeat(9), null, true, [1]]) assert.equal(value(text), null, String(text));
    assert.equal(value('$a', { a: '$a' }), null, 'a variable of itself'); assert.equal(value('$constructor', {}), null);
    assert.equal(value('1/0'), null);
    // the order of the solver, which is not that of JavaScript
    for (const [text, result] of [['2^3^2', 64], ['2**3**2', 64], ['-2^2', 4], ['5-2^2', 1], ['5*-2^2', 20], ['2^-2', 0.25], ['--3', 3], ['8/4/2', 1], ['7-4-2', 1], ['-(1+2)*3', -9], ['1e3/2.5E+2', 4], ['.5+1.', 1.5]]) assert.equal(value(text), result, text);
    for (const text of ['4//2', '(1+2', '1+2)', '2(3)', '()', '1+', '*2', '1.2.3', '1/*2*/', '('.repeat(1e5)]) assert.equal(value(text), null, text.slice(0, 9));
});

test('the run card says what will run in words and evaluated numbers', () => {
    const context = page({ jsyaml: yaml });
    evaluate(context, 'core/formula.js');
    vm.runInContext(moduleScript('run/review.js'), context);
    const review = (text, image = null) => {
        context.given = image; vm.runInContext('image = given', context);
        const doc = yaml.load(text);
        return Object.fromEntries(plain(context.reviewOf(doc, core.inspect(text, schema, yaml).summary)).map(([label, ...value]) => [label, value.filter(part => part !== null)]));
    };
    const linear = review('coordinate_system: cartesian\nmesh: {dx: 0.5e-3, dy: 0.5e-3}\nvariables: {N: 6}\nmaterials: {air: {rgb: [255,255,255]}, iron: {rgb: [1,2,3]}}\ntransient: {enabled: true, total_steps: $N}\n', { colours: new Set([0xffffff, 0x010203, 0x0a0b0c]) });
    assert.deepEqual(linear.Method, ['Finite differences']); assert.deepEqual(linear.Coordinates, ['Cartesian, 0.5 mm per pixel']);
    assert.deepEqual(linear.Steps, ['6']); assert.deepEqual(linear.Nonlinear, ['Off']);
    assert.deepEqual(linear.Materials, ['1 of 3 colours of the image have none: #0a0b0c', 'warn']);
    const polar = review('coordinate_system: polar\npolar_domain: {r_start: 0.02, r_end: 0.05, theta_range: pi/6}\nmaterials: {air: {rgb: [255,255,255]}}\nnonlinear_solver: {enabled: true, tolerance: 1e-4}\n', { colours: new Set([0xffffff]) });
    assert.deepEqual(polar.Coordinates, ['Polar, r 20 to 50 mm, 30°']); assert.deepEqual(polar.Steps, ['1, nothing moves']);
    assert.deepEqual(polar.Materials, ['The only colour of the image has one']); assert.match(polar.Nonlinear[0], /^On.*tolerance 0\.0001$/);
    assert.deepEqual(plain(context.reviewOf({}, null)), []);
    // as the solver reads them: on unless it is turned off, and the booleans of YAML 1.1
    const nonlinear = (material, rest = '') => review(`materials: {iron: {rgb: [1,2,3], ${material}}}\n${rest}`).Nonlinear[0];
    for (const material of ['"B-H": [[0, 1], [0, 1]]', 'preset: steel', 'mu_r: [[0, 1], [9, 8]]', 'mu_r: "100/(1+$H)"']) assert.equal(nonlinear(material), 'By the materials', material);
    assert.equal(nonlinear('mu_r: "$m"', 'variables: {m: 500}\n'), 'Off'); assert.equal(nonlinear('preset: steel', 'nonlinear_solver: {enabled: false}\n'), 'Off');
    assert.equal(nonlinear('preset: steel', 'nonlinear_solver: {tolerance: 1e-3}\n'), 'By the materials, tolerance 0.001');
    assert.equal(nonlinear('mu_r: 1', 'nonlinear_solver: {enabled: yes}\n'), 'On');
    assert.deepEqual(review('materials: {}\ntransient: {enabled: on, total_steps: 5}\n').Steps, ['5']);
});

test('the manuals are listed and served by name, and nothing else is', async t => {
    const express = require('express'), app = express(), { installManualRoutes } = require('../automation/reference');
    installManualRoutes(app, path.join(__dirname, '../..'));
    const server = await new Promise(resolve => { const made = app.listen(0, '127.0.0.1', () => resolve(made)); });
    t.after(() => new Promise(resolve => server.close(resolve)));
    const url = `http://127.0.0.1:${server.address().port}/api/manuals`;
    const { success, manuals } = await (await fetch(url)).json();
    assert.equal(success, true); assert.ok(manuals.length >= 6); assert.ok(manuals.every(({ document, title }) => /\.md$/.test(document) && title));
    const text = await fetch(`${url}/OPERATIONS.md`);
    assert.match(text.headers.get('content-type'), /text\/markdown/); assert.match(await text.text(), /^# /);
    for (const name of ['README.md', '..%2FREADME.md', '..%2F..%2Fwebui%2Fpackage.json', 'development%2Fx.md']) assert.equal((await fetch(`${url}/${name}`)).status, 404, name);
});

test('a manual becomes page elements, and nothing in it becomes markup', async () => {
    const context = page();
    evaluate(context, 'core/markdown.js');
    const outline = (text, link = target => target) => context.render(text, link).map(element => element.outline()).join('');
    assert.equal(outline('# A\n\nOne `a<b` **bold**\nline\n\n- x\n- y\n  - z\n'), '<h2>A</h2><p>One <code>a<b</code> <strong>bold</strong> line</p><ul><li>x</li><li>y<ul><li>z</li></ul></li></ul>');
    assert.equal(outline('1. first\n   ```yaml\n   a: 1\n     b: 2\n   ```\n2. second'), '<ol><li>first<pre>a: 1\n  b: 2</pre></li><li>second</li></ol>');
    assert.equal(outline('| a | b |\n|---|---|\n| 1 | `x\\|y` |'), '<div><table><thead><tr><th>a</th><th>b</th></tr></thead><tbody><tr><td>1</td><td><code>x|y</code></td></tr></tbody></table></div>');
    assert.equal(outline('> note\n> more\n\n---'), '<blockquote>note more</blockquote><hr></hr>');
    const [paragraph] = context.render('<img src=x onerror=alert(1)> [web](https://a.example/) [gone](x.md)', target => target.startsWith('https:') ? target : null);
    assert.equal(paragraph.children[0], '<img src=x onerror=alert(1)> ');
    assert.deepEqual([paragraph.children[1].tag, paragraph.children[1].href, paragraph.children[1].rel], ['a', 'https://a.example/', 'noopener']);
    assert.equal(paragraph.children[3].tag, 'span');
    // Every manual is read to its end, with a heading for each section.
    const { MANUALS, readManual, headings } = require('../automation/reference');
    for (const name of MANUALS) {
        const text = await readManual(path.join(__dirname, '../..'), name), made = context.render(text, target => target);
        assert.equal(made.filter(element => /^h[2-6]$/.test(element.tag)).length, headings(text).length, name);
        assert.equal(made.some(element => element.tag === 'p' && /^(\||```|#{1,6} )/.test(element.textContent)), false, `${name}: markup left in the text`);
    }
});

test('plots share one look: quiet axes, true proportions of the model, a legend above the curves', () => {
    const context = page();
    evaluate(context, 'plots/plot-style.js');
    const style = (...given) => plain(context.plotStyle(...given));
    const map = style([{ type: 'heatmap' }], { title: '|B|', xaxis: { title: 'X [mm]' }, yaxis: { title: { text: 'Y [mm]' } }, margin: { t: 40, l: 5 } }, { tile: true });
    assert.equal(map.title, undefined); assert.deepEqual(map.margin, { t: 10, l: 5 });
    assert.equal(map.xaxis.scaleanchor, 'y'); assert.equal(map.yaxis.constrain, 'domain'); assert.equal(map.xaxis.showgrid, false); assert.equal(map.xaxis.title.text, 'X [mm]');
    assert.equal(style([{ type: 'heatmap' }], { xaxis: { title: 'X [mm]' }, yaxis: { title: 'Y [mm]' } }, { sameScale: false }).xaxis.scaleanchor, undefined);
    assert.equal(style([{ type: 'heatmap' }], { xaxis: { title: 'r [mm]' }, yaxis: { title: 'θ [deg]' } }).xaxis.scaleanchor, undefined, 'an angle has no scale in millimetres');
    const curve = style([{ type: 'scatter' }], { title: 'Torque', showlegend: true, xaxis: { title: 'Step', range: [1, 6] }, yaxis: { title: 'T' } });
    assert.equal(curve.title, 'Torque', 'outside of a tile the title stays'); assert.equal(curve.legend.orientation, 'h'); assert.equal(curve.xaxis.dtick, 1); assert.equal(curve.xaxis.showgrid, undefined);
    assert.deepEqual(style([], { xaxis: { title: 'Step', range: [1, 1] }, yaxis: {} }).xaxis.range, [0.5, 1.5]);
});

function dashboard({ kept = null, steps = 6, forces = [], columns = 12, polar = false } = {}) {
    const stored = { plots: kept }, grid = { column: columns, engine: { nodes: [] }, getColumn: () => grid.column };
    const inserted = [];
    const context = page({
        plotDefinitions: Object.fromEntries(['b_magnitude', 'az_boundary', 'fem_mesh', 'force_x_time', 'force_y_time', 'torque_time'].map(type => [type, {}])),
        recall: name => stored[name], remember: (name, value) => { stored[name] = plain(value); }, getCurrentResultPath: () => 'outputs/wa/run',
        loadForceData: async () => forces.length ? { materials: forces } : null, ResultsWorkspace: { refresh() {}, canAddPlot: () => true },
        insertPlot(type, x, y, w, h) { inserted.push(type); grid.engine.nodes.push({ el: { dataset: { plotType: type } }, x, y, w, h }); },
        removeTile(el) { grid.engine.nodes = grid.engine.nodes.filter(node => node.el !== el); },
    });
    Object.assign(context.AppState, { gridStack: Object.assign(grid, { getColumn: () => grid.column, column: grid.column }), totalSteps: steps, isPolarCoordinates: polar, results: [{ path: 'outputs/wa/run', steps }] });
    // GridStack sets the columns with a function of the name that holds them in this stand-in
    let width = columns;
    grid.getColumn = () => width; grid.column = value => { width = value; };
    vm.runInContext(declarations('COLUMNS', 'arranging', 'layout', 'keepLayout', 'plotsChanged', 'standardPlots', 'arrange', 'opened', 'openPlots'), context);
    return { context, inserted, stored, width: () => width, shown: () => grid.engine.nodes.map(node => node.el.dataset.plotType) };
}
test('the first result shows the plots of the last visit, else the standard ones for what the machine does', async () => {
    const shown = async options => { const f = dashboard(options); await f.context.openPlots(); return f; };
    const force = [{ force_x: 1, force_y: -9 }];
    assert.deepEqual((await shown({ forces: force })).inserted, ['b_magnitude', 'az_boundary', 'force_y_time']);
    assert.deepEqual((await shown({ forces: force, polar: true })).inserted, ['b_magnitude', 'az_boundary', 'torque_time']);
    assert.deepEqual((await shown({ forces: [{ force_x: 5, force_y: 1 }] })).inserted.at(-1), 'force_x_time');
    assert.deepEqual((await shown({ steps: 1, forces: force })).inserted, ['b_magnitude', 'az_boundary']);
    assert.deepEqual((await shown({ steps: 0 })).inserted, ['fem_mesh']);
    const again = await shown({ kept: [{ type: 'torque_time', x: 0, y: 0, w: 12, h: 2 }, { type: 'no_longer_there', x: 0, y: 2, w: 6, h: 3 }] });
    assert.deepEqual(again.inserted, ['torque_time']);
    await again.context.openPlots(); assert.equal(again.inserted.length, 1, 'the next result keeps the plots that are open');
});
test('the standard plots follow the result until someone changes them, and only then they are remembered', async () => {
    const force = [{ force_x: 1, force_y: -9 }];
    const wide = dashboard({ steps: 1, forces: force }); await wide.context.openPlots();
    wide.context.keepLayout();
    assert.equal(wide.stored.plots, null, 'standard plots are not the choice of a user');
    wide.context.AppState.totalSteps = 6; await wide.context.openPlots();
    assert.deepEqual(wide.shown(), ['b_magnitude', 'az_boundary', 'force_y_time']);
    wide.context.AppState.results[0].steps = 0; await wide.context.openPlots();
    assert.deepEqual(wide.shown(), ['fem_mesh']);
    wide.context.insertPlot('torque_time', 0, 4, 6, 3); wide.context.plotsChanged();
    assert.deepEqual(wide.stored.plots, [{ type: 'fem_mesh', x: 0, y: 0, w: 12, h: 4 }, { type: 'torque_time', x: 0, y: 4, w: 6, h: 3 }]);
    wide.context.AppState.results[0].steps = 6; await wide.context.openPlots();
    assert.deepEqual(wide.shown(), ['fem_mesh', 'torque_time']);
    const moved = dashboard({ steps: 1 }); await moved.context.openPlots();
    moved.context.AppState.gridStack.engine.nodes[1].y = 3; moved.context.keepLayout();
    assert.equal(moved.stored.plots[1].y, 3);
    const phone = dashboard({ steps: 1, columns: 1 }); await phone.context.openPlots();
    phone.context.keepLayout();
    assert.equal(phone.stored.plots, null, 'the one column of a phone is not a layout to keep');
    phone.context.insertPlot('torque_time', 0, 3, 6, 3); phone.context.plotsChanged();
    assert.equal(phone.width(), 1); assert.deepEqual(phone.stored.plots.map(plot => plot.type), ['b_magnitude', 'az_boundary', 'torque_time'], 'but the choice of the plots is');
    phone.context.AppState.gridStack.engine.nodes = []; phone.context.plotsChanged();
    assert.deepEqual(phone.stored.plots, []);
});

test('what is remembered belongs to the workspace, and a browser that stores nothing is no error', () => {
    const stored = new Map(), context = page({ localStorage: { getItem: key => stored.get(key) ?? null, setItem: (key, value) => stored.set(key, value), removeItem: key => stored.delete(key) } });
    evaluate(context, 'core/remember.js');
    context.remember('config', 'a.yaml'); assert.equal(context.recall('config'), 'a.yaml');
    context.AppState.userId = 'other'; assert.equal(context.recall('config'), null);
    context.AppState.userId = 'wa'; context.remember('config', null); assert.equal(stored.size, 0);
    context.localStorage = { getItem() { throw Error('denied'); }, setItem() { throw Error('denied'); }, removeItem() { throw Error('denied'); } };
    context.remember('config', 'a.yaml'); assert.equal(context.recall('config'), null);
});

test('the only image of a workspace is opened without a choice, the last one where there are more', () => {
    const opened = (names, last, current = null) => {
        const select = { options: [{ value: '' }, ...names.map(value => ({ value }))], value: '' };
        let loaded = 0;
        const context = page({ recall: () => last, loadSelectedImage: () => { ++loaded; }, document: { getElementById: () => select } });
        context.AppState.uploadedImageFilename = current;
        vm.runInContext(declarations('openLastImage'), context);
        context.openLastImage();
        return loaded ? select.value : null;
    };
    assert.equal(opened(['a.png'], null), 'a.png'); assert.equal(opened(['a.png', 'b.png'], null), null);
    assert.equal(opened(['a.png', 'b.png'], 'b.png'), 'b.png'); assert.equal(opened(['a.png', 'b.png'], 'gone.png'), null);
    assert.equal(opened(['a.png'], null, 'c.png'), null); assert.equal(opened([], null), null);
});

test('an image that could not be uploaded gives way to the one that a run would take', async () => {
    for (const current of ['b.png', null]) {
        let read;
        const elements = {}, element = id => elements[id] ??= { hidden: false, classList: { toggle() {} }, removeAttribute(name) { delete this[name]; } }, said = [];
        const context = page({ document: { getElementById: element }, showStatus: (...given) => said.push(given), FormData: class { append() {} },
            FileReader: class { readAsDataURL() { read = () => this.onload({ target: { result: 'data:c' } }); } }, fetch: async () => ({ ok: false, json: async () => ({ error: 'too large' }) }) });
        context.AppState.uploadedImageFilename = current;
        vm.runInContext(declarations('handleImageUpload', 'showImage'), context);
        const upload = context.handleImageUpload({ target: { files: [{ name: 'c.png' }] } });
        if (current) read(); // before the answer of the server, or after it
        await upload;
        if (!current) read();
        assert.match(said.at(-1)[1], /too large/);
        if (current) assert.match(elements.uploadedImage.src, /^\/uploads\/wa\/b\.png\?/);
        else { assert.equal(elements.uploadedImage.src, undefined); assert.deepEqual([elements.imageTools.hidden, elements.imageDrop.hidden], [true, false]); }
    }
});

test('the last run on the run page follows a renamed result', async () => {
    const line = new Element(), opened = [];
    let tell;
    const context = page({ el: () => line, JobsPanel: { subscribe: listener => { tell = listener; }, openResult: job => opened.push(job.resultId) }, isActive: () => false, jobState: () => ({ text: 'Completed', tone: 'ok' }), jobName: () => 'a.yaml', when: String,
        actionButton: (text, act) => Object.assign(new Element('button'), { act }) });
    vm.runInContext(declarations('followLastRun'), context);
    context.followLastRun();
    for (const resultId of ['results/one', 'results/one', 'results/two']) tell({ jobs: [{ jobId: 1, status: 'completed', completed: true, finished: '2026-12-01T10:00:00Z', resultId }] });
    line.lastChild.act();
    assert.deepEqual(opened, ['results/two']); assert.equal(line.children.length, 2);
});

test('the results menu says how much of the machine a polar model covers', () => {
    const elements = {}, context = page({ document: { getElementById: id => elements[id] ??= { style: {} } } });
    evaluate(context, 'results/polar-transform.js');
    vm.runInContext(declarations('updatePolarControls'), context);
    const told = angle => { context.AppState.analysisConditions = { coordinate_system: 'polar', theta_range: angle }; context.updatePolarControls(); return elements.polarInfo.textContent; };
    assert.equal(told(Math.PI / 2), 'The model covers 90.0°, 1/4 of the machine.');
    assert.equal(told(2 * Math.PI), 'The model covers 360.0°, the whole machine.');
    assert.equal(told(2 * Math.PI / 7), 'The model covers 51.4°. The full machine cannot be drawn from it.');
});

test('all pages take their colours from the theme', async () => {
    const read = name => fs.readFile(path.join(__dirname, '../public', name), 'utf8');
    const theme = await read('theme.css'), defined = new Set([...theme.matchAll(/(--[\w-]+)\s*:/g)].map(match => match[1]));
    for (const name of ['theme.css', 'workspace.css', 'tools.css', 'editor.css', 'helper.css', 'login.html', 'index.html']) {
        const text = await read(name);
        for (const [, used] of text.matchAll(/var\((--[\w-]+)/g)) assert.ok(defined.has(used) || text.includes(`${used}:`) || used === '--helper-width', `${name}: ${used}`);
        assert.doesNotMatch(text, /linear-gradient\([^)]*#(667eea|764ba2)/i, name);
    }
    const html = await read('index.html');
    for (const sheet of ['theme.css', 'workspace.css', 'tools.css', 'editor.css', 'helper.css']) assert.match(html, new RegExp(`href="/${sheet}"`));
    assert.doesNotMatch(html, /<style/);
});
