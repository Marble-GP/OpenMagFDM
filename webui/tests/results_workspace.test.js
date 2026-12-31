const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const {declarations, evaluate, moduleScript} = require('./helpers/ui-source.cjs');
const ui = moduleScript('shell/results-workspace.js');
const html = fs.readFileSync(require.resolve('../public/index.html'), 'utf8');
const deferred = () => { let resolve; const promise = new Promise(r => { resolve = r; }); return { promise, resolve }; };
const tick = () => new Promise(resolve => setImmediate(resolve));

class Element {
    constructor(tag = 'div') {
        this.tag = tag; this.children = []; this.dataset = {}; this.attributes = {};
        this.value = ''; this.textContent = ''; this.style = {}; this.events = {};
        this.isConnected = true; this.disabled = false;
        const classes = new Set();
        this.classList = { add: x => classes.add(x), remove: x => classes.delete(x),
            contains: x => classes.has(x), toggle(x, on = !classes.has(x)) { on ? classes.add(x) : classes.delete(x); } };
    }
    setAttribute(k, v) { this.attributes[k] = String(v); }
    getAttribute(k) { return this.attributes[k]; }
    appendChild(child) { this.children.push(child); return child; }
    get options() { return this.children; }
    get selectedOptions() { return this.children.filter(c => c.value === this.value); }
    get scrollHeight() { return this.children.length * 40; }
    replaceChildren(...children) { this.children = children; }
    contains(target) { return this === target || this.children.some(c => c.contains(target)); }
    getBoundingClientRect() { return this.rect || {left:100, top:120, bottom:158, width:300}; }
    set innerHTML(value) { this._html = value; this.children = []; if (this.tag === 'select') this.value = ''; }
    get innerHTML() { return this._html || ''; }
    querySelector(selector) {
        if (selector === '.plot-source') return this.label;
        if (selector === '.custom-select-option-main') return this.children.find(c => c.className === 'custom-select-option-main');
        return null;
    }
    querySelectorAll() { return this.children; }
    closest() { return this.content; }
    focus() { this.focused = true; }
    scrollIntoView() { this.scrolled = true; }
    addEventListener(type, fn) { (this.events[type] ||= []).push(fn); }
    dispatchEvent(event) { for (const fn of this.events[event.type] || []) fn(event); }
}

function fixture() {
    const nodes = {};
    for (const match of html.matchAll(/\bid="([^"]+)"/g)) nodes[match[1]] = new Element(['resultSelect','configFileSelect'].includes(match[1]) ? 'select' : 'div');
    const controls = new Element(); const palette = new Element();
    palette.dataset.plotType = 'b_magnitude';
    const plots = [];
    const state = {
        results: [], resultsData: {}, currentStep: 1, totalSteps: 1, userId: 'test', analysisConditions: null,
        resultLoadGeneration: 0, resultLoadController: null, dashboardRenderGeneration: 0,
        containerRenderControllers: new Map(), containerRenderTokens: new Map(),
    };
    const document = {
        documentElement: {clientWidth:1200, clientHeight:800},
        addEventListener() {},
        getElementById: id => nodes[id] || null,
        createElement: tag => new Element(tag),
        querySelector: s => s === '.dashboard-controls' ? controls : s === '#dashboard-grid .grid-stack-item' ? plots[0] || null : null,
        querySelectorAll: s => s === '.palette-item' ? [palette] : s === '#dashboard-grid .plot-source' ? plots.map(p => p.label)
            : s === '#resultSelectOptions .custom-select-option' ? nodes.resultSelectOptions.children : [],
    };
    const counters = { cacheClears: 0, renders: 0, purges: 0, opened: 0 };
    const context = vm.createContext({
        AppState: state, document, window: {addEventListener() {}}, console: { log() {}, warn() {}, error() {} }, AbortController, Event,
        Workbench: { schedule() {} }, switchTab: async tab => { state.currentTab = tab; return true; },
        ResultImprovements: { description() {} }, recordMetric() {},
        updateCustomSelectDisplay() {}, pauseAnimation() {}, showStatus() {},
        invalidateDashboardRenders() { state.dashboardRenderGeneration++; },
        invalidateFieldLoads() {}, clearFieldDataCache() { counters.cacheClears++; }, clearCoarseningMaskCache() {},
        updateExportFormatBadge() {}, updatePolarControls() {}, remember() {}, history: { replaceState() {} },
        openPlots: async () => { counters.opened++; }, showResultPreview: async () => {},
        loadQuickPreviewFromResult: async () => {}, loadResultLog: async () => {},
        updateAllPlots: async () => { counters.renders++; },
        fetch: async url => ({ ok: true, json: async () => url.includes('detect-steps') ? { steps: 6 } : { coordinate_system: 'polar' } }),
        getCurrentResultPath: () => state.resultsData.currentResult || '',
        snapshotPolarView: () => ({ isPolar: false }),
        purgePlotlyTree: () => { counters.purges++; },
        Plotly: { newPlot: async () => ({}) },
    });
    evaluate(context, 'core/names.js', 'plots/plot-style.js');
    vm.runInContext(ui + '\nthis.ResultsWorkspace = ResultsWorkspace;', context);
    vm.runInContext(declarations('createAbortError', 'isResultLoadCurrent', 'assertResultLoadCurrent', 'loadSelectedResult',
        'reloadLoadedResult', 'finalizeCommittedResult', 'restoreCommittedResultAfterValidationFailure'), context);
    function plot(type = 'b_magnitude') {
        const content = new Element(); content.dataset.plotType = type; content.label = new Element();
        const container = new Element(); container.content = content; container.id = 'container-test';
        nodes[container.id] = container; plots.push(content);
        const token = {}; container._activeRenderToken = token;
        return { content, container, scope: 'dashboard', token, containerId: container.id, step: 2,
            resultPath: 'outputs/test/result-A', analysisConditions: { coordinate_system: 'polar' },
            polarView: { isPolar: true, cartesianTransform: true, fullModel: false } };
    }
    return { context, state, nodes, controls, palette, plots, counters, plot, api: context.ResultsWorkspace };
}

test('empty Results offers a result and disables field controls; adding a plot guides to the list', async () => {
    const f = fixture(); f.api.refresh();
    assert.equal(f.nodes.resultLoadStatus.textContent, '');
    assert.equal(f.nodes.resultsEmptyTitle.textContent, 'No result chosen');
    assert.equal(f.nodes.reloadResultBtn.disabled, true);
    assert.equal(f.controls.inert, true);
    assert.equal(f.nodes.resultsEmptyLoad.hidden, false);
    assert.equal(f.api.canAddPlot(), false);
    await tick();
    assert.equal(f.state.currentTab, 'dashboard');
    assert.equal(f.nodes.resultSelectTrigger.focused, true);
    f.api.listReady(0);
    assert.equal(f.nodes.resultsEmptyTitle.textContent, 'No results yet');
    assert.match(f.nodes.resultsEmptyHint.textContent, /import a backup/);
    assert.equal(f.nodes.resultsEmptyRun.hidden, false);
    f.api.listFailed(new Error('offline'));
    assert.match(f.nodes.resultLoadStatus.textContent, /offline/);
});

test('selected result never masquerades as loaded data; filenames are text, not HTML', () => {
    const f = fixture();
    vm.runInContext(declarations('updateCustomSelectDisplay'), f.context);
    f.context.updateCustomSelectDisplay('outputs/u/<img onerror=alert(1)>');
    assert.equal(f.nodes.resultSelectDisplay.textContent, '<img onerror=alert(1)>');
    assert.equal(f.nodes.resultSelectDisplay.innerHTML, '');
    assert.equal(f.controls.inert, true);
    f.state.resultsData.currentResult = 'outputs/u/A'; f.state.totalSteps = 12; f.api.refresh();
    assert.equal(f.nodes.resultsEmptyAdd.hidden, false);
    assert.equal(f.nodes.stepControls.hidden, false);
    assert.equal(f.controls.inert, false);
    f.state.totalSteps = 1; f.api.refresh();
    assert.equal(f.nodes.stepControls.hidden, true);
});

test('load notices are generation-safe and preserve an error beside the retained result', () => {
    const f = fixture(); const a = { resultPath: 'A' }, b = { resultPath: 'B' };
    f.api.beginLoad(a); f.api.beginLoad(b); f.api.loadFailed(a, new Error('old')); f.api.finishLoad(a);
    assert.match(f.nodes.resultLoadStatus.textContent, /Loading B/);
    f.state.resultsData.currentResult = 'A';
    f.api.loadFailed(b, new Error('offline')); f.api.finishLoad(b);
    assert.equal(f.nodes.resultLoadStatus.textContent, 'B could not be loaded: offline.');
    assert.equal(f.nodes.resultLoadStatus.dataset.state, 'error');
    assert.equal(f.controls.inert, false);
});

test('plot provenance is based on the completed render snapshot, and ignores stale tokens', () => {
    const f = fixture(), c = f.plot();
    f.state.currentStep = 9;
    f.api.plotStatus(c, 'loading');
    assert.equal(c.content.label.dataset.state, 'loading');
    f.api.plotStatus(c, 'ready');
    assert.equal(c.content.label.textContent, 'Step 2, arc view');
    assert.match(c.content.label.title, /Step 2, arc view of result-A\n.*polar coordinates/);
    c.container._activeRenderToken = {};
    f.api.plotStatus(c, 'unavailable');
    assert.equal(c.content.label.dataset.state, 'ready');
    f.api.invalidatePlots();
    assert.equal(c.content.label.dataset.state, 'loading');
    const css = fs.readFileSync(require.resolve('../public/workspace.css'), 'utf8');
    assert.match(css, /\.plot-tile:has\(\.plot-source\[data-state=loading\]\) \.plot-container \{ visibility:hidden/);
});

test('timeline provenance counts finite rendered points, not the field step or detected step count', () => {
    const f = fixture(), c = f.plot('flux_linkage_time');
    f.state.totalSteps = 99;
    f.api.plotStatus(c, 'ready', [{ x: [1, 2, 3, 4], y: [0.1, null, 0.3, 0.4] }]);
    assert.equal(c.content.label.textContent, 'Steps 1–4, 3 with values');
    f.api.plotStatus(c, 'ready', [{ x: [1, 2, 3, 4, 5], y: [1, 2, 3, 4, 5] }]);
    assert.equal(c.content.label.textContent, 'Steps 1–5');
    f.api.plotStatus(c, 'unavailable');
    assert.equal(c.content.label.textContent, 'Not available');
});

test('reload targets the loaded result, refreshes cached fields and retains a valid current step', async () => {
    const f = fixture(); f.state.resultsData.currentResult = 'A'; f.state.currentStep = 4;
    f.nodes.resultSelect.value = 'B';
    await f.context.reloadLoadedResult();
    assert.equal(f.nodes.resultSelect.value, 'A');
    assert.equal(f.state.resultsData.currentResult, 'A');
    assert.equal(f.state.currentStep, 4);
    assert.equal(f.counters.cacheClears, 1);
    assert.equal(f.counters.renders, 1);
    assert.equal(f.nodes.currentStep.textContent, 4);
    assert.equal(f.nodes.totalStepsDisplay.textContent, 6);
    assert.equal(f.nodes.resultLoadStatus.dataset.state, 'ready');
});

test('real load failure restores committed result, reports the error in Results and leaves controls usable', async () => {
    const f = fixture(); f.state.resultsData.currentResult = 'A'; f.nodes.resultSelect.value = 'B';
    f.context.fetch = async () => ({ ok: false });
    await f.context.loadSelectedResult();
    assert.equal(f.state.resultsData.currentResult, 'A');
    assert.equal(f.nodes.resultSelect.value, 'A');
    assert.match(f.nodes.resultLoadStatus.textContent, /B could not be loaded/);
    assert.equal(f.nodes.reloadResultBtn.disabled, false);
    assert.equal(f.controls.inert, false);
    assert.equal(f.counters.cacheClears, 0);
    assert.equal(f.counters.renders, 1);
});

test('overlapping real loads only commit the latest request and its status', async () => {
    const f = fixture(); const old = deferred();
    f.nodes.resultSelect.value = 'A';
    f.context.fetch = url => url.includes('result=A') ? old.promise
        : Promise.resolve({ ok: true, json: async () => url.includes('detect-steps') ? { steps: 8 } : { coordinate_system: 'cartesian' } });
    const a = f.context.loadSelectedResult();
    f.nodes.resultSelect.value = 'B'; await f.context.loadSelectedResult();
    old.resolve({ ok: true, json: async () => ({ steps: 20 }) }); await a;
    assert.equal(f.state.resultsData.currentResult, 'B');
    assert.equal(f.state.totalSteps, 8);
    assert.equal(f.nodes.reloadResultBtn.disabled, false);
    assert.equal(f.counters.opened, 1);
    assert.equal(f.nodes.resultLoadStatus.dataset.state, 'ready');
    assert.equal(f.counters.renders, 1);
});

test('real Plotly commit publishes provenance only after completion and cannot publish an obsolete step', async () => {
    const f = fixture(); const c = f.plot();
    vm.runInContext(declarations('createDashboardRenderContext'), f.context);
    vm.runInContext(declarations('isRenderContextCurrent', 'assertRenderContextCurrent', 'purgeOwnedStaleRender', 'newPlotForRender', 'commitPlotForRender'), f.context);
    f.state.resultsData.currentResult = 'A'; f.state.currentStep = 1;
    const context = f.context.createDashboardRenderContext(c.containerId, 'A', 1);
    const wait = deferred(); f.context.Plotly.newPlot = () => wait.promise;
    const render = f.context.newPlotForRender(c.container, [], {}, {}, context);
    assert.equal(c.content.label.dataset.state, 'loading');
    f.state.currentStep = 2; wait.resolve({});
    await assert.rejects(render, { name: 'AbortError' });
    assert.equal(c.content.label.dataset.state, 'loading');
    assert.equal(f.counters.purges, 1);
    const next = f.context.createDashboardRenderContext(c.containerId, 'A', 2);
    await f.context.newPlotForRender(c.container, [], {}, {}, next);
    assert.equal(c.content.label.dataset.state, 'ready');
    assert.match(c.content.label.textContent, /Step 2/);
});

test('a tile may hold several graphs: one inside its container is drawn, one elsewhere is not', async () => {
    const f = fixture(), c = f.plot('line_profile'), drawn = [];
    vm.runInContext(declarations('createDashboardRenderContext', 'isRenderContextCurrent', 'assertRenderContextCurrent', 'purgeOwnedStaleRender', 'newPlotForRender', 'commitPlotForRender'), f.context);
    f.state.resultsData.currentResult = 'A'; f.state.currentStep = 1;
    f.context.Plotly.newPlot = async graph => { drawn.push(graph); return {}; };
    const context = f.context.createDashboardRenderContext(c.containerId, 'A', 1), inside = c.container.appendChild(new Element()), outside = new Element();
    await f.context.newPlotForRender(inside, [], {}, {}, context);
    assert.equal(c.content.label.dataset.state, 'ready');
    await assert.rejects(f.context.newPlotForRender(outside, [], {}, {}, context), { name: 'AbortError' });
    f.state.currentStep = 2;
    await assert.rejects(f.context.newPlotForRender(inside, [], {}, {}, context), { name: 'AbortError' });
    assert.deepEqual(drawn, [inside]);
});

test('list refresh preserves a mid-fetch choice and ignores stale responses; failures preserve options', async () => {
    const f = fixture();
    f.context.AbortSignal=AbortSignal;
    vm.runInContext(declarations('resultListGeneration', 'pickerOption', 'refreshResultsList', 'readResultsList', 'resultsListed', 'updateCustomSelectDisplay') + '\nthis.refreshResultsList = refreshResultsList; this.resultsListed = resultsListed;', f.context);
    const response = rows => ({ ok: true, json: async () => ({ results: rows }) });
    const a = deferred(), b = deferred(); let calls = 0;
    f.context.fetch = url => url.startsWith('/api/results') ? (++calls === 1 ? a.promise : b.promise)
        : Promise.resolve({ ok: true, json: async () => ({ description: '' }) });
    const old = f.context.refreshResultsList(), latest = f.context.refreshResultsList();
    f.nodes.resultSelect.value = 'B';
    b.resolve(response([{ path: 'B', name: 'B', steps: 5 }])); await latest;
    a.resolve(response([{ path: 'A', name: 'A', steps: 1 }])); await old;
    assert.equal(f.nodes.resultSelect.value, 'B');
    assert.equal(f.nodes.resultSelectDisplay.textContent, 'B, 5 steps');
    // the page waits for the first reading; a newer one overtakes it: it ends with that one, when the list is there
    const c = deferred(), d = deferred(); calls = 0;
    f.context.fetch = () => ++calls === 1 ? c.promise : d.promise;
    f.state.results = [];
    let ended = false;
    const first = f.context.resultsListed().then(() => { ended = true; }), newer = f.context.refreshResultsList();
    c.resolve(response([])); await new Promise(resolve => setImmediate(resolve));
    assert.equal(ended, false);
    d.resolve(response([{ path: 'B', name: 'B', steps: 5 }])); await Promise.all([first, newer]);
    assert.equal(f.state.results.length, 1);
    const before = f.nodes.resultSelectOptions.children;
    f.context.fetch = async () => { throw new Error('offline'); };
    await f.context.refreshResultsList();
    assert.equal(f.nodes.resultSelectOptions.children, before);
    assert.match(f.nodes.resultLoadStatus.textContent, /offline/);
});

test('removing the last plot restores the empty-state actions', () => {
    const f = fixture(); f.state.resultsData.currentResult = 'A'; f.plot(); f.api.refresh();
    assert.equal(f.nodes.emptyCanvas.hidden, true);
    f.plots.length = 0; f.api.refresh();
    assert.equal(f.nodes.emptyCanvas.hidden, false);
    assert.equal(f.nodes.resultsEmptyAdd.hidden, false);
});

test('palette supports click/Enter/Space while rejecting additions before a result loads', async () => {
    const f = fixture(); const canvas = new Element();
    const original = f.context.document.querySelector;
    f.context.document.querySelector = s => s === '#dashboard-grid' ? canvas : original(s);
    f.context.plotDefinitions = { b_magnitude: { name: '|B|' } };
    let added = 0;
    f.context.addPlotWidget = () => { if (f.api.canAddPlot()) added++; };
    vm.runInContext(declarations('setupPaletteDragDrop'), f.context);
    f.context.setupPaletteDragDrop();
    assert.equal(f.palette.tabIndex, 0);
    f.palette.dispatchEvent({ type: 'click' }); assert.equal(added, 0);
    f.state.resultsData.currentResult = 'A';
    for (const key of ['Enter', ' ']) f.palette.dispatchEvent({ type: 'keydown', key, preventDefault() {} });
    f.palette.dispatchEvent({ type: 'click' });
    assert.equal(added, 3);
    await tick();
});

test('single Results-owned loader and accessible controls remain intact', () => {
    const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map(m => m[1]);
    assert.equal(new Set(ids).size, ids.length);
    const start = html.indexOf('id="tab-dashboard"'), end = html.indexOf('id="tab-files"');
    for (const id of ['resultSelect', 'resultLoadStatus', 'polarControls', 'resultMetaBadge', 'emptyCanvas']) {
        assert.ok(html.indexOf(`id="${id}"`) > start && html.indexOf(`id="${id}"`) < end, id);
    }
    assert.match(html, /id="resultSelectTrigger"[^>]+aria-haspopup="listbox"/);
    assert.match(html, /id="resultLoadStatus" role="status" aria-live="polite"/);
});

test('result picker keyboard navigation selects without implicitly loading and closes on Escape', () => {
    const f = fixture(); const { resultSelectContainer: container, resultSelectTrigger: trigger,
        resultSelectOptions: options, resultSelect: select } = f.nodes;
    const listeners = {};
    f.context.document.addEventListener = (type, fn) => { (listeners[type] ||= []).push(fn); };
    container.contains = target => [container, trigger, options, ...options.children].includes(target);
    for (const value of ['', 'A', 'B']) {
        const option = new Element(); option.setAttribute('data-value', value);
        option.closest = () => option; options.appendChild(option);
    }
    vm.runInContext(declarations('initCustomSelect'), f.context);
    f.context.initCustomSelect('result', select, {sync() {}, choose() {}});
    trigger.dispatchEvent({ type: 'keydown', key: 'ArrowDown', preventDefault() {} });
    assert.equal(trigger.getAttribute('aria-expanded'), 'true');
    assert.equal(options.children[0].focused, true);
    options.dispatchEvent({ type: 'keydown', key: 'End', target: options.children[0], preventDefault() {} });
    assert.equal(options.children[2].focused, true);
    options.dispatchEvent({ type: 'keydown', key: 'Enter', target: options.children[2], preventDefault() {} });
    assert.equal(select.value, 'B');
    assert.equal(trigger.getAttribute('aria-expanded'), 'false');
    assert.equal(f.state.resultsData.currentResult, undefined);
    trigger.dispatchEvent({ type: 'click', stopPropagation() {} });
    for (const fn of listeners.keydown) fn({ key: 'Escape' });
    assert.equal(trigger.getAttribute('aria-expanded'), 'false');
    assert.equal(trigger.focused, true);
});

function pickerFixture(kind, count = 100) {
    const f = fixture();
    const prefix = `${kind}Select`;
    const select = f.nodes[kind === 'config' ? 'configFileSelect' : 'resultSelect'];
    const options = f.nodes[`${prefix}Options`], trigger = f.nodes[`${prefix}Trigger`];
    const container = f.nodes[`${prefix}Container`];
    container.appendChild(trigger); container.appendChild(options);
    const listeners = {};
    f.context.document.addEventListener = (type, fn) => { (listeners[type] ||= []).push(fn); };
    f.context.window.addEventListener = (type, fn) => { (listeners[type] ||= []).push(fn); };
    for (let i = 0; i < count; i++) {
        const entry = new Element('option');
        entry.value = `${'long_model_name_'.repeat(15)}${i}.yaml`;
        entry.textContent = entry.value;
        select.appendChild(entry);
        if (kind === 'result') {
            const option = new Element(); option.className = 'custom-select-option';
            option.setAttribute('data-value', entry.value); option.closest = () => option;
            options.appendChild(option);
        }
    }
    select.value = select.children.at(-1)?.value || '';
    vm.runInContext(declarations('syncConfigPicker'), f.context);
    vm.runInContext(declarations('initCustomSelect'), f.context);
    // The same actions as pages/config.js and pages/results.js.
    if (kind === 'config') f.context.syncConfigPicker(true);
    f.context.initCustomSelect(kind, select, kind === 'config'
        ? {sync:() => f.context.syncConfigPicker(), choose:() => f.context.loadSelectedConfig()}
        : {sync:() => f.context.updateCustomSelectDisplay(select.value), choose() {}});
    for (const option of options.children) option.closest = () => option;
    const key = (name, target = options.children.at(-1)) => options.dispatchEvent({type:'keydown', key:name, target, preventDefault() {}});
    const open = () => trigger.dispatchEvent({type:'click'});
    return {...f, select, options, trigger, container, listeners, key, open};
}

test('both file pickers bound a large list to available viewport space and scroll to its selection', () => {
    for (const kind of ['config', 'result']) {
        const f = pickerFixture(kind);
        f.open();
        assert.equal(f.options.children.length, 100);
        assert.equal(f.options.style.maxHeight, '300px');
        assert.equal(f.options.children.at(-1).scrolled, true);
        assert.equal(f.trigger.getAttribute('aria-expanded'), 'true');
        // A low trigger opens upward. A narrow viewport clamps width/position.
        f.open();
        f.context.document.documentElement = {clientWidth:320, clientHeight:360};
        f.trigger.rect = {left:20, top:280, bottom:318, width:600};
        f.open();
        assert.equal(f.options.style.maxHeight, '268px');
        assert.equal(f.options.style.top, 'auto');
        assert.equal(f.options.style.bottom, '84px');
        assert.equal(f.options.style.width, '304px');
        assert.equal(f.options.style.left, '8px');
        // Scrolling the list stays open; moving the workspace closes it.
        f.listeners.scroll[0]({target:f.options});
        assert.equal(f.trigger.getAttribute('aria-expanded'), 'true');
        f.listeners.scroll[0]({target:{}});
        assert.equal(f.trigger.getAttribute('aria-expanded'), 'false');
        f.open(); f.listeners.resize[0]();
        assert.equal(f.trigger.getAttribute('aria-expanded'), 'false');
    }
});

test('YAML picker preserves a dirty editor on cancellation and restores its filename and selection', async () => {
    const f = pickerFixture('config', 30);
    const loaded = f.select.value;
    Object.assign(f.state, {loadedConfigFile:loaded, configData:'saved', configLoadGeneration:0,
        aceEditor:{getValue:() => 'unsaved draft'}});
    f.context.Workbench = {dirty:() => true, refresh() {}};
    f.context.confirm = () => false;
    f.context.fetch = () => { throw Error('must not load a discarded choice'); };
    vm.runInContext(declarations('loadSelectedConfig', 'loadConfig'), f.context);
    f.open(); f.key('Home');
    assert.equal(f.options.children[0].focused, true);
    f.key('Enter', f.options.children[0]); await tick();
    assert.equal(f.select.value, loaded);
    assert.equal(f.nodes.configSelectDisplay.textContent, loaded);
    assert.equal(f.options.children.at(-1).getAttribute('aria-selected'), 'true');
    assert.equal(f.options.children[0].getAttribute('aria-selected'), 'false');
    assert.equal(f.trigger.getAttribute('aria-expanded'), 'false');
    assert.equal(f.state.aceEditor.getValue(), 'unsaved draft');
});

test('YAML picker restores the displayed name after load failure and follows rebuilt file lists', async () => {
    const f = pickerFixture('config', 3);
    const loaded = f.select.value;
    Object.assign(f.state, {loadedConfigFile:loaded, configData:'saved', configLoadGeneration:0,
        aceEditor:{getValue:() => 'saved'}});
    f.context.Workbench = {dirty:() => false, refresh() {}};
    f.context.fetch = async () => ({ok:false});
    vm.runInContext(declarations('loadSelectedConfig', 'loadConfig'), f.context);
    f.open(); f.key('Enter', f.options.children[0]); await tick();
    assert.equal(f.select.value, loaded);
    assert.equal(f.nodes.configSelectDisplay.textContent, loaded);
    const added = new Element('option'); added.value = added.textContent = 'new_config.yaml';
    f.select.replaceChildren(added); f.select.value = added.value;
    f.context.syncConfigPicker(true);
    assert.equal(f.options.children.length, 1);
    assert.equal(f.options.children[0].title, added.value);
    assert.equal(f.nodes.configSelectDisplay.textContent, added.value);
    assert.equal(f.nodes.configSelectDisplay.title, added.value);
});

test('missing data uses the real message lifecycle and never remains labelled as plotted data', () => {
    const f = fixture(), c = f.plot();
    vm.runInContext(declarations('preparePlotlyContainer', 'showPlotMessage'), f.context);
    f.context.assertRenderContextCurrent = () => {};
    f.api.plotStatus(c, 'ready');
    f.context.showPlotMessage(c.container, '<p>No data available</p>', c);
    assert.equal(c.content.label.dataset.state, 'unavailable');
    assert.equal(c.container.getAttribute('aria-busy'), 'false');
    assert.match(c.container.innerHTML, /No data available/);
});

test('overlapping Plotly updates serialize commits and skip superseded pending steps',async()=>{
    const f=fixture(),c=f.plot();
    vm.runInContext(declarations('createDashboardRenderContext'),f.context);
    vm.runInContext(declarations('isRenderContextCurrent', 'assertRenderContextCurrent', 'purgeOwnedStaleRender', 'newPlotForRender', 'commitPlotForRender'),f.context);
    f.state.resultsData.currentResult='A';f.state.currentStep=1;
    const wait=deferred(),calls=[];
    c.container._fullLayout={};c.container._preservePlot=true;
    f.context.Plotly.react=(container,traces)=>{calls.push(traces[0].step);return calls.length===1?wait.promise:Promise.resolve({});};
    const render=step=>{f.state.currentStep=step;const ctx=f.context.createDashboardRenderContext(c.containerId,'A',step);return f.context.newPlotForRender(c.container,[{step}],{},{},ctx);};
    const first=render(1),second=render(2),third=render(3);
    const firstRejected=assert.rejects(first,{name:'AbortError'}),secondRejected=assert.rejects(second,{name:'AbortError'});
    assert.deepEqual(calls,[1]);wait.resolve({});
    await Promise.all([firstRejected,secondRejected,third]);
    assert.deepEqual(calls,[1,3]);assert.equal(f.counters.purges,0);
    assert.match(c.content.label.textContent,/Step 3/);assert.equal(c.container._plotlyPending,undefined);
});
