'use strict';
// Structure of the WebUI modules: every page brings what it uses, and only that.
const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const traverse = require('@babel/traverse').default;
const {files, load, moduleScript} = require('./helpers/ui-source.cjs');
const paths = require('../automation/pages');
const publicDir = path.join(__dirname, '../public');
const html = fs.readFileSync(path.join(publicDir, 'index.html'), 'utf8');

const modules = new Map(files.map(file => {
    const info = {imports: [], dynamic: [], workers: [], exports: new Set(), globals: new Set(), handlers: new Set(), libraries: new Set()};
    const resolve = source => path.posix.join(path.posix.dirname(file), source);
    traverse(load(file).ast, {
        Program(p) { for (const name of Object.keys(p.scope.globals)) info.globals.add(name); },
        ImportDeclaration(p) { for (const s of p.node.specifiers) info.imports.push([resolve(p.node.source.value), s.imported.name]); },
        ImportExpression(p) { info.dynamic.push(resolve(p.node.source.value)); },
        CallExpression({node}) {
            if (node.callee.type === 'Import') info.dynamic.push(resolve(node.arguments[0].value));
            if (node.callee.name === 'loadLibraries') for (const a of node.arguments) if (a.type === 'StringLiteral') info.libraries.add(a.value);
        },
        // a module worker: public/js is served at /js
        NewExpression({node}) { if (node.callee.name === 'Worker' && node.arguments[0].value?.startsWith('/js/')) info.workers.push(node.arguments[0].value.slice(4)); },
        ExportNamedDeclaration({node: {declaration: d, specifiers}}) { for (const s of specifiers) info.exports.add(s.exported.name); if (d) for (const n of d.id ? [d.id] : d.declarations.map(x => x.id)) info.exports.add(n.name); },
        VariableDeclarator({node, scope}) {
            if (node.id.name === 'handlers' && scope.path.isProgram()) for (const p of node.init.properties) info.handlers.add(p.key.name);
        },
    });
    return [file, info];
}));
function closure(...entries) {
    const seen = new Set(), queue = [...entries];
    while (queue.length) {
        const file = queue.pop();
        if (seen.has(file)) continue;
        seen.add(file);
        queue.push(...modules.get(file).imports.map(([from]) => from));
    }
    return [...seen];
}
// Functions called by inline event handlers in HTML text.
function handlerNames(text) {
    const names = new Set();
    // Template expressions are evaluated when the markup is made.
    for (const [, , code] of text.replace(/\$\{[^{}]*\}/g, '').matchAll(/\bon(?:click|change|input|submit|cancel|keydown|dblclick)\s*=\s*\\?(["'])([\s\S]*?)\1/g))
        for (const [, name] of code.matchAll(/(?<![\w$.'"-])([A-Za-z_$][\w$]*)\s*(?=[(.])/g))
            if (!['this', 'event', 'document', 'if', 'parseInt'].includes(name)) names.add(name);
    return names;
}

test('every import exists in the module it names', () => {
    for (const [file, info] of modules) {
        for (const [from, name] of info.imports) assert.ok(modules.get(from)?.exports.has(name), `${file}: ${name} from ${from}`);
        for (const from of [...info.dynamic, ...info.workers]) assert.ok(modules.has(from), `${file}: import('${from}')`);
    }
});

test('modules use no undeclared names', () => {
    const browser = `AbortController AbortSignal ArrayBuffer Blob CSS DOMException Event File FileReader FormData Headers Image
        ImageData MutationObserver ResizeObserver URL URLSearchParams Worker XMLHttpRequest alert cancelAnimationFrame clearInterval
        clearTimeout confirm console crypto devicePixelRatio document fetch getComputedStyle history innerHeight innerWidth
        localStorage location navigator performance prompt queueMicrotask requestAnimationFrame self sessionStorage setInterval
        setTimeout TextDecoder window`.split(/\s+/);
    // Classic scripts of core/libraries.js; FieldGPU is optional and tested with typeof.
    const libraries = 'FieldGPU FluxFilter GeoTIFF GridStack OpenMagYaml PlotColorThemes Plotly WorkspaceCore ace jsyaml'.split(' ');
    const language = vm.runInNewContext('Object.getOwnPropertyNames(globalThis)');
    const known = new Set([...browser, ...libraries, ...language, 'undefined', 'arguments']);
    for (const [file, info] of modules)
        assert.deepEqual([...info.globals].filter(name => !known.has(name)), [], file);
});

test('every inline event handler is exposed by its page', () => {
    const shell = modules.get('main.js').handlers;
    const exposed = page => new Set([...shell, ...modules.get(`pages/${page}.js`).handlers]);
    // The configuration page is always loaded; the run page starts after it.
    const available = {
        config: exposed('config'), run: new Set([...exposed('config'), ...exposed('run')]), jobs: shell,
        dashboard: exposed('results'), view3d: shell, files: exposed('files'), integrations: shell,
    };
    const sections = html.split(/(?=<div class="tab-content" id="tab-)/).slice(1);
    assert.equal(sections.length, 7);
    // The dialogs follow the last page and belong to different pages.
    const last = sections.pop(), dialogs = last.indexOf('class="modal');
    assert.ok(dialogs > 0);
    for (const section of [...sections, last.slice(0, dialogs)]) {
        const name = section.match(/id="tab-(\w+)"/)[1];
        assert.deepEqual([...handlerNames(section)].filter(n => !available[name].has(n)), [], name);
    }
    const all = new Set(Object.values(available).flatMap(names => [...names]));
    assert.deepEqual([...handlerNames(last.slice(dialogs))].filter(n => !all.has(n)), []);
    // Markup made by the modules.
    for (const file of files) {
        const page = {config: 'config', run: 'run', results: 'dashboard', plots: 'dashboard', files: 'files'}[file.split('/')[0]];
        if (page) assert.deepEqual([...handlerNames(load(file).text)].filter(n => !available[page].has(n)), [], file);
    }
});

test('a page does not pull in the scripts of another page', () => {
    const outside = (entry, pattern) => closure(entry).filter(file => pattern.test(file));
    assert.deepEqual(modules.get('shell/helper-button.js').dynamic, ['helper/panel.js']);
    assert.deepEqual(outside('helper/panel.js', /^(pages|run|results|plots|files|view3d)\/|^config\/(?!documents)/), []);
    assert.deepEqual(outside('main.js', /^(pages|run|results|plots|files|helper)\/|^config\/(?!documents)/), []);
    assert.deepEqual(outside('pages/config.js', /^(run|files)\/|^plots\/(?!plot-style)|dashboard|load-result|playback/), []);
    assert.deepEqual(outside('pages/run.js', /^(results|plots|files)\/|^config\/(?!documents)/), []);
    assert.deepEqual(outside('pages/results.js', /^(run|files)\/|^config\/(?!documents)/), []);
    assert.deepEqual(outside('pages/files.js', /^run\/(?!image-list)|^config\/(?!documents)|dashboard|load-result|playback/), []);
    // Everything is reachable: no module is left behind.
    const pages = files.filter(file => file.startsWith('pages/')), workers = [...modules.values()].flatMap(info => info.workers);
    assert.deepEqual(files.filter(file => !closure('main.js', ...pages, ...workers, 'helper/panel.js').includes(file)), []);
    assert.deepEqual(outside('pages/view3d.js', /^(config\/(?!documents)|run|results|plots|files)\//), []);
});

test('library files exist and are only loaded on demand', () => {
    const context = vm.createContext({});
    vm.runInContext(moduleScript('core/libraries.js') + '\nthis.libraries = libraries;', context);
    for (const list of Object.values(context.libraries)) for (const src of list) assert.ok(fs.existsSync(path.join(publicDir, src)), src);
    const used = new Set([...modules.values()].flatMap(info => [...info.libraries]));
    assert.deepEqual([...used].sort(), Object.keys(context.libraries).sort());
    assert.deepEqual([...html.matchAll(/<script[^>]*src="([^"]+)"/g)].map(m => m[1]), ['/js/main.js']);
    // Pages live at different URLs: relative addresses would break.
    assert.deepEqual([...html.matchAll(/\b(?:src|href)="(?!\/|#|data:|https?:)([^"]+)"/g)].map(m => m[1]), []);
});

function routerFixture(pathname = '/') {
    const element = data => ({hidden: false, textContent: '', dataset: {}, attributes: {}, listeners: {}, classes: new Set(), ...data,
        classList: {toggle(name, on) { on ? this.owner.classes.add(name) : this.owner.classes.delete(name); }},
        setAttribute(k, v) { this.attributes[k] = v; }, addEventListener(k, fn) { this.listeners[k] = fn; }, focus() { this.focused = true; }});
    const names = ['config', 'run', 'jobs', 'dashboard', 'view3d', 'files', 'integrations'];
    const tabs = names.map(tab => element({dataset: {tab}})), panels = names.map(name => element({id: `tab-${name}`}));
    for (const e of [...tabs, ...panels]) e.classList.owner = e;
    const notice = element(), listeners = {}, urls = [], log = [], state = {}, location = {pathname};
    const go = (kind, url) => { urls.push(`${kind} ${url}`); location.pathname = url.split('?')[0]; };
    const window = {addEventListener(k, fn) { listeners[k] = fn; }};
    const page = name => ({handlers: {[`${name}Handler`]: name}, init: async () => { log.push(`init ${name}`); }, enter: () => log.push(`enter ${name}`)});
    const context = vm.createContext({AppState: state, Workbench: {schedule() {}}, window, location, console: {error() {}},
        document: {querySelectorAll: s => s === '.tab' ? tabs : panels, getElementById: () => notice},
        history: {pushState: (a, b, url) => go('push', url), replaceState: (a, b, url) => go('replace', url)},
        importModule: async file => page(file.match(/(\w+)\.js$/)[1])});
    vm.runInContext(moduleScript('router.js'), context);
    const shown = () => panels.filter(p => p.classes.has('active')).map(p => p.id.slice(4)).join();
    return {context, tabs, notice, listeners, urls, log, state, location, window, shown};
}

test('a page URL shows its page and brings the page it depends on', async () => {
    const f = routerFixture('/run');
    assert.equal(await f.context.startRouter(), true);
    assert.equal(f.shown(), 'run');
    assert.deepEqual(f.log, ['init config', 'init run', 'enter run']);
    assert.deepEqual(f.urls, ['replace /run']);
    assert.equal(f.window.runHandler, 'run');
    assert.equal(f.notice.hidden, true);
    assert.equal(f.context.document.title, 'Model & Run - OpenMagFDM');
    for (const [url, name] of [['/', 'config'], ['/results/', 'dashboard'], ['/nothing', 'config']]) assert.equal(f.context.pageFromPath(url), name);
});

test('a link may tell the page what to show, and that part of the address is kept', async () => {
    const f = routerFixture('/view3d'); f.location.search = '?result=run';
    await f.context.startRouter();
    await f.context.switchTab('view3d', {query: '?result=run'});
    await f.context.switchTab('view3d', {query: '?model=a.step'});
    f.location.search = '?model=a.step';
    await f.context.switchTab('files');
    assert.deepEqual(f.urls, ['replace /view3d?result=run', 'push /view3d?model=a.step', 'push /files']);
    assert.equal(f.log.filter(x => x === 'enter view3d').length, 3);
});

test('links add to the history once, back does not, and a loaded page is shown at once', async () => {
    const f = routerFixture(); await f.context.startRouter();
    const click = (tab, extra = {}) => { let prevented = false; f.tabs.find(t => t.dataset.tab === tab).listeners.click({preventDefault() { prevented = true; }, ...extra}); return prevented; };
    assert.equal(click('files', {ctrlKey: true}), false, 'a new browser tab is left to the browser');
    assert.equal(await f.context.switchTab('files'), true);
    await f.context.switchTab('files');
    assert.deepEqual(f.urls, ['replace /config', 'push /files']);
    f.location.pathname = '/config'; f.listeners.popstate();
    assert.equal(f.shown(), 'config', 'no wait for a page that is loaded');
    assert.equal(f.urls.length, 2);
    assert.equal(click('files'), true);
    assert.equal(f.shown(), 'files');
    assert.deepEqual(f.log.filter(x => x.startsWith('init')), ['init config', 'init files']);
});

test('arrow keys move between pages, history shortcuts are left to the browser', async () => {
    const f = routerFixture(); await f.context.startRouter();
    const key = (tab, name, extra = {}) => { let prevented = false; f.tabs.find(t => t.dataset.tab === tab).listeners.keydown({key: name, preventDefault() { prevented = true; }, ...extra}); return prevented; };
    assert.equal(key('config', 'ArrowLeft', {altKey: true}), false);
    assert.equal(key('config', 'ArrowLeft', {metaKey: true}), false);
    assert.deepEqual(f.urls, ['replace /config']);
    assert.equal(key('config', 'ArrowRight'), true);
    assert.ok(f.tabs[1].focused);
});

test('the last navigation wins while pages load', async () => {
    const f = routerFixture(); await f.context.startRouter();
    const slow = f.context.switchTab('dashboard'), next = f.context.switchTab('jobs');
    assert.deepEqual(await Promise.all([slow, next]), [false, true]);
    assert.equal(f.shown(), 'jobs');
    assert.equal(f.location.pathname, '/jobs');
});

test('a page that cannot be loaded keeps the current page, says so and can be retried', async () => {
    const f = routerFixture(); await f.context.startRouter();
    const load = f.context.importModule;
    f.context.importModule = async () => { throw Error('offline'); };
    assert.equal(await f.context.switchTab('files'), false);
    assert.equal(f.shown(), 'config'); assert.equal(f.location.pathname, '/config');
    assert.match(f.notice.textContent, /Files is not available: offline/);
    assert.equal(f.notice.dataset.state, 'error');
    f.context.importModule = load;
    assert.equal(await f.context.switchTab('files'), true);
    assert.equal(f.notice.hidden, true);
});

test('the server returns the application for every page URL of the router', async t => {
    const context = vm.createContext({});
    vm.runInContext(moduleScript('router.js') + '\nthis.pages = pages;', context);
    assert.deepEqual(Object.values(context.pages).map(p => p.path), paths);
    process.env.OPENMAGFDM_NO_LISTEN = '1'; process.env.OPENMAGFDM_SKIP_INIT = '1';
    const {app} = require('../server');
    const server = await new Promise(resolve => { const s = app.listen(0, '127.0.0.1', () => resolve(s)); });
    t.after(() => new Promise(resolve => server.close(resolve)));
    const base = `http://127.0.0.1:${server.address().port}`;
    for (const url of ['/', ...paths]) {
        const response = await fetch(base + url);
        assert.equal(response.status, 200, url);
        assert.equal(await response.text(), html, url);
        assert.ok(html.includes(`href="${url}"`) || url === '/', `${url} has a link`);
    }
    assert.equal((await fetch(base + '/nothing')).status, 404);
    const script = await fetch(base + '/js/main.js');
    assert.match(script.headers.get('content-type'), /javascript/);
});
