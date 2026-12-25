// Page navigation in the single HTML document: every page has its own URL, and its
// scripts are loaded on the first visit.
//
// A page module (pages/*.js) exports
//   handlers  functions that the inline event handlers of the page call
//   init()    runs once, before the page is shown for the first time
//   enter()   runs at every visit
import { AppState } from './core/state.js';
import { Workbench } from './shell/workbench.js';

// The server returns index.html for these paths (automation/pages.js).
const pages = {
    config: { path: '/config', title: 'Configuration', load: () => import('./pages/config.js') },
    // The run review and the YAML tools work on the configuration editor.
    run: { path: '/run', title: 'Model & Run', requires: 'config', load: () => import('./pages/run.js') },
    jobs: { path: '/jobs', title: 'Jobs', load: () => import('./pages/jobs.js') },
    dashboard: { path: '/results', title: 'Results', load: () => import('./pages/results.js') },
    view3d: { path: '/view3d', title: '3D View', load: () => import('./pages/view3d.js') },
    files: { path: '/files', title: 'Files', load: () => import('./pages/files.js') },
    integrations: { path: '/integrations', title: 'Help & Integrations', load: () => import('./pages/integrations.js') },
};
let navigation = 0;

export function pageFromPath(pathname) {
    const path = pathname.replace(/\/+$/, '');
    return Object.keys(pages).find(name => pages[name].path === path) || 'config';
}

// Load and initialise a page without showing it.
export function ensurePage(name) {
    const page = pages[name];
    page.ready ??= (async () => {
        if (page.requires) await ensurePage(page.requires);
        const module = await page.load();
        Object.assign(window, module.handlers);
        await module.init?.();
        page.module = module;
    })().catch(error => {
        page.ready = null;
        throw error;
    });
    return page.ready;
}

function notice(message, error = false) {
    const element = document.getElementById('pageNotice');
    element.textContent = message;
    element.hidden = !message;
    element.dataset.state = error ? 'error' : 'loading';
}

function show(name) {
    document.querySelectorAll('.tab').forEach(tab => {
        const active = tab.dataset.tab === name;
        tab.classList.toggle('active', active);
        tab.setAttribute('aria-selected', String(active));
        tab.tabIndex = active ? 0 : -1;
    });
    document.querySelectorAll('.tab-content').forEach(content => {
        content.classList.toggle('active', content.id === `tab-${name}`);
    });
    document.title = `${pages[name].title} - OpenMagFDM`;
    AppState.currentTab = name;
    Workbench.schedule();
}

/**
 * Show a page. A page that is already loaded is shown before this returns its promise.
 * @param {string} name - Page name (data-tab of its link)
 * @param {{url?: 'push'|'replace'|'keep', query?: string}} options - What to do with the address bar; the query (?…) tells
 *     the page what to show
 * @returns {Promise<boolean>} - false when the page failed to load or the user went elsewhere
 */
export async function switchTab(name, { url = 'push', query = '' } = {}) {
    const page = pages[name], token = ++navigation;
    if (!page.module) {
        notice('Loading…');
        try {
            await ensurePage(name);
        } catch (error) {
            console.error(`Failed to load the page ${name}:`, error);
            if (token === navigation) notice(`${page.title} is not available: ${error.message}. Reload the browser page to try again.`, true);
            return false;
        }
        if (token !== navigation) return false;
    }
    notice('');
    if (url === 'replace') history.replaceState(null, '', page.path + (pageFromPath(location.pathname) === name && `${location.search || ''}${location.hash || ''}` || ''));
    else if (url === 'push' && (location.pathname !== page.path || (query && location.search !== query))) history.pushState(null, '', page.path + query);
    show(name);
    page.module.enter?.();
    return true;
}

// Bind the page links and the browser history, then show the page of the current URL.
export function startRouter() {
    const tabs = [...document.querySelectorAll('.tab')];
    tabs.forEach((tab, i) => {
        tab.addEventListener('click', event => {
            // Leave "open in a new tab or window" to the browser.
            if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
            event.preventDefault();
            void switchTab(tab.dataset.tab);
        });
        tab.addEventListener('keydown', event => {
            // Alt+Left and the like are the history keys of the browser.
            if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
            const step = { ArrowLeft: -1, ArrowUp: -1, ArrowRight: 1, ArrowDown: 1, ' ': 0 }[event.key];
            const next = event.key === 'Home' ? 0 : event.key === 'End' ? tabs.length - 1
                : step === undefined ? -1 : (i + step + tabs.length) % tabs.length;
            if (next < 0) return;
            event.preventDefault();
            tabs[next].focus();
            void switchTab(tabs[next].dataset.tab);
        });
    });
    document.querySelectorAll('.tab-content').forEach(panel => {
        panel.setAttribute('role', 'tabpanel');
        panel.setAttribute('aria-labelledby', panel.id.replace('tab-', 'nav-'));
    });
    window.addEventListener('popstate', () => void switchTab(pageFromPath(location.pathname), { url: 'keep' }));
    return switchTab(pageFromPath(location.pathname), { url: 'replace' });
}
