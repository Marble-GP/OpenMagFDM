// The manuals on the Help page: a list, and one of them to read. The address names the one that is open
// (/integrations?manual=CONFIGURATION.md#manual-mesh), so that links between manuals and the Back button work.
import { anchor, render } from '../core/markdown.js';

const el = id => document.getElementById(id);
const address = (document, section = '') => `/integrations?manual=${encodeURIComponent(document)}${section ? `#manual-${section}` : ''}`;
let known = null, shown = null, turn = 0;

function status(text, error = false) { el('manualStatus').textContent = text; el('manualStatus').dataset.state = error ? 'error' : ''; }
async function list() {
    if (known) return known;
    const response = await fetch('/api/manuals'), data = await response.json();
    if (!response.ok || !data.success) throw Error(data.error || `HTTP ${response.status}`);
    return known = data.manuals;
}
// Links of a manual: to a heading of the same one, to another manual, or to the web.
const linkFrom = name => target => {
    if (/^https?:\/\//.test(target)) return target;
    const [file, section = ''] = target.split('#');
    if (!file) return address(name, section);
    return known.some(manual => manual.document === file) ? address(file, section) : null;
};
function go(event) {
    const link = event.target.closest('a[href="/integrations"], a[href^="/integrations?manual="]');
    if (!link || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    history.pushState(null, '', link.href);
    void showManual();
}
export async function showManual() {
    const name = new URLSearchParams(location.search).get('manual'), token = ++turn;
    el('manualReader').hidden = !name;
    el('manualList').hidden = Boolean(name);
    el('integrationsRest').hidden = Boolean(name);
    status('');
    try {
        const manuals = await list();
        if (token !== turn) return;
        if (!name) {
            if (!manuals.length) return status('The manuals (the folder docs) are not installed next to this server.');
            el('manualList').replaceChildren(...manuals.map(({ document: file, title }) => {
                const item = document.createElement('li'), link = document.createElement('a');
                link.href = address(file); link.textContent = title;
                item.append(link);
                return item;
            }));
            return;
        }
        if (shown !== name) {
            shown = null;
            el('manualText').replaceChildren(); el('manualContents').replaceChildren();
            status('Loading…');
            const response = await fetch(`/api/manuals/${encodeURIComponent(name)}`);
            if (!response.ok) throw Error((await response.json().catch(() => ({}))).error || `HTTP ${response.status}`);
            const text = await response.text();
            if (token !== turn) return;
            el('manualText').replaceChildren(...render(text, linkFrom(name)));
            el('manualContents').replaceChildren(...[...el('manualText').querySelectorAll('h3')].map(heading => {
                const item = document.createElement('li'), link = document.createElement('a');
                link.href = address(name, anchor(heading.textContent)); link.textContent = heading.textContent;
                item.append(link);
                return item;
            }));
            shown = name;
            status('');
        }
        const place = location.hash && document.getElementById(decodeURIComponent(location.hash.slice(1)));
        if (place) place.scrollIntoView();
        else el('manuals').closest('.tab-content').scrollTop = 0;
    } catch (error) { if (token === turn) status(`The manual could not be read: ${error.message}`, true); }
}
export function mountManuals() {
    el('manuals').addEventListener('click', go);
}
