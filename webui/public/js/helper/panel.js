// The assistant: a conversation at the right edge of every page. What it wants to change is shown as a request, and only
// the server carries it out, exactly as shown, after the user's approval.
import { refreshConfigList, syncConfigPicker } from '../config/documents.js';
import { AppState } from '../core/state.js';
import { ensurePage, switchTab } from '../router.js';
import { JobsPanel } from '../shell/jobs-panel.js';
import { Workbench } from '../shell/workbench.js';
import { activity, described, element, showAnswer, stoppedText } from './answers.js';
import { setupView } from './setup.js';
import { ask, turn } from './stream.js';

const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
export const HelperPanel = (() => {
    let opener = null, status = null, conversation, working = null, requests = null, settingUp = false, polling = null, stoppedAt = 0;
    const title = element('strong', { id: 'helperTitle', text: 'Assistant' }), model = element('small');
    const button = (text, onclick, label) => element('button', { type: 'button', className: 'btn-secondary', text, onclick, ...(label ? { title: label, ariaLabel: label } : {}) });
    const fresh = button('New', () => void begin(), 'Begin a new conversation'), settings = button('Settings', () => { settingUp = !settingUp; render(); });
    const log = element('div', { className: 'helper-log', role: 'log', tabIndex: 0, ariaLabel: 'Conversation' });
    const setup = element('div');
    const input = element('textarea', { rows: 3, placeholder: 'Ask about OpenMagFDM, or say what to do', ariaLabel: 'Message to the assistant' });
    const withEditor = element('input', { type: 'checkbox' }), send = element('button', { type: 'submit', className: 'btn-primary', text: 'Send' });
    const form = element('form', { className: 'helper-form' }, input, element('div', {}, element('label', { title: 'Sends the text of the editor with the message, also what is not saved' }, withEditor, ' With the configuration in the editor'), send));
    const root = element('aside', { id: 'helperPanel', className: 'helper-panel', hidden: true }, element('div', { className: 'helper-head' }, element('span', {}, title, model), fresh, settings, button('×', () => close(), 'Close the assistant')), setup, log, form);
    root.setAttribute('aria-labelledby', title.id);

    // ---- the conversation ----
    const atEnd = () => log.scrollHeight - log.scrollTop - log.clientHeight < 60;
    function add(target, ...children) { const follow = atEnd(); target.append(...children); if (follow) log.scrollTop = log.scrollHeight; }
    function welcome() {
        log.replaceChildren(element('p', { className: 'helper-note', text: 'For example:' }), ...['How do I stop a running analysis?', 'Write a 2D polar configuration with an iron rotor and air.', 'Show my last results.'].map(text =>
            element('button', { type: 'button', className: 'helper-example', text, onclick: () => { input.value = text; input.focus(); } })));
    }
    async function begin() {
        const old = conversation;
        working?.abort();
        conversation = undefined; requests = null;
        welcome();
        input.focus();
        if (old) await ask(`conversations/${old}`, 'DELETE', { userId: AppState.userId }).catch(() => {});
    }
    async function manual({ document: name, section }) {
        const dialog = element('dialog', { className: 'workspace-dialog helper-manual' }), shut = element('button', { type: 'button', className: 'btn-secondary', text: 'Close', onclick: () => dialog.close() });
        dialog.append(element('h2', { text: `${name} › ${section}` }), element('pre', { text: 'Loading…' }), element('div', { className: 'button-group' }, shut));
        dialog.addEventListener('close', () => dialog.remove(), { once: true });
        document.body.append(dialog);
        dialog.showModal();
        const text = await ask(`manual?${new URLSearchParams({ document: name, section })}`).then(({ content }) => content, error => error.message);
        dialog.querySelector('pre').textContent = text;
    }
    async function toEditor(yaml, note) {
        try {
            await ensurePage('config');
            const editor = AppState.aceEditor;
            if (AppState.configSaving || AppState.configLoadPending) { note.textContent = 'Wait until the configuration is loaded or saved.'; return; }
            if (editor.getValue() !== yaml && !confirm(`Replace the text in the editor (${AppState.loadedConfigFile || 'no file'}) with the draft? Nothing is saved; Undo in the editor brings the text back.`)) return;
            editor.setValue(yaml, -1);
            await switchTab('config');
            note.textContent = 'In the editor, not saved. "Save" would replace the open file; "Save As" makes a new one.';
        } catch (error) { note.textContent = error.message; }
    }
    function draftCard() {
        let yaml = '';
        const text = element('pre'), note = element('small', { role: 'status' });
        const card = element('details', { className: 'helper-card', open: true }, element('summary', { text: 'Draft, not saved' }), text, element('div', { className: 'button-group' },
            button('Copy', () => navigator.clipboard.writeText(yaml).then(() => { note.textContent = 'Copied.'; }, () => { note.textContent = 'The browser did not allow it.'; })), button('Put into the editor', () => void toEditor(yaml, note))), note);
        return { card, show(content) { yaml = text.textContent = content; } };
    }
    // The cards of the requests of one turn; they are answered together.
    function requestCards(events) {
        const answers = {}, cards = [];
        for (const event of events) {
            const { title: heading, facts, content } = described(event), state = element('p', { role: 'status' });
            const list = element('dl', {}, ...facts.flatMap(([name, value]) => [element('dt', { text: name }), element('dd', { text: value })]));
            const decide = approved => {
                answers[event.id] = approved;
                buttons.remove();
                state.textContent = approved ? 'Approved.' : 'Refused.';
                if (Object.keys(answers).length === events.length) { requests = null; void run('decisions', { decisions: answers }, { asked: events }); }
            };
            const buttons = element('div', { className: 'button-group' }, element('button', { type: 'button', className: 'btn-primary', text: 'Approve', onclick: () => decide(true) }), button('Refuse', () => decide(false)));
            cards.push({ card: element('section', { className: 'helper-card helper-request', ariaLabel: heading }, element('h3', { text: heading }), list, ...(content === undefined ? [] : [element('details', {}, element('summary', { text: 'Contents' }), element('pre', { text: content }))]), buttons, state), drop: () => { if (buttons.isConnected) { buttons.remove(); state.textContent = 'Not carried out.'; } } });
        }
        requests = cards;
        return cards.map(({ card }) => card);
    }
    // The file in the editor may have a new name: Save would look for the old one.
    async function refreshConfigs(asked = []) {
        await refreshConfigList();
        const select = document.getElementById('configFileSelect'), there = name => [...select.options].some(({ value }) => value === name);
        const renamed = asked.find(({ tool, input }) => tool === 'files_rename' && input.id === `configs/${AppState.loadedConfigFile}`)?.input.targetId.slice('configs/'.length);
        if (!renamed || there(AppState.loadedConfigFile) || !there(renamed)) return;
        AppState.loadedConfigFile = select.value = renamed;
        syncConfigPicker();
        Workbench.refresh();
    }
    // What the assistant changed is shown on the pages too.
    function changed(name, asked) {
        if (['yaml_save', 'files_rename', 'files_delete'].includes(name) && AppState.aceEditor) void refreshConfigs(asked);
        if (/^analysis_(start|cancel|resume)$/.test(name)) void JobsPanel.refresh();
    }
    // text: what the user wrote, asked: the requests that were answered; both come back when the server could not begin.
    const NOT_BEGUN = ['HELPER_BUSY', 'HELPER_MEMORY', 'HELPER_NOT_INSTALLED', 'HELPER_RUNTIME'];
    async function run(path, body, { text: before, asked } = {}) {
        const answer = element('div', { className: 'helper-answer' }), line = element('p', { className: 'helper-activity', role: 'status' }), thoughts = element('pre'), thinking = element('details', { className: 'helper-thoughts', hidden: true }, element('summary', { text: 'Thoughts' }), thoughts);
        const controller = working = new AbortController(), started = performance.now(), waiting = [];
        let doing = 'Sending', block = null, words = '', draft = null, sources = null, ended = false, begun = false;
        const tell = () => { line.textContent = `${doing}… ${Math.round((performance.now() - started) / 1000)} s`; };
        const clock = setInterval(tell, 1000), note = (text, className = 'helper-note') => add(answer, element('p', { className, text }));
        tell();
        add(log, answer, thinking, line);
        log.scrollTop = log.scrollHeight;
        render();
        const show = event => {
            if (event.type === 'error' && !begun) throw Object.assign(new Error(event.message), { code: event.code });
            if (!['conversation', 'starting'].includes(event.type)) begun = true;
            const next = activity(event), follow = atEnd();
            if (next && next !== doing) { doing = next; tell(); }
            switch (event.type) {
                case 'conversation': conversation = event.id; break;
                // A second task begins the answer anew.
                case 'task': block?.remove(); block = null; words = ''; break;
                case 'sources': sources = event.sources; break;
                case 'thinking': thinking.hidden = false; thoughts.textContent += event.text; break;
                case 'text':
                    if (!block) { words = ''; block = element('div', { className: 'helper-text' }); answer.append(block); }
                    showAnswer(block, words += event.text);
                    break;
                case 'tool': block = null; break;
                case 'result':
                    if (event.ok) changed(event.name, asked);
                    answer.append(element('p', { className: 'helper-step', text: `${event.ok ? '✓' : '✗'} ${event.name}${event.ok || !event.message ? '' : `: ${event.message}`}` }));
                    break;
                case 'picture': answer.append(element('img', { alt: `Picture from ${event.tool}`, src: `data:image/png;base64,${event.png}` })); break;
                case 'draft':
                    if (!draft) { draft = draftCard(); answer.append(draft.card); }
                    draft.show(event.yaml);
                    break;
                case 'approval': waiting.push(event); break;
                case 'waiting': ended = true; answer.append(...requestCards(waiting)); break;
                case 'done':
                    ended = true;
                    if (!event.documented) note('The manuals do not tell this, as far as the assistant found.');
                    if (sources?.length) answer.append(element('div', { className: 'helper-sources' }, 'Manuals: ', ...sources.map(source => element('button', { type: 'button', text: source.section, title: source.document, onclick: () => void manual(source) }))));
                    break;
                case 'stopped': ended = true; note(stoppedText(event.reason)); break;
                case 'error': ended = true; note(event.message, 'helper-error'); break;
            }
            if (follow) log.scrollTop = log.scrollHeight;
        };
        try {
            for (;;) {
                try { await turn(path, { ...body, ...(conversation ? { conversation } : {}) }, show, controller.signal); break; }
                // After Stop the server needs a moment to end the last answer.
                catch (error) { if (error.code !== 'HELPER_BUSY' || performance.now() - stoppedAt > 5000) throw error; await wait(300); }
            }
            if (!ended) note('The connection ended before the answer was complete.', 'helper-error');
        } catch (error) {
            if (controller.signal.aborted) note(stoppedText('user'));
            else {
                if (error.code === 'HELPER_CONVERSATION') conversation = undefined;
                note(error.message, 'helper-error');
                // Nothing was done: the text goes back, and requests can be answered again.
                if (error.code && before && !input.value) input.value = before;
                if (asked && NOT_BEGUN.includes(error.code)) add(answer, ...requestCards(asked));
                if (['HELPER_DISABLED', 'HELPER_NOT_INSTALLED'].includes(error.code)) void refresh();
            }
        } finally {
            clearInterval(clock);
            line.remove();
            if (working === controller) working = null;
            render();
        }
    }
    function submit() {
        if (working) { stoppedAt = performance.now(); working.abort(); return; }
        const text = input.value.trim();
        if (!text) return;
        const yaml = withEditor.checked ? AppState.aceEditor?.getValue() : undefined;
        if (!conversation) log.replaceChildren();
        requests?.forEach(({ drop }) => drop());
        requests = null;
        add(log, element('div', { className: 'helper-question', text: yaml ? `${text}\n\n(with ${AppState.loadedConfigFile || 'the text'} from the editor)` : text }));
        input.value = '';
        withEditor.checked = false;
        void run('chat', { text: yaml ? `${text}\n\n\`\`\`yaml\n${yaml.replace(/\n*$/, '\n')}\`\`\`` : text }, { text });
    }
    form.addEventListener('submit', event => { event.preventDefault(); submit(); });
    // Enter sends, but not the one that ends a Japanese conversion.
    input.addEventListener('keydown', event => { if (event.key === 'Enter' && !event.shiftKey && !event.isComposing && event.keyCode !== 229) { event.preventDefault(); if (!working) submit(); } });
    root.addEventListener('keydown', event => { if (event.key === 'Escape' && !event.isComposing) close(); });

    // ---- the panel ----
    function render() {
        if (!status) return;
        const ready = status.enabled && status.installed && !settingUp;
        model.textContent = status.enabled ? status.models.find(({ id }) => id === status.model).name : '';
        setup.hidden = ready; log.hidden = form.hidden = fresh.hidden = !ready;
        settings.hidden = !(status.enabled && status.installed && status.editable);
        settings.disabled = Boolean(working);
        settings.textContent = settingUp ? 'Back' : 'Settings';
        send.textContent = working ? 'Stop' : 'Send';
        if (!ready) setup.replaceChildren(setupView(status, { update, done: () => { settingUp = false; render(); input.focus(); } }));
    }
    function update(next) {
        const installing = status?.install?.active;
        status = next;
        // A finished download leads to the conversation.
        if (installing && !next.install?.active && next.installed) settingUp = false;
        render();
        clearTimeout(polling);
        if (next.install?.active && !root.hidden) polling = setTimeout(() => void refresh(), 1000);
    }
    const refresh = () => ask('status').then(update, () => { if (status?.install?.active && !root.hidden) polling = setTimeout(() => void refresh(), 3000); });
    function shown(open) {
        root.hidden = !open;
        document.body.classList.toggle('helper-open', open);
        opener.setAttribute('aria-expanded', String(open));
        // The editor and the plots take their width from the page.
        window.dispatchEvent(new Event('resize'));
    }
    function close() { clearTimeout(polling); shown(false); opener.focus(); }
    async function toggle(from) {
        opener = from;
        if (!root.isConnected) { document.body.append(root); welcome(); }
        if (!root.hidden) return close();
        update(await ask('status'));
        shown(true);
        if (status.install?.active) void refresh();
        (form.hidden ? setup.querySelector('button, input') : input)?.focus();
    }
    return { toggle };
})();
