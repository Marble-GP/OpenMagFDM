// The assistant: a conversation at the right edge of every page (its place there: shell/helper-button.js). What it wants to
// change is shown as a request, and only the server carries it out, exactly as shown, after the user's approval.
import { loadConfig, refreshConfigList, saveConfig } from '../config/documents.js';
import { render as formatted } from '../core/markdown.js';
import { AppState } from '../core/state.js';
import { ensurePage, switchTab } from '../router.js';
import { JobsPanel } from '../shell/jobs-panel.js';
import { Workbench } from '../shell/workbench.js';
import { activity, computer, described, element, showAnswer, showChanges, stoppedText } from './answers.js';
import { openSetup, setupView } from './setup.js';
import { ask, turn } from './stream.js';

const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
export const HelperPanel = (() => {
    let place = null, status = null, conversation, working = null, requests = null, settingUp = false, polling = null, stoppedAt = 0, seen = true, proposed = null, refused = false;
    const title = element('strong', { id: 'helperTitle', text: 'Assistant' }), model = element('small');
    const button = (text, onclick, label) => element('button', { type: 'button', className: 'btn-secondary', text, onclick, ...(label ? { title: label, ariaLabel: label } : {}) });
    const fresh = button('New', () => void begin(), 'Begin a new conversation'), settings = button('Settings', () => void toggleSetup());
    const log = element('div', { className: 'helper-log', role: 'log', tabIndex: 0, ariaLabel: 'Conversation' });
    const setup = element('div', { className: 'helper-settings' });
    const input = element('textarea', { rows: 3, placeholder: 'Ask about OpenMagFDM, or say what to do', ariaLabel: 'Message to the assistant' });
    const reads = element('span', { className: 'helper-reads' }), send = element('button', { type: 'submit', className: 'btn-primary', text: 'Send' });
    const goes = element('p', { className: 'helper-goes' });
    const form = element('form', { className: 'helper-form' }, goes, input, element('div', {}, reads, send));
    const root = element('aside', { id: 'helperPanel', className: 'helper-panel', hidden: true }, element('div', { className: 'helper-head' }, element('span', {}, title, model), fresh, settings, element('button', { type: 'button', className: 'helper-close', text: '×', title: 'Close', ariaLabel: 'Close the assistant', onclick: () => place.close() })), setup, log, form);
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
        if (working) { stoppedAt = performance.now(); working.abort(); }
        conversation = undefined; requests = null; proposed = null; refused = false;
        welcome();
        render();
        input.focus();
        if (old) await ask(`conversations/${old}`, 'DELETE', { userId: AppState.userId }).catch(() => {});
    }
    async function manual({ document: name, section }) {
        const dialog = element('dialog', { className: 'workspace-dialog helper-manual' }), shut = element('button', { type: 'button', className: 'btn-secondary', text: 'Close', onclick: () => dialog.close() });
        dialog.append(element('h2', { text: `${section}, ${name}` }), element('div', { className: 'manual-text', text: 'Loading…' }), element('div', { className: 'button-group' }, shut));
        dialog.addEventListener('close', () => dialog.remove(), { once: true });
        document.body.append(dialog);
        dialog.showModal();
        const text = await ask(`manual?${new URLSearchParams({ document: name, section })}`).then(({ content }) => content, error => error.message);
        dialog.querySelector('.manual-text').replaceChildren(...formatted(text, target => /^https?:/.test(target) ? target : null));
    }
    // What is open in the editor goes with every message, up to the size that the server takes; it decides whether the message
    // is about it.
    function open() {
        const name = AppState.loadedConfigFile, yaml = AppState.aceEditor?.getValue();
        return name && yaml !== undefined && !AppState.configLoadPending && new Blob([yaml]).size <= 100 * 1024 ? { name, yaml, saved: !Workbench.dirty() } : null;
    }
    // ---- drafts: nothing of them is in the editor or in a file before the user says so ----
    // sent: what was open when the message was written, the text that a change is about.
    function draftCard(sent) {
        let event = null, decided = false;
        const heading = element('h3'), extent = element('small'), text = element('pre', { className: 'helper-draft' }), note = element('p', { role: 'status' }), name = element('input', { type: 'text', ariaLabel: 'File name', value: 'new_config.yaml' });
        const buttons = element('div', { className: 'button-group', hidden: true }), card = element('section', { className: 'helper-card helper-request', ariaLabel: 'Proposed configuration' }, heading, extent, text, buttons, note);
        const end = words => { decided = true; buttons.remove(); note.textContent = words; if (proposed === self) proposed = null; render(); };
        const act = (label, primary, work) => element('button', { type: 'button', className: primary ? 'btn-primary' : 'btn-secondary', text: label, onclick: async () => {
            for (const one of buttons.querySelectorAll('button')) one.disabled = true;
            note.textContent = '';
            try { const words = await work(); if (words) end(words); } catch (error) { note.textContent = error.message; }
            for (const one of buttons.querySelectorAll('button')) one.disabled = false;
        } });
        async function apply(save) {
            const now = open();
            if (AppState.configSaving || !now) throw new Error('Wait until the configuration is loaded or saved.');
            if (now.name !== sent.name || now.yaml !== sent.yaml) throw new Error(`The editor has changed since you asked. Ask again, so that nothing of it is lost.`);
            await switchTab('config');
            const editor = AppState.aceEditor, whole = new (ace.require('ace/range').Range)(0, 0, editor.session.getLength(), 0);
            // One step for Undo, unlike a new text for the editor.
            editor.session.replace(whole, event.yaml);
            if (!save) return 'Applied in the editor, not saved. Undo there takes it back.';
            if (!await saveConfig()) return 'Applied in the editor, but it could not be saved: see the message below the editor.';
            return `Applied and saved in ${sent.name}.`;
        }
        async function create() {
            const file = /\.ya?ml$/i.test(name.value.trim()) ? name.value.trim() : `${name.value.trim()}.yaml`;
            const response = await fetch('/api/config', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ file, userId: AppState.userId, content: event.yaml, expectedRevision: null }) }), result = await response.json();
            if (response.status === 409) throw new Error(`${file} exists already: choose another name.`);
            if (!response.ok) throw new Error(result.error || 'The file could not be saved.');
            await refreshConfigList();
            await switchTab('config');
            const select = document.getElementById('configFileSelect');
            select.value = file;
            if (!await loadConfig()) return `Saved as ${file}. The editor kept what it had.`;
            // From now on the editor has it: the server must not go on with its own draft, which misses what the user writes there.
            refused = true;
            return `Saved as ${file} and opened in the editor.`;
        }
        const refuse = () => { refused = true; return 'Refused. Nothing was changed.'; };
        const self = {
            card,
            changesOpen: () => Boolean(event.name),
            show(next) {
                event = { ...next, save: next.save || event?.save };
                heading.textContent = event.name ? `Change ${event.name}` : 'New configuration';
                if (event.name && event.changes) extent.textContent = showChanges(text, event.changes);
                else { extent.textContent = ''; text.textContent = event.yaml; }
            },
            // The answer is complete: now the user can decide. A change that changes nothing needs no decision.
            finish() {
                if (event.name && event.yaml === sent?.yaml) { card.remove(); return; }
                proposed = self;
                // The decision is the last thing to read, whatever the answer says about it.
                const sources = card.parentElement?.querySelector('.helper-sources');
                if (sources) sources.before(card); else card.parentElement?.append(card);
                note.textContent = event.name ? 'Nothing has been changed yet.' : 'It is not saved yet.';
                buttons.append(...(event.name ? [act('Apply', !event.save, () => apply(false)), act('Apply and save', event.save, () => apply(true))] : [name, act('Save and open', true, create)]), act('Refuse', false, async () => refuse()));
                buttons.hidden = false;
            },
            drop() { if (!decided) end('Replaced by what came after it. Nothing was changed.'); }
        };
        return self;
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
    // What is open on the pages may have a new name: Save and Run would look for the old one.
    async function followRenames(asked = []) {
        await ensurePage('files');
        const { followRename, refreshUserFiles } = await import('../files/file-manager.js');
        await refreshUserFiles({ preserveStatus: true });
        const there = id => (AppState.userFiles ?? []).some(({ category, name }) => `${category}/${name}` === id);
        // Of several requests, some may have failed or are still to come.
        const done = asked.filter(({ tool, input }) => tool === 'files_rename' && !there(input.id) && there(input.targetId));
        for (const { input: { id, targetId } } of done) {
            const at = id.indexOf('/') + 1;
            await followRename({ category: id.slice(0, at - 1), name: id.slice(at) }, targetId.slice(at));
        }
    }
    // What the assistant changed is shown on the pages too.
    function changed(name, asked) {
        if (name === 'files_rename') void followRenames(asked).catch(console.error);
        if (['yaml_save', 'files_delete'].includes(name) && AppState.aceEditor) void refreshConfigList();
        if (/^analysis_(start|cancel|resume)$/.test(name)) void JobsPanel.refresh();
    }
    // text: what the user wrote, asked: the requests that were answered; both come back when the server could not begin.
    let editorThen = null; // what was open at the last message; the answers to its requests go on with it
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
            if (!begun && !['conversation', 'starting'].includes(event.type)) { begun = true; if (body.refused) refused = false; }
            const next = event.type === 'starting' && status.place === 'service' ? 'Getting ready' : activity(event), follow = atEnd();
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
                    if (!draft) { proposed?.drop(); refused = false; draft = draftCard(body.editor ?? editorThen); answer.append(draft.card); }
                    draft.show(event);
                    break;
                case 'approval': waiting.push(event); break;
                case 'waiting': ended = true; answer.append(...requestCards(waiting)); break;
                case 'done':
                    ended = true;
                    if (!event.documented) note('The manuals do not tell this, as far as the assistant found.');
                    if (sources?.length) answer.append(element('div', { className: 'helper-sources' }, 'From the manuals:', element('ul', {}, ...sources.map(source => element('li', {}, element('button', { type: 'button', text: source.section, title: source.document, onclick: () => void manual(source) }))))));
                    break;
                case 'stopped': ended = true; note(stoppedText(event.reason)); break;
                case 'error':
                    ended = true;
                    note(event.message, 'helper-error');
                    if (!words && before && !input.value) input.value = before;
                    break;
            }
            if (follow) log.scrollTop = log.scrollHeight;
        };
        try {
            for (;;) {
                // destination: where this page says that the message goes. The server sends it nowhere else.
                try { await turn(path, { ...body, destination: status.destination, ...(conversation ? { conversation } : {}) }, show, controller.signal); break; }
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
                if (['HELPER_DISABLED', 'HELPER_NOT_INSTALLED', 'HELPER_DESTINATION'].includes(error.code)) void refresh();
            }
        } finally {
            clearInterval(clock);
            line.remove();
            // A draft can be decided about however the turn ended, unless a new conversation took its place. When the model asked
            // to save a new configuration, that request is the one to answer.
            if (draft && answer.isConnected && (draft.changesOpen() || !waiting.some(({ tool }) => tool === 'yaml_write'))) draft.finish();
            if (working === controller) working = null;
            if (root.hidden) seen = false;
            render();
        }
    }
    function submit() {
        if (working) { stoppedAt = performance.now(); working.abort(); return; }
        const text = input.value.trim();
        if (!text) return;
        if (!conversation) log.replaceChildren();
        requests?.forEach(({ drop }) => drop());
        requests = null;
        add(log, element('div', { className: 'helper-question', text }));
        input.value = '';
        const editor = editorThen = open();
        void run('chat', { text, ...(editor ? { editor } : {}), ...(refused ? { refused } : {}) }, { text });
    }
    form.addEventListener('submit', event => { event.preventDefault(); submit(); });
    // Enter sends, but not the one that ends a Japanese conversion.
    input.addEventListener('keydown', event => { if (event.key === 'Enter' && !event.shiftKey && !event.isComposing && event.keyCode !== 229) { event.preventDefault(); if (!working) submit(); } });
    root.addEventListener('keydown', event => { if (event.key === 'Escape' && !event.isComposing && !place.docked()) place.close(); });

    // ---- the panel ----
    // The settings show the present state, read before they open: what is entered there must not be built anew.
    async function toggleSetup() {
        settings.disabled = true;
        if (!settingUp) await refresh();
        settingUp = !settingUp;
        openSetup();
        render();
    }
    const tellOpen = () => { const editor = open(); reads.textContent = editor ? `Reads ${editor.name} in the editor` : ''; };
    function render() {
        if (!status) return;
        tellOpen();
        place.tell(requests || proposed ? 'Needs your approval' : working ? 'Answering' : seen ? '' : 'Answer ready', Boolean(requests || proposed));
        const ready = status.enabled && status.ready && !settingUp, local = status.place === 'local';
        model.textContent = !status.enabled ? '' : local ? status.models.find(({ id }) => id === status.model).name : status.service.model.split(/[\\/]/).at(-1);
        // Where a message goes stands above the place where it is written.
        goes.replaceChildren('Messages and what the assistant reads ', ...(local ? [`stay on ${computer()}`] : ['go to ', element('strong', { text: status.destination })]));
        setup.hidden = ready; log.hidden = form.hidden = fresh.hidden = !ready;
        settings.hidden = !(status.enabled && status.ready && status.editable);
        settings.disabled = Boolean(working);
        settings.textContent = settingUp ? 'Back' : 'Settings';
        send.textContent = working ? 'Stop' : 'Send';
        if (ready) return;
        const choosing = document.activeElement?.type === 'radio' && setup.contains(document.activeElement) ? document.activeElement.name : null;
        setup.replaceChildren(setupView(status, { update, done: () => { settingUp = false; render(); input.focus(); } }));
        if (choosing) setup.querySelector(`input[name=${choosing}]:checked`)?.focus({ preventScroll: true });
    }
    function update(next) {
        const before = status;
        status = next;
        // What was chosen is ready: on to the conversation. After a download only when it was for the model in use.
        if (before && (before.install?.active && !next.install?.active && next.installed && next.place === 'local' || before.destination !== next.destination && next.ready)) settingUp = false;
        // The server has ended the conversations with the other place.
        if (before && before.destination !== next.destination && conversation) {
            conversation = undefined; proposed = null;
            requests?.forEach(({ drop }) => drop());
            requests = null;
            add(log, element('p', { className: 'helper-note', text: next.place === 'local' ? `From here on the assistant works on ${computer()} and does not know what was said before.` : `From here on the assistant works with ${next.destination} and does not know what was said before.` }));
        }
        render();
        clearTimeout(polling);
        if (next.install?.active && !root.hidden) polling = setTimeout(() => void refresh(), 1000);
    }
    const refresh = () => ask('status').then(update, () => { if (status?.install?.active && !root.hidden) polling = setTimeout(() => void refresh(), 3000); });
    // ---- its place in the window ----
    // It must not show an old state: opened() ends when the server has told the present one.
    async function opened() {
        if (!log.childElementCount) welcome();
        update(await ask('status'));
        seen = true;
        render();
        if (status.install?.active) polling = setTimeout(() => void refresh(), 1000);
    }
    const closed = () => clearTimeout(polling);
    const focus = () => (form.hidden ? setup.querySelector('button, input') : input)?.focus({ preventScroll: true });
    return { root, connect: value => { place = value; Workbench.onChange(tellOpen); }, opened, closed, focus };
})();
