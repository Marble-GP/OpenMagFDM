// Turning the assistant on, choosing its model and downloading it.
import { ask } from './stream.js';
import { element } from './answers.js';

const gigabytes = bytes => bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : `${Math.round(bytes / 1e6)} MB`;
const NOTES = { small: 'quicker, but more often wrong', medium: 'recommended' };

// status: the last answer of the server; update(status) takes a newer one; done(): the user goes to the conversation.
export function setupView(status, { update, done }) {
    const root = element('div', { className: 'helper-setup' }), message = element('p', { className: 'helper-error', role: 'alert' });
    const act = (text, className, work, question) => {
        const button = element('button', { type: 'button', className, text });
        button.addEventListener('click', async () => {
            if (question && !confirm(question)) return;
            button.disabled = true;
            message.textContent = '';
            try { update(await work()); } catch (error) { message.textContent = error.message; } finally { button.disabled = false; }
        });
        return button;
    };
    root.append(element('p', { text: 'The assistant answers questions about OpenMagFDM, writes configurations and works with your files and analyses. Its language model runs on the computer of this server: questions and files are not sent to other services. Every change waits for your approval. Its answers can be wrong: check them.' }));
    if (!status.enabled) {
        root.append(status.editable ? element('div', { className: 'button-group' }, act('Turn on', 'btn-primary', () => ask('settings', 'PUT', { enabled: true }))) : element('p', { text: 'An administrator has turned it off.' }), message);
        return root;
    }
    const { install } = status;
    if (install?.active) {
        const share = install.total ? install.done / install.total : 0;
        root.append(element('p', { role: 'status', text: `Downloading ${install.what}: ${gigabytes(install.done)} of ${gigabytes(install.total)} (${Math.floor(100 * share)} %)` }), element('progress', { max: 1, value: share }));
        if (status.editable) root.append(element('div', { className: 'button-group' }, act('Pause', 'btn-secondary', () => ask('install', 'DELETE'))));
        root.append(element('p', { className: 'helper-note', text: 'This page may be closed meanwhile.' }), message);
        return root;
    }
    if (!status.editable) {
        root.append(element('p', { text: status.installed ? 'The model is chosen by the administrator.' : 'Its model is not there yet. Ask the administrator.' }));
        if (status.installed) root.append(element('div', { className: 'button-group' }, element('button', { type: 'button', className: 'btn-primary', text: 'Back to the conversation', onclick: done })));
        return root;
    }
    const models = element('fieldset', { className: 'helper-models' }, element('legend', { text: 'Model' }));
    for (const model of status.models) {
        const input = element('input', { type: 'radio', name: 'helperModel', value: model.id, checked: model.id === status.model });
        input.addEventListener('change', async () => {
            message.textContent = '';
            try { update(await ask('settings', 'PUT', { model: model.id })); } catch (error) { for (const radio of models.querySelectorAll('input')) radio.checked = radio.value === status.model; message.textContent = error.message; }
        });
        const line = element('div', { className: 'helper-model' }, element('label', {}, input, element('span', {}, element('strong', { text: model.name }), ` · ${NOTES[model.tier] ?? model.tier}`,
            element('small', { text: `${gigabytes(model.size)} from huggingface.co/${model.repo} · ${model.license} · needs about ${gigabytes(model.memory)} of free memory` }))));
        if (model.installed) line.append(act('Delete', 'btn-delete', () => ask(`models/${encodeURIComponent(model.id)}`, 'DELETE'), `Delete ${model.name} (${gigabytes(model.size)}) from this computer? It can be downloaded again.`));
        models.append(line);
    }
    root.append(models);
    const chosen = status.models.find(({ id }) => id === status.model), missing = [...status.parts, { ...chosen, source: `huggingface.co/${chosen.repo}` }].filter(part => !part.installed);
    if (install?.error) message.textContent = install.error;
    if (missing.length) {
        root.append(element('p', { text: 'Still to download:' }), element('ul', {}, ...missing.map(({ name, size, source, own }) => element('li', { text: own ? 'llama-server: the path set in the server console does not exist' : `${name} · ${size ? gigabytes(size) : 'not offered for this system'} · ${source}` }))));
        if (!missing.some(({ own }) => own)) root.append(element('div', { className: 'button-group' }, act(`${install?.cancelled || install?.error ? 'Continue the download' : 'Download'} (${gigabytes(missing.reduce((sum, { size }) => sum + (size ?? 0), 0))})`, 'btn-primary', () => ask('install', 'POST', {}))));
    } else root.append(element('div', { className: 'button-group' }, element('button', { type: 'button', className: 'btn-primary', text: 'Back to the conversation', onclick: done })));
    root.append(message, element('div', { className: 'button-group helper-off' }, act('Turn off', 'btn-secondary', () => ask('settings', 'PUT', { enabled: false }), 'Turn the assistant off for everybody on this server? Its conversations end; the downloaded files stay.')));
    return root;
}
