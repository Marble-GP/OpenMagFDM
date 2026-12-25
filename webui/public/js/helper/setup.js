// Turning the assistant on and choosing where its model runs: on this computer, with a look at what it can do and the
// download of a model, or at a service.
import { ask } from './stream.js';
import { computer, element } from './answers.js';
import { limitForm, serviceForm } from './service-form.js';

const gigabytes = bytes => bytes >= 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : `${Math.round(bytes / 1e6)} MB`;
const NOTES = { small: 'quicker but more often wrong', medium: 'recommended' };
const FITS = {
    graphics: 'runs on the graphics processor', partly: 'too large for the graphics processor alone, so slower',
    processor: 'runs on the processor, so an answer takes minutes', none: 'needs more memory than this computer has'
};
const link = (text, href) => element('a', { text, href, target: '_blank', rel: 'noreferrer' });
const hub = repo => link(repo, `https://huggingface.co/${repo}`);
const tested = result => result ? `Tested with OpenMagFDM: right in ${result.questions} % of questions, ${result.configurations} % of configurations, ${result.operations} % of operations.` : 'Not tested with OpenMagFDM.';

// A device that is there but cannot be used: why, and what the user does about it. Nothing is installed from here.
export function remedy({ maker, page, name, version, date, code, fault }) {
    const again = 'Start OpenMagFDM again and choose “Check again” here.';
    const install = [['Open ', link(`the driver page of ${maker}`, page), ' and get the driver for this device. For a notebook, look at the support page of its maker first.'], ['Install it and restart the computer.'], [again]];
    const driver = [version && `version ${version}`, date && `of ${date}`].filter(Boolean).join(' ');
    return { title: `${name} cannot be used yet`, ...{
        disabled: { reason: 'It is disabled in Windows.', steps: [['Open the Device Manager of Windows, and under “Display adapters” choose “Enable device” for it.'], ['Restart the computer.'], [again]] },
        missing: { reason: 'Windows has no driver for it.', steps: install },
        faulty: { reason: `Windows reports a fault of the device or its driver (code ${code}).`, steps: install },
        unsuitable: { reason: `Its driver${driver ? ` (${driver})` : ''} does not offer Vulkan, which the assistant needs.`, steps: install, rest: 'If this is the newest driver already, the device is too old for the assistant, and the processor does the work.' }
    }[fault] };
}
const card = ({ title, reason, steps, rest }) => element('section', { className: 'helper-card', ariaLabel: title }, element('h3', { text: title }), element('p', { text: reason }), element('ol', {}, ...steps.map(parts => element('li', {}, ...parts))), ...(rest ? [element('p', { className: 'helper-note', text: rest })] : []));

let looking = null; // the diagnosis that runs; the view may be built anew meanwhile
let typed = {}; // the same for what was entered for a service, and for the place that is shown but not in use yet
// The settings are opened: they begin with the place in use.
export const openSetup = () => { delete typed.place; };
const forgetting = async work => { const next = await work; typed = {}; return next; };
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
    const buttons = (...children) => element('div', { className: 'button-group' }, ...children), heading = text => element('h3', { text });
    root.append(element('p', { text: `The assistant answers questions about OpenMagFDM, writes configurations and works with your files and analyses. ${status.enabled ? '' : `Its language model runs on ${computer()}, or at a service that the administrator chooses. `}Every change waits for your approval. Its answers can be wrong: check them.` }));
    if (!status.enabled) {
        root.append(status.editable ? buttons(act('Turn on', 'btn-primary', () => ask('settings', 'PUT', { enabled: true }))) : element('p', { text: 'An administrator has turned it off.' }), message);
        return root;
    }
    const { install } = status;
    if (install?.active) {
        const share = install.total ? install.done / install.total : 0;
        root.append(element('p', { role: 'status', text: `Downloading ${install.what}: ${gigabytes(install.done)} of ${gigabytes(install.total)} (${Math.floor(100 * share)} %)` }), element('progress', { max: 1, value: share }));
        if (status.editable) root.append(buttons(act('Pause', 'btn-secondary', () => ask('install', 'DELETE'))));
        root.append(element('p', { className: 'helper-note', text: 'This page may be closed meanwhile.' }), message);
        return root;
    }
    if (!status.editable) {
        root.append(element('p', { text: status.ready ? 'The model is chosen by the administrator.' : 'Its model is not there yet. Ask the administrator.' }));
        if (status.ready) root.append(buttons(element('button', { type: 'button', className: 'btn-primary', text: 'Back to the conversation', onclick: done })));
        return root;
    }
    if (install?.error) message.textContent = install.error;
    const off = element('div', { className: 'button-group helper-off' }, act('Turn off', 'btn-secondary', () => ask('settings', 'PUT', { enabled: false }), 'Turn the assistant off for everybody on this server? Its conversations end; the downloaded files stay.'));
    const back = () => buttons(element('button', { type: 'button', className: 'btn-primary', text: 'Back to the conversation', onclick: done }));
    // Showing the other place changes nothing yet: the button at its end does.
    const service = typed.place ? typed.place === 'service' : status.place === 'service', active = status.place === 'service';
    const places = element('fieldset', { className: 'helper-models' }, element('legend', { text: 'Where the model runs' }));
    for (const [value, name, note] of [
        ['local', `On ${computer()}`, 'Nothing is sent to other services. The model is a download of some gigabytes, and it is quick only with a graphics processor.'],
        ['service', 'At a service', 'For computers without a suitable graphics processor: a provider where you have an account, or a model server in your network. Your messages go there, with the file open in the editor and what the assistant reads for an answer.']
    ]) places.append(element('div', { className: 'helper-model' }, element('label', {}, element('input', { type: 'radio', name: 'helperPlace', value, checked: service === (value === 'service'), onchange: () => { typed.place = value; update(status); } }),
        element('span', {}, element('strong', { text: name }), status.ready && status.place === value ? ', in use' : '', element('small', { text: note })))));
    root.append(places);
    const program = status.parts.find(({ id }) => id === 'runtime');
    if (service) {
        const missing = status.parts.filter(part => !part.installed && part.size), size = gigabytes(missing.reduce((sum, part) => sum + part.size, 0)), search = missing.some(({ id }) => id !== 'runtime') && (program.installed || program.size) ? { words: size } : null;
        root.append(serviceForm(status, typed, { search, update, done }));
        if (active) {
            root.append(heading('Limit'), limitForm(status, { update }));
            if (search) root.append(heading('Search in the manuals'), element('p', { text: `It stays on ${computer()}. With a small model for it, it also finds what the manuals say in other words, and more for a question in Japanese.` }), buttons(act(`${install?.cancelled || install?.error ? 'Continue the download' : 'Download the search model'} (${size})`, 'btn-secondary', () => ask('install', 'POST', { only: 'search' }))));
            root.append(message, back());
            off.prepend(act('Remove the service', 'btn-secondary', () => forgetting(ask('service', 'DELETE', {})), `Remove ${status.destination} and its API key from this server? The assistant then works with a model on ${computer()}.`));
        } else root.append(message);
        root.append(off);
        return root;
    }

    // The program comes first: it tells which models suit this computer.
    if (!program.installed) {
        root.append(heading('First, the program that runs the model'));
        if (program.own) root.append(element('p', { text: 'The llama-server set in the server console does not exist. Correct its path there: helper set-runtime <path>.' }));
        else if (!program.size) root.append(element('p', { text: 'There is no llama.cpp to download for this system. Install llama-server and give its path in the server console: helper set-runtime <path>.' }));
        else root.append(element('p', {}, `${program.name} (${gigabytes(program.size)}) comes from `, link(program.source, `https://${program.source}`), '. It also finds out which models suit this computer.'), buttons(act(install?.cancelled || install?.error ? 'Continue the download' : 'Get llama.cpp', 'btn-primary', () => ask('install', 'POST', { only: 'runtime' }))));
        root.append(message, off);
        return root;
    }
    // ---- the graphics processor ----
    const check = () => looking ??= ask('devices', 'POST', {}).finally(() => { looking = null; }), { devices } = status;
    root.append(heading('Graphics processor'));
    if (!devices) {
        const line = element('p', { role: 'status', text: 'Looking for the graphics processor…' });
        root.append(line);
        // The user may have gone on to the other place meanwhile.
        check().then(next => { if (root.isConnected) update(next); }, error => { line.replaceChildren(`It could not be checked: ${error.message} `, act('Check again', 'btn-secondary', check)); });
    } else {
        const again = act('Check again', 'btn-secondary', check);
        for (const { name, total } of devices.devices) root.append(element('p', { text: `${name} is ready, with ${gigabytes(total)} of memory for models.` }));
        for (const problem of devices.problems) root.append(card(remedy(problem)));
        if (devices.state === 'none') root.append(element('p', { text: 'None was found that the assistant can use. The processor does the work, so an answer takes minutes: a small model suits best.' }));
        if (devices.state === 'attention') root.append(element('p', { text: 'Until then the processor does the work, and an answer takes minutes.' }));
        if (devices.state === 'failed') root.append(card(devices.library
            ? { title: 'llama.cpp does not start', reason: 'Windows lacks the Microsoft Visual C++ runtime, or has an old one.', steps: [['Get the version for X64 from ', link('the page of Microsoft', devices.library), ' and install it.'], ['Choose “Check again” here.']] }
            : { title: 'llama.cpp does not start', reason: program.own ? 'The llama-server set in the server console cannot be run on this computer.' : 'A virus scanner may have blocked it.', steps: [[program.own ? 'Set another one in the server console: helper set-runtime <path|default>.' : 'Look in the messages of the virus scanner for llama-server.exe and allow it.'], ['Choose “Check again” here.']] }));
        if (devices.state !== 'usable' || devices.problems.length) root.append(buttons(again));
        if (devices.state === 'failed') { root.append(message, off); return root; }
    }
    // ---- the models ----
    const models = element('fieldset', { className: 'helper-models' }, element('legend', { text: 'Model' }));
    for (const model of status.models) {
        const input = element('input', { type: 'radio', name: 'helperModel', value: model.id, checked: model.id === status.model, disabled: model.fit === 'none' && model.id !== status.model });
        input.addEventListener('change', async () => {
            message.textContent = '';
            try { update(await ask('settings', 'PUT', { model: model.id })); } catch (error) { for (const radio of models.querySelectorAll('input[type=radio]')) radio.checked = radio.value === status.model; message.textContent = error.message; }
        });
        const line = element('div', { className: 'helper-model' }, element('label', {}, input, element('span', {}, element('strong', { text: model.name }), NOTES[model.tier] ? `, ${NOTES[model.tier]}` : '',
            element('small', { text: `${gigabytes(model.size)}${model.fit ? `, ${FITS[model.fit]}` : `, needs about ${gigabytes(model.memory)} of free memory`}. ${tested(model.tested)}` }),
            element('small', {}, hub(model.repo), ` (${model.license})`))));
        const remove = () => ask(`models/${encodeURIComponent(model.id)}`, 'DELETE');
        if (model.added) line.append(act('Remove', 'btn-delete', remove, `Remove ${model.name} from the list${model.installed ? `, and its file (${gigabytes(model.size)}) from this computer` : ''}?`));
        else if (model.installed) line.append(act('Delete', 'btn-delete', remove, `Delete ${model.name} (${gigabytes(model.size)}) from this computer? It can be downloaded again.`));
        models.append(line);
    }
    models.append(another({ act }));
    root.append(models);
    const chosen = status.models.find(({ id }) => id === status.model), missing = [...status.parts, { ...chosen, source: `huggingface.co/${chosen.repo}` }].filter(part => !part.installed);
    if (missing.length) root.append(element('p', { text: `Still to download: ${missing.map(({ name, size }) => `${name} (${gigabytes(size)})`).join(' and ')}.` }),
        buttons(act(`${install?.cancelled || install?.error ? 'Continue the download' : 'Download'} (${gigabytes(missing.reduce((sum, { size }) => sum + size, 0))})`, 'btn-primary', () => ask('install', 'POST', {}))));
    else root.append(active ? buttons(act('Use this model', 'btn-primary', () => forgetting(ask('settings', 'PUT', { place: 'local' })))) : back());
    root.append(message, off);
    return root;
}
// Any other model at Hugging Face, by the name of its repository.
function another({ act }) {
    const name = element('input', { type: 'text', placeholder: 'owner/name-GGUF', ariaLabel: 'Repository at Hugging Face', spellcheck: false, autocomplete: 'off' }), found = element('div', { role: 'status' });
    const search = element('button', { type: 'submit', className: 'btn-secondary', text: 'Look up' }), form = element('form', {}, name, search);
    form.addEventListener('submit', async event => {
        event.preventDefault();
        if (!name.value.trim()) return name.focus();
        search.disabled = true;
        found.replaceChildren('Asking Hugging Face…');
        try {
            const { repo, license, files } = await ask(`repository?${new URLSearchParams({ name: name.value })}`);
            found.replaceChildren(element('p', {}, hub(repo), ` (${license}) offers:`), ...files.map(({ file, size, fit }) => {
                const add = act('Add', 'btn-secondary', () => ask('models', 'POST', { repo, file }));
                add.ariaLabel = `Add ${file}`;
                return element('div', { className: 'helper-model' }, element('span', {}, file, element('small', { text: `${gigabytes(size)}${fit ? `, ${FITS[fit]}` : ''}` })), add);
            }));
        } catch (error) { found.replaceChildren(element('p', { className: 'helper-error', text: error.message })); }
        finally { search.disabled = false; }
    });
    return element('details', { className: 'helper-another' }, element('summary', { text: 'Add another model' }), element('p', { text: 'Any model for conversations in the GGUF format, by the name of its repository at Hugging Face. Take only those of publishers you trust: how well they work with OpenMagFDM is not known.' }), form, found);
}
