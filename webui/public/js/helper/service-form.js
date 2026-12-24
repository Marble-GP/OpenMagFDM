// The connection of the assistant to a language model of another service.
import { ask } from './stream.js';
import { computer, element } from './answers.js';

const count = number => number.toLocaleString('en');
const hostOf = url => { try { return new URL(url.trim()).host; } catch { return ''; } };
const originOf = url => { try { return new URL(url.trim()).origin; } catch { return ''; } };
const field = (label, input, note) => element('label', { className: 'helper-field' }, label, input, ...(note ? [element('small', {}, note)] : []));
// The line of a form that tells what came of it.
function line() {
    const made = element('p', { role: 'status' });
    return Object.assign(made, { tell: (text, bad = false) => { made.className = bad ? 'helper-error' : 'helper-note'; made.textContent = text; made.scrollIntoView({ block: 'nearest' }); } });
}

// typed: what was entered and not saved; the view may be built anew meanwhile. search: the search model, while it is missing.
// update(status) takes a newer status; done(): the service is in use, on to the conversation.
export function serviceForm(status, typed, { search, update, done }) {
    const saved = status.service, active = status.place === 'service';
    const names = element('datalist', { id: 'helperServiceModels' }), result = line();
    const remembered = (name, input) => { input.value = typed[name] ?? saved?.[name] ?? ''; input.addEventListener('input', () => { typed[name] = input.value; unsure = false; name === 'url' && tellKey(); use.textContent = label; }); return input; };
    const text = { required: true, spellcheck: false, autocomplete: 'off' }, label = active ? 'Save changes' : 'Use this service';
    let unsure = false;
    const use = element('button', { type: 'submit', className: active ? 'btn-secondary' : 'btn-primary', text: label }), check = element('button', { type: 'button', className: 'btn-secondary', text: 'Check connection' });
    const url = remembered('url', element('input', { type: 'url', placeholder: 'https://api.example.com/v1', ...text }));
    const model = remembered('model', element('input', { type: 'text', ...text }));
    // new-password: the browser must not fill in the password of this server's user.
    const key = element('input', { type: 'password', autocomplete: 'new-password', value: typed.key ?? '' });
    key.addEventListener('input', () => { typed.key = key.value; });
    model.setAttribute('list', names.id);
    // The key belongs to its address; the server does not give it to another one.
    function tellKey() { key.placeholder = saved?.key && originOf(url.value) === originOf(saved.url) ? 'Saved; leave empty to keep it' : ''; }
    tellKey();
    const given = () => ({ url: url.value, ...(key.value.trim() ? { key: key.value } : {}) });
    const busy = async work => {
        use.disabled = check.disabled = true;
        result.tell(`Asking ${hostOf(url.value) || 'the service'}…`);
        try { result.tell(await work() ?? ''); } catch (error) { result.tell(error.message, true); } finally { use.disabled = check.disabled = false; }
    };
    // One short message to the model; without a model only the list of what there is.
    async function tried() {
        const chosen = model.value.trim();
        const { models } = await ask('service/check', 'POST', given()).catch(error => { if (!chosen) throw error; return { models: [] }; });
        names.replaceChildren(...models.map(name => element('option', { value: name })));
        if (!chosen) return { words: models.length ? `${hostOf(url.value)} answers and offers ${models.length === 1 ? 'one model' : `${models.length} models`}: choose one under “Model”.` : `${hostOf(url.value)} answers, but names no model. Look for the name there.` };
        const { tools } = await ask('service/check', 'POST', { ...given(), model: chosen });
        return { tools, words: tools ? `${chosen} answers and can work with files and analyses.` : `${chosen} answers, but did not use a tool when it was asked to. Questions will work; configurations and analyses probably will not.` };
    }
    check.addEventListener('click', () => { if (!url.value.trim()) { url.focus(); return; } void busy(async () => (await tried()).words); });
    const also = search && !active ? element('input', { type: 'checkbox', checked: typed.search ?? true, onchange: () => { typed.search = also.checked; } }) : null;
    const form = element('form', { className: 'helper-service' },
        field('Address', url, 'Of an API that is compatible with OpenAI, as most services and programs such as Ollama or LM Studio have it. It often ends in /v1.'),
        field('API key', key, 'It is kept on the server and not shown again. A program in your own network may need none.'),
        field('Model', model, 'Its name at the service. “Check connection” lists the names.'), names,
        ...(also ? [element('label', { className: 'helper-check' }, also, element('span', {}, `Also download the search model (${search.words})`, element('small', { text: `The search in the manuals stays on ${computer()}. Without this model it finds only the same words, and little for a question in Japanese.` })))] : []),
        element('div', { className: 'button-group' }, use, check), result);
    form.addEventListener('submit', event => {
        event.preventDefault();
        void busy(async () => {
            if (!unsure) {
                const { tools, words } = await tried();
                if (!tools) { unsure = true; use.textContent = active ? 'Save anyway' : 'Use it anyway'; return words; }
            }
            const next = await ask('service', 'PUT', { ...given(), model: model.value });
            for (const name of Object.keys(typed)) if (name !== 'search') delete typed[name];
            update(also?.checked ? await ask('install', 'POST', { only: 'search' }).catch(() => next) : next);
            done();
        });
    });
    return form;
}
// What may be used in a day, and what was used today.
export function limitForm({ usage: { today, limit } }, { update }) {
    const most = element('input', { type: 'number', min: 0, max: 1e9, step: 1, required: true, value: limit, ariaDescription: 'From 10000; 0 for no limit' }), save = element('button', { type: 'submit', className: 'btn-secondary', text: 'Save limit' }), result = line();
    const form = element('form', { className: 'helper-service' }, element('p', { text: limit ? `Used today: ${count(today)} of ${count(limit)} tokens, for all users of this server together.` : `Used today: ${count(today)} tokens. There is no limit.` }),
        element('div', { className: 'helper-row' }, field('Most tokens a day', most), save), element('small', { text: 'From 10000; 0 for no limit. A question takes about 5,000, a longer task several times that. The service tells what a token costs.' }), result);
    form.addEventListener('submit', async event => {
        event.preventDefault();
        save.disabled = true;
        try { update(await ask('settings', 'PUT', { tokensPerDay: Number(most.value) })); } catch (error) { result.tell(error.message, true); } finally { save.disabled = false; }
    });
    return form;
}
