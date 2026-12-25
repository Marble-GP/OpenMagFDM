'use strict';
// The assistant's connection to a language model of another service, instead of the one on this computer: any service with
// the OpenAI-compatible chat API. What the services do differently, the key and the limit of what is used are handled here.
const fs = require('node:fs/promises');
const path = require('node:path');
const { fail, locked } = require('../automation/workspace');
const { privateDirectory, atomicJSON, ensurePrivateDirectory } = require('../automation/access');
// About how many tokens a text has, rather too many: every digit and sign is one, so a table of numbers has three times as
// many as a text of the same length.
const tokensOf = text => { const signs = text.match(/[^A-Za-z\s]/g)?.length ?? 0; return Math.ceil(signs + (text.length - signs) / 4); };
// Loaded when it is needed: model.js brings the AI SDK along.
const streamed = (...given) => require('./model').streamed(...given);
const error = (code, message, more) => Object.assign(Error(message), { code, ...more });

// ---- the address ----
// Names and addresses of the own network: there a key may travel without encryption.
const near = host => host === 'localhost' || !/[.:]/.test(host) || /\.(local|lan|internal|home\.arpa)$/.test(host)
    || /^(127|10)\.\d+\.\d+\.\d+$|^192\.168\.\d+\.\d+$|^172\.(1[6-9]|2\d|3[01])\.\d+\.\d+$/.test(host) || /^\[(::1\]|f[cd][0-9a-f]{2}:)/.test(host);
// The address as it is saved: without what belongs to a single request.
function addressOf(text) {
    let url;
    try { url = new URL(String(text).trim()); } catch { fail('INVALID_INPUT', 'Address: a URL such as https://api.example.com/v1'); }
    if (!['http:', 'https:'].includes(url.protocol)) fail('INVALID_INPUT', 'Address: it begins with https://');
    if (url.username || url.password || url.search || url.hash) fail('INVALID_INPUT', 'Address: without a user name, “?” or “#”; the key has its own field');
    if (url.protocol === 'http:' && !near(url.hostname)) fail('INVALID_INPUT', 'Address: outside of the own network only https://, so that nobody can read the key and the messages');
    return url.origin + url.pathname.replace(/\/+$/, '').replace(/\/(chat\/completions|completions|models)$/, '');
}
// Some servers name a model by the path of its file.
const modelOf = text => typeof text === 'string' && /^[^\x00-\x1f\x7f]{1,300}$/.test(text.trim()) ? text.trim() : fail('INVALID_INPUT', 'Model: its name at the service, 1 to 300 characters');
const isService = value => { try { return addressOf(value.url) === value.url && modelOf(value.model) === value.model; } catch { return false; } };

// ---- the key ----
// In a file of its own in the server's private folder, together with the origin it was given for: it is never sent anywhere
// else, whatever the settings say.
const keyFile = base => path.join(privateDirectory(base), 'helper-service.json');
async function keyFor(base, url) {
    try {
        const { origin, key } = JSON.parse(await fs.readFile(keyFile(base), 'utf8'));
        return origin === new URL(url).origin && typeof key === 'string' ? key : null;
    } catch (e) { if (e.code === 'ENOENT' || e instanceof SyntaxError) return null; throw e; }
}
const checkedKey = key => typeof key === 'string' && /^[\x21-\x7e]{1,1000}$/.test(key.trim()) ? key.trim() : fail('INVALID_INPUT', 'API key: the characters as the service shows them, without spaces');
// key: null forgets it, whatever its address.
async function saveKey(base, url, key) {
    const file = keyFile(base), value = key === null ? null : { origin: new URL(url).origin, key: checkedKey(key) };
    await locked(file, async () => {
        if (!value) return fs.rm(file, { force: true });
        await ensurePrivateDirectory(privateDirectory(base));
        await atomicJSON(file, value, { durable: true });
    });
}

// ---- what is used ----
// Tokens by day, for all users of the server together: {input, output, requests}. A service without numbers is estimated.
class Usage {
    constructor(base, { now = Date.now } = {}) { this.file = path.join(privateDirectory(base), 'helper-usage.json'); this.now = now; this.days = null; this.saving = Promise.resolve(); }
    day() { const date = new Date(this.now()); return [date.getFullYear(), date.getMonth() + 1, date.getDate()].map(part => String(part).padStart(2, '0')).join('-'); }
    async read() {
        this.reading ??= fs.readFile(this.file, 'utf8').then(JSON.parse).then(({ days }) => days, () => null);
        const saved = await this.reading;
        this.days ??= saved !== null && typeof saved === 'object' ? saved : {};
        const { input = 0, output = 0, requests = 0 } = this.days[this.day()] ?? {};
        return { input, output, requests, total: input + output };
    }
    add({ input, output }) {
        return this.saving = this.saving.then(async () => {
            const today = await this.read();
            this.days[this.day()] = { input: today.input + input, output: today.output + output, requests: today.requests + 1 };
            this.days = Object.fromEntries(Object.entries(this.days).sort(([a], [b]) => a < b ? -1 : 1).slice(-31));
            await fs.mkdir(path.dirname(this.file), { recursive: true, mode: 0o700 });
            await atomicJSON(this.file, { days: this.days });
        }).catch(e => console.error('The use of the assistant\'s service could not be noted:', e.message));
    }
    // The same answer, counted when it ends, however it ends. What the service does not tell is guessed: a piece of a stream is
    // one token or more, as some services send many at once.
    watch(reply, sent, signal) {
        const lines = /event-stream/.test(reply.headers.get('content-type') ?? ''), decoder = new TextDecoder(), reader = reply.body.getReader(), usage = this;
        let rest = '', told = null, parts = 0, said = '', length = 0, ended = false;
        const take = text => {
            try {
                const { usage: used, choices } = JSON.parse(text);
                told = used ?? told;
                for (const { delta } of choices ?? []) said += [delta?.content, delta?.reasoning_content, delta?.reasoning, ...(delta?.tool_calls ?? []).map(call => call.function?.arguments)].filter(piece => typeof piece === 'string').join('');
            } catch { /* not complete, or no JSON */ }
        };
        const seen = chunk => {
            const text = decoder.decode(chunk, { stream: true });
            length += text.length;
            rest += text;
            if (!lines) return;
            const whole = rest.split('\n');
            rest = whole.pop();
            for (const line of whole) if (line.startsWith('data:')) { ++parts; take(line.slice(5)); }
        };
        const end = () => {
            if (ended) return;
            ended = true;
            if (!lines) take(rest);
            const count = value => Number.isFinite(value) && value >= 0 ? value : null;
            const input = count(told?.prompt_tokens) || Math.ceil(sent.length / 3), output = count(told?.completion_tokens) ?? (lines ? Math.max(parts, tokensOf(said)) : Math.ceil(length / 4));
            void usage.add({ input, output });
        };
        signal?.addEventListener('abort', end, { once: true });
        const body = new ReadableStream({
            async pull(controller) {
                try {
                    const { done, value } = await reader.read();
                    if (done) { end(); return controller.close(); }
                    seen(value);
                    controller.enqueue(value);
                } catch (e) { end(); controller.error(e); }
            },
            cancel(reason) { end(); return reader.cancel(reason); }
        });
        return new Response(body, { status: reply.status, headers: reply.headers });
    }
}

// ---- the connection ----
// What a service may not accept, told by its refusal, and what is sent instead from then on.
const MOST_OUTPUT = 2500;
const CHANGES = {
    renamed: { told: /max_completion_tokens/, applies: body => body.max_tokens !== undefined, change: ({ max_tokens: most, ...body }) => most === undefined ? body : { ...body, max_completion_tokens: most } },
    shorter: { told: /max_(completion_|output_|new_)?tokens/, applies: body => (body.max_tokens ?? body.max_completion_tokens) > MOST_OUTPUT, change: body => Object.fromEntries(Object.entries(body).map(([key, value]) => [key, /^max_/.test(key) ? Math.min(value, MOST_OUTPUT) : value])) },
    temperature: { told: /temperature/, applies: body => body.temperature !== undefined, change: ({ temperature, ...body }) => body },
    usage: { told: /stream_options|include_usage/, applies: body => body.stream_options !== undefined, change: ({ stream_options, ...body }) => body },
    choice: { told: /tool_choice/, applies: body => body.tool_choice === 'required', change: body => body.tool_choice === 'required' ? { ...body, tool_choice: 'auto' } : body },
    thoughts: { told: /reasoning_content/, applies: body => body.messages?.some(message => message.reasoning_content !== undefined), change: body => ({ ...body, messages: body.messages?.map(({ reasoning_content, ...message }) => message) }) }
};
const hostOf = url => new URL(url).host;
class Connection {
    // limit: () => the most tokens a day, 0 for none
    constructor({ url, model, key = null, usage, limit = () => 0, fetch = streamed }) { Object.assign(this, { url, model, key, usage, limit, send: fetch, changes: new Set() }); }
    // For languageModel() of model.js; fault: what went wrong within an answer, as an error for the user.
    get server() { return { baseURL: this.url, apiKey: this.key ?? undefined, model: this.model, external: true, fetch: (url, options) => this.fetch(url, options), fault: message => this.refusal(null, JSON.stringify({ error: { message } })) }; }
    async room() {
        const limit = this.limit(), { total } = await this.usage.read();
        if (limit && total >= limit) throw error('HELPER_LIMIT', `The assistant has used the ${limit.toLocaleString('en')} tokens that are allowed for a day at ${hostOf(this.url)}. It goes on tomorrow, or when an administrator raises the limit in its settings`, { statusCode: 429 });
    }
    async fetch(url, { headers, body, signal, method = 'POST' }, { limited = true } = {}) {
        if (limited) await this.room();
        const given = JSON.parse(body);
        for (;;) {
            let changed = given;
            for (const name of this.changes) changed = CHANGES[name].change(changed);
            const text = JSON.stringify(changed), reply = await this.request(url, { method, headers, body: text, signal });
            if (reply.ok && !reply.body) throw error('HELPER_SERVICE', `${hostOf(this.url)} sent an empty answer (${reply.status})`, { statusCode: 502 });
            if (reply.ok) return this.usage.watch(reply, text, signal);
            const answer = await this.textOf(reply);
            const next = [400, 422].includes(reply.status) && Object.keys(CHANGES).find(name => !this.changes.has(name) && CHANGES[name].told.test(answer) && CHANGES[name].applies(changed));
            if (!next) throw this.refusal(reply.status, answer);
            this.changes.add(next);
        }
    }
    async request(url, options) {
        try { return await this.send(url, options); }
        catch (e) {
            if (options.signal?.aborted) throw e;
            throw error('HELPER_SERVICE', `${hostOf(this.url)} cannot be reached (${e.cause?.code ?? e.code ?? 'network'})`, { statusCode: 502 });
        }
    }
    // No more than a refusal needs, whatever answers there.
    async textOf(reply) {
        let text = '';
        const decoder = new TextDecoder();
        for await (const chunk of reply.body ?? []) if ((text += decoder.decode(chunk, { stream: true })).length > 20000) break;
        return text;
    }
    // status: null when the answer had begun. detail: the words of the service, for administrators; never with the key.
    refusal(status, text) {
        let detail = '', code = '';
        try { const data = JSON.parse(text), told = [data].flat()[0]?.error ?? data; detail = typeof told === 'string' ? told : String(told?.message ?? ''); code = `${told?.code ?? ''} ${told?.type ?? ''}`; } catch { /* a page, not an answer */ }
        if (this.key) detail = detail.replaceAll(this.key, '…');
        detail = [401, 403].includes(status) ? '' : detail.replace(/\s+/g, ' ').trim().slice(0, 300);
        const host = hostOf(this.url), long = /context.{0,40}(length|window|size)|(prompt|input|request).{0,40}too (long|large)|too many tokens/i.test(detail);
        const message = long || status === 413 ? 'The conversation is too long for the model of the service; begin a new one'
            : [401, 403].includes(status) ? `${host} does not accept the ${this.key ? 'API key' : 'request without an API key'}`
            : status === 402 || /insufficient[_ ](quota|credit|balance|funds)|credit balance|(no|out of) credits?\b/i.test(code + ' ' + detail) ? `${host} reports that the account has no credit left`
            : status === null ? `${host} broke off the answer; try again later`
            : status === 404 ? `${host} does not know this address or the model ${this.model}`
            : status === 429 ? `${host} has no room for the assistant at the moment (429); try again later`
            : status >= 500 ? `${host} has a fault (${status}); try again later`
            : `${host} refused the request (${status})`;
        return error(long || status === 413 ? 'HELPER_CONTEXT' : 'HELPER_SERVICE', message, { statusCode: 502, detail });
    }
    headers() { return { 'Content-Type': 'application/json', ...(this.key ? { Authorization: `Bearer ${this.key}` } : {}) }; }
    // The names of the models that the service offers; not every service tells them.
    async models(signal) {
        const reply = await this.request(`${this.url}/models`, { method: 'GET', headers: this.headers(), signal });
        if (!reply.ok) throw this.refusal(reply.status, await this.textOf(reply));
        const { data } = await reply.json().catch(() => ({}));
        if (!Array.isArray(data)) throw error('HELPER_SERVICE', `${hostOf(this.url)} does not tell its models; look for the name there`, { statusCode: 502 });
        return data.map(({ id }) => id).filter(id => typeof id === 'string' && id && id.length <= 300).sort().slice(0, 500);
    }
    // One short message, as the assistant will send them: whether the model answers, and whether it uses tools.
    async check(signal) {
        const reply = await this.fetch(`${this.url}/chat/completions`, { headers: this.headers(), signal, body: JSON.stringify({
            model: this.model, max_tokens: 1000, temperature: 0, messages: [{ role: 'user', content: 'Call the tool "ready" with the number 7. Write nothing else.' }],
            tools: [{ type: 'function', function: { name: 'ready', description: 'Tells that you can call tools.', parameters: { type: 'object', properties: { number: { type: 'integer' } }, required: ['number'], additionalProperties: false } } }], tool_choice: 'auto'
        }) }, { limited: false });
        const message = (await reply.json().catch(() => null))?.choices?.[0]?.message;
        if (!message) throw error('HELPER_SERVICE', `${hostOf(this.url)} answers, but not as an OpenAI-compatible API; often the address ends in /v1`, { statusCode: 502 });
        return { tools: Boolean(message.tool_calls?.some(call => call.function?.name === 'ready')) };
    }
}
module.exports = { tokensOf, addressOf, modelOf, isService, keyFor, saveKey, checkedKey, hostOf, Usage, Connection };
