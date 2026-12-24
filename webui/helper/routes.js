'use strict';
// The WebUI's routes for the helper. An answer comes as a stream of events, one JSON object in each `data:` line.
const { fail, userKey } = require('../automation/workspace');
const { closed } = require('../automation/closed');
const settings = require('./settings');
const PING_MS = 15000, MAX_EDITOR = 100 * 1024;

function installHelperRoutes(app, base, service) {
    const administrator = req => !req.identity || req.identity.role === 'admin';
    const refuse = (res, e, req) => res.status(e.statusCode || (e.code === 'INVALID_INPUT' ? 400 : 500)).json({ success: false, code: e.code || 'OPERATION_FAILED', error: e.statusCode || /^(HELPER|MODEL|INVALID)_/.test(e.code) ? told(req, e) : 'The helper could not do this' });
    const route = (fn, { admin = false } = {}) => async (req, res) => {
        res.set('Cache-Control', 'no-store');
        try {
            if (admin && !administrator(req)) fail('FORBIDDEN', 'Administrator required', 403);
            // A page of another site can send a POST without asking, but not as JSON: local mode has no session that would stop it.
            if (req.method === 'POST' && !req.is('application/json')) fail('INVALID_INPUT', 'Send JSON (Content-Type: application/json)', 415);
            res.json({ success: true, ...await fn(req, res) });
        } catch (e) { refuse(res, e, req); }
    };
    // These messages name folders of the server; the other users of a shared one do not get to see them.
    const status = async req => {
        const { install, devices, service: chosen, ...values } = await service.status(), editable = administrator(req);
        return { ...values, service: chosen && (editable ? chosen : { model: chosen.model.split(/[\\/]/).at(-1) }), devices: editable ? devices : null, install: install?.error && !editable ? { ...install, error: 'The download failed' } : install, editable };
    };
    // What the service itself says about a refusal may name its account.
    const told = (req, e) => e.detail && administrator(req) ? `${e.message}: ${e.detail}` : e.message;
    const messageOf = (req, e) => e.code === 'HELPER_RUNTIME' && !administrator(req) ? 'The model server did not start; ask the administrator'
        : e.statusCode || /^HELPER_/.test(e.code) || e.code === 'INVALID_INPUT' ? told(req, e) : 'The helper failed; the server\'s log may tell more';
    app.get('/api/helper/status', route(status));
    app.put('/api/helper/settings', route(async req => {
        // The folders are paths of the server: only its console sets them.
        const changes = Object.fromEntries(['enabled', 'model', 'place', 'tokensPerDay'].filter(key => req.body?.[key] !== undefined).map(key => [key, req.body[key]]));
        if (!Object.keys(changes).length) fail('INVALID_INPUT', 'enabled, model, place or tokensPerDay is required');
        if (Object.values(changes).includes(null)) fail('INVALID_INPUT', 'enabled: true or false; model: the id of a model; place: local or service; tokensPerDay: a number');
        await settings.save(base, changes);
        // The limit is read with every request: no answer has to end for it.
        if (Object.keys(changes).some(key => key !== 'tokensPerDay')) await service.changed();
        return status(req);
    }, { admin: true }));
    app.post('/api/helper/install', route(async req => {
        const { only } = req.body ?? {};
        if (only !== undefined && !['runtime', 'search'].includes(only)) fail('INVALID_INPUT', 'only: runtime or search, or nothing for all that the chosen model needs');
        service.install({ only });
        return status(req);
    }, { admin: true }));
    // key: left out keeps the one that was saved for this address; null forgets it. No answer ever has it.
    const serviceOf = ({ url, model, key } = {}) => {
        if (typeof url !== 'string' || ![model, key].every(value => value === undefined || value === null || typeof value === 'string')) fail('INVALID_INPUT', 'url: the address of the service; model: a name there; key: its API key');
        return { url, model, key };
    };
    app.put('/api/helper/service', route(async req => { await service.useService(serviceOf(req.body ?? {})); return status(req); }, { admin: true }));
    app.delete('/api/helper/service', route(async req => { await service.dropService(); return status(req); }, { admin: true }));
    app.post('/api/helper/service/check', route(async (req, res) => service.checkService(serviceOf(req.body ?? {}), closed(res)), { admin: true }));
    app.post('/api/helper/devices', route(async req => { await service.diagnose(); return status(req); }, { admin: true }));
    app.get('/api/helper/repository', route(async req => service.repository(String(req.query.name ?? '')), { admin: true }));
    app.post('/api/helper/models', route(async req => {
        const { repo, file } = req.body ?? {};
        if (typeof repo !== 'string' || typeof file !== 'string') fail('INVALID_INPUT', 'repo: the name of a repository at Hugging Face; file: one of its GGUF files');
        await service.add(repo, file);
        return status(req);
    }, { admin: true }));
    app.delete('/api/helper/install', route(async req => { await service.cancelInstall(); return status(req); }, { admin: true }));
    app.delete('/api/helper/models/:id', route(async req => { await service.remove(req.params.id); return status(req); }, { admin: true }));
    app.get('/api/helper/manual', route(async req => service.manual(String(req.query.document), String(req.query.section))));
    app.delete('/api/helper/conversations/:id', route(async req => { service.forget(userKey(req.body?.userId), req.params.id); return {}; }));

    const answer = read => async (req, res) => {
        res.set('Cache-Control', 'no-store');
        let ping;
        try {
            const user = userKey(req.body?.userId), { conversation, destination } = req.body;
            if (conversation !== undefined && typeof conversation !== 'string') fail('INVALID_INPUT', 'conversation: the id of a conversation');
            if (destination !== undefined && typeof destination !== 'string') fail('INVALID_INPUT', 'destination: as the status tells it');
            // Leaving the page or its Stop button ends the request, and with it the work of the model.
            const { events } = await service.turn(user, { conversation, destination, ...read(req.body) }, closed(res));
            res.writeHead(200, { 'Content-Type': 'text/event-stream; charset=utf-8', 'X-Accel-Buffering': 'no' });
            const send = text => { if (!res.destroyed) res.write(text); };
            ping = setInterval(() => send(': still there\n\n'), PING_MS);
            try { for await (const event of events) send(`data: ${JSON.stringify(event.type === 'picture' ? { ...event, png: event.png.toString('base64') } : event)}\n\n`); }
            catch (e) { send(`data: ${JSON.stringify({ type: 'error', code: e.code || 'OPERATION_FAILED', message: messageOf(req, e) })}\n\n`); if (!e.code || e.code === 'HELPER_RUNTIME') console.error('Helper:', e); }
            res.end();
        } catch (e) { if (res.headersSent) res.end(); else refuse(res, e, req); }
        finally { clearInterval(ping); }
    };
    // The configuration in the page's editor, as the user sees it: it may have changes that are not saved.
    const editorOf = editor => {
        if (editor === undefined || editor === null) return null;
        const { name, yaml, saved } = editor;
        if (typeof name !== 'string' || !/^[^\\/]{1,200}\.ya?ml$/i.test(name) || typeof yaml !== 'string' || Buffer.byteLength(yaml) > MAX_EDITOR || typeof saved !== 'boolean') fail('INVALID_INPUT', 'editor: {name: a YAML file, yaml: at most 100 KiB, saved: true or false}');
        return { name, yaml, saved };
    };
    app.post('/api/helper/chat', answer(({ text, editor, refused }) => typeof text === 'string' && text.trim() ? { text, editor: editorOf(editor), refused: refused === true } : fail('INVALID_INPUT', 'text is required')));
    app.post('/api/helper/decisions', answer(({ decisions }) => decisions && typeof decisions === 'object' && !Array.isArray(decisions) && Object.values(decisions).every(value => typeof value === 'boolean') ? { decisions } : fail('INVALID_INPUT', 'decisions: {request id: true or false}')));
}
module.exports = { installHelperRoutes };
