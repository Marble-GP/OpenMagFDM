'use strict';
// The WebUI's routes for the helper. An answer comes as a stream of events, one JSON object in each `data:` line.
const { fail, userKey } = require('../automation/workspace');
const { closed } = require('../automation/closed');
const settings = require('./settings');
const PING_MS = 15000;

function installHelperRoutes(app, base, service) {
    const administrator = req => !req.identity || req.identity.role === 'admin';
    const refuse = (res, e) => res.status(e.statusCode || (e.code === 'INVALID_INPUT' ? 400 : 500)).json({ success: false, code: e.code || 'OPERATION_FAILED', error: e.statusCode || /^(HELPER|MODEL|INVALID)_/.test(e.code) ? e.message : 'The helper could not do this' });
    const route = (fn, { admin = false } = {}) => async (req, res) => {
        res.set('Cache-Control', 'no-store');
        try {
            if (admin && !administrator(req)) fail('FORBIDDEN', 'Administrator required', 403);
            res.json({ success: true, ...await fn(req) });
        } catch (e) { refuse(res, e); }
    };
    // These messages name folders of the server; the other users of a shared one do not get to see them.
    const status = async req => {
        const { install, ...values } = await service.status(), editable = administrator(req);
        return { ...values, install: install?.error && !editable ? { ...install, error: 'The download failed' } : install, editable };
    };
    const messageOf = (req, e) => e.code === 'HELPER_RUNTIME' && !administrator(req) ? 'The model server did not start; ask the administrator'
        : e.statusCode || /^HELPER_/.test(e.code) || e.code === 'INVALID_INPUT' ? e.message : 'The helper failed; the server\'s log may tell more';
    app.get('/api/helper/status', route(status));
    app.put('/api/helper/settings', route(async req => {
        const { enabled, model } = req.body ?? {}, changes = { ...(enabled === undefined ? {} : { enabled }), ...(model === undefined ? {} : { model }) };
        // The folders are paths of the server: only its console sets them.
        if (!Object.keys(changes).length) fail('INVALID_INPUT', 'enabled or model is required');
        if (Object.values(changes).includes(null)) fail('INVALID_INPUT', 'enabled: true or false; model: the id of a model');
        await settings.save(base, changes);
        await service.changed();
        return status(req);
    }, { admin: true }));
    app.post('/api/helper/install', route(async req => { service.install(); return status(req); }, { admin: true }));
    app.delete('/api/helper/install', route(async req => { await service.cancelInstall(); return status(req); }, { admin: true }));
    app.delete('/api/helper/models/:id', route(async req => { await service.remove(req.params.id); return status(req); }, { admin: true }));
    app.get('/api/helper/manual', route(async req => service.manual(String(req.query.document), String(req.query.section))));
    app.delete('/api/helper/conversations/:id', route(async req => { service.forget(userKey(req.body?.userId), req.params.id); return {}; }));

    const answer = read => async (req, res) => {
        res.set('Cache-Control', 'no-store');
        let ping;
        try {
            const user = userKey(req.body?.userId), { conversation } = req.body;
            if (conversation !== undefined && typeof conversation !== 'string') fail('INVALID_INPUT', 'conversation: the id of a conversation');
            // Leaving the page or its Stop button ends the request, and with it the work of the model.
            const { events } = await service.turn(user, { conversation, ...read(req.body) }, closed(res));
            res.writeHead(200, { 'Content-Type': 'text/event-stream; charset=utf-8', 'X-Accel-Buffering': 'no' });
            const send = text => { if (!res.destroyed) res.write(text); };
            ping = setInterval(() => send(': still there\n\n'), PING_MS);
            try { for await (const event of events) send(`data: ${JSON.stringify(event.type === 'picture' ? { ...event, png: event.png.toString('base64') } : event)}\n\n`); }
            catch (e) { send(`data: ${JSON.stringify({ type: 'error', code: e.code || 'OPERATION_FAILED', message: messageOf(req, e) })}\n\n`); if (!e.code || e.code === 'HELPER_RUNTIME') console.error('Helper:', e); }
            res.end();
        } catch (e) { if (res.headersSent) res.end(); else refuse(res, e); }
        finally { clearInterval(ping); }
    };
    app.post('/api/helper/chat', answer(({ text }) => typeof text === 'string' && text.trim() ? { text } : fail('INVALID_INPUT', 'text is required')));
    app.post('/api/helper/decisions', answer(({ decisions }) => decisions && typeof decisions === 'object' && !Array.isArray(decisions) && Object.values(decisions).every(value => typeof value === 'boolean') ? { decisions } : fail('INVALID_INPUT', 'decisions: {request id: true or false}')));
}
module.exports = { installHelperRoutes };
