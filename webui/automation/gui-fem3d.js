'use strict';
// The WebUI's routes for 3D analyses: what the 3D solver can do, starter files, the check of a configuration and the
// contents of a model file. The runs themselves are jobs (/api/jobs).
const { Workspace, fail } = require('./workspace');
const { MODEL_ID } = require('./models');
const { closed } = require('./closed');
const { machineTemplate, cadTemplate } = require('./reference');
// runtime: async () => the initialised automation runtime
function installFem3dRoutes(app, base, runtime) {
    const route = fn => async (req, res) => {
        res.set('Cache-Control', 'no-store');
        try {
            const user = req.body?.userId || req.query.userId || 'default';
            res.json({ success: true, ...await fn(req, new Workspace(base, user), await runtime(), closed(res)) });
        } catch (e) {
            res.status(e.statusCode || (e.code === 'ENOENT' ? 404 : 500)).json({ success: false, code: e.code || 'OPERATION_FAILED', error: e.statusCode ? e.message : e.code === 'ENOENT' ? 'File not found' : 'The 3D solver could not be asked' });
        }
    };
    app.get('/api/fem3d', route(async (req, ws, { solver3d }) => solver3d.capabilities()));
    app.get('/api/fem3d/template', route(async req => {
        if (req.query.kind === 'machine') return machineTemplate();
        return req.query.kind === 'cad' ? cadTemplate() : fail('INVALID_INPUT', 'kind: machine or cad');
    }));
    app.post('/api/fem3d/check', route(async (req, ws, { jobs }, gone) => {
        const reference = async (category, name) => ({ id: `${category}/${name}`, revision: (await ws.describe(`${category}/${name}`)).revision });
        const input = { config: await reference('configs', req.body.configFile) };
        if (req.body.materialLibraryFile) input.library = await reference('libraries', req.body.materialLibraryFile);
        return { check: await jobs.check({ id: `gui:${ws.user}`, user: ws.user, name: 'WebUI', guard: () => {} }, input, gone) };
    }));
    app.get('/api/models/:filename/contents', route(async (req, ws, { solver3d }, gone) => {
        const id = `models/${req.params.filename}`;
        if (!MODEL_ID.test(id)) fail('INVALID_INPUT', 'Not a 3D model file');
        const { ok, error, ...contents } = await solver3d.inspect(ws, id, gone);
        return ok ? { contents } : fail('INVALID_MODEL', error || 'The model could not be read');
    }));
}
module.exports = { installFem3dRoutes };
