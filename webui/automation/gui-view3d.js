'use strict';
// The WebUI's routes for its 3D view: what a 3D result holds, its meshes and fields, and pictures of model files.
const { Readable } = require('node:stream');
const { pipeline } = require('node:stream/promises');
const { Workspace, fail } = require('./workspace');
const { MODEL_ID } = require('./models');
const { meshStream, sources, resultInfo, resultMesh, resultField, modelMesh } = require('./view3d');
const stepOf = value => value === undefined ? undefined : /^\d{1,9}$/.test(value) ? Number(value) : fail('INVALID_INPUT', 'step: a number from 0');
// runtime: async () => the initialised automation runtime
function installView3dRoutes(app, base, runtime) {
    const route = fn => async (req, res) => {
        res.set('Cache-Control', 'no-store');
        try { await fn(req, res, new Workspace(base, req.query.userId || 'default')); }
        catch (e) {
            if (res.headersSent || res.destroyed) return res.destroy(); // the client went away, or the file ended early
            res.status(e.statusCode || (e.code === 'ENOENT' ? 404 : 500)).json({ success: false, code: e.code || 'OPERATION_FAILED', error: e.statusCode ? e.message : e.code === 'ENOENT' ? 'File not found' : 'The 3D view could not be prepared' });
        }
    };
    // with its length, so that the browser can tell how much is still to come
    const send = async (res, { length, stream }) => { res.type('application/octet-stream').set('Content-Length', String(length)); await pipeline(Readable.from(stream, { objectMode: false }), res); };
    app.get('/api/view3d', route(async (req, res, ws) => res.json({ success: true, ...await sources(ws) })));
    app.get('/api/view3d/results/:name', route(async (req, res, ws) => res.json({ success: true, result: await resultInfo(ws, req.params.name) })));
    app.get('/api/view3d/results/:name/mesh', route(async (req, res, ws) => {
        const mesh = await resultMesh(ws, req.params.name, stepOf(req.query.step));
        try { await send(res, meshStream(mesh.vtu, mesh)); } finally { await mesh.vtu.close(); }
    }));
    app.get('/api/view3d/results/:name/field', route(async (req, res, ws) => {
        const field = await resultField(ws, req.params.name, stepOf(req.query.step), String(req.query.field));
        try { await send(res, field); } finally { await field.vtu.close(); }
    }));
    app.get('/api/view3d/models/:filename', route(async (req, res, ws) => {
        const id = `models/${req.params.filename}`;
        if (!MODEL_ID.test(id)) fail('INVALID_INPUT', 'Not a 3D model file');
        const gone = new AbortController(); // a client that no longer waits ends Gmsh
        if (res.destroyed) gone.abort(); // it left during the login check
        else res.once('close', () => gone.abort());
        const mesh = await modelMesh(ws, (await runtime()).solver3d, id, gone.signal);
        try { await send(res, meshStream(mesh.vtu, mesh)); } finally { await mesh.vtu.close(); await mesh.done(); }
    }));
}
module.exports = { installView3dRoutes };
