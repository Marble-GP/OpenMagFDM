'use strict';
// The WebUI's route for 3D model files: an upload into models/ and a download, with the checks of the automation tools.
const fs = require('node:fs/promises');
const { constants } = require('node:fs');
const { Workspace, fail } = require('./workspace');
const { MODEL_ID, inspectModelFile } = require('./models');
function installModelRoutes(app, base, busy, upload) {
    const route = fn => async (req, res) => {
        res.set('Cache-Control', 'no-store');
        try {
            const user = req.body?.userId || req.query.userId || 'default';
            await fn(req, res, new Workspace(base, user, { busy: id => busy(user, id) }));
        } catch (e) {
            // also when the workspace was refused, before the handler ran
            if (req.file) await fs.rm(req.file.path, { force: true }).catch(() => {});
            if (res.headersSent) return res.destroy();
            res.status(e.statusCode || (e.code === 'ENOENT' ? 404 : 500)).json({ success: false, code: e.code || 'OPERATION_FAILED', error: e.statusCode ? e.message : 'Model file operation failed' });
        }
    };
    app.post('/api/models', upload.single('model'), route(async (req, res, ws) => {
        if (!req.file) fail('INVALID_INPUT', 'Select a model file');
        const { path: uploaded, originalname, size } = req.file;
        let file;
        try {
            const id = `models/${req.body.name ?? originalname}`;
            if (!MODEL_ID.test(id)) fail('INVALID_INPUT', 'Expected a .json, .step, .stp, .iges, .igs, .brep, .stl or .msh file');
            await inspectModelFile(uploaded, id);
            file = await ws.store(id, size, temporary => fs.copyFile(uploaded, temporary, constants.COPYFILE_EXCL), req.body.expectedRevision || null);
        } finally { await fs.rm(uploaded, { force: true }).catch(() => {}); }
        res.json({ success: true, file });
    }));
    app.get('/api/models/:filename', route(async (req, res, ws) => {
        const id = `models/${req.params.filename}`;
        if (!MODEL_ID.test(id)) fail('INVALID_INPUT', 'Not a 3D model file');
        const filename = await ws.resolve(id);
        await new Promise((resolve, reject) => res.download(filename, req.params.filename, { dotfiles: 'allow' }, error => error ? reject(error) : resolve()));
    }));
}
module.exports = { installModelRoutes };
