'use strict';
// GUI adapters for the same revision-checked operations used by MCP.
// The legacy GUI workspace selector is not an authentication mechanism.
const {Workspace, fail} = require('./workspace');
const {MODEL_ID} = require('./models');
function installFileRoutes(app, base, busy, renameResult = async () => {}) {
    const {FileOperations} = require('./operations');
    const {privateDirectory} = require('./access');
    let operations;
    const getOperations = async () => {
        operations ||= new FileOperations(base, privateDirectory(base), busy);
        await operations.ready; return operations;
    };
    const workspace = req => {
        const user = req.body?.userId || req.query.userId || 'default';
        return new Workspace(base, user, {busy: id => busy(user, id)});
    };
    const revision = req => {
        const value = req.body?.revision ?? req.headers['if-match'];
        if (typeof value !== 'string' || !/^[a-f0-9]{64}$/.test(value))
            fail('PRECONDITION_REQUIRED', 'Retrieve the file revision before changing or deleting it', 428);
        return value;
    };
    const route = fn => async (req, res) => {
        res.set('Cache-Control', 'no-store');
        try { res.json({success: true, ...await fn(req, workspace(req))}); }
        catch (e) { res.status(e.statusCode || (e.code === 'ENOENT' ? 404 : 500)).json({success: false, code: e.code || 'OPERATION_FAILED', error: e.statusCode ? e.message : 'File operation failed'}); }
    };
    app.post('/api/file-operations', route(async (req, ws) => ({operation: await (await getOperations()).start(ws.user, req.body.files)})));
    app.get('/api/file-operations', route(async (req, ws) => ({operations: (await getOperations()).list(ws.user)})));
    app.get('/api/file-operations/:id', route(async (req, ws) => ({operation: (await getOperations()).get(ws.user, req.params.id)})));
    app.get('/api/workspace/file', route(async (req, ws) => {
        try { return {file: await ws.describe(req.query.id)}; }
        catch (e) { if (e.code === 'ENOENT') return {file: null}; throw e; }
    }));
    app.delete('/api/user-files', route((req, ws) => ws.remove(`${req.body.category}/${req.body.name}`, revision(req))));
    app.put('/api/user-files/rename', route(async (req, ws) => {
        const {category, name, newName} = req.body;
        if (!['configs','images','libraries','models','results'].includes(category) ||
            typeof name !== 'string' || typeof newName !== 'string' ||
            !name || !newName || /[\\/]/.test(name) || /[\\/]/.test(newName) || newName.length > 100)
            fail('INVALID_INPUT', 'Invalid file name');
        if (['configs','libraries'].includes(category) && !/\.(yaml|yml)$/.test(newName))
            fail('INVALID_INPUT', 'YAML filenames must end in .yaml or .yml');
        if (category === 'images') {
            const oldExt = /\.(png|jpe?g|bmp)$/i.exec(name), newExt = /\.(png|jpe?g|bmp)$/i.exec(newName);
            if (!oldExt || !newExt || oldExt[1].toLowerCase() !== newExt[1].toLowerCase())
                fail('INVALID_INPUT', 'Keep the original image filename extension');
        }
        if (category === 'models') {
            const extension = value => MODEL_ID.exec(`models/${value}`)?.[1].toLowerCase();
            if (!extension(name) || extension(name) !== extension(newName)) fail('INVALID_INPUT', 'Keep the original model filename extension');
        }
        const file = await ws.rename(`${category}/${name}`, `${category}/${newName}`, revision(req));
        let warning;
        if (category === 'results') {
            try { await renameResult(ws.user, `results/${name}`, `results/${newName}`); }
            catch { warning = 'The folder was renamed, but job history could not be updated.'; }
        }
        return {file, warning};
    }));
    app.delete('/api/user-outputs/bulk', route(async (req, ws) => {
        const files = req.body.files;
        if (!Array.isArray(files) || !files.length || files.length > 100)
            fail('PRECONDITION_REQUIRED', 'Supply 1..100 result names and their revisions', 428);
        const results = [];
        for (const file of files) {
            try { await ws.remove(`results/${file.name}`, file.revision); results.push({name: file.name, success: true}); }
            catch (e) { results.push({name: file.name, success: false, error: e.statusCode ? e.message : 'Deletion failed'}); }
        }
        return {results};
    }));
    for (const [url, category, param] of [
        ['/api/images/:filename', 'images', 'filename'],
        ['/api/config/:filename', 'configs', 'filename'],
        ['/api/material-libraries/:filename', 'libraries', 'filename'],
        ['/api/user-outputs/:folderName', 'results', 'folderName']
    ]) app.delete(url, route((req, ws) => ws.remove(`${category}/${req.params[param]}`, revision(req))));
    app.put('/api/user-outputs/:folderName/rename', route(async (req, ws) => {
        if (typeof req.body.newName !== 'string' || req.body.newName.includes('/') || req.body.newName.length > 100)
            fail('INVALID_INPUT', 'Invalid result folder name');
        const file = await ws.rename(`results/${req.params.folderName}`, `results/${req.body.newName}`, revision(req));
        let warning;
        try { await renameResult(ws.user, `results/${req.params.folderName}`, `results/${req.body.newName}`); }
        catch { warning = 'The folder was renamed, but job history could not be updated.'; }
        return {newName: file.name, revision: file.revision, warning};
    }));
    app.get('/api/user-outputs/:folderName/description', route(async (req, ws) => {
        const id = `results/${req.params.folderName}/description.txt`;
        await ws.resolve(`results/${req.params.folderName}`);
        try {
            const value = await ws.read(id, {text: true, length: 32768});
            if (value.nextOffset !== null) fail('LIMIT_EXCEEDED', 'Description is too large');
            return {description: value.content, revision: value.revision};
        } catch (e) { if (e.code === 'ENOENT') return {description: '', revision: null}; throw e; }
    }));
    app.put('/api/user-outputs/:folderName/description', route(async (req, ws) => {
        const {description, expectedRevision} = req.body;
        if (typeof description !== 'string' || Buffer.byteLength(description) > 32768)
            fail('INVALID_INPUT', 'Description must be at most 32 KiB');
        if (expectedRevision === undefined) fail('PRECONDITION_REQUIRED', 'Load the description before editing', 428);
        await ws.resolve(`results/${req.params.folderName}`);
        return ws.write(`results/${req.params.folderName}/description.txt`, Buffer.from(description), expectedRevision);
    }));
}
module.exports = {installFileRoutes};
