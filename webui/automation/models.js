'use strict';
// 3D model files of a workspace (models/): polygon sections and part data (JSON), CAD files and Gmsh meshes. Gmsh .geo
// scripts are not among them: they are programs and could run commands on this computer.
const fs = require('node:fs/promises');
const { fail } = require('./workspace');
const MODEL_ID = /^models\/[^/]+\.(json|step|stp|iges|igs|brep|stl|msh)$/i;
const MAX_MODEL_BYTES = 512 * 1024 * 1024;
const MAX_JSON_BYTES = 16 * 1024 * 1024;
function parseModelJSON(text) {
    let value;
    try { value = JSON.parse(text); } catch (e) { fail('INVALID_MODEL', `Not valid JSON: ${e.message}`); }
    if (!value || typeof value !== 'object') fail('INVALID_MODEL', 'Expected a polygon section (units, domain, parts) or a part data list');
    if (!Array.isArray(value) && !(value.domain && Array.isArray(value.parts))) fail('INVALID_MODEL', 'A polygon section needs domain and parts');
    return value;
}
// A quick look at the content, so that a mislabelled file is refused at upload; the solver reads it in full.
async function inspectModelFile(filename, id) {
    const extension = id.slice(id.lastIndexOf('.') + 1).toLowerCase();
    const { size } = await fs.stat(filename);
    if (size > MAX_MODEL_BYTES) fail('LIMIT_EXCEEDED', 'Model files are limited to 512 MiB');
    if (extension === 'json') {
        if (size > MAX_JSON_BYTES) fail('LIMIT_EXCEEDED', 'Section JSON files are limited to 16 MiB');
        parseModelJSON(await fs.readFile(filename, 'utf8'));
        return;
    }
    const handle = await fs.open(filename, 'r');
    let head;
    try {
        const buffer = Buffer.alloc(Math.min(size, 4096));
        await handle.read(buffer, 0, buffer.length, 0);
        head = buffer.toString('latin1');
    } finally { await handle.close(); }
    const expected = { step: /ISO-10303-21/, stp: /ISO-10303-21/, msh: /\$MeshFormat/, brep: /(DBRep_DrawableShape|CASCADE Topology)/ }[extension];
    if (!size || (expected && !expected.test(head))) fail('INVALID_MODEL', `The content is not a .${extension} file`);
}
module.exports = { MODEL_ID, MAX_MODEL_BYTES, parseModelJSON, inspectModelFile };
