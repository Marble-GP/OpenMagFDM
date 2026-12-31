'use strict';
// The iron loss of a result, 2D or 3D (IronLoss/iron_loss.json of the solvers).
const fs = require('node:fs/promises');
const LIMIT = 4 * 1024 * 1024;
// {file, period_s, steps, harmonics, unit, materials, total, warnings}, or null for a result without it.
async function ironLoss(ws, id) {
    const file = `${id}/IronLoss/iron_loss.json`;
    let loss;
    try {
        const filename = await ws.resolve(file);
        if ((await fs.stat(filename)).size > LIMIT) return null;
        loss = JSON.parse(await fs.readFile(filename, 'utf8'));
    } catch (e) { if (e.code === 'ENOENT' || e instanceof SyntaxError) return null; throw e; }
    if (!Array.isArray(loss?.materials) || !loss.total) return null;
    return { file, ...loss, warnings: Array.isArray(loss.warnings) ? loss.warnings.map(String) : [] };
}
// The loss per element of a 3D result, on the mesh of the first step.
const DENSITY = 'IronLoss/density.vtu';
module.exports = { ironLoss, DENSITY };
