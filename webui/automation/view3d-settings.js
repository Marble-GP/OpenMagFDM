'use strict';
// The limits of the 3D view: `view3d` in server-settings.json, overridden by the environment.
const { fail } = require('./workspace');
const KEYS = Object.freeze({
    // elements of a mesh, or triangles of a model, that a browser is given
    maxElements: { least: 1000, most: 64 * 1024 * 1024, standard: 8 * 1024 * 1024, variable: 'OMFDM_VIEW3D_MAX_ELEMENTS' },
    // room for the surfaces of CAD models (model-cache.js) in MiB; 0: none are kept
    cacheMib: { least: 0, most: 1024 * 1024, standard: 1024, variable: 'OMFDM_MODEL_CACHE_MIB' }
});
const accepted = ({ least, most }, value) => Number.isInteger(value) && value >= least && value <= most;
// {maxElements, cacheMib, fixed}; fixed names the environment variable that decides a value.
function effective(settings = {}, env = process.env) {
    const out = { fixed: {} };
    for (const [key, rule] of Object.entries(KEYS)) {
        const text = env[rule.variable], given = /^\d+$/.test(text ?? '') && accepted(rule, Number(text)), saved = settings.view3d?.[key];
        out[key] = given ? Number(text) : accepted(rule, saved) ? saved : rule.standard;
        out.fixed[key] = given ? rule.variable : null;
    }
    return out;
}
const of = base => effective(require('./storage').settings(base));
// value: a number, or null or 'default'
async function save(base, key, value) {
    const rule = KEYS[key], number = value === null || value === 'default' ? null : /^\d+$/.test(String(value)) ? Number(value) : NaN;
    if (number !== null && !accepted(rule, number)) fail('INVALID_INPUT', `${key}: a whole number from ${rule.least} to ${rule.most}, or default`);
    return effective(await require('./storage').saveSection(base, 'view3d', { [key]: number }));
}
module.exports = { effective, of, save };
