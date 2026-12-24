'use strict';
// The settings of the helper: `helper` in server-settings.json. It is off until an administrator turns it on.
const path = require('node:path');
const { fail } = require('../automation/workspace');
const storage = require('../automation/storage');
const { privateDirectory } = require('../automation/access');
const catalog = require('./catalog.json');

const offered = Object.fromEntries(Object.entries(catalog.models).filter(([, model]) => model.tier));
const STANDARD = Object.freeze({ enabled: false, model: 'gemma-4-e4b', idleMinutes: 5 });
const absolute = value => typeof value === 'string' && path.isAbsolute(value);
const RULES = {
    enabled: [value => typeof value === 'boolean', 'true or false'],
    model: [value => Object.hasOwn(offered, value), `one of ${Object.keys(offered).join(', ')}`],
    // where the models and llama.cpp are kept: outside the program's folder, so that a new version finds them again
    folder: [absolute, 'an absolute folder'],
    // a llama-server of the user's own instead of the downloaded one
    runtime: [absolute, 'the absolute path of llama-server'],
    idleMinutes: [value => Number.isInteger(value) && value >= 1 && value <= 1440, 'a whole number from 1 to 1440']
};
function of(base) {
    const saved = storage.settings(base).helper ?? {}, values = { ...STANDARD, folder: path.join(privateDirectory(base), '..', '..', 'helper') };
    for (const [key, [accepted]] of Object.entries(RULES)) if (accepted(saved[key])) values[key] = saved[key];
    return values;
}
// changes: {key: value}; null: back to the default. Everything is checked before anything is saved.
async function save(base, changes) {
    for (const [key, value] of Object.entries(changes)) {
        if (!Object.hasOwn(RULES, key)) fail('INVALID_INPUT', `Unknown setting of the helper: ${key}`);
        if (value !== null && !RULES[key][0](value)) fail('INVALID_INPUT', `${key}: ${RULES[key][1]}, or default`);
    }
    await storage.saveSection(base, 'helper', changes);
    return of(base);
}
module.exports = { of, save, offered, catalog };
