'use strict';
// The settings of the helper: `helper` in server-settings.json. It is off until an administrator turns it on.
const path = require('node:path');
const { fail } = require('../automation/workspace');
const storage = require('../automation/storage');
const { privateDirectory } = require('../automation/access');
const { checkEntry } = require('./models');
const { isService } = require('./external');
const catalog = require('./catalog.json');

const offered = Object.fromEntries(Object.entries(catalog.models).filter(([, model]) => model.tier)), MOST_ADDED = 20;
// Every model to choose from: those of catalog.json and the ones that an administrator added.
const choices = ({ added }) => ({ ...added, ...offered });
const STANDARD = Object.freeze({ enabled: false, place: 'local', service: null, tokensPerDay: 500000, model: 'gemma-4-e4b', added: Object.freeze({}), idleMinutes: 5 });
const absolute = value => typeof value === 'string' && path.isAbsolute(value);
function complete([id, entry]) {
    try { checkEntry(entry); return /^[a-z0-9][a-z0-9._-]{0,190}$/.test(id) && [entry.name, entry.license].every(text => typeof text === 'string' && text); }
    catch { return false; }
}
// In this order: the model may be one of the added ones, and the place needs the service.
const RULES = {
    enabled: [value => typeof value === 'boolean', 'true or false'],
    added: [value => value !== null && typeof value === 'object' && !Array.isArray(value) && Object.keys(value).length <= MOST_ADDED && Object.entries(value).every(complete), `at most ${MOST_ADDED} models, each a file of one revision`],
    // {url, model} of external.js; the key is not among the settings
    service: [value => value !== null && typeof value === 'object' && isService(value), 'the address and the model of a service'],
    // where the language model runs: on the server's computer, or at the service
    place: [(value, values) => value === 'local' || (value === 'service' && Boolean(values.service)), 'local, or service when its address and model are set'],
    tokensPerDay: [value => value === 0 || (Number.isInteger(value) && value >= 10000 && value <= 1e9), 'the most tokens a day at the service, a whole number from 10000, or 0 for no limit'],
    model: [(value, values) => typeof value === 'string' && Object.hasOwn(choices(values), value), 'the id of a model in the list'],
    // where the models and llama.cpp are kept: outside the program's folder, so that a new version finds them again
    folder: [absolute, 'an absolute folder'],
    // a llama-server of the user's own instead of the downloaded one
    runtime: [absolute, 'the absolute path of llama-server'],
    idleMinutes: [value => Number.isInteger(value) && value >= 1 && value <= 1440, 'a whole number from 1 to 1440']
};
function of(base) {
    const saved = storage.settings(base).helper ?? {}, values = { ...STANDARD, folder: path.join(privateDirectory(base), '..', '..', 'helper') };
    // One bad entry does not take the others along.
    if (saved.added !== null && typeof saved.added === 'object') values.added = Object.fromEntries(Object.entries(saved.added).filter(complete).slice(0, MOST_ADDED));
    for (const [key, [accepted]] of Object.entries(RULES)) if (accepted(saved[key], values)) values[key] = saved[key];
    return values;
}
// changes: {key: value}; null: back to the default. Everything is checked before anything is saved.
async function save(base, changes) {
    const now = of(base), after = { added: changes.added ?? (changes.added === null ? {} : now.added), service: changes.service === undefined ? now.service : changes.service };
    for (const [key, value] of Object.entries(changes)) {
        if (!Object.hasOwn(RULES, key)) fail('INVALID_INPUT', `Unknown setting of the helper: ${key}`);
        if (value !== null && !RULES[key][0](value, after)) fail('INVALID_INPUT', `${key}: ${RULES[key][1]}, or default`);
    }
    await storage.saveSection(base, 'helper', changes);
    return of(base);
}
module.exports = { of, save, choices, catalog };
