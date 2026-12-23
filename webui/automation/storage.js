'use strict';
const path = require('node:path');
const fs = require('node:fs');
const configurations = new Map();
function readSettings(base) {
    const filename = path.join(require('./access').privateDirectory(base), 'server-settings.json');
    try { return JSON.parse(fs.readFileSync(filename, 'utf8')); }
    catch(error) { if (error.code === 'ENOENT') return {version:1,mode:'local'}; throw error; }
}
function configure(base, settings = readSettings(base)) { configurations.set(path.resolve(base), settings); return settings; }
function root(base, category) {
    const settings = configurations.get(path.resolve(base)) || {};
    return category === 'outputs' && settings.resultsRoot ? path.resolve(settings.resultsRoot)
        : path.join(settings.workspaceRoot ? path.resolve(settings.workspaceRoot) : base, category);
}
function settings(base) { return configurations.get(path.resolve(base)) || readSettings(base); }
// Changes values of one part of the settings (null: back to the default), which take effect at once. Gives the settings in force.
async function saveSection(base, section, changes) {
    const { privateDirectory, atomicJSON } = require('./access'), filename = path.join(privateDirectory(base), 'server-settings.json');
    return require('./workspace').locked(filename, async () => {
        const saved = readSettings(base), values = { ...saved[section] };
        for (const [key, value] of Object.entries(changes)) if (value === null) delete values[key]; else values[key] = value;
        await atomicJSON(filename, { ...saved, [section]: values });
        // only this part takes effect now: a storage or network change made meanwhile waits for the restart
        return configure(base, { ...settings(base), [section]: values });
    });
}
module.exports = {configure, root, readSettings, settings, saveSection};
