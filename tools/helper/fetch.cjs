'use strict';
// Gets the runtime and the models of webui/helper/catalog.json into a folder outside the repository.
// node tools/helper/fetch.cjs --to DIR [NAME ...]      without names: everything
const path = require('node:path');
const { download, installRuntime } = require('../../webui/helper/models');
const list = require('../../webui/helper/catalog.json');

async function main() {
    const args = process.argv.slice(2), at = args.indexOf('--to');
    if (at < 0 || !args[at + 1]) throw Error('--to DIR is required');
    const [, to] = args.splice(at, 2), directory = path.resolve(to), names = args.length ? args : ['runtime', ...Object.keys(list.models)];
    const unknown = names.filter(name => name !== 'runtime' && !Object.hasOwn(list.models, name));
    if (unknown.length) throw Error(`Not in catalog.json: ${unknown.join(', ')}`);
    for (const name of names) {
        let told = -10;
        const place = name === 'runtime' ? await installRuntime(directory, list.runtime) : await download(path.join(directory, 'gguf'), list.models[name], {
            onProgress: (done, all) => { const percent = Math.floor(100 * done / all); if (percent >= told + 10) { told = percent; console.log(`${name}: ${percent} %`); } }
        });
        console.log(`${name}: ${place}`);
    }
}
main().catch(e => { console.error(e.message); process.exitCode = 1; });
