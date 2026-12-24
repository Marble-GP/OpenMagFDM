'use strict';
// Gets the runtime and the models of models.json into a folder outside the repository.
// node tools/helper/fetch.cjs --to DIR [NAME ...]      without names: everything
const fs = require('node:fs/promises');
const path = require('node:path');
const crypto = require('node:crypto');
const { execFileSync } = require('node:child_process');
const { download } = require('../../webui/helper/models');
const list = require('./models.json');

async function runtime(directory) {
    const asset = list.runtime.assets[`${process.platform}-${process.arch}`], { version } = list.runtime;
    if (!asset) throw Error(`models.json has no llama.cpp build for ${process.platform}-${process.arch}`);
    const folder = path.join(directory, 'runtime', version);
    if (await fs.access(folder).then(() => true, () => false)) return folder;
    const response = await fetch(`https://github.com/ggml-org/llama.cpp/releases/download/${version}/${asset.file}`);
    if (!response.ok) throw Error(`${asset.file}: ${response.status}`);
    const data = Buffer.from(await response.arrayBuffer());
    if (data.length !== asset.size || crypto.createHash('sha256').update(data).digest('hex') !== asset.sha256) throw Error(`${asset.file} is not the expected file`);
    const temp = `${folder}.new`, archive = path.join(directory, 'runtime', asset.file);
    await fs.mkdir(temp, { recursive: true });
    await fs.writeFile(archive, data);
    const tar = process.platform === 'win32' ? path.join(process.env.SystemRoot, 'System32', 'tar.exe') : 'tar';
    execFileSync(tar, ['-xf', archive, '-C', temp]);
    await fs.rm(archive);
    await fs.rename(temp, folder);
    return folder;
}
async function main() {
    const args = process.argv.slice(2), at = args.indexOf('--to');
    if (at < 0 || !args[at + 1]) throw Error('--to DIR is required');
    const [, to] = args.splice(at, 2), directory = path.resolve(to), names = args.length ? args : ['runtime', ...Object.keys(list.models)];
    const unknown = names.filter(name => name !== 'runtime' && !Object.hasOwn(list.models, name));
    if (unknown.length) throw Error(`Not in models.json: ${unknown.join(', ')}`);
    for (const name of names) {
        let told = -10;
        const place = name === 'runtime' ? await runtime(directory) : await download(path.join(directory, 'gguf'), list.models[name], {
            onProgress: (done, all) => { const percent = Math.floor(100 * done / all); if (percent >= told + 10) { told = percent; console.log(`${name}: ${percent} %`); } }
        });
        console.log(`${name}: ${place}`);
    }
}
main().catch(e => { console.error(e.message); process.exitCode = 1; });
