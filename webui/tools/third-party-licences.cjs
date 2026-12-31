'use strict';
// Writes the licences of the npm packages in webui-server, for the folder licences/ of the WebUI packages:
//   node tools/third-party-licences.cjs OUTPUT_FILE
const fs = require('node:fs'), path = require('node:path');
const webui = path.resolve(__dirname, '..');
// Licences that ask for their notice only. Another one needs a decision before it is shipped.
const permissive = new Set(['MIT', 'ISC', 'Apache-2.0', 'BSD-2-Clause', 'BSD-3-Clause', '0BSD', 'BlueOak-1.0.0', 'Python-2.0', 'Zlib', 'Unlicense', 'CC0-1.0']);
const mit = `Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.`;
const person = who => typeof who === 'string' ? who : who?.name || '';

// The packages of the server: everything in package-lock.json that is not for development only.
function packages(root = webui) {
    const lock = JSON.parse(fs.readFileSync(path.join(root, 'package-lock.json'), 'utf8')).packages;
    return Object.entries(lock).filter(([folder, entry]) => folder && !entry.dev && fs.existsSync(path.join(root, folder))).map(([folder]) => {
        const at = path.join(root, folder), info = JSON.parse(fs.readFileSync(path.join(at, 'package.json'), 'utf8'));
        const texts = fs.readdirSync(at).filter(name => /^(licen[cs]e|copying|notice|unlicense)/i.test(name)).sort()
            .map(name => fs.readFileSync(path.join(at, name), 'utf8').replaceAll('\r\n', '\n').trim());
        const declared = info.license || (info.licenses || []).map(l => l.type || l).join(' OR ');
        return {name:`${info.name}@${info.version}`, author:person(info.author), licence:declared || (/\bMIT\b/.test(texts[0]) ? 'MIT' : ''), text:texts.join('\n\n')};
    });
}
function allowed(licence) {
    const either = licence.replace(/[()]/g, '').split(' OR ');
    return either.some(choice => choice.split(' AND ').every(id => permissive.has(id.trim())));
}
function compose(list) {
    const unclear = list.filter(p => !allowed(p.licence));
    if (unclear.length) throw Error(`Licences to be checked: ${unclear.map(p => `${p.name} (${p.licence || 'none'})`).join(', ')}`);
    const groups = new Map();
    for (const p of list) {
        // A package without a licence file: the text of the licence that it declares.
        const text = p.text || (p.licence === 'MIT' ? `Copyright (c) ${p.author || `the authors of ${p.name}`}\n\n${mit}`
            : list.find(other => other.licence === p.licence && other.text)?.text);
        if (!text) throw Error(`No licence text for ${p.name} (${p.licence})`);
        groups.set(text, [...groups.get(text) || [], `${p.name} (${p.licence})`]);
    }
    const line = '='.repeat(78);
    return ['The program webui-server contains Node.js (nodejs.txt in this folder) and these npm packages.',
        'The licences of the libraries for the browser are in public/vendor.', '',
        ...[...groups].flatMap(([text, names]) => [line, ...[...new Set(names)].sort(), line, '', text, ''])].join('\n');
}
module.exports = {packages, allowed, compose};
if (require.main === module) {
    const [output, ...rest] = process.argv.slice(2);
    if (!output || rest.length) { console.error('usage: node tools/third-party-licences.cjs OUTPUT_FILE'); process.exit(1); }
    const list = packages();
    fs.writeFileSync(output, compose(list));
    console.log(`Licences of ${list.length} packages written to ${output}`);
}
