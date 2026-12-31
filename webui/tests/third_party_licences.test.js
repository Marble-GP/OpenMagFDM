const test = require('node:test'), assert = require('node:assert/strict');
const {packages, allowed, compose} = require('../tools/third-party-licences.cjs');

test('every package of the server is named with a licence text', () => {
    const list = packages(), text = compose(list);
    for (const name of Object.keys(require('../package.json').dependencies)) assert.ok(list.some(p => p.name.startsWith(`${name}@`)), name);
    for (const p of list) assert.ok(text.includes(`\n${p.name} (${p.licence})\n`), p.name);
    assert.ok(!list.some(p => p.name.startsWith('@yao-pkg/pkg@')), 'tools of the build are not a part of it');
});
test('a licence that asks for more than its notice stops the build', () => {
    const p = (licence, text = 'text') => ({name:'a@1.0.0', author:'A', licence, text});
    assert.ok(['MIT', '(MIT AND Zlib)', '(AFL-2.1 OR BSD-3-Clause)', '(GPL-3.0 OR MIT)'].every(allowed));
    for (const bad of ['GPL-3.0', '(MIT AND GPL-2.0)', '', 'SEE LICENSE IN x']) assert.throws(() => compose([p(bad)]), /Licences to be checked: a@1\.0\.0/);
    assert.throws(() => compose([p('ISC', '')]), /No licence text for a@1\.0\.0/);
    assert.match(compose([p('MIT', '')]), /Copyright \(c\) A\n\nPermission is hereby granted/);
});
