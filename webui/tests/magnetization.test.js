// The magnetisation controls of Detect Colors: the arrows show what the solver computes, the YAML names every choice.
const test = require('node:test'), assert = require('node:assert/strict'), yaml = require('js-yaml');
const context = require('node:vm').createContext({});
require('./helpers/ui-source.cjs').evaluate(context, 'run/magnetization.js');
const {evalMagnetizationDirection: direction, appendMagnetizationBlock: block} = context, deg = Math.PI / 180;
const angle = (m, theta) => {
    const d = direction(m, theta * deg, 1);
    return ((d.angle_rad / deg + (d.sign < 0 ? 180 : 0)) % 360 + 360) % 360;
};
const near = (got, want) => assert.ok(Math.abs((got - want + 540) % 360 - 180) < 1e-6, `${got} instead of ${want}`);

test('a Halbach ring has p poles, its field inside or outside', () => {
    for (const p of [2, 4, 6]) for (const field_side of ['inside', 'outside']) for (const offset of [0, -20]) {
        const m = {pattern: 'halbach_continuous', p, field_side, orientation_offset: offset}, pole = 360 / p;
        for (let k = 0; k < p; k++) {
            // outward and inward in turn at the middle of the poles; between them along the ring, onwards for a field outside
            near(angle(m, offset + (k + .5) * pole), offset + (k + .5) * pole + 180 * (k % 2));
            near(angle(m, offset + k * pole), offset + k * pole + (field_side === 'outside' ? 90 : -90) + 180 * (k % 2));
        }
        near(angle({...m, direction: 'inward'}, offset + pole / 2), offset + pole / 2 + 180);
    }
    near(angle({pattern: 'halbach_continuous', p: 4}, 0), angle({pattern: 'halbach_continuous', p: 4, field_side: 'inside'}, 0));
});

test('the YAML of a Halbach ring names the side of the field', () => {
    const read = m => { const lines = []; block(lines, '', m); return yaml.load(lines.join('\n')).magnetization; };
    assert.deepEqual(read({pattern: 'halbach_continuous', p: 4, orientation_offset: -45, field_side: 'outside', direction: 'inward'}),
        {pattern: 'halbach_continuous', p: 4, field_side: 'outside', direction: 'inward', cx: 0, cy: 0, orientation_offset: -45});
    assert.deepEqual(read({pattern: 'halbach_continuous', p: 6, orientation_offset: 0}), {pattern: 'halbach_continuous', p: 6, field_side: 'inside', direction: 'outward', cx: 0, cy: 0});
});

test('a preset gives the side of the field and the direction of the first pole', () => {
    context.AppState = {};
    const magnetization = context.defaultMagnetizationState();
    context.seedMagnetizationFromLibrary({magnetization}, {magnetization: {Br: 1.2, pattern: 'halbach_continuous', field_side: 'outside', direction: 'inward'}});
    assert.deepEqual([magnetization.pattern, magnetization.field_side, magnetization.direction], ['halbach_continuous', 'outside', 'inward']);
    // another magnet that names neither: the defaults again, but not over a choice of the user
    context.seedMagnetizationFromLibrary({magnetization}, {'B-H': [[-1, 0], [0, 1.2]]});
    assert.deepEqual([magnetization.field_side, magnetization.direction], ['inside', 'outward']);
    magnetization.direction = 'inward';
    context.seedMagnetizationFromLibrary({magnetization}, {magnetization: {Br: 1.2}});
    assert.equal(magnetization.direction, 'inward');
});
