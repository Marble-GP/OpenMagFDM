// Polar results in the plane: every plot shows a cell where the solver has it, the last row of the image at the start.
const test = require('node:test'), assert = require('node:assert/strict'), vm = require('node:vm');
const { evaluate, declarations } = require('./helpers/ui-source.cjs');

// as much of a canvas as the transform of a picture needs
class Canvas {
    constructor(width = 0, height = 0) { this.width = width; this.height = height; }
    getContext() {
        const canvas = this, blank = (width, height) => ({ width, height, data: new Uint8ClampedArray(4 * width * height) });
        return {
            createImageData: blank, getImageData: () => canvas.image || blank(canvas.width, canvas.height), putImageData: image => { canvas.image = image; }
        };
    }
}
const context = vm.createContext({ document: { createElement: () => new Canvas() }, AppState: {}, console });
evaluate(context, 'results/polar-transform.js', 'plots/axes.js');
vm.runInContext(declarations('calculateMagneticField', 'interpolateMuHarmonic', 'lineProfile', 'cellsBetween', 'transformPolarImageToCartesian'), context);
const { transformPolarToCartesian, transformPolarImageToCartesian, gridAxes, axisRange, calculateMagneticField, lineProfile } = context;

const plain = value => JSON.parse(JSON.stringify(value)), near = (got, want, tolerance, what) => assert.ok(Math.abs(got - want) <= tolerance, `${what}: ${got} instead of ${want}`);
// 46 radii from 5 to 50 mm, `cells` angles over 2π/parts
const model = (r_orientation, parts, cells, side) => ({
    coordinate_system: 'polar', polar: { r_start: 0.005, r_end: 0.05, theta_range: 2 * Math.PI / parts, r_orientation }, dr: 0.001, dtheta: 2 * Math.PI / parts / cells,
    boundary_conditions: side ? { theta_min: { type: 'periodic', value: side }, theta_max: { type: 'periodic', value: side } } : {}
});
const grid = (conditions, cells, value) => conditions.polar.r_orientation === 'vertical'
    ? Array.from({ length: 46 }, (_, i) => Array.from({ length: cells }, (_, j) => value(i, j)))
    : Array.from({ length: cells }, (_, j) => Array.from({ length: 46 }, (_, i) => value(i, j)));
const centre = points => [0, 1].map(k => points.reduce((sum, p) => sum + p[k], 0) / points.length);

test('a map and a picture show the same cell at its r and θ', () => {
    for (const orientation of ['horizontal', 'vertical']) for (const [parts, cells, at] of [[1, 360, 40], [6, 60, 15]]) {
        const conditions = model(orientation, parts, cells, 1), marked = grid(conditions, cells, (i, j) => Math.abs(i - 25) < 2 && Math.abs(j - at) < 2 ? 1 : 0);
        const want = [30 * Math.cos(at * Math.PI / 180), 30 * Math.sin(at * Math.PI / 180)], what = `${orientation}, ${parts}`;
        const map = transformPolarToCartesian(marked, conditions), points = [];
        map.z.forEach((row, j) => row.forEach((z, i) => z > .5 && points.push([map.x[i], map.y[j]])));
        centre(points).forEach((got, k) => near(got, want[k], .2, `map ${what}`));

        // the picture counts its rows from the top
        const rows = marked.length, cols = marked[0].length, source = new Canvas(cols, rows), pixels = new Uint8ClampedArray(4 * rows * cols).fill(255);
        marked.forEach((row, j) => row.forEach((z, i) => { if (z) pixels[4 * ((rows - 1 - j) * cols + i) + 1] = 0; }));
        source.image = { data: pixels };
        const { width, image: { data } } = transformPolarImageToCartesian(source, conditions), red = [];
        for (let k = 0; k < width * width; k++) if (data[4 * k + 3] && !data[4 * k + 1]) red.push([(k % width + .5) / width * 100 - 50, 50 - (Math.floor(k / width) + .5) / width * 100]);
        centre(red).forEach((got, k) => near(got, want[k], .2, `picture ${what}`));
        assert.equal(data[3], 0, 'transparent outside the model');
    }
});

test('the full machine of an anti-periodic sector: signs in turn, no jump at its sides', () => {
    // two poles: half a machine
    const conditions = model('horizontal', 2, 90, -1), potential = grid(conditions, 90, (i, j) => Math.cos(j * Math.PI / 90));
    const full = transformPolarToCartesian(potential, conditions, { repeats: 2, signed: true });
    full.z.forEach((row, j) => row.forEach((z, i) => { if (z !== null) near(z, full.x[i] / Math.hypot(full.x[i], full.y[j]), 1e-3, `${full.x[i]}, ${full.y[j]}`); }));
    // a magnitude keeps its sign, also between the last cell and the side
    const magnitude = transformPolarToCartesian(grid(conditions, 90, () => 2), conditions, { repeats: 2 });
    assert.deepEqual([...new Set(magnitude.z.flat())].filter(z => z !== null), [2]);
    // one sector without its copies
    const half = transformPolarToCartesian(potential, conditions, { signed: true });
    assert.ok(half.z.every((row, j) => half.y[j] > -1e-9 || row.every(z => z === null)));
});

test('the axes follow r_orientation', () => {
    const horizontal = gridAxes(model('horizontal', 1, 360), 360, 46), vertical = gridAxes(model('vertical', 1, 360), 46, 360);
    assert.deepEqual([horizontal.x.title, horizontal.y.title, vertical.x.title, vertical.y.title], ['r - r_start [mm]', 'θ [rad]', 'θ [rad]', 'r - r_start [mm]']);
    near(vertical.y.end, 45, 1e-9, 'r'); near(vertical.x.end, 359 * Math.PI / 180, 1e-9, 'θ');
    assert.deepEqual(plain(axisRange(gridAxes({ coordinate_system: 'cartesian', dx: 0.002, dy: 0.001 }, 10, 5).x)), [-1, 9]);
    assert.equal(gridAxes(null, 10, 5).y.title, 'Y [pixels]');
});

test('the line profile of a polar result: Br, Bθ and the length of the arc', () => {
    // a uniform field of 1 T along x: Az = y
    for (const orientation of ['horizontal', 'vertical']) {
        const conditions = model(orientation, 1, 360, 1), az = grid(conditions, 360, (i, j) => (0.005 + i * 0.001) * Math.sin(j * Math.PI / 180));
        const mu = az.map(row => row.map(() => 4e-7 * Math.PI)), axes = gridAxes(conditions, az.length, az[0].length), B = calculateMagneticField(az, mu, .001, .001, null, conditions);
        const point = (r, degrees) => orientation === 'vertical' ? { x: degrees * Math.PI / 180, y: r - 5 } : { x: r - 5, y: degrees * Math.PI / 180 };
        const arc = lineProfile(conditions, axes, point(30, 10), point(30, 100), { az, mu, ...B });
        assert.equal(arc.bn.length, 91);
        arc.bn.forEach((value, k) => near(value, Math.cos((10 + k) * Math.PI / 180), 1e-3, `Br ${orientation} ${k}`));
        arc.bt.forEach((value, k) => near(value, -Math.sin((10 + k) * Math.PI / 180), 1e-3, `Bθ ${orientation} ${k}`));
        near(arc.distance.at(-1), 30 * Math.PI / 2, 1e-6, 'arc'); near(arc.hn[0], arc.bn[0] / (4e-7 * Math.PI), 1, 'Hr');
        near(lineProfile(conditions, axes, point(10, 50), point(40, 50), { az, mu, ...B }).distance.at(-1), 30, 1e-9, 'radius');
    }
    // Cartesian: across the line to its left, and along it
    const conditions = { coordinate_system: 'cartesian', dx: .001, dy: .001 }, az = Array.from({ length: 20 }, (_, j) => Array(20).fill(j * .001));
    const mu = az.map(row => row.map(() => 1)), B = calculateMagneticField(az, mu, .001, .001, null, conditions);
    const line = lineProfile(conditions, gridAxes(conditions, 20, 20), { x: 5, y: 2 }, { x: 5, y: 12 }, { az, mu, ...B });
    near(line.bn[3], -1, 1e-9, 'Bn'); near(line.bt[3], 0, 1e-9, 'Bt'); near(line.distance.at(-1), 10, 1e-9, 'distance');
});

test('a zoom and picked points hold only for the axes they were made on', () => {
    const state = vm.createContext({ AppState: { plotZoomStates: {} } });
    evaluate(state, 'results/probe-state.js');
    vm.runInContext(declarations('axisTitle', 'saveZoomState', 'restoreZoomState'), state);
    const layout = (x, y) => ({ xaxis: { title: x, range: [0, 9] }, yaxis: { title: y, range: [0, 9] } });
    state.saveZoomState('a', { xaxis: { title: { text: 'r' }, range: [1, 2] }, yaxis: { title: { text: 'θ' }, range: [3, 4] } });
    assert.deepEqual(plain(state.restoreZoomState('a', layout('r', 'θ')).xaxis.range), [1, 2]);
    assert.deepEqual(plain(state.restoreZoomState('a', layout('X', 'Y')).xaxis.range), [0, 9]);

    const picked = { startPoint: null }, axes = cols => gridAxes(null, 5, cols);
    state.keepForAxes(picked, axes(10));
    Object.assign(picked, { startPoint: { x: 1, y: 2 }, selectingStart: false, zoomRange: {} });
    state.keepForAxes(picked, axes(10)); assert.equal(picked.startPoint.x, 1);
    state.keepForAxes(picked, axes(20)); assert.deepEqual([picked.startPoint, picked.selectingStart, picked.zoomRange], [null, true, null]);
});

test('the picture of a fine grid stays within the size of a canvas', () => {
    const { width, height } = transformPolarImageToCartesian(new Canvas(4, 9000), model('horizontal', 1, 9000, 1));
    assert.deepEqual([width, height], [4096, 4096]);
});
