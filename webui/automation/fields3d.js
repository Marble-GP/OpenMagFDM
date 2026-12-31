'use strict';
// Pictures and values of a 3D result's field files: a plane through the model as a PNG with its numbers, and the fields
// at points (a circle in the air gap, say). The fields are constant in each element, as the solver writes them.
const { Jimp } = require('jimp');
const { fail, locked } = require('./workspace');
const { Vtu, cutCells, cutPolygon, locatePoints } = require('./vtu');
const { drawText, textWidth } = require('./pixel-font');
const AXES = { x: { axis: 0, u: 1, v: 2, names: ['y', 'z'] }, y: { axis: 1, u: 0, v: 2, names: ['x', 'z'] }, z: { axis: 2, u: 0, v: 1, names: ['x', 'y'] } };
const FIELDS = {
    B: { unit: 'T', vector: true }, H: { unit: 'A/m', vector: true }, A: { unit: 'Wb/m', vector: true }, J: { unit: 'A/m^2', vector: true }, M: { unit: 'A/m', vector: true },
    mu_r: { unit: '', logarithmic: true }, energy_density: { unit: 'J/m^3' }, material: { unit: '' }, loss_density: { unit: 'W/m^3' }
};
const COMPONENTS = ['magnitude', 'x', 'y', 'z', 'r', 't'];
// one hue from light to dark; signed values: two hues about a neutral grey
const SEQUENTIAL = ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'];
const DIVERGING = ['#0e3d7e', '#257de0', '#84b9f3', '#efefef', '#f4a3a3', '#ec4647', '#8a1f22'];
const PARTS = ['#257de0', '#e0812a', '#2fa58c', '#c9a21a', '#8a63d2', '#c94f8c', '#6b8e23', '#7d7d7d']; // materials without an rgb
const INK = [51, 51, 51], AIR = [245, 245, 245], MAX_HEIGHT = 1200;
const rgb = hex => [1, 3, 5].map(at => parseInt(hex.slice(at, at + 2), 16));
function ramp(colours) {
    const stops = colours.map(rgb);
    return s => {
        const at = Math.min(1, Math.max(0, s)) * (stops.length - 1), k = Math.min(stops.length - 2, Math.floor(at));
        return stops[k].map((c, i) => Math.round(c + (at - k) * (stops[k + 1][i] - c)));
    };
}
const short = value => value === 0 ? '0' : Math.abs(value) >= 1e5 || Math.abs(value) < 1e-3 ? value.toExponential(2) : String(Number(value.toPrecision(4)));
const rounded = value => Number.isFinite(value) ? Number(value.toPrecision(6)) : null;
const nameOf = (materials, number) => number < 0 ? 'air' : materials?.[number] ?? `material ${number}`;
const isAir = (materials, number) => nameOf(materials, number) === 'air';
// The value drawn for an element from its field and its place (x, y) about the z axis.
function componentOf(field, name) {
    if (!FIELDS[field].vector) return { label: field, value: data => data[0] };
    if (name === 'magnitude') return { label: `|${field}|`, value: data => Math.hypot(data[0], data[1], data[2]) };
    const at = 'xyz'.indexOf(name);
    if (at >= 0) return { label: field + name, signed: true, value: data => data[at] };
    return { label: field + name, signed: true, value: (data, x, y) => polar(data, x, y)[name === 'r' ? 0 : 1] };
}
function polar([a, b], x, y) {
    const r = Math.hypot(x, y) || 1;
    return [(a * x + b * y) / r, (b * x - a * y) / r];
}
async function withFile(filename, names, use) {
    // one at a time: a large file's nodes and blocks take some hundred MB
    return locked('fem3d-fields', async () => {
        const vtu = await Vtu.open(filename);
        try {
            for (const name of names) if (!vtu.arrays.has(name))
                fail('NOT_FOUND', `This file has no ${name}; it holds ${[...vtu.arrays.keys()].filter(key => FIELDS[key]).join(', ')} (export.fields of the YAML chooses the arrays)`, 404);
            return await use(vtu);
        } finally { await vtu.close(); }
    });
}

// The numbers of the elements seen at the picture's pixels (-1: none), from their polygons in the plane.
function rasterise(polygons, [u0, u1, v0, v1], W, H) {
    const seen = new Int32Array(W * H).fill(-1), du = (u1 - u0) / W, dv = (v1 - v0) / H;
    polygons.forEach(({ points }, k) => {
        let low = Infinity, high = -Infinity;
        for (const p of points) { low = Math.min(low, p[1]); high = Math.max(high, p[1]); }
        const last = Math.min(H - 1, Math.floor((v1 - low) / dv - .5));
        for (let j = Math.max(0, Math.ceil((v1 - high) / dv - .5)); j <= last; ++j) {
            const y = v1 - (j + .5) * dv;
            let left = Infinity, right = -Infinity;
            for (let e = 0; e < points.length; ++e) {
                const p = points[e], q = points[(e + 1) % points.length];
                if ((p[1] <= y) === (q[1] <= y)) continue;
                const x = p[0] + (y - p[1]) / (q[1] - p[1]) * (q[0] - p[0]);
                left = Math.min(left, x); right = Math.max(right, x);
            }
            const end = Math.min(W - 1, Math.floor((right - u0) / du - .5));
            for (let i = Math.max(0, Math.ceil((left - u0) / du - .5)); i <= end; ++i) seen[j * W + i] = k;
        }
    });
    return seen;
}
function extent(polygons, counts) {
    const b = [Infinity, -Infinity, Infinity, -Infinity];
    polygons.forEach(({ points }, k) => {
        if (counts(k)) for (const [p, q] of points) { b[0] = Math.min(b[0], p); b[1] = Math.max(b[1], p); b[2] = Math.min(b[2], q); b[3] = Math.max(b[3], q); }
    });
    return b[1] > b[0] && b[3] > b[2] ? b : null;
}
// The colour scale of the values seen: {colour(value), at(s) the value at s in 0..1, low, high, logarithmic}.
function colourScale(values, { signed, logarithmic, range }) {
    // a few elements at corners would set the scale alone: it ends at the 0.5 % and 99.5 % points
    const sorted = Float64Array.from(values).sort(), quantile = q => sorted[Math.min(sorted.length - 1, Math.floor(q * sorted.length))];
    const a = quantile(.005), b = quantile(.995), log = Boolean(logarithmic) && !range && sorted[0] > 0;
    let [low, high] = range || (signed ? [-1, 1].map(side => side * Math.max(Math.abs(a), Math.abs(b))) : [log ? a : Math.min(0, a), b]);
    if (!(high > low)) [low, high] = signed ? [-1, 1] : [low, low + (Math.abs(low) * 1e-3 || 1)]; // signed: zero everywhere, the middle colour
    const colours = ramp(signed ? DIVERGING : SEQUENTIAL);
    const place = value => log ? Math.log(value / low) / Math.log(high / low) : (value - low) / (high - low);
    return { low, high, logarithmic: log, min: sorted[0], max: sorted[sorted.length - 1], ramp: colours, colour: value => colours(place(value)), at: s => log ? low * (high / low) ** s : low + s * (high - low) };
}

// options: field, component, axis ('x' | 'y' | 'z'), position [m] or null (the middle of the mesh), bounds [u0, u1, v0,
// v1] [m] or null (the parts and a margin), width [pixels], range [low, high] or null, materials (their names by number),
// colours (name -> [r, g, b]). The mesh of a section alone (triangles with a region) is drawn as it is, with regions:
// region -> the number of its material.
async function sliceField(filename, { field, component, axis: name, position, bounds, width, range, materials, colours, regions, title = '' }) {
    const { axis, u, v, names } = AXES[name], unit = FIELDS[field].unit, part = componentOf(field, component), solid = field === 'material';
    return withFile(filename, [regions ? 'region' : field], async vtu => {
        if (regions && name !== 'z') fail('INVALID_INPUT', 'This result holds the mesh of the section alone: only axis z');
        const x = await vtu.nodes(); let low = Infinity, high = -Infinity;
        for (let i = axis; i < x.length; i += 3) { if (x[i] < low) low = x[i]; if (x[i] > high) high = x[i]; }
        position = regions ? 0 : position ?? (low + high) / 2;
        const cut = await cutCells(vtu, axis, position), count = cut.cells.length;
        if (!count) fail('INVALID_INPUT', `The plane ${name} = ${position} m misses the mesh (${name} from ${short(low)} to ${short(high)} m)`);
        const material = regions ? (await vtu.pick('region', cut.cells)).map(region => regions(region))
            : vtu.arrays.has('material') ? await vtu.pick('material', cut.cells) : new Float64Array(count).fill(-1);
        const polygons = [], value = new Float64Array(count);
        for (let k = 0; k < count; ++k) polygons.push(cutPolygon(vtu, cut, k, axis, position, u, v));
        if (!solid) {
            const data = await vtu.pick(field, cut.cells), size = data.length / count, x = [0, 0, 0];
            for (let k = 0; k < count; ++k) {
                x[axis] = position; [x[u], x[v]] = polygons[k].centre;
                value[k] = part.value(data.subarray(k * size, (k + 1) * size), x[0], x[1]);
            }
        }
        let [u0, u1, v0, v1] = bounds || extent(polygons, k => !isAir(materials, material[k])) || extent(polygons, () => true);
        if (!(u1 > u0) || !(v1 > v0)) fail('INVALID_INPUT', 'bounds: [low, high, low, high] of the picture\'s two axes');
        if (!bounds) { const margin = .03 * Math.max(u1 - u0, v1 - v0); u0 -= margin; u1 += margin; v0 -= margin; v1 += margin; }
        const pixel = Math.max((u1 - u0) / width, (v1 - v0) / MAX_HEIGHT), W = Math.max(16, Math.round((u1 - u0) / pixel)), H = Math.max(16, Math.round((v1 - v0) / pixel));
        const seen = rasterise(polygons, [u0, u1, v0, v1], W, H), area = (u1 - u0) / W * (v1 - v0) / H;
        const groups = new Map(), values = [];
        let peak = -1;
        for (const k of seen) {
            if (k < 0) continue;
            values.push(value[k]);
            if (peak < 0 || Math.abs(value[k]) > Math.abs(value[peak])) peak = k;
            if (!groups.has(material[k])) groups.set(material[k], { pixels: 0, sum: 0, min: Infinity, max: -Infinity });
            const g = groups.get(material[k]);
            ++g.pixels; g.sum += value[k]; g.min = Math.min(g.min, value[k]); g.max = Math.max(g.max, value[k]);
        }
        if (!values.length) fail('INVALID_INPUT', 'bounds: the model is not there');
        const numbers = [...groups.keys()].sort((a, b) => a - b), scale = solid ? null : colourScale(values, { ...FIELDS[field], signed: part.signed, range });
        const partColour = new Map(numbers.map((number, index) => [number, colours?.[nameOf(materials, number)] || (isAir(materials, number) ? AIR : rgb(PARTS[index % PARTS.length]))]));
        const legend = solid ? numbers.map(number => ({ name: nameOf(materials, number), colour: partColour.get(number) })) : null;
        const png = await draw({ W, H, seen, material, scale, legend, paint: k => solid ? partColour.get(material[k]) : scale.colour(value[k]),
            title: `${part.label}${unit ? ` [${unit}]` : ''}, ${title}${regions ? 'section' : `${name} = ${short(position * 1e3)} mm`}`,
            caption: `${names[0]} ${short(u0 * 1e3)} .. ${short(u1 * 1e3)}, ${names[1]} ${short(v0 * 1e3)} .. ${short(v1 * 1e3)} mm` });
        return { png, info: {
            field, ...(FIELDS[field].vector ? { component } : {}), unit, plane: { axis: name, ...(regions ? { section: true } : { position_m: rounded(position), mesh_from_m: rounded(low), mesh_to_m: rounded(high) }) }, axes: names, bounds_m: [u0, u1, v0, v1].map(rounded),
            ...(solid ? {} : { min: rounded(scale.min), max: rounded(scale.max), colour_range: [rounded(scale.low), rounded(scale.high)], colour_scale: scale.logarithmic ? 'logarithmic' : 'linear',
                peak: { value: rounded(value[peak]), [names[0]]: rounded(polygons[peak].centre[0]), [names[1]]: rounded(polygons[peak].centre[1]), material: nameOf(materials, material[peak]) } }),
            materials: numbers.map(number => { const g = groups.get(number); return { material: nameOf(materials, number), area_m2: rounded(g.pixels * area),
                ...(solid ? { rgb: partColour.get(number) } : { min: rounded(g.min), mean: rounded(g.sum / g.pixels), max: rounded(g.max) }) }; })
        } };
    });
}
// The picture: the title above, the axes' extents below, the colour bar or the materials' names on the right; a line where
// the material changes.
async function draw({ W, H, seen, material, paint, scale, legend, title, caption }) {
    const left = 10, top = 32, bottom = 30, bar = scale ? 152 : 44 + Math.min(300, Math.max(...legend.map(entry => textWidth(entry.name, 2))));
    const width = Math.max(left + W + bar, textWidth(title, 2) + 2 * left, textWidth(caption, 2) + 2 * left), height = top + H + bottom, data = Buffer.alloc(width * height * 4, 255);
    const put = (x, y, [r, g, b]) => { if (x >= 0 && y >= 0 && x < width && y < height) { const at = 4 * (y * width + x); data[at] = r; data[at + 1] = g; data[at + 2] = b; } };
    const text = (content, x, y) => drawText(content, x, y, 2, (px, py) => put(px, py, INK));
    text(title, left, 8);
    text(caption, left, top + H + 9);
    const differs = (k, other) => other >= 0 && material[other] !== material[k];
    for (let j = 0; j < H; ++j) for (let i = 0; i < W; ++i) {
        const at = j * W + i, k = seen[at];
        if (k < 0) continue;
        put(left + i, top + j, (i + 1 < W && differs(k, seen[at + 1])) || (j + 1 < H && differs(k, seen[at + W])) ? INK : paint(k));
    }
    if (scale) {
        const x = left + W + 14, length = Math.max(16, Math.min(H - 16, 400));
        for (let j = 0; j < length; ++j) for (let i = 0; i < 16; ++i) put(x + i, top + 8 + j, scale.ramp(1 - j / (length - 1)));
        for (let tick = 0; tick <= 4; ++tick) {
            if (length < 100 && tick % 4) continue;
            const y = top + 8 + Math.round(tick / 4 * (length - 1));
            for (let i = 16; i < 21; ++i) put(x + i, y, INK);
            text(short(scale.at(1 - tick / 4)), x + 26, y - 7);
        }
    } else legend.slice(0, Math.max(1, Math.floor(H / 20))).forEach(({ name, colour }, row) => {
        const x = left + W + 14, y = top + 20 * row;
        for (let j = 0; j < 14; ++j) for (let i = 0; i < 14; ++i) put(x + i, y + j, i % 13 && j % 13 ? colour : INK);
        text(name, x + 20, y);
    });
    return new Jimp({ width, height, data }).getBuffer('image/png');
}

// The fields at points [[x, y, z], ...] [m]: {columns, units, rows, outside}, the vectors also with their radial and
// tangential parts about the z axis. A point outside the mesh has nulls.
async function sampleFields(filename, { fields, points, materials }) {
    return withFile(filename, fields, async vtu => {
        const found = await locatePoints(vtu, points);
        const order = [...points.keys()].filter(i => found[i] >= 0).sort((a, b) => found[a] - found[b]), cells = order.map(i => found[i]);
        const columns = ['x', 'y', 'z'], rows = points.map(p => p.map(rounded));
        const add = async (name, labels, entries) => {
            columns.push(...labels);
            for (const row of rows) row.push(...labels.map(() => null));
            if (!cells.length || !vtu.arrays.has(name)) return;
            const data = await vtu.pick(name, cells), size = data.length / cells.length;
            order.forEach((i, k) => entries(data.subarray(k * size, (k + 1) * size), points[i]).forEach((value, c) => { rows[i][columns.length - labels.length + c] = value; }));
        };
        await add('material', ['material'], ([number]) => [nameOf(materials, number)]);
        for (const name of fields) {
            if (FIELDS[name].vector) await add(name, ['x', 'y', 'z', 'r', 't'].map(c => name + c), (data, [x, y]) => [...data, ...polar(data, x, y)].map(rounded));
            else if (name !== 'material') await add(name, [name], ([value]) => [rounded(value)]);
        }
        return { columns, units: Object.fromEntries(fields.map(name => [name, FIELDS[name].unit])), rows, outside: points.length - order.length };
    });
}
module.exports = { FIELDS, COMPONENTS, sliceField, sampleFields };
