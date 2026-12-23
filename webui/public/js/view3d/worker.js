// The worker of the 3D view: holds the mesh, answers with what the renderer draws and the page tells about it.
import { bounds, centre, cut, keptSide, neighbours, outline, outlines, pick, quality, readMesh, scalar, statistics, surface, triangles, usualRange, worseWhen } from './mesh.js';
import { readStl } from './stl.js';
import { lookup } from './colours.js';

let mesh = null, header = null, beyond = null, sides = null, metrics = null, fields = new Map();
let drawn = {}; // {key, visible, faces, cells} of the surface, {sectionKey, section} of the cut
let values = null; // what the elements are coloured by, if it is a number

let current = null; // the request being answered: {id, signal}
// Tells the page how far the request is: phase 'wait' (for the server), 'receive' (done, total in bytes) or 'prepare'.
const report = (phase, done, total) => self.postMessage({ id: current.id, progress: { phase, done, total } });
// Lets a message in that stops this request.
async function pause() { await new Promise(resolve => setTimeout(resolve)); current.signal.throwIfAborted(); }

async function download(url) {
    report('wait');
    const response = await fetch(url, { signal: current.signal });
    if (!response.ok) throw Error((await response.json().catch(() => ({}))).error || `HTTP ${response.status}`);
    // the length of a compressed answer is not that of its content
    const total = response.headers.has('Content-Encoding') ? 0 : Number(response.headers.get('Content-Length')) || 0;
    const whole = total ? new Uint8Array(total) : null, chunks = [], reader = response.body.getReader();
    let done = 0, told = 0;
    for (let next; !(next = await reader.read()).done;) {
        if (whole) whole.set(next.value, done); else chunks.push(next.value);
        done += next.value.length;
        if (performance.now() - told > 100) { told = performance.now(); report('receive', done, total); }
    }
    if (whole && done !== total) throw Error('The answer of the server broke off');
    return whole ? whole.buffer : new Blob(chunks).arrayBuffer();
}
// picture: triangles that only draw a surface: without the sides between them
async function load({ url, format, scale, most, picture }) {
    mesh = beyond = sides = metrics = values = null; fields = new Map(); drawn = {}; // the old mesh goes before the new one comes
    const buffer = await download(url);
    report('prepare'); await pause();
    const read = format === 'stl' ? readStl(buffer, scale, most) : readMesh(buffer);
    await pause();
    beyond = read.mesh.corners === 3 ? null : neighbours(read.mesh);
    sides = picture && read.mesh.corners === 3 ? outlines(read.mesh) : null;
    await pause();
    metrics = quality(read.mesh);
    ({ mesh, header } = read);
    const counts = new Map();
    for (const group of mesh.group) counts.set(group, (counts.get(group) || 0) + 1);
    return {
        cells: mesh.cells, nodes: mesh.points.length / 3, corners: mesh.corners, arrays: header.arrays, volumes: mesh.corners !== 3,
        groups: header.groups.filter(group => counts.has(group.id)).map(group => ({ ...group, elements: counts.get(group.id) })),
    };
}
const inGroups = groups => { const wanted = new Set(groups), out = new Uint8Array(mesh.cells); for (let c = 0; c < mesh.cells; ++c) out[c] = wanted.has(mesh.group[c]) ? 1 : 0; return out; };
function poor({ metric, limit }) {
    const value = metrics[metric], sign = worseWhen[metric] === 'low' ? 1 : -1;
    return c => sign * value[c] < sign * limit;
}
async function field(url, name) {
    if (!fields.has(name)) {
        const { components } = header.arrays.find(array => array.name === name), data = new Float32Array(await download(url));
        if (data.length !== components * mesh.cells) throw Error(`The field ${name} arrived incomplete`);
        fields.set(name, { data, components });
    }
    return fields.get(name);
}
// The colours of the triangles, 4 bytes per corner.
function paint(cells, colourOf) {
    const out = new Uint32Array(3 * cells.length);
    for (let t = 0; t < cells.length; ++t) out.fill(colourOf(cells[t]), 3 * t, 3 * t + 3);
    return new Uint8Array(out.buffer);
}
const packed = ([r, g, b]) => (255 << 24 | b << 16 | g << 8 | r) >>> 0;

// groups: the visible ones; plane: null or {normal, offset, whole: draw whole elements}; filter: null or {metric, limit}:
// only the elements worse than that; colour: {kind: 'group', palette: [[id, rgb]]} or {kind: 'metric' | 'field', name,
// component, url, range: null or [low, high], scale}
async function show({ groups, plane, filter, colour, fresh }) {
    if (fresh) drawn = {}; // the page lost the picture
    const answer = { transfer: [] };
    if (colour.kind === 'field') {
        const { data, components } = await field(colour.url, colour.name);
        const key = `${colour.name}:${colour.component}`;
        if (values?.key !== key) values = { key, data: scalar(mesh, data, components, colour.component) };
    } else values = colour.kind === 'metric' ? { key: colour.name, data: metrics[colour.name] } : null;

    const chosenKey = JSON.stringify([groups, filter]), key = JSON.stringify([chosenKey, plane?.whole ? plane : null]);
    if (drawn.chosenKey !== chosenKey) {
        const chosen = inGroups(groups);
        if (filter) { const bad = poor(filter); for (let c = 0; c < mesh.cells; ++c) if (chosen[c] && !bad(c)) chosen[c] = 0; }
        drawn = { chosenKey, chosen, elements: chosen.reduce((sum, x) => sum + x, 0) };
    }
    if (drawn.key !== key) {
        let visible = drawn.chosen;
        if (plane?.whole) { visible = keptSide(mesh, plane.normal, plane.offset); for (let c = 0; c < mesh.cells; ++c) visible[c] &= drawn.chosen[c]; }
        const faces = surface(mesh, beyond, visible), { positions, sides: drawnSides, cells } = triangles(mesh, faces, sides);
        Object.assign(drawn, { key, faces, cells });
        answer.surface = { positions, sides: drawnSides };
        answer.transfer.push(positions.buffer, drawnSides.buffer);
    }
    const sectionKey = JSON.stringify([chosenKey, plane && !plane.whole ? plane : null]);
    if (drawn.sectionKey !== sectionKey) {
        const section = plane && !plane.whole ? cut(mesh, drawn.chosen, plane.normal, plane.offset) : null;
        Object.assign(drawn, { sectionKey, section, plane: section && plane });
        answer.section = section ? { positions: section.positions.slice(), sides: section.sides } : { positions: new Float32Array(0), sides: new Uint8Array(0) };
        answer.transfer.push(answer.section.positions.buffer, answer.section.sides.buffer);
    }
    let colourOf;
    if (colour.kind === 'group') {
        const palette = new Map(colour.palette.map(([id, rgb]) => [id, packed(rgb)]));
        colourOf = c => palette.get(mesh.group[c]) ?? 0xff999999;
    } else {
        let [low, high] = answer.range = colour.range || (colour.kind === 'metric' && colour.name === 'shape' ? [0, 1] : usualRange(values.data, drawn.chosen));
        // grey, the middle of the signed colours, means zero
        if (colour.signed && !colour.range) { const most = Math.max(Math.abs(low), Math.abs(high)); answer.range = [low, high] = [-most, most]; }
        const table = lookup(colour.scale).map(packed);
        colourOf = c => table[Math.max(0, Math.min(255, Math.floor((values.data[c] - low) / (high - low) * 256)))] ?? 0xff999999;
    }
    answer.elements = drawn.elements;
    answer.surfaceColours = paint(drawn.cells, colourOf);
    answer.sectionColours = paint(drawn.section?.cells || [], colourOf);
    answer.transfer.push(answer.surfaceColours.buffer, answer.sectionColours.buffer);
    return answer;
}
const operations = {
    load, show,
    bounds: ({ groups }) => bounds(mesh, inGroups(groups)) || bounds(mesh, new Uint8Array(mesh.cells).fill(1)),
    statistics: ({ groups, metric }) => statistics(mesh, metrics, metric, inGroups(groups)),
    element: ({ cell }) => ({ cell, centre: centre(mesh, cell), group: mesh.group[cell], shape: metrics.shape[cell], aspect: metrics.aspect[cell], size: metrics.size[cell], value: values ? values.data[cell] : null, outline: outline(mesh, cell) }),
    pick({ origin, direction }) {
        const hit = drawn.faces && pick(mesh, drawn.faces, drawn.section, origin, direction, drawn.plane);
        return hit && { ...operations.element({ cell: hit.cell }), point: hit.point };
    },
};

// One request after another, in the order they came. {stop: true} drops those that came before it: the page expects no answer.
let queue = Promise.resolve(), stopper = new AbortController();
self.onmessage = ({ data: { id, operation, input, stop } }) => {
    if (stop) { stopper.abort(); stopper = new AbortController(); return; }
    const { signal } = stopper;
    queue = queue.then(async () => {
        if (signal.aborted) return;
        current = { id, signal };
        try {
            if (!mesh && operation !== 'load') throw Error('No mesh is loaded');
            const result = await operations[operation](input), transfer = result?.transfer || [];
            if (result?.transfer) delete result.transfer;
            self.postMessage({ id, result }, { transfer });
        } catch (error) { self.postMessage({ id, error: error instanceof RangeError ? 'This mesh needs more memory than the browser gives' : error.message }); }
    });
};
