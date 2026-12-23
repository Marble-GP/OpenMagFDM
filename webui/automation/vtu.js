'use strict';
// Reads the 3D solver's field files (.vtu: an unstructured grid, raw appended little-endian data, one cell type) in
// pieces: the nodes in memory, everything per cell in blocks, so a file may be larger than the memory it is given.
const fs = require('node:fs/promises');
const { fail } = require('./workspace');
const HEADER_BYTES = 65536, MAX_POINTS = 16 * 1024 * 1024, BLOCK = 262144;
const BYTES = { Float64: 8, Int64: 8, Int32: 4, UInt8: 1 };
// edges of the cells, by their number of corners: triangle (a section alone), tetrahedron, wedge
const EDGES = {
    3: [[0, 1], [1, 2], [2, 0]],
    4: [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]],
    6: [[0, 1], [1, 2], [2, 0], [3, 4], [4, 5], [5, 3], [0, 3], [1, 4], [2, 5]]
};
const attribute = (tag, name) => new RegExp(`\\b${name}="([^"]*)"`).exec(tag)?.[1];

class Vtu {
    // maxPoints: for callers that hold all nodes
    static async open(filename, { maxPoints = MAX_POINTS } = {}) {
        const handle = await fs.open(filename, 'r');
        try {
            const { size } = await handle.stat();
            const buffer = Buffer.alloc(Math.min(size, HEADER_BYTES));
            await handle.read(buffer, 0, buffer.length, 0);
            const text = buffer.toString('latin1'), appended = text.indexOf('<AppendedData encoding="raw">');
            const start = appended < 0 ? -1 : text.indexOf('_', appended + 29);
            const piece = /<Piece [^>]*>/.exec(text)?.[0];
            if (start < 0 || !piece || !/header_type="UInt64"/.test(text) || !/byte_order="LittleEndian"/.test(text)) fail('INVALID_FIELD', 'Not a complete field file of the 3D solver');
            const vtu = new Vtu();
            Object.assign(vtu, { handle, start: start + 1, points: Number(attribute(piece, 'NumberOfPoints')), cells: Number(attribute(piece, 'NumberOfCells')), arrays: new Map() });
            for (const tag of text.slice(0, appended).match(/<DataArray [^>]*>/g) || []) {
                const type = attribute(tag, 'type');
                if (BYTES[type]) vtu.arrays.set(attribute(tag, 'Name'), { type, components: Number(attribute(tag, 'NumberOfComponents') || 1), offset: Number(attribute(tag, 'offset')) });
            }
            if (!(vtu.cells > 0) || !(vtu.points > 0) || !vtu.arrays.has('Points') || !vtu.arrays.has('connectivity')) fail('INVALID_FIELD', 'The field file holds no mesh');
            if (vtu.points > maxPoints) fail('LIMIT_EXCEEDED', 'The mesh is too large to be read here; open the .vtu file in ParaView');
            vtu.corners = (await vtu.byteLength('connectivity')) / 8 / vtu.cells;
            if (!EDGES[vtu.corners]) fail('INVALID_FIELD', 'Expected a mesh of tetrahedra, prisms or section triangles');
            return vtu;
        } catch (e) { await handle.close(); throw e; }
    }
    close() { return this.handle.close(); }
    async bytes(position, length) {
        const data = new Uint8Array(length);
        for (let done = 0; done < length;) {
            const { bytesRead } = await this.handle.read(data, done, Math.min(length - done, 1 << 28), position + done);
            if (!bytesRead) fail('NOT_READY', 'The field file is not complete yet', 409);
            done += bytesRead;
        }
        return data.buffer;
    }
    async byteLength(name) {
        const { offset } = this.arrays.get(name);
        return Number(new DataView(await this.bytes(this.start + offset, 8)).getBigUint64(0, true));
    }
    // Items first .. first + count - 1 of an array (an item: its components, or `width` values) as numbers.
    async items(name, first, count, width = this.arrays.get(name).components) {
        const { type, offset } = this.arrays.get(name), each = width * BYTES[type];
        const buffer = await this.bytes(this.start + offset + 8 + first * each, count * each);
        if (type === 'Float64') return new Float64Array(buffer);
        if (type === 'Int32') return new Int32Array(buffer);
        if (type === 'UInt8') return new Uint8Array(buffer);
        const words = new Int32Array(buffer), out = new Int32Array(count * width); // Int64 below 2^31: the low words
        for (let k = 0; k < out.length; ++k) out[k] = words[2 * k];
        return out;
    }
    async nodes() { return this.coordinates ||= await this.items('Points', 0, this.points); }
    // visit(first cell, corners of the block's cells, their count) for every block of cells
    async eachBlock(visit) {
        for (let first = 0; first < this.cells; first += BLOCK) {
            const count = Math.min(BLOCK, this.cells - first);
            visit(first, await this.items('connectivity', first, count, this.corners), count);
        }
    }
    // The array's values at the given cells (ascending numbers).
    async pick(name, cells) {
        const { components } = this.arrays.get(name), out = new Float64Array(cells.length * components);
        for (let k = 0; k < cells.length;) {
            const first = cells[k];
            let end = k;
            while (end < cells.length && cells[end] < first + BLOCK) ++end;
            const block = await this.items(name, first, cells[end - 1] - first + 1);
            for (; k < end; ++k) for (let c = 0; c < components; ++c) out[k * components + c] = block[(cells[k] - first) * components + c];
        }
        return out;
    }
}

// The cells a plane (coordinate `axis` = position) cuts: {cells, corners: their nodes}. A plane on element faces counts
// as lying just above them. A section's triangles are taken as they are.
async function cutCells(vtu, axis, position) {
    const x = await vtu.nodes(), n = vtu.corners;
    const cells = [], corners = [];
    await vtu.eachBlock((first, nodes, count) => {
        for (let c = 0; c < count; ++c) {
            let below = false, above = false;
            for (let k = 0; k < n; ++k) if (x[3 * nodes[c * n + k] + axis] <= position) below = true; else above = true;
            if (n !== 3 && (!below || !above)) continue;
            cells.push(first + c);
            for (let k = 0; k < n; ++k) corners.push(nodes[c * n + k]);
        }
    });
    return { cells, corners };
}
// The cut through cell k of cutCells as a convex polygon in the plane's coordinates u, v, and its centre.
function cutPolygon(vtu, cut, k, axis, position, u, v) {
    const x = vtu.coordinates, n = vtu.corners, points = [];
    for (const [a, b] of EDGES[n]) {
        const i = 3 * cut.corners[k * n + a], j = 3 * cut.corners[k * n + b];
        if (n === 3) { points.push([x[i + u], x[i + v]]); continue; }
        const xi = x[i + axis], xj = x[j + axis];
        if ((xi <= position) === (xj <= position)) continue;
        const s = (position - xi) / (xj - xi);
        points.push([x[i + u] + s * (x[j + u] - x[i + u]), x[i + v] + s * (x[j + v] - x[i + v])]);
    }
    const cu = points.reduce((sum, p) => sum + p[0], 0) / points.length, cv = points.reduce((sum, p) => sum + p[1], 0) / points.length;
    return { points: points.sort((p, q) => Math.atan2(p[1] - cv, p[0] - cu) - Math.atan2(q[1] - cv, q[0] - cu)), centre: [cu, cv] };
}

// The tetrahedra a cell splits into (a wedge into three).
const TETRAHEDRA = { 4: [[0, 1, 2, 3]], 6: [[0, 1, 2, 5], [0, 1, 5, 4], [0, 4, 5, 3]] };
function determinant(o, q, r, s) {
    const ax = q[0] - o[0], ay = q[1] - o[1], az = q[2] - o[2], bx = r[0] - o[0], by = r[1] - o[1], bz = r[2] - o[2], cx = s[0] - o[0], cy = s[1] - o[1], cz = s[2] - o[2];
    return ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx);
}
function insideTetrahedron(a, b, c, d, p) {
    const volume = determinant(a, b, c, d), slack = -1e-9 * Math.abs(volume), sign = Math.sign(volume);
    return volume !== 0 && sign * determinant(p, b, c, d) >= slack && sign * determinant(a, p, c, d) >= slack &&
        sign * determinant(a, b, p, d) >= slack && sign * determinant(a, b, c, p) >= slack;
}
// The number of the cell that holds each point ([x, y, z]), -1 outside the mesh.
async function locatePoints(vtu, points) {
    const x = await vtu.nodes(), n = vtu.corners, found = new Int32Array(points.length).fill(-1);
    const corner = node => [x[3 * node], x[3 * node + 1], x[3 * node + 2]];
    // the points in a grid of bins over their extent
    const N = 32, low = [0, 1, 2].map(a => Math.min(...points.map(p => p[a]))), high = [0, 1, 2].map(a => Math.max(...points.map(p => p[a])));
    const bin = (a, value) => high[a] > low[a] ? Math.min(N - 1, Math.max(0, Math.floor((value - low[a]) / (high[a] - low[a]) * N))) : 0;
    const table = new Map();
    points.forEach((p, i) => {
        const key = (bin(0, p[0]) * N + bin(1, p[1])) * N + bin(2, p[2]);
        if (table.has(key)) table.get(key).push(i); else table.set(key, [i]);
    });
    await vtu.eachBlock((first, nodes, count) => {
        const lo = [0, 0, 0], hi = [0, 0, 0];
        for (let c = 0; c < count; ++c) {
            let near = true;
            for (let a = 0; a < 3 && near; ++a) {
                lo[a] = Infinity; hi[a] = -Infinity;
                for (let k = 0; k < n; ++k) {
                    const value = x[3 * nodes[c * n + k] + a];
                    if (value < lo[a]) lo[a] = value;
                    if (value > hi[a]) hi[a] = value;
                }
                near = lo[a] <= high[a] && hi[a] >= low[a];
            }
            if (!near) continue;
            let tetrahedra = null;
            for (let i = bin(0, lo[0]); i <= bin(0, hi[0]); ++i) for (let j = bin(1, lo[1]); j <= bin(1, hi[1]); ++j) for (let k = bin(2, lo[2]); k <= bin(2, hi[2]); ++k)
                for (const p of table.get((i * N + j) * N + k) || []) {
                    if (found[p] >= 0) continue;
                    tetrahedra ||= TETRAHEDRA[n].map(t => t.map(at => corner(nodes[c * n + at])));
                    if (tetrahedra.some(t => insideTetrahedron(...t, points[p]))) found[p] = first + c;
                }
        }
    });
    return found;
}
module.exports = { Vtu, cutCells, cutPolygon, locatePoints };
