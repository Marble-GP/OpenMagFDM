// The geometry of the 3D view: element faces, cuts, element quality and picking on a mesh of triangles, tetrahedra or
// prisms. Runs in the view's worker; no DOM.
// A mesh: {points: Float32Array (x, y, z), corners: 3 | 4 | 6, connectivity: Uint32Array, group: Int32Array, cells}

// The faces of an element by its corners.
const FACES = {
    3: [[0, 1, 2]],
    4: [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]],
    6: [[0, 2, 1], [3, 4, 5], [0, 1, 4, 3], [1, 2, 5, 4], [2, 0, 3, 5]],
};
const EDGES = {
    3: [[0, 1], [1, 2], [2, 0]],
    4: [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]],
    6: [[0, 1], [1, 2], [2, 0], [3, 4], [4, 5], [5, 3], [0, 3], [1, 4], [2, 5]],
};
const TETRAHEDRA = { 4: [[0, 1, 2, 3]], 6: [[0, 1, 2, 5], [0, 1, 5, 4], [0, 4, 5, 3]] };

// The answer of /api/view3d/…/mesh: {header, mesh}
export function readMesh(buffer) {
    const length = new DataView(buffer).getUint32(0, true), header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 4, length)));
    const { points, cells, corners } = header, start = 4 + length;
    if (buffer.byteLength !== start + 4 * (3 * points + corners * cells + cells)) throw Error('The mesh arrived incomplete');
    return {
        header,
        mesh: {
            cells, corners, points: new Float32Array(buffer, start, 3 * points),
            connectivity: new Uint32Array(buffer, start + 12 * points, corners * cells),
            group: new Int32Array(buffer, start + 12 * points + 4 * corners * cells, cells),
        },
    };
}

// For every face of every element (cell * faces per element + face) the element beyond it, or -1.
export function neighbours({ points, cells, corners, connectivity }) {
    const faces = FACES[corners], n = faces.length, total = cells * n;
    const beyond = new Int32Array(total).fill(-1);
    // the faces sorted by their lowest node; two faces that match share it
    const start = new Uint32Array(points.length / 3 + 1), low = new Uint32Array(total), sum = new Uint32Array(total);
    for (let c = 0, f = 0; c < cells; ++c) for (let k = 0; k < n; ++k, ++f) {
        let least = Infinity, all = 0;
        for (const at of faces[k]) { const node = connectivity[c * corners + at]; if (node < least) least = node; all += node; }
        low[f] = least; sum[f] = all;
        ++start[least + 1];
    }
    for (let i = 1; i < start.length; ++i) start[i] += start[i - 1];
    const fill = start.slice(0, -1), order = new Uint32Array(total);
    for (let f = 0; f < total; ++f) order[fill[low[f]]++] = f;
    const same = (f, g) => {
        const a = faces[f % n], b = faces[g % n], p = (f - f % n) / n * corners, q = (g - g % n) / n * corners;
        return a.length === b.length && a.every(i => b.some(j => connectivity[p + i] === connectivity[q + j]));
    };
    for (let node = 0; node + 1 < start.length; ++node) for (let i = start[node]; i < start[node + 1]; ++i) {
        const f = order[i];
        if (beyond[f] >= 0) continue;
        for (let j = i + 1; j < start[node + 1]; ++j) {
            const g = order[j];
            if (sum[f] !== sum[g] || beyond[g] >= 0 || !same(f, g)) continue;
            beyond[f] = (g - g % n) / n; beyond[g] = (f - f % n) / n;
            break;
        }
    }
    return beyond;
}

// Of a surface of triangles, the sides worth drawing (bit k: the side opposite corner k): where the part ends or bends.
export function outlines({ points, cells, connectivity, group }, bend = Math.cos(Math.PI / 9)) {
    const normals = new Float32Array(3 * cells), start = new Uint32Array(points.length / 3 + 1), at = (c, k) => connectivity[3 * c + k];
    for (let c = 0; c < cells; ++c) {
        const [p, q, r] = [0, 1, 2].map(k => points.subarray(3 * at(c, k), 3 * at(c, k) + 3));
        normals.set(unit(cross([q[0] - p[0], q[1] - p[1], q[2] - p[2]], [r[0] - p[0], r[1] - p[1], r[2] - p[2]])), 3 * c);
        for (let k = 0; k < 3; ++k) ++start[Math.min(at(c, (k + 1) % 3), at(c, (k + 2) % 3)) + 1];
    }
    for (let i = 1; i < start.length; ++i) start[i] += start[i - 1];
    // the sides sorted by their lower node
    const fill = start.slice(0, -1), order = new Uint32Array(3 * cells), out = new Uint8Array(cells).fill(7), ends = side => { const c = Math.floor(side / 3); return at(c, (side + 1) % 3) + at(c, (side + 2) % 3); };
    for (let side = 0; side < 3 * cells; ++side) { const c = Math.floor(side / 3); order[fill[Math.min(at(c, (side + 1) % 3), at(c, (side + 2) % 3))]++] = side; }
    for (let node = 0; node + 1 < start.length; ++node) for (let i = start[node]; i < start[node + 1]; ++i) {
        const a = order[i], same = [];
        for (let j = start[node]; j < start[node + 1]; ++j) if (j !== i && ends(order[j]) === ends(a)) same.push(order[j]);
        if (same.length !== 1) continue;
        const c = Math.floor(a / 3), d = Math.floor(same[0] / 3), n = k => normals.subarray(3 * k, 3 * k + 3);
        if (group[c] === group[d] && Math.abs(dot(n(c), n(d))) > bend) out[c] &= ~(1 << a % 3);
    }
    return out;
}

// The outside of the visible elements (visible: 1 per element): numbers of faces as in neighbours().
export function surface(mesh, beyond, visible) {
    const n = FACES[mesh.corners].length, inside = f => { const other = n === 1 ? -1 : beyond[f]; return other >= 0 && visible[other]; };
    let count = 0;
    for (let c = 0; c < mesh.cells; ++c) if (visible[c]) for (let k = 0; k < n; ++k) if (!inside(c * n + k)) ++count;
    const out = new Uint32Array(count);
    count = 0;
    for (let c = 0; c < mesh.cells; ++c) if (visible[c]) for (let k = 0; k < n; ++k) if (!inside(c * n + k)) out[count++] = c * n + k;
    return out;
}

// Triangles for the renderer: positions (9 per triangle), sides (12 bytes per triangle: for each corner its three
// barycentric coordinates, one that belongs to an inner diagonal being 255 everywhere, and a spare byte) and the
// element of each triangle.
class Triangles {
    constructor(count) { this.positions = new Float32Array(9 * count); this.sides = new Uint8Array(12 * count); this.cells = new Uint32Array(count); this.count = 0; }
    // corners a, b, c as [array, offset]; drawn: whether the sides opposite a, b, c are edges of the element
    add(from, a, b, c, opposite, cell) {
        const t = this.count++;
        for (let k = 0; k < 3; ++k) {
            const at = k === 0 ? a : k === 1 ? b : c;
            for (let i = 0; i < 3; ++i) {
                this.positions[9 * t + 3 * k + i] = from[at + i];
                this.sides[12 * t + 4 * k + i] = i === k || !(opposite & 1 << i) ? 255 : 0;
            }
        }
        this.cells[t] = cell;
    }
    // a convex polygon as a fan
    fan(from, corners, cell) {
        const last = corners.length - 2;
        for (let k = 1; k <= last; ++k) this.add(from, corners[0], corners[k], corners[k + 1], 1 | (k === last ? 2 : 0) | (k === 1 ? 4 : 0), cell);
    }
    result() { return { positions: this.positions.subarray(0, 9 * this.count), sides: this.sides.subarray(0, 12 * this.count), cells: this.cells.subarray(0, this.count) }; }
}
// sides: of a surface, which sides of its triangles to draw (outlines)
export function triangles(mesh, list, sides = null) {
    const { corners, connectivity, points } = mesh, faces = FACES[corners], n = faces.length;
    let count = 0;
    for (const f of list) count += faces[f % n].length - 2;
    const out = new Triangles(count);
    for (const f of list) {
        const k = f % n, cell = (f - k) / n;
        if (sides) { const at = 3 * cell; out.add(points, 3 * connectivity[at], 3 * connectivity[at + 1], 3 * connectivity[at + 2], sides[cell], cell); continue; }
        out.fan(points, faces[k].map(at => 3 * connectivity[cell * corners + at]), cell);
    }
    return out.result();
}

// The cut of the plane normal . x = offset through the visible elements, as triangles.
export function cut(mesh, visible, normal, offset) {
    const { corners, connectivity, points, cells } = mesh, edges = EDGES[corners], [nx, ny, nz] = normal;
    if (corners === 3) return new Triangles(0).result();
    const distance = new Float32Array(points.length / 3);
    for (let i = 0; i < distance.length; ++i) distance[i] = nx * points[3 * i] + ny * points[3 * i + 1] + nz * points[3 * i + 2] - offset;
    const crossed = c => {
        if (!visible[c]) return false;
        let below = false, above = false;
        for (let k = 0; k < corners; ++k) if (distance[connectivity[c * corners + k]] <= 0) below = true; else above = true;
        return below && above;
    };
    let count = 0;
    for (let c = 0; c < cells; ++c) if (crossed(c)) ++count;
    const out = new Triangles(count * (corners === 4 ? 2 : 4)), at = new Float64Array(18), angle = new Float64Array(6);
    // two directions in the plane
    const u = Math.abs(nz) < .9 ? unit([-ny, nx, 0]) : unit([0, -nz, ny]), v = cross(normal, u);
    for (let c = 0; c < cells; ++c) {
        if (!crossed(c)) continue;
        let m = 0;
        const centre = [0, 0, 0];
        for (const [i, j] of edges) {
            const p = connectivity[c * corners + i], q = connectivity[c * corners + j], a = distance[p], b = distance[q];
            if (a <= 0 === b <= 0) continue;
            const s = a / (a - b);
            for (let k = 0; k < 3; ++k) { at[3 * m + k] = points[3 * p + k] + s * (points[3 * q + k] - points[3 * p + k]); centre[k] += at[3 * m + k]; }
            ++m;
        }
        for (let k = 0; k < 3; ++k) centre[k] /= m;
        const ring = [];
        for (let i = 0; i < m; ++i) {
            const d = [at[3 * i] - centre[0], at[3 * i + 1] - centre[1], at[3 * i + 2] - centre[2]];
            angle[i] = Math.atan2(dot(d, v), dot(d, u));
            ring.push(i);
        }
        out.fan(at, ring.sort((i, j) => angle[i] - angle[j]).map(i => 3 * i), c);
    }
    return out.result();
}

export const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
export const unit = a => { const l = Math.hypot(...a) || 1; return a.map(x => x / l); };

export function centre({ points, connectivity, corners }, cell) {
    const out = [0, 0, 0];
    for (let k = 0; k < corners; ++k) for (let i = 0; i < 3; ++i) out[i] += points[3 * connectivity[cell * corners + k] + i] / corners;
    return out;
}
// 1 for the elements whose centre lies on the kept side (normal . x <= offset)
export function keptSide(mesh, normal, offset) {
    const { points, connectivity, corners, cells } = mesh, out = new Uint8Array(cells);
    for (let c = 0; c < cells; ++c) {
        let sum = 0;
        for (let k = 0; k < corners; ++k) { const at = 3 * connectivity[c * corners + k]; sum += normal[0] * points[at] + normal[1] * points[at + 1] + normal[2] * points[at + 2]; }
        out[c] = sum <= offset * corners ? 1 : 0;
    }
    return out;
}

// Per element:
//   shape   1 for the regular tetrahedron or the equilateral triangle, towards 0 for a flat one (a prism: its triangle,
//           as the layers of a stack are thin on purpose)
//   aspect  longest edge / shortest edge
//   size    mean edge length [m]
//   volume  [m^3], of a triangle its area [m^2]
export function quality(mesh) {
    const { points, connectivity, corners, cells } = mesh, edges = EDGES[corners], length2 = new Float64Array(edges.length);
    const shape = new Float32Array(cells), aspect = new Float32Array(cells), size = new Float32Array(cells), volume = new Float32Array(cells);
    const at = k => [points[3 * k], points[3 * k + 1], points[3 * k + 2]], minus = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    for (let c = 0; c < cells; ++c) {
        let least = Infinity, most = 0, sum = 0;
        for (let e = 0; e < edges.length; ++e) {
            const p = 3 * connectivity[c * corners + edges[e][0]], q = 3 * connectivity[c * corners + edges[e][1]];
            const l2 = (points[p] - points[q]) ** 2 + (points[p + 1] - points[q + 1]) ** 2 + (points[p + 2] - points[q + 2]) ** 2;
            length2[e] = l2; least = Math.min(least, l2); most = Math.max(most, l2); sum += Math.sqrt(l2);
        }
        const x = Array.from({ length: corners }, (_, k) => at(connectivity[c * corners + k]));
        const face = Math.hypot(...cross(minus(x[1], x[0]), minus(x[2], x[0]))) / 2;
        let v = 0;
        for (const [i, j, k, l] of TETRAHEDRA[corners] || []) v += Math.abs(dot(minus(x[j], x[i]), cross(minus(x[k], x[i]), minus(x[l], x[i])))) / 6;
        volume[c] = corners === 3 ? face : v;
        aspect[c] = least > 0 ? Math.sqrt(most / least) : Infinity;
        size[c] = sum / edges.length;
        if (corners === 4) { const all = length2.reduce((a, b) => a + b); shape[c] = all > 0 ? 12 * Math.cbrt(9 * v * v) / all : 0; }
        else { const all = length2[0] + length2[1] + length2[2]; shape[c] = all > 0 ? 4 * Math.sqrt(3) * face / all : 0; }
    }
    return { shape, aspect, size, volume };
}
// Which way an element is bad.
export const worseWhen = { shape: 'low', aspect: 'high', size: 'low' };

// Of the chosen elements: a histogram of the metric, a row per group and the worst elements.
export function statistics(mesh, metrics, metric, chosen, worst = 10) {
    const values = metrics[metric], sign = worseWhen[metric] === 'low' ? 1 : -1, log = metric !== 'shape', rows = new Map();
    let low = Infinity, high = -Infinity, count = 0;
    const list = []; // the worst, worst first
    for (let c = 0; c < mesh.cells; ++c) {
        if (!chosen[c]) continue;
        const group = mesh.group[c];
        let row = rows.get(group);
        if (!row) rows.set(group, row = { group, elements: 0, volume: 0, shapeMin: Infinity, shapeSum: 0, aspectMax: 0, sizeMin: Infinity, sizeMax: 0 });
        ++row.elements; row.volume += metrics.volume[c]; row.shapeSum += metrics.shape[c];
        row.shapeMin = Math.min(row.shapeMin, metrics.shape[c]); row.aspectMax = Math.max(row.aspectMax, metrics.aspect[c]);
        row.sizeMin = Math.min(row.sizeMin, metrics.size[c]); row.sizeMax = Math.max(row.sizeMax, metrics.size[c]);
        const value = values[c];
        ++count;
        // elements without a size, or with an edge of length zero, go to the ends of the scale
        if (Number.isFinite(value) && (value > 0 || !log)) { low = Math.min(low, value); high = Math.max(high, value); }
        if (list.length < worst || sign * value < sign * values[list.at(-1)]) {
            let k = list.length;
            while (k > 0 && sign * values[list[k - 1]] > sign * value) --k;
            list.splice(k, 0, c);
            if (list.length > worst) list.pop();
        }
    }
    const BINS = 20, bins = new Array(BINS).fill(0);
    if (!log) { low = 0; high = 1; }
    if (low === Infinity) low = 1;
    if (!(high > low)) high = low * 1.0001;
    const scale = x => log ? Math.log(x) : x, back = x => log ? Math.exp(x) : x, a = scale(low), b = scale(high);
    for (let c = 0; c < mesh.cells; ++c) if (chosen[c]) ++bins[Math.max(0, Math.min(BINS - 1, Math.floor((scale(values[c]) - a) / (b - a) * BINS)))];
    return {
        count, bins, edges: count ? Array.from({ length: BINS + 1 }, (_, k) => back(a + (b - a) * k / BINS)) : [],
        rows: [...rows.values()].sort((p, q) => p.group - q.group).map(({ shapeSum, ...row }) => ({ ...row, shapeMean: shapeSum / row.elements })),
        worst: list.map(cell => ({ cell, group: mesh.group[cell], value: values[cell], centre: centre(mesh, cell) })),
    };
}

// One number per element from a field: its value, or of a vector the magnitude or a component (r and t: about the z axis).
export function scalar(mesh, values, components, component = 'magnitude') {
    if (components === 1) return values;
    const out = new Float32Array(mesh.cells), axis = { x: 0, y: 1, z: 2 }[component];
    for (let c = 0; c < mesh.cells; ++c) {
        const x = values[3 * c], y = values[3 * c + 1];
        if (axis !== undefined) out[c] = values[3 * c + axis];
        else if (component === 'magnitude') out[c] = Math.hypot(x, y, values[3 * c + 2]);
        else {
            const p = centre(mesh, c), r = Math.hypot(p[0], p[1]) || 1;
            out[c] = component === 'r' ? (x * p[0] + y * p[1]) / r : (y * p[0] - x * p[1]) / r;
        }
    }
    return out;
}
// The range that holds the chosen elements' values but for half a percent at either end.
export function usualRange(values, chosen) {
    let count = 0;
    for (let c = 0; c < values.length; ++c) if (chosen[c] && Number.isFinite(values[c])) ++count;
    if (!count) return [0, 1];
    const stride = Math.max(1, Math.floor(count / 200000)), sample = new Float32Array(Math.ceil(count / stride));
    let k = 0;
    for (let c = 0; c < values.length; ++c) if (chosen[c] && Number.isFinite(values[c]) && k++ % stride === 0) sample[(k - 1) / stride] = values[c];
    sample.sort();
    const at = q => sample[Math.round(q * (sample.length - 1))], low = at(.005), high = at(.995);
    return high > low ? [low, high] : [low, low + (Math.abs(low) || 1) * 1e-6];
}

// The nearest hit of the ray on the drawn faces and the cut: {cell, point} or null. plane: {normal, offset}, faces beyond it are not there.
export function pick(mesh, list, section, origin, direction, plane) {
    const { corners, connectivity, points } = mesh, faces = FACES[corners], n = faces.length;
    let best = Infinity, found = -1;
    const test = (from, a, b, c, cell, bounded) => {
        const e1x = from[b] - from[a], e1y = from[b + 1] - from[a + 1], e1z = from[b + 2] - from[a + 2];
        const e2x = from[c] - from[a], e2y = from[c + 1] - from[a + 1], e2z = from[c + 2] - from[a + 2];
        const px = direction[1] * e2z - direction[2] * e2y, py = direction[2] * e2x - direction[0] * e2z, pz = direction[0] * e2y - direction[1] * e2x;
        const det = e1x * px + e1y * py + e1z * pz;
        if (det === 0) return;
        const tx = origin[0] - from[a], ty = origin[1] - from[a + 1], tz = origin[2] - from[a + 2], u = (tx * px + ty * py + tz * pz) / det;
        if (u < 0 || u > 1) return;
        const qx = ty * e1z - tz * e1y, qy = tz * e1x - tx * e1z, qz = tx * e1y - ty * e1x, v = (direction[0] * qx + direction[1] * qy + direction[2] * qz) / det;
        if (v < 0 || u + v > 1) return;
        const t = (e2x * qx + e2y * qy + e2z * qz) / det;
        if (t >= best) return;
        if (bounded && plane && dot(plane.normal, origin) + t * dot(plane.normal, direction) > plane.offset) return;
        best = t; found = cell;
    };
    for (const f of list) {
        const k = f % n, cell = (f - k) / n, face = faces[k], node = at => 3 * connectivity[cell * corners + face[at]];
        test(points, node(0), node(1), node(2), cell, true);
        if (face.length === 4) test(points, node(0), node(2), node(3), cell, true);
    }
    for (let t = 0; t < (section?.cells.length || 0); ++t) test(section.positions, 9 * t, 9 * t + 3, 9 * t + 6, section.cells[t], false);
    return found < 0 ? null : { cell: found, point: origin.map((x, i) => x + best * direction[i]) };
}
// The edges of an element as pairs of points.
export function outline({ points, connectivity, corners }, cell) {
    return Float32Array.from(EDGES[corners].flat().flatMap(k => { const at = 3 * connectivity[cell * corners + k]; return [points[at], points[at + 1], points[at + 2]]; }));
}
export function bounds(mesh, chosen) {
    const low = [Infinity, Infinity, Infinity], high = [-Infinity, -Infinity, -Infinity];
    for (let c = 0; c < mesh.cells; ++c) if (chosen[c]) for (let k = 0; k < mesh.corners; ++k) for (let i = 0; i < 3; ++i) {
        const x = mesh.points[3 * mesh.connectivity[c * mesh.corners + k] + i];
        if (x < low[i]) low[i] = x;
        if (x > high[i]) high[i] = x;
    }
    return low[0] <= high[0] ? { low, high } : null;
}
