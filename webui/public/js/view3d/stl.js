// An STL file as a mesh of triangles; its closed or open shells are the groups.
// most: triangles this server lets the view show
function checked(count, most) {
    if (count > most) throw Error(`The file has ${count} triangles; this server shows up to ${most} (view3d set-max-elements in its console).`);
    return count;
}
function binary(buffer, most) {
    const view = new DataView(buffer), count = buffer.byteLength >= 84 ? view.getUint32(80, true) : -1;
    if (buffer.byteLength !== 84 + 50 * count) return null;
    const out = new Float32Array(9 * checked(count, most));
    for (let t = 0; t < count; ++t) for (let k = 0; k < 9; ++k) out[9 * t + k] = view.getFloat32(84 + 50 * t + 12 + 4 * k, true);
    return out;
}
function text(buffer) {
    const values = [];
    for (const [, x, y, z] of new TextDecoder().decode(buffer).matchAll(/\bvertex\s+(\S+)\s+(\S+)\s+(\S+)/gi)) values.push(Number(x), Number(y), Number(z));
    return Float32Array.from(values);
}
// scale: metres per unit of the file
export function readStl(buffer, scale = 1e-3, most = Infinity) {
    const vertices = binary(buffer, most) || text(buffer), count = checked(vertices.length / 9, most);
    if (!count || count % 1 || !vertices.every(Number.isFinite)) throw Error('This is not a readable STL file');
    // equal vertices become one node
    const words = new Uint32Array(vertices.buffer), size = 2 ** Math.ceil(Math.log2(6 * count + 2)), table = new Int32Array(size).fill(-1);
    const nodes = new Float32Array(vertices.length), connectivity = new Uint32Array(3 * count), seen = new Uint32Array(nodes.buffer);
    let found = 0;
    for (let k = 0; k < words.length; ++k) if (words[k] === 0x80000000) words[k] = 0; // -0
    for (let i = 0; i < 3 * count; ++i) {
        const a = words[3 * i], b = words[3 * i + 1], c = words[3 * i + 2];
        let h = Math.imul(Math.imul(Math.imul(a ^ a >>> 15, 0x9E3779B1) ^ b ^ b >>> 13, 0x85EBCA6B) ^ c ^ c >>> 14, 0xC2B2AE35);
        h = (h ^ h >>> 16) & size - 1;
        while (table[h] >= 0 && !(seen[3 * table[h]] === a && seen[3 * table[h] + 1] === b && seen[3 * table[h] + 2] === c)) h = h + 1 & size - 1;
        if (table[h] < 0) { table[h] = found; seen.set([a, b, c], 3 * found++); }
        connectivity[i] = table[h];
    }
    // triangles that share a node belong to one shell
    const parent = Uint32Array.from({ length: found }, (_, k) => k), root = k => { while (parent[k] !== k) k = parent[k] = parent[parent[k]]; return k; };
    for (let t = 0; t < count; ++t) for (let k = 1; k < 3; ++k) { const a = root(connectivity[3 * t]), b = root(connectivity[3 * t + k]); if (a !== b) parent[Math.max(a, b)] = Math.min(a, b); }
    const shells = new Map(), group = new Int32Array(count);
    for (let t = 0; t < count; ++t) { const r = root(connectivity[3 * t]); if (!shells.has(r)) shells.set(r, shells.size); group[t] = shells.get(r); }
    return {
        header: { points: found, cells: count, corners: 3, arrays: [], groups: Array.from(shells.values(), k => ({ id: k, name: `Shell ${k}`, rgb: null, air: false })) },
        mesh: { cells: count, corners: 3, points: nodes.slice(0, 3 * found).map(x => x * scale), connectivity, group },
    };
}
