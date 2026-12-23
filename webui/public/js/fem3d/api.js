// Requests to the server's 3D routes.
import { AppState } from '../core/state.js';

export const url = (path, query = {}) => `${path}?${new URLSearchParams({ userId: AppState.userId, ...query })}`;

export async function request(address, options) {
    const response = await fetch(address, options), data = await response.json().catch(() => ({}));
    if (!response.ok || !data.success) throw new Error(data.error || `HTTP ${response.status}`);
    return data;
}
export const post = (path, body) => request(path, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ userId: AppState.userId, ...body }),
});

const node = (tag, className, text) => {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
};
// A table of plain texts. columns: [title, row => text]
export function table(columns, rows) {
    const root = node('table', 'jobs-table fem3d-table'), head = node('tr'), body = node('tbody');
    for (const [title] of columns) head.append(node('th', '', title));
    for (const row of rows) {
        const line = node('tr');
        for (const [, text] of columns) line.append(node('td', '', text(row)));
        body.append(line);
    }
    const top = node('thead');
    top.append(head);
    root.append(top, body);
    const wrap = node('div', 'jobs-table-wrap');
    wrap.append(root);
    return wrap;
}
export { node };

export const digits = value => Number(value.toPrecision(4)).toString();
// lengths in millimetres
export const mm = metres => digits(metres * 1000);
export const range = (low, high) => `${mm(low)} to ${mm(high)}`;

// The contents of a model file as a table: parts of a section, solids of a CAD file, groups of a mesh.
export function contentsView(contents) {
    const root = node('div');
    const extent = row => row.min ? row.min.map((low, k) => `${'xyz'[k]} ${range(low, row.max[k])}`).join(', ') : '—';
    const radii = row => row.r_min === undefined ? '—' : range(row.r_min, row.r_max);
    if (contents.kind === 'polygons') {
        const own = row => Object.entries(row).filter(([key]) => !['part', 'area_m2', 'min', 'max', 'r_min', 'r_max'].includes(key))
            .map(([key, value]) => `${key}: ${typeof value === 'object' ? JSON.stringify(value) : value}`).join(', ') || '—';
        root.append(table([['Part', row => row.part], ['Data', own], ['Radius [mm]', radii], ['Area [mm²]', row => digits(row.area_m2 * 1e6)]], contents.parts));
        const gaps = contents.free_annuli_m.map(([low, high]) => range(low, high));
        root.append(node('p', '', gaps.length ? `Rings no part reaches into, where the air-gap band can lie: ${gaps.join('; ')} mm.` : 'The parts leave no free ring for an air-gap band.'));
    } else if (contents.kind === 'cad') {
        root.append(table([['Solid', row => row.solid], ['Extent [mm]', extent], ['Vertex radius [mm]', row => range(row.vertex_r_min, row.vertex_r_max)], ['Volume [mm³]', row => digits(row.volume_m3 * 1e9)]], contents.solids));
        root.append(node('p', '', 'mesh_3d.parts names the solids by these numbers.'));
    } else {
        root.append(node('p', '', `${contents.nodes} nodes, ${contents.tetrahedra} tetrahedra.`));
        root.append(table([['Volume', row => row.name], ['Tetrahedra', row => row.tetrahedra], ['Extent [mm]', extent], ['Radius [mm]', radii], ['Volume [mm³]', row => digits(row.volume_m3 * 1e9)]], contents.volumes));
        if (contents.surfaces.length) root.append(table([['Surface', row => row.name], ['Triangles', row => row.triangles], ['Extent [mm]', extent], ['Radius [mm]', radii]], contents.surfaces));
    }
    return root;
}
