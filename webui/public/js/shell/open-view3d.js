// Links into the page "3D View".
import { switchTab } from '../router.js';

// id: results/NAME or models/NAME
export function openView3d(id) {
    const [category, name] = id.split('/');
    return switchTab('view3d', { query: `?${new URLSearchParams({ [category === 'results' ? 'result' : 'model']: name })}` });
}
