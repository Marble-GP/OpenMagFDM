// The small charts below the 3D view: how the element quality is spread, a torque or force over the steps.
import { digits, node } from '../fem3d/api.js';

const NS = 'http://www.w3.org/2000/svg', BLUE = '#2a78d6', LINE = '#d9e2e8';
function shape(tag, attributes, text) {
    const out = document.createElementNS(NS, tag);
    for (const [key, value] of Object.entries(attributes)) out.setAttribute(key, value);
    if (text !== undefined) out.textContent = text;
    return out;
}
function frame(container, height, label) {
    const root = node('div', 'view3d-chart'), width = Math.max(260, container.clientWidth || 560), svg = shape('svg', { viewBox: `0 0 ${width} ${height}`, height, role: 'img', 'aria-label': label }), tip = node('div', 'view3d-tip');
    tip.hidden = true;
    root.append(svg, tip);
    container.replaceChildren(root);
    const say = (x, y, text) => { tip.hidden = !text; tip.textContent = text; tip.style.left = `${Math.max(60, Math.min(width - 60, x))}px`; tip.style.top = `${y}px`; };
    return { svg, width, say };
}

// bins: counts between the edges; format: the text of an edge
export function histogram(container, { bins, edges, count }, format) {
    if (!count) return container.replaceChildren(node('p', 'page-intro', 'No elements are shown.'));
    const height = 120, base = height - 20, { svg, width, say } = frame(container, height, 'Number of elements by quality'), step = width / bins.length, most = Math.max(...bins);
    svg.append(shape('line', { x1: 0, x2: width, y1: base, y2: base, stroke: LINE }));
    bins.forEach((value, k) => {
        const tall = value ? Math.max(2, (base - 8) * value / most) : 0, bar = shape('rect', { class: 'bar', x: k * step + 1, width: step - 2, y: base - tall, height: tall, rx: Math.min(3, tall / 2), fill: BLUE });
        // the whole column answers, not only the bar
        const column = shape('rect', { x: k * step, width: step, y: 0, height: base, fill: 'transparent' });
        column.addEventListener('pointerenter', () => { bar.classList.add('near'); say((k + .5) * step, base - tall, `${format(edges[k])} to ${format(edges[k + 1])}: ${value} elements`); });
        column.addEventListener('pointerleave', () => { bar.classList.remove('near'); say(0, 0, ''); });
        svg.append(bar, column);
    });
    for (const [k, anchor] of [[0, 'start'], [bins.length / 2, 'middle'], [bins.length, 'end']]) svg.append(shape('text', { x: k * step, y: height - 5, 'text-anchor': anchor }, format(edges[k])));
}

// what: {name, unit}; rows: [{step, angle, value, converged}]; current: the step shown; choose(step)
export function stepChart(container, what, rows, current, choose) {
    if (rows.length < 2) return container.replaceChildren();
    const overAngle = rows.every((row, k) => row.angle !== null && (!k || row.angle > rows[k - 1].angle)), x = row => overAngle ? row.angle : row.step;
    const height = 180, left = 62, right = 10, top = 12, base = height - 24, { svg, width, say } = frame(container, height, `${what.name} over the steps`);
    let low = Math.min(...rows.map(row => row.value)), high = Math.max(...rows.map(row => row.value));
    if (high === low) { const pad = Math.abs(high) * .1 || 1; low -= pad; high += pad; }
    const first = x(rows[0]), last = x(rows.at(-1)), px = row => left + (x(row) - first) / (last - first) * (width - left - right), py = value => base - (value - low) / (high - low) * (base - top);
    for (const value of [low, (low + high) / 2, high]) {
        svg.append(shape('line', { x1: left, x2: width - right, y1: py(value), y2: py(value), stroke: LINE }));
        svg.append(shape('text', { x: left - 6, y: py(value) + 4, 'text-anchor': 'end' }, digits(value)));
    }
    svg.append(shape('text', { x: left, y: height - 5 }, digits(first)), shape('text', { x: width - right, y: height - 5, 'text-anchor': 'end' }, digits(last)));
    svg.append(shape('path', { d: rows.map((row, k) => `${k ? 'L' : 'M'}${px(row).toFixed(1)},${py(row.value).toFixed(1)}`).join(''), fill: 'none', stroke: BLUE, 'stroke-width': 2, 'stroke-linejoin': 'round' }));
    const hair = shape('line', { y1: top, y2: base, stroke: '#586b7a', visibility: 'hidden' }), here = rows.find(row => row.step === current);
    svg.append(hair);
    if (here) svg.append(shape('circle', { cx: px(here), cy: py(here.value), r: 5, fill: BLUE, stroke: 'white', 'stroke-width': 2 }));
    const nearest = event => { const at = event.clientX - svg.getBoundingClientRect().left; return rows.reduce((best, row) => Math.abs(px(row) - at) < Math.abs(px(best) - at) ? row : best); };
    svg.addEventListener('pointermove', event => {
        const row = nearest(event);
        hair.setAttribute('x1', px(row)); hair.setAttribute('x2', px(row)); hair.setAttribute('visibility', 'visible');
        say(px(row), py(row.value), `step ${row.step}${row.angle === null ? '' : `, ${digits(row.angle)}°`}: ${digits(row.value)} ${what.unit}${row.converged ? '' : ' (not converged)'}`);
    });
    svg.addEventListener('pointerleave', () => { hair.setAttribute('visibility', 'hidden'); say(0, 0, ''); });
    svg.addEventListener('click', event => choose(nearest(event).step));
    container.prepend(node('h3', '', `${what.name} [${what.unit}] over the ${overAngle ? 'rotor angle [deg]' : 'steps'}`));
}
