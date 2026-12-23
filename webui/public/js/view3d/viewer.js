// The picture of the 3D view: its worker, its renderer, the camera and the pointer.
import { Camera } from './camera.js';
import { Renderer } from './renderer.js';

// The error of a request that the page itself dropped
export class Stopped extends Error {}

export class Viewer {
    // onpick(element or null), onlost(): the picture has to be sent again; axes: the <svg> of the directions
    constructor(canvas, { axes, onpick, onlost, onerror }) {
        this.canvas = canvas; this.axes = axes; this.onpick = onpick; this.onerror = onerror;
        this.camera = new Camera(); this.renderer = new Renderer(canvas); this.renderer.onrestored = onlost;
        this.look = { plane: null, edges: true, box: false }; this.box = null; this.chosen = null; this.shown = false;
        this.pending = new Map(); this.number = 0;
        this.start();
        this.listen();
        new ResizeObserver(() => this.redraw()).observe(canvas);
    }
    start() {
        this.worker = new Worker('/js/view3d/worker.js', { type: 'module' });
        this.worker.onmessage = ({ data: { id, result, error, progress } }) => {
            const request = this.pending.get(id);
            if (!request) return; // stopped
            if (progress) return void request.onprogress?.(progress);
            this.pending.delete(id);
            if (error === undefined) request.resolve(result); else request.reject(Error(error));
        };
        this.worker.onerror = event => {
            for (const { reject } of this.pending.values()) reject(Error(`The 3D view's worker stopped${event.message ? `: ${event.message}` : ''}. Reload the browser page.`));
            this.pending.clear();
        };
    }
    // onprogress({phase, done, total}): see the worker's `report`
    ask(operation, input = {}, onprogress) {
        return new Promise((resolve, reject) => {
            this.pending.set(++this.number, { resolve, reject, onprogress });
            this.worker.postMessage({ id: this.number, operation, input });
        });
    }
    // Drops everything asked so far, a download or a running CAD program included, and with it the mesh: the next thing
    // to ask is `load`. The worker ends, as it would hear nothing in the middle of a calculation.
    stop() {
        if (!this.pending.size) return;
        this.worker.terminate();
        this.start();
        for (const { reject } of this.pending.values()) reject(new Stopped('Stopped'));
        this.pending.clear();
    }
    // Draws what the worker answers to `input`; look: {plane, edges, box: draw the extent} belongs to the same picture.
    async show(input, look, onprogress) {
        const answer = await this.ask('show', input, onprogress), { renderer } = this;
        for (const [name, part] of [['surface', answer.surface], ['section', answer.section]])
            if (part) { renderer.set(name, 'position', part.positions); renderer.set(name, 'side', part.sides); }
        renderer.set('surface', 'colour', answer.surfaceColours); renderer.set('section', 'colour', answer.sectionColours);
        this.look = look; this.shown = true;
        this.redraw();
        return answer;
    }
    // The extent of what is loaded
    setBox(box) {
        this.box = box;
        this.camera.middle = box.low.map((x, i) => (x + box.high[i]) / 2);
        this.camera.radius = Math.hypot(...box.high.map((x, i) => x - box.low[i])) / 2 || 1e-3;
    }
    get aspect() { return this.canvas.clientWidth / this.canvas.clientHeight || 1; }
    fit() { if (this.box) this.camera.fit(this.box, this.aspect); this.redraw(); }
    view(name) {
        const angles = { iso: [-60, 30], x: [0, 0], y: [-90, 0], z: [-90, 90] }[name];
        if (angles) this.camera.look(...angles);
        this.fit();
    }
    // Marks an element (from the worker's `element` or `pick`); fly: brings it to the middle
    mark(element, fly = false) {
        this.chosen = element;
        if (element && fly) { this.camera.target = [...element.centre]; this.camera.height = Math.max(element.size * 14, this.camera.radius * 1e-4); }
        this.redraw();
    }
    redraw() { this.frame ||= requestAnimationFrame(() => { this.frame = 0; this.draw(); }); }
    draw() {
        if (!this.shown || !this.canvas.clientWidth) return;
        const lines = [];
        if (this.box && this.look.box) {
            const { low, high } = this.box, corner = k => [0, 1, 2].map(i => k >> i & 1 ? high[i] : low[i]);
            lines.push({ points: Float32Array.from([0, 1, 2, 3, 4, 5, 6, 7].flatMap(k => [1, 2, 4].filter(bit => !(k & bit)).flatMap(bit => [...corner(k), ...corner(k | bit)]))), colour: [.35, .42, .48, .35] });
        }
        if (this.chosen) lines.push({ points: this.chosen.outline, colour: [.85, .1, .45, 1], over: true });
        this.renderer.draw(this.camera, { ...this.look, lines });
        const { right, up } = this.camera.axes();
        this.axes.innerHTML = ['#c0392b', '#1e8449', '#2a5db0'].map((colour, i) => {
            const x = right[i] * 26, y = -up[i] * 26;
            return `<line x1="0" y1="0" x2="${x}" y2="${y}" stroke="${colour}"/><text x="${x * 1.3}" y="${y * 1.3}">${'xyz'[i]}</text>`;
        }).join('');
    }
    // A point of the event from the centre of the picture, in parts of its height
    place(event) {
        const box = this.canvas.getBoundingClientRect();
        return [(event.clientX - box.left - box.width / 2) / box.height, (event.clientY - box.top - box.height / 2) / box.height];
    }
    async pick(x, y) {
        if (!this.shown) return;
        try { this.onpick(await this.ask('pick', this.camera.ray(x, y))); } catch (error) { if (!(error instanceof Stopped)) this.onerror(error); }
    }
    listen() {
        const { canvas, camera } = this, pointers = new Map();
        let travelled = 0;
        const distance = () => { const [a, b] = [...pointers.values()]; return Math.hypot(a[0] - b[0], a[1] - b[1]); };
        canvas.addEventListener('pointerdown', event => {
            canvas.setPointerCapture(event.pointerId);
            if (!pointers.size) travelled = 0;
            pointers.set(event.pointerId, this.place(event));
            canvas.classList.add('turning');
        });
        canvas.addEventListener('pointermove', event => {
            const before = pointers.get(event.pointerId);
            if (!before) return;
            const now = this.place(event), dx = now[0] - before[0], dy = now[1] - before[1];
            travelled += Math.hypot(dx, dy);
            if (pointers.size === 2) {
                const apart = distance();
                pointers.set(event.pointerId, now);
                camera.zoom(apart / (distance() || apart));
                camera.move(dx / 2, dy / 2);
            } else {
                pointers.set(event.pointerId, now);
                if (event.shiftKey || event.buttons & 6) camera.move(dx, dy);
                else camera.turn(dx * 220, dy * 220);
            }
            this.redraw();
        });
        const up = event => {
            if (!pointers.delete(event.pointerId)) return;
            if (!pointers.size) canvas.classList.remove('turning');
            if (event.type === 'pointerup' && event.button === 0 && !pointers.size && travelled < .006) void this.pick(...this.place(event));
        };
        canvas.addEventListener('pointerup', up);
        canvas.addEventListener('pointercancel', up);
        canvas.addEventListener('contextmenu', event => event.preventDefault());
        canvas.addEventListener('wheel', event => {
            event.preventDefault();
            camera.zoom(Math.exp(Math.max(-1, Math.min(1, event.deltaY * (event.deltaMode ? 33 : 1) * .0013))), ...this.place(event));
            this.redraw();
        }, { passive: false });
        canvas.addEventListener('keydown', event => {
            if (event.ctrlKey || event.metaKey || event.altKey) return;
            const step = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[event.key];
            if (step) { if (event.shiftKey) camera.move(step[0] * .05, step[1] * .05); else camera.turn(step[0] * 5, step[1] * 5); }
            else if (event.key === '+') camera.zoom(.85);
            else if (event.key === '-') camera.zoom(1 / .85);
            else if (event.key === 'f') this.fit();
            else return;
            event.preventDefault();
            this.redraw();
        });
    }
}
