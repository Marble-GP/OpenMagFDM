// An orthographic camera that turns about the z axis and tilts: what lies where on the screen.
import { cross, dot } from './mesh.js';

const RAD = Math.PI / 180;
export class Camera {
    constructor() { this.azimuth = -60; this.elevation = 30; this.target = [0, 0, 0]; this.height = 1; this.radius = 1; }
    // right, up and towards the viewer
    axes() {
        const a = this.azimuth * RAD, e = this.elevation * RAD, back = [Math.cos(e) * Math.cos(a), Math.cos(e) * Math.sin(a), Math.sin(e)], right = [-Math.sin(a), Math.cos(a), 0];
        return { right, up: cross(back, right), back };
    }
    fit({ low, high }, aspect = 1) {
        this.target = low.map((x, i) => (x + high[i]) / 2);
        this.radius = Math.hypot(...high.map((x, i) => x - low[i])) / 2 || 1e-3;
        const { right, up } = this.axes(), size = axis => axis.reduce((sum, x, i) => sum + Math.abs(x) * (high[i] - low[i]), 0);
        this.height = Math.max(size(up), size(right) / aspect, this.radius * 1e-3) * 1.12;
    }
    turn(dx, dy) { this.azimuth = (this.azimuth - dx) % 360; this.elevation = Math.max(-90, Math.min(90, this.elevation + dy)); }
    look(azimuth, elevation) { this.azimuth = azimuth; this.elevation = elevation; }
    // dx, dy in parts of the picture's height
    move(dx, dy) { const { right, up } = this.axes(); this.target = this.target.map((x, i) => x - (dx * right[i] - dy * up[i]) * this.height); }
    // factor < 1 comes closer; x, y: the point that stays, from the centre in parts of the height, y downwards
    zoom(factor, x = 0, y = 0) {
        const height = Math.max(this.radius * 1e-4, Math.min(this.radius * 50, this.height * factor));
        const { right, up } = this.axes(), shift = this.height - height;
        this.target = this.target.map((v, i) => v + (x * right[i] - y * up[i]) * shift);
        this.height = height;
    }
    // column-major
    matrix(aspect) {
        const { right, up, back } = this.axes(), sx = 2 / (this.height * aspect), sy = 2 / this.height;
        const depth = 2 * (this.radius + Math.hypot(...this.target.map((x, i) => x - (this.middle?.[i] ?? x)))) || 1, sz = -1 / depth;
        return new Float32Array([
            right[0] * sx, up[0] * sy, back[0] * sz, 0, right[1] * sx, up[1] * sy, back[1] * sz, 0, right[2] * sx, up[2] * sy, back[2] * sz, 0,
            -dot(right, this.target) * sx, -dot(up, this.target) * sy, -dot(back, this.target) * sz, 1,
        ]);
    }
    // the ray through a point of the picture
    ray(x, y) {
        const { right, up, back } = this.axes(), away = 4 * this.radius + Math.hypot(...this.target.map((v, i) => v - (this.middle?.[i] ?? v)));
        return { origin: this.target.map((v, i) => v + (x * right[i] - y * up[i]) * this.height + away * back[i]), direction: back.map(v => -v) };
    }
}
