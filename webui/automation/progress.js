'use strict';
// The state of a running analysis, read from the lines the solvers print.
const number = text => { const value = Number(text); return Number.isFinite(value) ? value : null; };
// what a line of the 3D solver says about its phase
const PHASES_3D = [
    [/^(image|polar image) /, 'Fitting the section image'],
    [/^section \(/, 'Meshing the section'],
    [/^section mesh:/, 'Building the 3D mesh'],
    [/^gmsh /, 'Meshing the 3D model (Gmsh)'],
    [/^meshed in /, 'Checking the 3D mesh'],
    [/^estimate:/, 'Solving']
];
class Progress {
    constructor(dimension = 2, now = Date.now) {
        this.three = dimension === 3; this.now = now;
        this.phase = this.three ? 'Reading the model' : 'Starting';
        this.steps = null; this.step = null; this.iteration = null; this.residual = null; this.torque = null;
        this.started = new Set(); this.done = new Set(); this.notConverged = new Set();
        this.chunks = 0; this.solving = null; this.lastDone = null; this.finished = false;
    }
    begin(step) {
        this.step = step; this.started.add(step); this.solving ??= this.now();
        this.phase = 'Solving'; this.iteration = this.residual = null;
    }
    end(step, converged) {
        if (this.done.has(step)) return;
        this.done.add(step); this.lastDone = this.now();
        if (!converged) this.notConverged.add(step);
    }
    line(text) {
        if (this.three) this.line3d(text); else this.line2d(text);
    }
    line2d(text) {
        let m;
        if (m = /^--- Step (\d+) \/ (\d+) ---/.exec(text)) { this.steps = Number(m[2]); this.begin(Number(m[1])); }
        else if (m = /^Total steps: (\d+)(.*this chunk)?/.exec(text)) { this.steps = Number(m[1]); if (m[2]) ++this.chunks; }
        else if (m = /^FEM transient sweep: (\d+) parallel chunk/.exec(text)) this.chunks = Number(m[1]);
        else if (m = /^Step (\d+) (?:complete:|elapsed time:)/.exec(text)) this.end(Number(m[1]), !text.includes('NOT CONVERGED'));
        else if (m = /^FEM step (\d+)\/\d+: .*?(NOT converged|solve failed)?$/.exec(text)) this.end(Number(m[1]), !m[2]);
        else if (m = /^(?:NK|NL|AA|FEM) iter +(\d+): [^=]*= ([-+.\deE]+)/.exec(text)) {
            this.solving ??= this.now(); this.phase = 'Solving';
            this.iteration = Number(m[1]); this.residual = number(m[2]);
        }
        else if (/^Computing initial guess/.test(text)) this.phase = 'Computing the initial guess';
        else if (/completed successfully/.test(text)) this.finished = true;
    }
    line3d(text) {
        let m;
        if (m = /^step (\d+)\/(\d+): (?:.*?torque ([-+.\deE]+))?/.exec(text)) {
            const step = Number(m[1]); this.steps = Number(m[2]);
            this.solving ??= this.now(); this.end(step, !text.includes('NOT converged'));
            this.torque = m[3] === undefined ? null : number(m[3]);
            this.step = Math.min(step + 1, this.steps); this.iteration = this.residual = null;
        } else if (m = /^ *newton (\d+): residual ([-+.\deE]+)/.exec(text)) {
            this.solving ??= this.now(); this.phase = 'Solving'; this.step ??= 1;
            this.iteration = Number(m[1]); this.residual = number(m[2]);
        } else for (const [pattern, phase] of PHASES_3D) if (pattern.test(text)) this.phase = phase;
        if (this.phase === 'Solving') this.solving ??= this.now();
    }
    // Steps done. Quiet workers of a parallel sweep announce only the start of their steps.
    count() { return this.finished && this.steps ? this.steps : Math.max(this.done.size, this.started.size - Math.max(1, this.chunks), 0); }
    percent() {
        if (this.finished) return 100;
        return this.steps ? Math.min(99, Math.floor(this.count() / this.steps * 100)) : 0;
    }
    // {phase, step, steps, stepsDone, parallel, iteration, residual, torque, notConverged, remainingSeconds}: null where unknown
    summary() {
        const done = this.count(), parallel = this.chunks > 1 ? this.chunks : null, now = this.now();
        const from = this.lastDone ?? now; // between the ends of two steps the estimate counts down
        const remaining = done && this.steps && this.solving !== null
            ? Math.max(0, (from - this.solving) / done * (this.steps - done) - (now - from)) / 1000 : null;
        return {
            phase: this.phase, step: parallel ? null : this.step, steps: this.steps, stepsDone: done, parallel,
            iteration: parallel ? null : this.iteration, residual: parallel ? null : this.residual, torque: this.torque,
            notConverged: this.notConverged.size, remainingSeconds: remaining === null ? null : Math.round(remaining)
        };
    }
}
module.exports = { Progress };
