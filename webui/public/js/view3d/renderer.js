// WebGL 2 drawing of the 3D view: flat-shaded triangles with element edges, cut by a plane, and lines.
const VERTEX = `#version 300 es
in vec3 position; in vec4 side; in vec4 colour;
uniform mat4 matrix;
out vec3 place; out vec3 bary; flat out vec4 tint;
void main() { place = position; bary = side.xyz; tint = colour; gl_Position = matrix * vec4(position, 1.0); }`;
const FRAGMENT = `#version 300 es
precision highp float;
in vec3 place; in vec3 bary; flat in vec4 tint;
uniform vec4 plane; uniform vec3 back; uniform vec3 up; uniform vec3 unit; uniform float edges;
out vec4 result;
void main() {
    if (dot(plane.xyz, place) > plane.w) discard;
    vec3 p = place * unit.x;
    vec3 normal = normalize(cross(dFdx(p), dFdy(p)));
    float light = 0.62 + 0.38 * abs(dot(normal, normalize(back + 0.35 * up)));
    vec3 width = fwidth(bary), near = smoothstep(vec3(0.0), width * 1.2, bary);
    float line = 1.0 - min(min(near.x, near.y), near.z);
    // where the elements are smaller than a few pixels the edges fade
    float fine = clamp(1.0 - 2.2 * max(max(width.x, width.y), width.z), 0.0, 1.0);
    result = vec4(mix(tint.rgb * light, vec3(0.09, 0.17, 0.24), edges * line * fine), 1.0);
}`;
const LINE_VERTEX = `#version 300 es
in vec3 position; uniform mat4 matrix;
void main() { gl_Position = matrix * vec4(position, 1.0); }`;
const LINE_FRAGMENT = `#version 300 es
precision mediump float; uniform vec4 colour; out vec4 result;
void main() { result = colour; }`;

function program(gl, vertex, fragment) {
    const out = gl.createProgram();
    for (const [type, text] of [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]]) {
        const shader = gl.createShader(type);
        gl.shaderSource(shader, text); gl.compileShader(shader); gl.attachShader(out, shader);
        if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS) && !gl.isContextLost()) throw Error(`WebGL: ${gl.getShaderInfoLog(shader)}`);
    }
    gl.linkProgram(out);
    if (!gl.getProgramParameter(out, gl.LINK_STATUS) && !gl.isContextLost()) throw Error(`WebGL: ${gl.getProgramInfoLog(out)}`);
    return new Proxy({ program: out, places: {} }, { get: (at, name) => name === 'program' ? at.program : at.places[name] ??= gl.getUniformLocation(at.program, name) });
}

export class Renderer {
    constructor(canvas) {
        const gl = this.gl = canvas.getContext('webgl2', { alpha: false, antialias: true });
        if (!gl) throw Error('This browser offers no WebGL 2, which the 3D view needs');
        this.canvas = canvas; this.data = {}; this.lines = {};
        this.start();
        canvas.addEventListener('webglcontextlost', event => event.preventDefault());
        // the page sends everything again
        canvas.addEventListener('webglcontextrestored', () => { this.start(); this.onrestored?.(); });
    }
    start() {
        const gl = this.gl;
        this.solid = program(gl, VERTEX, FRAGMENT); this.line = program(gl, LINE_VERTEX, LINE_FRAGMENT);
        this.parts = Object.fromEntries(['surface', 'section'].map(name => {
            const array = gl.createVertexArray(), buffers = {};
            gl.bindVertexArray(array);
            for (const [attribute, size, type] of [['position', 3, gl.FLOAT], ['side', 4, gl.UNSIGNED_BYTE], ['colour', 4, gl.UNSIGNED_BYTE]]) {
                const at = gl.getAttribLocation(this.solid.program, attribute);
                gl.bindBuffer(gl.ARRAY_BUFFER, buffers[attribute] = gl.createBuffer());
                gl.enableVertexAttribArray(at); gl.vertexAttribPointer(at, size, type, type !== gl.FLOAT, 0, 0);
            }
            return [name, { array, buffers, count: 0 }];
        }));
        this.lineArray = gl.createVertexArray(); this.lineBuffer = gl.createBuffer();
        gl.bindVertexArray(this.lineArray); gl.bindBuffer(gl.ARRAY_BUFFER, this.lineBuffer);
        const at = gl.getAttribLocation(this.line.program, 'position');
        gl.enableVertexAttribArray(at); gl.vertexAttribPointer(at, 3, gl.FLOAT, false, 0, 0);
    }
    set(name, attribute, data) {
        const gl = this.gl, part = this.parts[name];
        gl.bindBuffer(gl.ARRAY_BUFFER, part.buffers[attribute]); gl.bufferData(gl.ARRAY_BUFFER, data, gl.DYNAMIC_DRAW);
        if (attribute === 'position') part.count = data.length / 3;
        if (gl.getError() === gl.OUT_OF_MEMORY) throw Error('The graphics memory is too small for this mesh: hide some parts');
    }
    // lines: [{points: Float32Array, colour: [r, g, b, a], over: drawn on top of everything}]
    draw(camera, { plane, edges, lines }) {
        const gl = this.gl, { canvas } = this, ratio = devicePixelRatio || 1, width = Math.max(1, Math.round(canvas.clientWidth * ratio)), height = Math.max(1, Math.round(canvas.clientHeight * ratio));
        if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
        gl.viewport(0, 0, width, height);
        gl.clearColor(1, 1, 1, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
        gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL);
        const matrix = camera.matrix(width / height), { back, up } = camera.axes();
        gl.useProgram(this.solid.program);
        gl.uniformMatrix4fv(this.solid.matrix, false, matrix);
        gl.uniform3fv(this.solid.back, back); gl.uniform3fv(this.solid.up, up); gl.uniform3f(this.solid.unit, 1 / camera.height, 0, 0);
        gl.uniform1f(this.solid.edges, edges ? .75 : 0);
        // lines and faces in one plane: the lines win
        gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1, 1);
        for (const [name, part] of Object.entries(this.parts)) {
            if (!part.count) continue;
            gl.uniform4fv(this.solid.plane, name === 'surface' && plane ? [...plane.normal, plane.offset] : [0, 0, 0, 1]);
            gl.bindVertexArray(part.array); gl.drawArrays(gl.TRIANGLES, 0, part.count);
        }
        gl.disable(gl.POLYGON_OFFSET_FILL);
        gl.useProgram(this.line.program); gl.uniformMatrix4fv(this.line.matrix, false, matrix); gl.bindVertexArray(this.lineArray);
        gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
        for (const { points, colour, over } of lines) {
            if (over) gl.disable(gl.DEPTH_TEST); else gl.enable(gl.DEPTH_TEST);
            gl.bindBuffer(gl.ARRAY_BUFFER, this.lineBuffer); gl.bufferData(gl.ARRAY_BUFFER, points, gl.DYNAMIC_DRAW);
            gl.uniform4fv(this.line.colour, colour); gl.drawArrays(gl.LINES, 0, points.length / 3);
        }
        gl.disable(gl.BLEND); gl.bindVertexArray(null);
    }
}
