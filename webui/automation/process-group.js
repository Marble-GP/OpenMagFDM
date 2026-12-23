'use strict';
// The 3D solver runs Gmsh as a program of its own. On Windows Gmsh ends with the solver (a job object there); elsewhere
// the solver leads a process group of its own, and stopping it signals the whole group.
const groupOptions = process.platform === 'win32' ? {} : { detached: true };
const leaders = new WeakSet();
function markGroup(child) { if (process.platform !== 'win32') leaders.add(child); return child; }
function signal(child, name) {
    if (leaders.has(child) && child.pid) {
        try { return process.kill(-child.pid, name); } catch (e) { if (e.code !== 'ESRCH') throw e; }
    }
    return child.kill(name);
}
module.exports = { groupOptions, markGroup, signal };
