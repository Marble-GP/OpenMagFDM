'use strict';
// An AbortSignal for the work of a response: aborted when its client no longer waits, which ends the solver and Gmsh.
function closed(res) {
    const gone = new AbortController();
    if (res.destroyed) gone.abort(); // it left before the work began, such as during the login check
    else res.once('close', () => gone.abort());
    return gone.signal;
}
module.exports = { closed };
