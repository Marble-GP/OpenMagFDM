// The axes of the plots of a result: where the cells of its grid lie, in every coordinate system and orientation.
// Rows count from the bottom of the picture, as in the solver.
export function gridAxes(conditions, rows, cols) {
    const axis = (title, step, count, start = 0) => ({ title, step, start, end: start + (count - 1) * step, count });
    if (!conditions) return { x: axis('X [pixels]', 1, cols), y: axis('Y [pixels]', 1, rows) };
    if (conditions.coordinate_system !== 'polar') {
        return { x: axis('X [mm]', (conditions.dx || 0.001) * 1000, cols), y: axis('Y [mm]', (conditions.dy || 0.001) * 1000, rows) };
    }
    const r = count => axis('r - r_start [mm]', (conditions.dr || 0.001) * 1000, count);
    const theta = count => axis('θ [rad]', conditions.dtheta || 0.001, count, conditions.theta_start || 0);
    return conditions.polar?.r_orientation === 'vertical' ? { x: theta(cols), y: r(rows) } : { x: r(cols), y: theta(rows) };
}

export const axisValues = ({ start, step, count }) => Array.from({ length: count }, (_, k) => start + k * step);
// The number of the cell at a value of the axis, also of one beyond its ends.
export const cellAt = ({ start, step }, value) => Math.round((value - start) / step);
// From edge to edge of the outer cells.
export const axisRange = ({ start, end, step }) => [start - step / 2, end + step / 2];

// A picture with a pixel per cell, for the layout of a plot with these axes.
export function gridPicture({ x, y }, source, layer = 'below') {
    const [left, right] = axisRange(x), [bottom, top] = axisRange(y);
    return { source, xref: 'x', yref: 'y', x: left, y: top, sizex: right - left, sizey: top - bottom, sizing: 'stretch', opacity: 1, layer };
}
