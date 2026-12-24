// One look for all plots: quiet axes, room for every label, and the legend above the curves.
const INK = '#182c3d', MUTED = '#586b7a', GRID = '#e6edf1', ZERO = '#b9c8d1';
// of theme.css; Plotly measures its texts, so the name has to be the one that is drawn
const FONT = "'Segoe UI', 'Yu Gothic UI', 'Hiragino Sans', Meiryo, system-ui, sans-serif";

/**
 * @param {object[]} traces - Plotly traces
 * @param {object} layout - Plotly layout as the plot makes it
 * @param {{tile?: boolean, sameScale?: boolean}} options - tile: on the results page, where the header of the tile
 *     names the plot; sameScale: maps in millimetres keep the proportions of the model
 * @returns {object} - The layout to draw
 */
export function plotStyle(traces, layout, { tile = false, sameScale = true } = {}) {
    // Maps cover the plane: lines of the grid would run over the material.
    const map = !!layout.images?.length || traces.some(trace => ['heatmap', 'contour'].includes(trace.type));
    const titleOf = title => typeof title === 'object' && title ? title : { text: title || '' };
    const axis = given => {
        const title = titleOf(given.title);
        return {
            gridcolor: GRID, zerolinecolor: ZERO, ...given, automargin: true,
            tickfont: { size: 12, color: MUTED, ...given.tickfont },
            title: { standoff: 8, ...title, font: { size: 13, color: INK, ...title.font } },
            // the frame shows how far the model goes, also where it is white
            ...(map && { showgrid: false, zeroline: false, showline: true, mirror: true, linewidth: 1, linecolor: ZERO }),
        };
    };
    const styled = { ...layout, font: { family: FONT, color: INK, ...layout.font } };
    for (const key of Object.keys(layout)) if (/^[xy]axis\d*$/.test(key)) styled[key] = axis(layout[key]);
    if (layout.xaxis && titleOf(layout.xaxis.title).text === 'Step') {
        const last = layout.xaxis.range?.[1];
        if (last <= 12) Object.assign(styled.xaxis, { tick0: 1, dtick: 1 });
        if (last === 1) styled.xaxis.range = [0.5, 1.5];
    }
    const millimetres = given => titleOf(given?.title).text.includes('[mm]');
    if (map && sameScale && millimetres(layout.xaxis) && millimetres(layout.yaxis) && !layout.xaxis.scaleanchor && !layout.yaxis.scaleanchor) {
        Object.assign(styled.xaxis, { scaleanchor: 'y', scaleratio: 1 });
    }
    // The frame follows the model, not the other way round.
    if (styled.xaxis?.scaleanchor || styled.yaxis?.scaleanchor) for (const key of ['xaxis', 'yaxis']) styled[key].constrain = 'domain';
    // A plain title repeats the header of the tile; an object carries a message of the plot.
    if (tile && typeof layout.title === 'string') {
        delete styled.title;
        styled.margin = { ...layout.margin, t: 10 };
    }
    // a note of the plot may already stand above the curves
    if (layout.showlegend && !layout.annotations?.some(note => note.yref === 'paper' && note.y > 1)) {
        styled.legend = { orientation: 'h', x: 0, xanchor: 'left', y: 1.02, yanchor: 'bottom', font: { size: 12, color: INK } };
    }
    return styled;
}
