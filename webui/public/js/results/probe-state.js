// Points picked in the line profile and flux linkage plots, by container.

// State for interactive line profile
export const lineProfileState = {};

// State for interactive flux linkage
export const fluxLinkageState = {};

// Forgets the points and the zoom of the plot in a container.
export function resetProbe(containerId) {
    for (const state of [lineProfileState[containerId], fluxLinkageState[containerId]]) {
        if (state) Object.assign(state, { startPoint: null, endPoint: null, selectingStart: true, zoomRange: null });
        if (state && 'fluxValue' in state) state.fluxValue = null;
    }
}

// The points and the zoom hold for the axes they were picked on: a result with another grid starts anew.
export function keepForAxes(state, axes) {
    const key = JSON.stringify(axes);
    if (state.axes !== key) Object.assign(state, { axes: key, startPoint: null, endPoint: null, selectingStart: true, zoomRange: null });
}
