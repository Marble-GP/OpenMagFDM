// Points picked in the line profile and flux linkage plots, by container.

// State for interactive line profile
export const lineProfileState = {};

// State for interactive flux linkage
export const fluxLinkageState = {};

// The points and the zoom hold for the axes they were picked on: a result with another grid starts anew.
export function keepForAxes(state, axes) {
    const key = JSON.stringify(axes);
    if (state.axes !== key) Object.assign(state, { axes: key, startPoint: null, endPoint: null, selectingStart: true, zoomRange: null });
}
