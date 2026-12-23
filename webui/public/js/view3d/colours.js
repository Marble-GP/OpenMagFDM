// Colours of the 3D view: one hue from light to dark for magnitudes, two hues around grey for signed values, light to
// strong orange for the badness of elements.
const STOPS = {
    magnitude: ['#e3effc', '#b7d3f6', '#86b6ef', '#5598e7', '#2a78d6', '#1c5cab', '#0d366b'],
    signed: ['#1c5cab', '#5598e7', '#b7d3f6', '#f0efec', '#f5b5ab', '#e34948', '#9e2322'],
    badHigh: ['#e6ecef', '#f9d9bd', '#f3a56c', '#e0661f', '#a33c0a', '#5e1f05'],
};
STOPS.badLow = STOPS.badHigh.toReversed();
const PARTS = ['#2a78d6', '#eda100', '#1baf7a', '#e34948', '#4a3aa7', '#eb6834', '#008300', '#e87ba4'];
const rgb = hex => [1, 3, 5].map(k => parseInt(hex.slice(k, k + 2), 16));

export function lookup(name) {
    const stops = STOPS[name].map(rgb), last = stops.length - 1;
    return Array.from({ length: 256 }, (_, i) => {
        const at = i / 255 * last, k = Math.min(last - 1, Math.floor(at));
        return stops[k].map((value, c) => Math.round(value + (at - k) * (stops[k + 1][c] - value)));
    });
}
export const gradient = name => `linear-gradient(to right, ${STOPS[name].join(', ')})`;
// The colour of a part without one of its own; after eight parts lighter, then darker variants.
export function partColour(k) {
    const base = rgb(PARTS[k % 8]), round = Math.floor(k / 8) % 3;
    return round === 0 ? base : base.map(value => Math.round(round === 1 ? value + (255 - value) * .45 : value * .6));
}
export const css = ([r, g, b]) => `rgb(${r}, ${g}, ${b})`;
