// Coordinate transform of polar fields.

/**
 * Calculate full model multiplier N from theta_range
 * Returns N if theta_range ≈ 2π/N, otherwise returns 1
 * @param {number} thetaRange - Theta range in radians
 * @returns {number} - Multiplier N (1 if not applicable)
 */
export function calculateFullModelMultiplier(thetaRange) {
    const TWO_PI = 2 * Math.PI;
    const TOLERANCE = 0.02; // 2% tolerance

    // Check for common divisors: 2, 3, 4, 5, 6, 8, 10, 12, 16, 18, 20, 24, 30, 36, 40, 60, 72, 120
    const commonDivisors = [2, 3, 4, 5, 6, 8, 10, 12, 16, 18, 20, 24, 30, 36, 40, 60, 72, 120];

    for (const N of commonDivisors) {
        const expectedAngle = TWO_PI / N;
        const relativeError = Math.abs(thetaRange - expectedAngle) / expectedAngle;

        if (relativeError < TOLERANCE) {
            return N;
        }
    }

    return 1; // Not a clean divisor of 2π
}

/**
 * Where a point of the plane lies in a polar grid. find(x, y) [m] says whether it lies in the grid and sets r and theta,
 * counted in cells (a value of the grid lies at a whole number), and odd: the point is in a copy of a sector that has the
 * opposite sign with anti-periodic sides.
 * @param {object} conditions - Analysis conditions with polar, theta_range and boundary_conditions
 * @param {number} repeats - Copies of the sector in the full machine; 1 draws the sector only
 */
export function polarLookup(conditions, nr, ntheta, repeats = 1) {
    const { r_start = conditions.r_i ?? 0, r_end = conditions.r_o ?? 1, theta_range = conditions.theta_range || 0 } = conditions.polar || {};
    const { theta_min, theta_max } = conditions.boundary_conditions || {};
    const periodic = theta_min?.type === 'periodic' && theta_max?.type === 'periodic';
    const range = repeats > 1 ? 2 * Math.PI / repeats : theta_range;
    return {
        r: 0, theta: 0, odd: false, radius: r_end, periodic,
        antiperiodic: periodic && (theta_min.value < 0 || theta_max.value < 0),
        find(x, y) {
            const r = Math.sqrt(x * x + y * y);
            if (r < r_start || r > r_end) return false;
            let theta = Math.atan2(y, x);
            if (theta < 0) theta += 2 * Math.PI;
            const sector = Math.floor(theta / range);
            if (sector >= repeats && theta > range * repeats) return false;
            this.odd = this.antiperiodic && Math.min(sector, repeats - 1) % 2 === 1;
            this.r = (r - r_start) / (r_end - r_start) * (nr - 1);
            this.theta = (theta - Math.min(sector, repeats - 1) * range) / range * ntheta;
            return true;
        },
    };
}

const arithmetic = (a, b, t) => a * (1 - t) + b * t;
// permeability in series: 1/μ = (1-t)/μ_A + t/μ_B
const harmonic = (a, b, t) => a === b ? a : a > 0 && b > 0 ? 1 / ((1 - t) / a + t / b) : arithmetic(a, b, t);

/**
 * Polar coordinate data on a square grid of the plane (arc or full donut)
 * @param {Array<Array<number>>} polarData - rows along θ with r_orientation horizontal, along r with vertical, the first at θ or r of the start
 * @param {object} conditions - Analysis conditions
 * @param {{repeats?: number, harmonicMean?: boolean, signed?: boolean}} options - repeats: copies of the sector in the full
 *     machine; harmonicMean: for the permeability; signed: the data change their sign at anti-periodic sides (Az, Jz)
 * @returns {object} - {x: Array, y: Array, z: Array} for Plotly heatmap, x and y in mm, null outside the model
 */
export function transformPolarToCartesian(polarData, conditions, { repeats = 1, harmonicMean = false, signed = false } = {}) {
    const vertical = conditions.polar?.r_orientation === 'vertical', rows = polarData.length, cols = polarData[0].length;
    const nr = vertical ? rows : cols, ntheta = vertical ? cols : rows;
    const at = polarLookup(conditions, nr, ntheta, repeats), mean = harmonicMean ? harmonic : arithmetic;
    const value = vertical ? (j, i) => polarData[i][j] : (j, i) => polarData[j][i];
    const sample = () => {
        const i0 = Math.min(Math.floor(at.r), nr - 1), i1 = Math.min(i0 + 1, nr - 1), dr = at.r - i0;
        let j0 = Math.min(Math.floor(at.theta), ntheta - 1), j1 = j0 + 1, dt = at.theta - j0, across = 1;
        if (j1 === ntheta) {
            // between the last cell and the side
            if (at.periodic) { j1 = 0; across = signed && at.antiperiodic ? -1 : 1; } else { j1 = j0; dt = 0; }
        }
        const v00 = value(j0, i0), v01 = value(j0, i1), v10 = value(j1, i0), v11 = value(j1, i1);
        if (v00 == null || v01 == null || v10 == null || v11 == null) return null;
        const z = mean(mean(v00, v01, dr), across * mean(v10, v11, dr), dt);
        return signed && at.odd ? -z : z;
    };

    // Higher resolution for interpolation, as far as the browser's memory allows
    const resolution = Math.min(Math.max(nr, ntheta) * 2, 4096), step = 2 * at.radius / resolution;
    const place = Array.from({ length: resolution }, (_, k) => -at.radius + k * step);
    const z = place.map(y => place.map(x => at.find(x, y) ? sample() : null));
    return { x: place.map(v => v * 1000), y: place.map(v => v * 1000), z };
}
