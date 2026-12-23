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
 * Transform polar coordinate data to cartesian (arc or full donut)
 * @param {Array<Array<number>>} polarData - 2D array in polar coordinates
 * @param {object} conditions - Analysis conditions containing r_i, r_o, theta_range, r_orientation, boundary_conditions
 * @param {boolean} fullModel - If true, replicate to full 360 degrees
 * @returns {object} - {x: Array, y: Array, z: Array} for Plotly heatmap
 */
export function transformPolarToCartesian(
    polarData,
    conditions,
    fullModel = false,
    useHarmonicMean = false,
    fullModelMultiplier = 1
) {
    // Extract polar parameters (check both nested and top-level locations)
    const r_i = conditions.polar?.r_start || conditions.r_i || 0;
    const r_o = conditions.polar?.r_end || conditions.r_o || 1;
    const thetaRange = conditions.polar?.theta_range || conditions.theta_range || 0;
    const r_orientation = conditions.polar?.r_orientation || 'horizontal';

    // Determine theta boundary conditions
    const bcTheta = conditions.boundary_conditions || {};
    const thetaMinBC = bcTheta.theta_min || {};
    const thetaMaxBC = bcTheta.theta_max || {};
    const thetaPeriodic = (thetaMinBC.type === 'periodic' && thetaMaxBC.type === 'periodic');
    const thetaAntiperiodic = thetaPeriodic &&
        ((thetaMinBC.value !== undefined && thetaMinBC.value < 0) ||
         (thetaMaxBC.value !== undefined && thetaMaxBC.value < 0));

    // Determine nr and ntheta based on r_orientation
    let ntheta, nr;
    if (r_orientation === 'horizontal') {
        // polarData[theta_idx][r_idx]: rows = ntheta, cols = nr
        ntheta = polarData.length;
        nr = polarData[0].length;
    } else {
        // polarData[r_idx][theta_idx]: rows = nr, cols = ntheta
        nr = polarData.length;
        ntheta = polarData[0].length;
    }

    // Determine number of repetitions
    const N = fullModel ? Math.max(1, fullModelMultiplier) : 1;

    // Create output grid
    const resolution = Math.max(nr, ntheta) * 2; // Higher resolution for interpolation
    const gridSize = 2 * r_o;
    const dx = gridSize / resolution;
    const dy = gridSize / resolution;

    // Create 1D arrays for x and y coordinates (in mm)
    const x = Array.from({ length: resolution }, (_, j) => (-r_o + j * dx) * 1000);
    const y = Array.from({ length: resolution }, (_, i) => (-r_o + i * dy) * 1000);
    const z = [];

    for (let i = 0; i < resolution; i++) {
        const row_z = [];
        const py = -r_o + i * dy; // in meters

        for (let j = 0; j < resolution; j++) {
            const px = -r_o + j * dx; // in meters

            // Convert to polar
            const r = Math.sqrt(px * px + py * py);
            let theta = Math.atan2(py, px);
            if (theta < 0) theta += 2 * Math.PI;

            // Check if within valid range
            if (r < r_i || r > r_o) {
                row_z.push(null); // Outside domain
                continue;
            }

            // Map theta to sector
            if (fullModel) {
                // Map theta to original sector [0, thetaRange]
                const sectorAngle = 2 * Math.PI / N;
                theta = theta % sectorAngle;
            } else {
                // Single arc
                if (theta > thetaRange) {
                    row_z.push(null);
                    continue;
                }
            }

            // Interpolate from polar data
            const r_idx = (r - r_i) / (r_o - r_i) * (nr - 1);
            const theta_idx = theta / thetaRange * (ntheta - 1);

            // Bilinear interpolation with periodic/anti-periodic BC support
            // Use harmonic mean for permeability (series magnetic circuit), arithmetic mean otherwise
            const value = useHarmonicMean
                ? bilinearInterpolateHarmonic(polarData, theta_idx, r_idx, thetaPeriodic, thetaAntiperiodic, r_orientation)
                : bilinearInterpolate(polarData, theta_idx, r_idx, thetaPeriodic, thetaAntiperiodic, r_orientation);
            row_z.push(value);
        }

        z.push(row_z);
    }

    return { x, y, z };
}

/**
 * Bilinear interpolation for 2D array with periodic/anti-periodic BC support
 * @param {Array<Array<number>>} data - 2D array [ntheta][nr] or [nr][ntheta] depending on r_orientation
 * @param {number} theta_idx - Theta index (fractional)
 * @param {number} r_idx - R index (fractional)
 * @param {boolean} thetaPeriodic - If true, wrap theta index periodically
 * @param {boolean} thetaAntiperiodic - If true, apply sign flip when crossing theta boundary
 * @param {string} r_orientation - 'horizontal' (data[theta][r]) or 'vertical' (data[r][theta])
 * @returns {number} - Interpolated value
 */
function bilinearInterpolate(data, theta_idx, r_idx, thetaPeriodic = false, thetaAntiperiodic = false, r_orientation = 'horizontal') {
    // Safety checks
    if (!data || data.length === 0 || !data[0] || data[0].length === 0) {
        return 0;
    }

    let ntheta, nr;
    if (r_orientation === 'horizontal') {
        // data[theta_idx][r_idx]: rows = ntheta, cols = nr
        ntheta = data.length;
        nr = data[0].length;
    } else {
        // data[r_idx][theta_idx]: rows = nr, cols = ntheta
        nr = data.length;
        ntheta = data[0].length;
    }

    // Clamp r index to valid range
    r_idx = Math.max(0, Math.min(nr - 1.001, r_idx));

    // Handle theta index based on periodicity
    let crossesBoundary = false;
    let i0, i1, dt;

    if (thetaPeriodic) {
        // Wrap theta index periodically
        theta_idx = ((theta_idx % ntheta) + ntheta) % ntheta;
        i0 = Math.floor(theta_idx);
        i1 = (i0 + 1) % ntheta;
        dt = theta_idx - i0;
        // Check if interpolation crosses the theta boundary
        crossesBoundary = (i1 < i0);
    } else {
        // Clamp theta index
        theta_idx = Math.max(0, Math.min(ntheta - 1.001, theta_idx));
        i0 = Math.floor(theta_idx);
        i1 = Math.min(i0 + 1, ntheta - 1);
        dt = theta_idx - i0;
    }

    const j0 = Math.floor(r_idx);
    const j1 = Math.min(j0 + 1, nr - 1);
    const dr = r_idx - j0;

    // Get corner values with safety checks (handle r_orientation)
    let v00, v01, v10, v11;
    if (r_orientation === 'horizontal') {
        // data[theta_idx][r_idx]
        v00 = (data[i0] && data[i0][j0] !== undefined) ? data[i0][j0] : 0;
        v01 = (data[i0] && data[i0][j1] !== undefined) ? data[i0][j1] : 0;
        v10 = (data[i1] && data[i1][j0] !== undefined) ? data[i1][j0] : 0;
        v11 = (data[i1] && data[i1][j1] !== undefined) ? data[i1][j1] : 0;
    } else {
        // data[r_idx][theta_idx]
        v00 = (data[j0] && data[j0][i0] !== undefined) ? data[j0][i0] : 0;
        v01 = (data[j1] && data[j1][i0] !== undefined) ? data[j1][i0] : 0;
        v10 = (data[j0] && data[j0][i1] !== undefined) ? data[j0][i1] : 0;
        v11 = (data[j1] && data[j1][i1] !== undefined) ? data[j1][i1] : 0;
    }

    // Apply sign flip for anti-periodic BC when crossing boundary
    if (thetaAntiperiodic && crossesBoundary) {
        v10 = -v10;
        v11 = -v11;
    }

    // Bilinear interpolation
    const v0 = v00 * (1 - dr) + v01 * dr;  // at theta=i0
    const v1 = v10 * (1 - dr) + v11 * dr;  // at theta=i1

    return v0 * (1 - dt) + v1 * dt;
}

/**
 * Bilinear interpolation using harmonic mean (for permeability in series magnetic circuits)
 * Formula: 1/μ_eff = (1-t)/μ_A + t/μ_B  =>  μ_eff = 1 / ((1-t)/μ_A + t/μ_B)
 * @param {Array<Array<number>>} data - 2D array [ntheta][nr] or [nr][ntheta] depending on r_orientation
 * @param {number} theta_idx - Theta index (fractional)
 * @param {number} r_idx - R index (fractional)
 * @param {boolean} thetaPeriodic - If true, wrap theta index periodically
 * @param {boolean} thetaAntiperiodic - If true, apply sign flip when crossing theta boundary
 * @param {string} r_orientation - 'horizontal' (data[theta][r]) or 'vertical' (data[r][theta])
 * @returns {number} - Interpolated value using harmonic mean
 */
function bilinearInterpolateHarmonic(data, theta_idx, r_idx, thetaPeriodic = false, thetaAntiperiodic = false, r_orientation = 'horizontal') {
    // Safety checks
    if (!data || data.length === 0 || !data[0] || data[0].length === 0) {
        return 1.0; // Default to mu_r = 1 (air) if no data
    }

    let ntheta, nr;
    if (r_orientation === 'horizontal') {
        // data[theta_idx][r_idx]: rows = ntheta, cols = nr
        ntheta = data.length;
        nr = data[0].length;
    } else {
        // data[r_idx][theta_idx]: rows = nr, cols = ntheta
        nr = data.length;
        ntheta = data[0].length;
    }

    // Clamp r index to valid range
    r_idx = Math.max(0, Math.min(nr - 1.001, r_idx));

    // Handle theta index based on periodicity
    let crossesBoundary = false;
    let i0, i1, dt;

    if (thetaPeriodic) {
        // Wrap theta index periodically
        theta_idx = ((theta_idx % ntheta) + ntheta) % ntheta;
        i0 = Math.floor(theta_idx);
        i1 = (i0 + 1) % ntheta;
        dt = theta_idx - i0;
        // Check if interpolation crosses the theta boundary
        crossesBoundary = (i1 < i0);
    } else {
        // Clamp theta index
        theta_idx = Math.max(0, Math.min(ntheta - 1.001, theta_idx));
        i0 = Math.floor(theta_idx);
        i1 = Math.min(i0 + 1, ntheta - 1);
        dt = theta_idx - i0;
    }

    const j0 = Math.floor(r_idx);
    const j1 = Math.min(j0 + 1, nr - 1);
    const dr = r_idx - j0;

    // Get corner values with safety checks (handle r_orientation)
    let v00, v01, v10, v11;
    if (r_orientation === 'horizontal') {
        // data[theta_idx][r_idx]
        v00 = (data[i0] && data[i0][j0] !== undefined) ? data[i0][j0] : 1.0;
        v01 = (data[i0] && data[i0][j1] !== undefined) ? data[i0][j1] : 1.0;
        v10 = (data[i1] && data[i1][j0] !== undefined) ? data[i1][j0] : 1.0;
        v11 = (data[i1] && data[i1][j1] !== undefined) ? data[i1][j1] : 1.0;
    } else {
        // data[r_idx][theta_idx]
        v00 = (data[j0] && data[j0][i0] !== undefined) ? data[j0][i0] : 1.0;
        v01 = (data[j1] && data[j1][i0] !== undefined) ? data[j1][i0] : 1.0;
        v10 = (data[j0] && data[j0][i1] !== undefined) ? data[j0][i1] : 1.0;
        v11 = (data[j1] && data[j1][i1] !== undefined) ? data[j1][i1] : 1.0;
    }

    // Apply sign flip for anti-periodic BC when crossing boundary
    // Note: Harmonic mean doesn't work with negative values, so we take absolute values
    // and restore sign at the end (though this is unusual for permeability)
    let signFlip = 1.0;
    if (thetaAntiperiodic && crossesBoundary) {
        signFlip = -1.0;
        v10 = Math.abs(v10);
        v11 = Math.abs(v11);
    }

    // Ensure no zero or negative values (permeability must be positive)
    const epsilon = 1e-10;
    v00 = Math.max(epsilon, Math.abs(v00));
    v01 = Math.max(epsilon, Math.abs(v01));
    v10 = Math.max(epsilon, Math.abs(v10));
    v11 = Math.max(epsilon, Math.abs(v11));

    // Harmonic mean interpolation in r direction
    // 1/v0 = (1-dr)/v00 + dr/v01
    const v0 = 1.0 / ((1.0 - dr) / v00 + dr / v01);  // at theta=i0
    // 1/v1 = (1-dr)/v10 + dr/v11
    const v1 = 1.0 / ((1.0 - dr) / v10 + dr / v11);  // at theta=i1

    // Harmonic mean interpolation in theta direction
    // 1/result = (1-dt)/v0 + dt/v1
    const result = 1.0 / ((1.0 - dt) / v0 + dt / v1);

    return result * signFlip;
}
