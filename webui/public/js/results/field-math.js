// Magnetic field from the vector potential, and array helpers.
import { AppState } from '../core/state.js';

/**
 * Flip 2D array vertically (convert from analysis coordinate system y-up to image coordinate system y-down)
 * @param {Array<Array<number>>} data - 2D array
 * @returns {Array<Array<number>>} - Flipped 2D array
 */
export function flipVertical(data) {
    if (!data || !Array.isArray(data) || data.length === 0) {
        return data;
    }
    // Clone and reverse array (do not modify original data)
    return data.slice().reverse();
}

// Helper: Harmonic mean interpolation of μ at inactive cells
// Two-pass approach:
//   Pass 1: 1D harmonic interpolation along x for inactive cells on active rows
//   Pass 2: Column-wise Hermite (C^1) interpolation in y for inactive rows
// Returns a new 2D array with interpolated values (does not modify input)
function interpolateMuHarmonic(Mu, activeMask) {
    const rows = Mu.length;
    const cols = Mu[0].length;
    const result = Mu.map(row => [...row]);

    // Precompute which rows have interior active cells
    const activeRowFlag = Array(rows).fill(false);
    activeRowFlag[0] = true;
    activeRowFlag[rows - 1] = true;
    for (let j = 1; j < rows - 1; j++) {
        for (let i = 1; i < cols - 1; i++) {
            if (activeMask[j][i]) { activeRowFlag[j] = true; break; }
        }
    }

    // Pass 1: 1D harmonic interpolation along x for inactive cells on active rows
    for (let j = 0; j < rows; j++) {
        if (!activeRowFlag[j]) continue;
        for (let i = 0; i < cols; i++) {
            if (activeMask[j][i]) continue;
            let il = -1, ir = -1;
            for (let ii = i - 1; ii >= 0; ii--) {
                if (activeMask[j][ii]) { il = ii; break; }
            }
            for (let ii = i + 1; ii < cols; ii++) {
                if (activeMask[j][ii]) { ir = ii; break; }
            }
            if (il >= 0 && ir >= 0 && Mu[j][il] > 0 && Mu[j][ir] > 0) {
                const t = (i - il) / (ir - il);
                result[j][i] = 1.0 / ((1 - t) / Mu[j][il] + t / Mu[j][ir]);
            } else if (il >= 0) {
                result[j][i] = Mu[j][il];
            } else if (ir >= 0) {
                result[j][i] = Mu[j][ir];
            }
        }
    }

    // Collect active row list
    const activeRowList = [];
    for (let j = 0; j < rows; j++) {
        if (activeRowFlag[j]) activeRowList.push(j);
    }

    // Pass 2: Column-wise Hermite (C^1) interpolation in y for inactive rows
    // Uses result[] values from Pass 1 (active rows now fully populated)
    if (activeRowList.length >= 2) {
        const nAR = activeRowList.length;
        for (let i = 0; i < cols; i++) {
            // Compute dμ/dy tangents at active rows (Catmull-Rom)
            const dMu_dy = new Float64Array(nAR);
            for (let k = 0; k < nAR; k++) {
                const jc = activeRowList[k];
                const jp = k > 0 ? activeRowList[k - 1] : -1;
                const jn = k < nAR - 1 ? activeRowList[k + 1] : -1;
                if (jp >= 0 && jn >= 0) {
                    dMu_dy[k] = (result[jn][i] - result[jp][i]) / (jn - jp);
                } else if (jn >= 0) {
                    dMu_dy[k] = (result[jn][i] - result[jc][i]) / (jn - jc);
                } else if (jp >= 0) {
                    dMu_dy[k] = (result[jc][i] - result[jp][i]) / (jc - jp);
                }
            }

            // Hermite fill between consecutive active rows
            for (let k = 0; k < nAR - 1; k++) {
                const j1 = activeRowList[k];
                const j2 = activeRowList[k + 1];
                if (j2 - j1 <= 1) continue;
                const span = j2 - j1;
                const mu0 = result[j1][i], mu1 = result[j2][i];
                const m0 = dMu_dy[k] * span, m1 = dMu_dy[k + 1] * span;
                for (let j = j1 + 1; j < j2; j++) {
                    const t = (j - j1) / span;
                    const t2 = t * t, t3 = t2 * t;
                    const H00 = 2 * t3 - 3 * t2 + 1;
                    const H10 = t3 - 2 * t2 + t;
                    const H01 = -2 * t3 + 3 * t2;
                    const H11 = t3 - t2;
                    result[j][i] = H00 * mu0 + H10 * m0 + H01 * mu1 + H11 * m1;
                }
            }
        }
    }

    return result;
}

// Helper: Calculate magnetic fields from Az and Mu (supports both polar and Cartesian coordinates)
// activeMask: optional 2D boolean array (same size as Az) indicating active cells for coarsening-aware differentiation
export function calculateMagneticField(
    Az,
    Mu,
    dx = 0.001,
    dy = 0.001,
    activeMask = null,
    analysisConditions = AppState.analysisConditions
) {
    const rows = Az.length;
    const cols = Az[0].length;

    const Bx = Array(rows).fill(0).map(() => Array(cols).fill(0));
    const By = Array(rows).fill(0).map(() => Array(cols).fill(0));

    // Determine coordinate system (if analysisConditions is loaded)
    const coordSystem = analysisConditions ? analysisConditions.coordinate_system : 'cartesian';

    if (coordSystem === 'polar') {
        // Polar coordinate magnetic field calculation
        const polar = analysisConditions.polar;
        // r_start=0 is valid for a full-disc polar model; use null checks,
        // not truthiness, or every such run is reported as missing conditions.
        if (!polar || polar.r_start == null || polar.r_end == null || polar.theta_range == null) {
            console.error('Polar coordinate parameters missing in analysisConditions:', analysisConditions);
            throw new Error('Polar coordinate parameters not found in conditions.json');
        }
        const r_start = polar.r_start;
        const r_end = polar.r_end;
        const r_orientation = polar.r_orientation || 'horizontal';

        // Determine nr and ntheta based on r_orientation
        let nr, ntheta;
        if (r_orientation === 'horizontal') {
            // Az[theta_idx][r_idx]: rows = ntheta, cols = nr
            nr = cols;
            ntheta = rows;
        } else {
            // Az[r_idx][theta_idx]: rows = nr, cols = ntheta
            nr = rows;
            ntheta = cols;
        }

        // Calculate dr, dtheta (use from conditions.json if available, otherwise calculate)
        const dr = analysisConditions.dr || (r_end - r_start) / (nr - 1);
        const dtheta = analysisConditions.dtheta || polar.theta_range / (ntheta - 1);

        // Determine theta boundary conditions
        const bc = analysisConditions.boundary_conditions || {};
        const thetaMinBC = bc.theta_min || {};
        const thetaMaxBC = bc.theta_max || {};
        const thetaPeriodic = (thetaMinBC.type === 'periodic' && thetaMaxBC.type === 'periodic');
        const thetaAntiperiodic = thetaPeriodic &&
            ((thetaMinBC.value !== undefined && thetaMinBC.value < 0) ||
             (thetaMaxBC.value !== undefined && thetaMaxBC.value < 0));

        // Generate r coordinate array
        const r_coords = Array(nr).fill(0).map((_, ir) => r_start + ir * dr);

        // Calculate magnetic field in polar coordinates: Br, Bθ
        const Br = Array(rows).fill(0).map(() => Array(cols).fill(0));
        const Btheta = Array(rows).fill(0).map(() => Array(cols).fill(0));

        // Helper function to get Az value at (ir, jt) with r_orientation handling
        const getAz = (ir, jt) => {
            if (r_orientation === 'horizontal') {
                return Az[jt][ir];
            } else {
                return Az[ir][jt];
            }
        };

        // Helper function to set field value at (ir, jt) with r_orientation handling
        const setField = (field, ir, jt, value) => {
            if (r_orientation === 'horizontal') {
                field[jt][ir] = value;
            } else {
                field[ir][jt] = value;
            }
        };

        // Helper: check if cell (ir, jt) is active (true when no coarsening mask)
        const getActivePolar = (ir, jt) => {
            if (!activeMask) return true;
            return r_orientation === 'horizontal' ? activeMask[jt][ir] : activeMask[ir][jt];
        };

        if (activeMask) {
            // Full-grid step=1 stencil at active cells.
            // C++ exports interpolated Az at ALL cells (active + inactive via interpolateToFullGrid),
            // so immediate ±1 neighbors are always valid. This matches the non-coarsened solver
            // behavior exactly at material boundaries, eliminating surface concentration artifacts.
            // Inactive cells remain 0; _fillInactiveScalar() fills them after Bx/By conversion.
            for (let jt = 0; jt < ntheta; jt++) {
                for (let ir = 0; ir < nr; ir++) {
                    if (!getActivePolar(ir, jt)) continue;

                    const r = r_coords[ir];
                    const safe_r = Math.max(r, 1e-15);

                    // Br = (1/r) * ∂Az/∂θ — full-grid step=1 stencil.
                    // C++ exports interpolated Az at ALL cells (active + inactive),
                    // so use immediate ±1 neighbors to match non-coarsened behavior exactly.
                    let jt_prev = jt - 1, jt_next = jt + 1;
                    if (jt_prev < 0) jt_prev = thetaPeriodic ? ntheta - 1 : -1;
                    if (jt_next >= ntheta) jt_next = thetaPeriodic ? 0 : -1;

                    let Br_val = 0;
                    if (jt_prev >= 0 && jt_next >= 0) {
                        let Az_next = getAz(ir, jt_next), Az_prev = getAz(ir, jt_prev);
                        if (thetaAntiperiodic) {
                            if (jt_next < jt) Az_next = -Az_next;
                            if (jt_prev > jt) Az_prev = -Az_prev;
                        }
                        Br_val = (Az_next - Az_prev) / (2 * dtheta) / safe_r;
                    } else if (jt_next >= 0) {
                        Br_val = (getAz(ir, jt_next) - getAz(ir, jt)) / dtheta / safe_r;
                    } else if (jt_prev >= 0) {
                        Br_val = (getAz(ir, jt) - getAz(ir, jt_prev)) / dtheta / safe_r;
                    }
                    setField(Br, ir, jt, Br_val);

                    // Bθ = -∂Az/∂r — full-grid step=1 stencil (same rationale as Br).
                    const ir_prev = ir > 0 ? ir - 1 : -1;
                    const ir_next = ir < nr - 1 ? ir + 1 : -1;

                    let Btheta_val = 0;
                    if (ir_prev >= 0 && ir_next >= 0) {
                        Btheta_val = -(getAz(ir_next, jt) - getAz(ir_prev, jt)) / (2 * dr);
                    } else if (ir_next >= 0) {
                        Btheta_val = -(getAz(ir_next, jt) - getAz(ir, jt)) / dr;
                    } else if (ir_prev >= 0) {
                        Btheta_val = -(getAz(ir, jt) - getAz(ir_prev, jt)) / dr;
                    }
                    setField(Btheta, ir, jt, Btheta_val);
                }
            }
        } else {
            // Uniform grid (no coarsening)
            for (let jt = 0; jt < ntheta; jt++) {
                for (let ir = 0; ir < nr; ir++) {
                    const r = r_coords[ir];
                    const safe_r = Math.max(r, 1e-15);

                    // Br = (1/r) * ∂Az/∂θ
                    let jt_next, jt_prev;
                    let Az_next, Az_prev;

                    if (thetaPeriodic) {
                        jt_next = (jt + 1) % ntheta;
                        jt_prev = (jt - 1 + ntheta) % ntheta;
                        Az_next = getAz(ir, jt_next);
                        Az_prev = getAz(ir, jt_prev);
                        if (thetaAntiperiodic) {
                            if (jt === ntheta - 1) Az_next = -Az_next;
                            if (jt === 0) Az_prev = -Az_prev;
                        }
                    } else {
                        if (jt === 0) {
                            jt_next = 1; jt_prev = 0;
                        } else if (jt === ntheta - 1) {
                            jt_next = ntheta - 1; jt_prev = ntheta - 2;
                        } else {
                            jt_next = jt + 1; jt_prev = jt - 1;
                        }
                        Az_next = getAz(ir, jt_next);
                        Az_prev = getAz(ir, jt_prev);
                    }

                    const denom = (jt === 0 || jt === ntheta - 1) && !thetaPeriodic ? dtheta : (2 * dtheta);
                    setField(Br, ir, jt, (Az_next - Az_prev) / denom / safe_r);

                    // Bθ = -∂Az/∂r
                    let dAz_dr = 0;
                    if (ir === 0) {
                        dAz_dr = (getAz(1, jt) - getAz(0, jt)) / dr;
                    } else if (ir === nr - 1) {
                        dAz_dr = (getAz(nr-1, jt) - getAz(nr-2, jt)) / dr;
                    } else {
                        dAz_dr = (getAz(ir+1, jt) - getAz(ir-1, jt)) / (2 * dr);
                    }
                    setField(Btheta, ir, jt, -dAz_dr);
                }
            }
        }

        // Polar → Cartesian transformation (for visualization)
        // Physical coordinates: x = r*cos(θ), y = r*sin(θ)
        // Field transformation: Bx = Br*cos(θ) - Bθ*sin(θ), By = Br*sin(θ) + Bθ*cos(θ)
        for (let jt = 0; jt < ntheta; jt++) {
            const theta = jt * dtheta;
            const cos_theta = Math.cos(theta);
            const sin_theta = Math.sin(theta);

            for (let ir = 0; ir < nr; ir++) {
                let Br_val, Btheta_val;
                if (r_orientation === 'horizontal') {
                    Br_val = Br[jt][ir];
                    Btheta_val = Btheta[jt][ir];
                    Bx[jt][ir] = Br_val * cos_theta - Btheta_val * sin_theta;
                    By[jt][ir] = Br_val * sin_theta + Btheta_val * cos_theta;
                } else {
                    Br_val = Br[ir][jt];
                    Btheta_val = Btheta[ir][jt];
                    Bx[ir][jt] = Br_val * cos_theta - Btheta_val * sin_theta;
                    By[ir][jt] = Br_val * sin_theta + Btheta_val * cos_theta;
                }
            }
        }
    } else if (activeMask) {
        // Cartesian with coarsening: full-grid step=1 stencil.
        // C++ exports interpolated Az at ALL cells (active + inactive via interpolateToFullGrid),
        // so use immediate ±1 neighbors to match non-coarsened behavior at material boundaries.
        const bc = analysisConditions ? analysisConditions.boundary_conditions : null;
        const x_periodic = bc && bc.left && bc.right &&
                          bc.left.type === 'periodic' && bc.right.type === 'periodic';
        const y_periodic = bc && bc.bottom && bc.top &&
                          bc.bottom.type === 'periodic' && bc.top.type === 'periodic';

        for (let j = 0; j < rows; j++) {
            for (let i = 0; i < cols; i++) {
                if (!activeMask[j][i]) continue;

                // Bx = ∂Az/∂y — full-grid step=1 stencil
                let j_prev = j - 1, j_next = j + 1;
                if (j_prev < 0) j_prev = y_periodic ? rows - 1 : -1;
                if (j_next >= rows) j_next = y_periodic ? 0 : -1;

                if (j_prev >= 0 && j_next >= 0) {
                    Bx[j][i] = (Az[j_next][i] - Az[j_prev][i]) / (2 * dy);
                } else if (j_next >= 0) {
                    Bx[j][i] = (Az[j_next][i] - Az[j][i]) / dy;
                } else if (j_prev >= 0) {
                    Bx[j][i] = (Az[j][i] - Az[j_prev][i]) / dy;
                }

                // By = -∂Az/∂x — full-grid step=1 stencil
                let i_prev = i - 1, i_next = i + 1;
                if (i_prev < 0) i_prev = x_periodic ? cols - 1 : -1;
                if (i_next >= cols) i_next = x_periodic ? 0 : -1;

                if (i_prev >= 0 && i_next >= 0) {
                    By[j][i] = -(Az[j][i_next] - Az[j][i_prev]) / (2 * dx);
                } else if (i_next >= 0) {
                    By[j][i] = -(Az[j][i_next] - Az[j][i]) / dx;
                } else if (i_prev >= 0) {
                    By[j][i] = -(Az[j][i] - Az[j][i_prev]) / dx;
                }
            }
        }

        // Inactive cells: Bx/By left as 0 (initialized value).
        // |B|/|H| magnitudes are computed at active cells, then _fillInactiveScalar()
        // interpolates the scalar values directly — avoids vector-component artifacts.
    } else {
        // Cartesian coordinate magnetic field calculation (standard uniform grid)
        const bc = analysisConditions ? analysisConditions.boundary_conditions : null;
        const x_periodic = bc && bc.left && bc.right &&
                          bc.left.type === 'periodic' && bc.right.type === 'periodic';
        const y_periodic = bc && bc.bottom && bc.top &&
                          bc.bottom.type === 'periodic' && bc.top.type === 'periodic';

        for (let j = 0; j < rows; j++) {
            for (let i = 0; i < cols; i++) {
                // Bx = ∂Az/∂y
                if (j === 0) {
                    if (y_periodic) {
                        Bx[j][i] = (Az[1][i] - Az[rows-1][i]) / (2 * dy);
                    } else {
                        Bx[j][i] = (Az[1][i] - Az[0][i]) / dy;
                    }
                } else if (j === rows - 1) {
                    if (y_periodic) {
                        Bx[j][i] = (Az[0][i] - Az[rows-2][i]) / (2 * dy);
                    } else {
                        Bx[j][i] = (Az[rows-1][i] - Az[rows-2][i]) / dy;
                    }
                } else {
                    Bx[j][i] = (Az[j+1][i] - Az[j-1][i]) / (2 * dy);
                }

                // By = -∂Az/∂x
                if (i === 0) {
                    if (x_periodic) {
                        By[j][i] = -(Az[j][1] - Az[j][cols-1]) / (2 * dx);
                    } else {
                        By[j][i] = -(Az[j][1] - Az[j][0]) / dx;
                    }
                } else if (i === cols - 1) {
                    if (x_periodic) {
                        By[j][i] = -(Az[j][0] - Az[j][cols-2]) / (2 * dx);
                    } else {
                        By[j][i] = -(Az[j][cols-1] - Az[j][cols-2]) / dx;
                    }
                } else {
                    By[j][i] = -(Az[j][i+1] - Az[j][i-1]) / (2 * dx);
                }
            }
        }
    }

    // H = B / μ (use harmonic-mean-interpolated μ for coarsened grids)
    const MuFinal = activeMask ? interpolateMuHarmonic(Mu, activeMask) : Mu;
    const Hx = Bx.map((row, j) => row.map((val, i) => val / MuFinal[j][i]));
    const Hy = By.map((row, j) => row.map((val, i) => val / MuFinal[j][i]));

    // Fill inactive cells for all field arrays using Gauss-Seidel diffusion.
    // Components (Bx, By, Hx, Hy) are filled for Line Profile vector decomposition.
    // Magnitudes (B, H) are filled separately from scalar values to avoid
    // vector-component artifacts (interpolating |B| ≠ |interpolated B|).
    if (activeMask) {
        _fillInactiveScalar(Bx, activeMask);
        _fillInactiveScalar(By, activeMask);
        _fillInactiveScalar(Hx, activeMask);
        _fillInactiveScalar(Hy, activeMask);
    }

    const B = Bx.map((row, j) => row.map((val, i) => Math.sqrt(val**2 + By[j][i]**2)));
    const H = Hx.map((row, j) => row.map((val, i) => Math.sqrt(val**2 + Hy[j][i]**2)));

    return { Bx, By, B, Hx, Hy, H };
}

// Interpolate inactive cells using iterative Gauss-Seidel diffusion.
// Same algorithm as Plotly's interp2d (connectgaps) but without Plotly overhead.
// Phase 1: Flood-fill nulls from active cell boundaries (neighbor averaging).
// Phase 2: Relaxation sweeps to smooth (active cells pinned).
// Operates on scalar values (|B|, |H|, Az) to avoid vector-component artifacts.
function _fillInactiveScalar(data, mask) {
    const rows = data.length;
    const cols = data[0].length;

    // Mark inactive cells as null (distinguishes "unfilled" from "value = 0")
    for (let j = 0; j < rows; j++) {
        for (let i = 0; i < cols; i++) {
            if (!mask[j][i]) data[j][i] = null;
        }
    }

    // Phase 1: Iterative flood-fill from active cells outward
    // Each iteration fills cells adjacent to already-filled cells.
    // For coarsening ratio R, needs ~R iterations to reach all cells.
    for (let iter = 0; iter < 100; iter++) {
        let filled = 0;
        for (let j = 0; j < rows; j++) {
            for (let i = 0; i < cols; i++) {
                if (data[j][i] !== null) continue;
                let sum = 0, n = 0;
                if (j > 0 && data[j - 1][i] !== null) { sum += data[j - 1][i]; n++; }
                if (j < rows - 1 && data[j + 1][i] !== null) { sum += data[j + 1][i]; n++; }
                if (i > 0 && data[j][i - 1] !== null) { sum += data[j][i - 1]; n++; }
                if (i < cols - 1 && data[j][i + 1] !== null) { sum += data[j][i + 1]; n++; }
                if (n > 0) { data[j][i] = sum / n; filled++; }
            }
        }
        if (filled === 0) break;
    }

    // Phase 2: Gauss-Seidel relaxation to smooth (active cells pinned)
    // Converges quickly for small gaps between active cells.
    for (let iter = 0; iter < 10; iter++) {
        for (let j = 1; j < rows - 1; j++) {
            for (let i = 1; i < cols - 1; i++) {
                if (mask[j][i]) continue;
                data[j][i] = (data[j - 1][i] + data[j + 1][i] +
                              data[j][i - 1] + data[j][i + 1]) * 0.25;
            }
        }
    }
}
