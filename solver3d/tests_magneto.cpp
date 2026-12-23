// Gates for the prototype edge-element magnetostatic solver (design V1/V2/V4/V5).
#include "force.h"
#include "krylov.h"
#include "magneto.h"
#include <cmath>
#include <cstdlib>
#include <iostream>

using namespace omfdm::d3;
namespace {
const double pi = 3.14159265358979323846;
const double mu0 = 4e-7 * pi;
int failures = 0;
void check(bool ok, const std::string& what, double value = NAN, double limit = NAN) {
    std::cout << (ok ? "  ok   " : "  FAIL ") << what;
    if (!std::isnan(value)) std::cout << "  value=" << value;
    if (!std::isnan(limit)) std::cout << "  limit=" << limit;
    std::cout << '\n';
    if (!ok) ++failures;
}

MagnetoModel uniform(Index cells, Vec h, double nu) {
    MagnetoModel m;
    m.cells = cells;
    m.spacing = h;
    m.nu.assign(CubicalComplex::count(cells), nu);
    return m;
}
double relativeDifference(const std::vector<Vec>& x, const std::vector<Vec>& y) {
    double d = 0, n = 0;
    for (size_t i = 0; i < x.size(); ++i)
        for (int a = 0; a < 3; ++a) { d += std::pow(x[i][a] - y[i][a], 2); n += y[i][a] * y[i][a]; }
    return std::sqrt(d / n);
}

// ---- V1: manufactured solution, second-order convergence of B -------------
// A* = c sin(pi x) sin(pi y) sin(pi z) on the unit cube (tangential A = 0 on the walls).
struct Manufactured {
    Vec c{1, 2, 3};
    static double S(double x, double y, double z) { return std::sin(pi * x) * std::sin(pi * y) * std::sin(pi * z); }
    static Vec gradient(double x, double y, double z) {
        return {pi * std::cos(pi * x) * std::sin(pi * y) * std::sin(pi * z), pi * std::sin(pi * x) * std::cos(pi * y) * std::sin(pi * z),
                pi * std::sin(pi * x) * std::sin(pi * y) * std::cos(pi * z)};
    }
    Vec B(double x, double y, double z) const {
        auto g = gradient(x, y, z);
        return {g[1] * c[2] - g[2] * c[1], g[2] * c[0] - g[0] * c[2], g[0] * c[1] - g[1] * c[0]};
    }
    // J = curl curl A = 3 pi^2 c S + grad(c . grad S)
    Vec J(double x, double y, double z) const {
        const double s = S(x, y, z), cx = std::cos(pi * x), cy = std::cos(pi * y), cz = std::cos(pi * z);
        const double sx = std::sin(pi * x), sy = std::sin(pi * y), sz = std::sin(pi * z);
        const double hxx = -pi * pi * s, hyy = hxx, hzz = hxx;
        const double hxy = pi * pi * cx * cy * sz, hxz = pi * pi * cx * sy * cz, hyz = pi * pi * sx * cy * cz;
        return {3 * pi * pi * c[0] * s + c[0] * hxx + c[1] * hxy + c[2] * hxz, 3 * pi * pi * c[1] * s + c[0] * hxy + c[1] * hyy + c[2] * hyz,
                3 * pi * pi * c[2] * s + c[0] * hxz + c[1] * hyz + c[2] * hzz};
    }
};
double manufacturedError(int n, Preconditioner pc, int* iterations = nullptr) {
    Manufactured mf;
    auto m = uniform({n, n, n}, {1. / n, 1. / n, 1. / n}, 1.0);
    CubicalComplex cx;
    cx.cells = m.cells;
    for (int a = 0; a < 3; ++a) {
        const int u = (a + 1) % 3, w = (a + 2) % 3;
        m.current[a].resize(CubicalComplex::count(cx.edges(a)));
        CubicalComplex::each(cx.edges(a), [&](Index p) {
            double x[3] = {p[0] / double(n), p[1] / double(n), p[2] / double(n)};
            x[a] += .5 / n;
            m.current[a][CubicalComplex::index(p, cx.edges(a))] = mf.J(x[0], x[1], x[2])[a] * m.spacing[u] * m.spacing[w];
        });
    }
    MagnetoOptions o;
    o.preconditioner = pc;
    o.tolerance = 1e-11;
    auto r = solveMagnetostatic(m, o);
    if (iterations) *iterations = r.iterations;
    require(r.converged, "manufactured case did not converge");
    std::vector<Vec> ref(r.cellB.size());
    CubicalComplex::each(m.cells, [&](Index p) { ref[CubicalComplex::index(p, m.cells)] = mf.B((p[0] + .5) / n, (p[1] + .5) / n, (p[2] + .5) / n); });
    return relativeDifference(r.cellB, ref);
}

// ---- V2-type: iron layers, exact piecewise-linear A -------------------------
// H_y = 1 everywhere, B_y = 1/nu(z), A_x(z) = int B_y dz: tangential H is continuous, B jumps.
void ironLayers() {
    const int nx = 6, ny = 6, nz = 12;
    auto m = uniform({nx, ny, nz}, {.1, .1, .1}, 1.0);
    std::vector<double> nuLayer(nz, 1.0);
    for (int k = 4; k < 8; ++k) nuLayer[k] = 1e-3;
    CubicalComplex::each(m.cells, [&](Index p) { m.nu[CubicalComplex::index(p, m.cells)] = nuLayer[p[2]]; });
    std::vector<double> ax(nz + 1, 0);
    for (int k = 0; k < nz; ++k) ax[k + 1] = ax[k] + m.spacing[2] / nuLayer[k];
    m.boundaryValue = [&](int axis, const Index& p) { return axis == 0 ? ax[p[2]] * m.spacing[0] : 0.0; };
    for (auto pc : {Preconditioner::Jacobi, Preconditioner::SymmetricGaussSeidel, Preconditioner::HiptmairXu}) {
        MagnetoOptions o;
        o.preconditioner = pc;
        o.tolerance = 1e-14; // the 1e3 contrast amplifies the residual into the field
        auto r = solveMagnetostatic(m, o);
        double err = 0;
        for (int k = 0; k < nz; ++k)
            for (int j = 0; j < ny; ++j)
                for (int i = 0; i < nx; ++i) {
                    const auto& B = r.cellB[CubicalComplex::index({i, j, k}, m.cells)];
                    err = std::max({err, std::abs(B[0]), std::abs(B[2]), std::abs(B[1] - 1 / nuLayer[k]) * nuLayer[k]});
                }
        check(r.converged && err < 1e-8, std::string("iron layers, contrast 1e3, exact B (") + name(pc) + ")", err, 1e-8);
    }
}

// ---- V4-type: uniformly magnetised cube, on-axis field (closed form) -------
double cubeAxisField(double M, double a, double z) { // z from the top face
    auto term = [&](double d) { return std::atan(a * a / (2 * d * std::sqrt(4 * d * d + 2 * a * a))); };
    return mu0 * M / pi * (term(z) - term(z + a));
}
double magnetCube(int n, int cubeCells, double* worst, bool compare = false) {
    const double h = 1e-3, M = 1e6;
    auto m = uniform({n, n, n}, {h, h, h}, 1 / mu0);
    m.magnetization.assign(m.nu.size(), Vec{});
    const int lo = (n - cubeCells) / 2, hi = lo + cubeCells;
    CubicalComplex::each(m.cells, [&](Index p) {
        if (p[0] >= lo && p[0] < hi && p[1] >= lo && p[1] < hi && p[2] >= lo && p[2] < hi) m.magnetization[CubicalComplex::index(p, m.cells)] = {0, 0, M};
    });
    MagnetoOptions o;
    o.tolerance = 1e-10;
    auto r = solveMagnetostatic(m, o);
    require(r.converged, "magnet case did not converge");
    std::cout << "    " << name(o.preconditioner) << ": " << r.iterations << " iterations, setup " << r.setupSeconds << " s, solve " << r.solveSeconds << " s, " << r.unknowns << " unknowns\n";
    if (compare) {
        o.preconditioner = Preconditioner::Jacobi;
        auto j = solveMagnetostatic(m, o);
        std::cout << "    " << name(o.preconditioner) << ": " << j.iterations << " iterations, solve " << j.solveSeconds << " s\n";
        check(j.converged && r.iterations * 2 < j.iterations, "Hiptmair-Xu needs less than half the iterations of Jacobi on a rough source", r.iterations, j.iterations / 2.0);
    }
    const double a = cubeCells * h;
    double w = 0;
    for (double zFrac : {.5, 1.0}) {
        const int k = hi + int(std::lround(zFrac * cubeCells)) - 1; // cell centre zFrac*a above the top face (+ half cell)
        double bz = 0;
        for (int dj : {-1, 0})
            for (int di : {-1, 0}) bz += r.cellB[CubicalComplex::index({n / 2 + di, n / 2 + dj, k}, m.cells)][2] / 4;
        const double zc = (k + .5 - hi) * h;
        const double exact = cubeAxisField(M, a, zc);
        const double rel = std::abs(bz - exact) / exact;
        w = std::max(w, rel);
        std::cout << "    n=" << n << " cube=" << cubeCells << " z=" << zc * 1e3 << "mm  B_z=" << bz << " exact=" << exact << " rel=" << rel << '\n';
    }
    *worst = w;
    return r.divergenceB;
}

// ---- V1-type: square current loop, field at the centre ----------------------
double loopCenterError(int n, int side) {
    const double h = 1e-3, I = 100;
    auto m = uniform({n, n, n}, {h, h, h}, 1 / mu0);
    CubicalComplex cx;
    cx.cells = m.cells;
    for (int a = 0; a < 3; ++a) m.current[a].assign(CubicalComplex::count(cx.edges(a)), 0.0);
    const int i1 = n / 2 - side / 2, i2 = i1 + side, k0 = n / 2;
    for (int i = i1; i < i2; ++i) {
        m.current[0][CubicalComplex::index({i, i1, k0}, cx.edges(0))] += I;
        m.current[0][CubicalComplex::index({i, i2, k0}, cx.edges(0))] -= I;
        m.current[1][CubicalComplex::index({i2, i, k0}, cx.edges(1))] += I;
        m.current[1][CubicalComplex::index({i1, i, k0}, cx.edges(1))] -= I;
    }
    MagnetoOptions o;
    o.tolerance = 1e-10;
    auto r = solveMagnetostatic(m, o);
    require(r.converged, "loop case did not converge");
    const int c = n / 2;
    double bz = 0;
    for (int dj : {-1, 0})
        for (int di : {-1, 0}) bz += r.cellB[CubicalComplex::index({c + di, c + dj, k0}, m.cells)][2] / 4 / 2 + r.cellB[CubicalComplex::index({c + di, c + dj, k0 - 1}, m.cells)][2] / 4 / 2;
    const double exact = 2 * std::sqrt(2.0) * mu0 * I / (pi * side * h);
    std::cout << "    n=" << n << " side=" << side << " B_center=" << bz << " exact=" << exact << " rel=" << (bz - exact) / exact << '\n';
    return std::abs(bz - exact) / exact;
}
// ---- P2-type: saturating iron core in a current loop ------------------------
// mu(B) = mu0 (1 + (muR - 1) / (1 + (B/Bs)^2)): high permeability that decays to mu0 in saturation.
void saturation() {
    const int n = 32;
    const double h = 1e-3, muR = 2000, Bs = 0.8;
    auto make = [&](double amps) {
        auto m = uniform({n, n, n}, {h, h, h}, 1 / mu0);
        CubicalComplex cx;
        cx.cells = m.cells;
        for (int a = 0; a < 3; ++a) m.current[a].assign(CubicalComplex::count(cx.edges(a)), 0.0);
        const int i1 = n / 8, i2 = n - n / 8, k0 = n / 2;
        for (int i = i1; i < i2; ++i) {
            m.current[0][CubicalComplex::index({i, i1, k0}, cx.edges(0))] += amps;
            m.current[0][CubicalComplex::index({i, i2, k0}, cx.edges(0))] -= amps;
            m.current[1][CubicalComplex::index({i2, i, k0}, cx.edges(1))] += amps;
            m.current[1][CubicalComplex::index({i1, i, k0}, cx.edges(1))] -= amps;
        }
        return m;
    };
    std::vector<char> iron(CubicalComplex::count(Index{n, n, n}), 0);
    CubicalComplex::each({n, n, n}, [&](Index p) {
        if (p[0] >= n / 4 && p[0] < n - n / 4 && p[1] >= n / 4 && p[1] < n - n / 4 && p[2] >= n / 4 && p[2] < n - n / 4) iron[CubicalComplex::index(p, {n, n, n})] = 1;
    });
    auto meanIronB = [&](const std::vector<Vec>& B) {
        double s = 0; size_t c = 0;
        for (size_t i = 0; i < B.size(); ++i) if (iron[i]) { s += std::sqrt(B[i][0] * B[i][0] + B[i][1] * B[i][1] + B[i][2] * B[i][2]); ++c; }
        return s / c;
    };
    NonlinearOptions o;
    o.linear.tolerance = 1e-10;
    o.nu = [&](size_t c, double b2) { return iron[c] ? 1 / (mu0 * (1 + (muR - 1) / (1 + b2 / (Bs * Bs)))) : 1 / mu0; };
    double previous = 0;
    for (double amps : {2.0, 200.0, 4000.0}) {
        auto m = make(amps);
        CubicalComplex::each({n, n, n}, [&](Index p) { auto i = CubicalComplex::index(p, {n, n, n}); if (iron[i]) m.nu[i] = 1 / (mu0 * muR); });
        auto r = solveNonlinear(m, o);
        double fixed = 0; // distance from the fixed point nu = nu(|B|)
        for (size_t c = 0; c < r.reluctivity.size(); ++c) {
            const Vec& B = r.field.cellB[c];
            fixed = std::max(fixed, std::abs(r.reluctivity[c] - o.nu(c, B[0] * B[0] + B[1] * B[1] + B[2] * B[2])) / r.reluctivity[c]);
        }
        const double bi = meanIronB(r.field.cellB);
        std::cout << "    I=" << amps << " A: iron <|B|>=" << bi << " T, " << r.iterations << " Picard iterations, " << r.linearIterations << " CG iterations, fixed-point defect " << fixed << '\n';
        check(r.converged, "Picard converges at " + std::to_string(int(amps)) + " A");
        check(fixed < 1e-4, "fixed point nu = nu(|B|) holds", fixed, 1e-4);
        check(r.field.divergenceB < 1e-12, "div B = 0 with nonlinear nu", r.field.divergenceB, 1e-12);
        if (previous > 0) check(bi > previous, "iron B grows with current");
        previous = bi;
    }
}

// ---- P3-type: Maxwell-stress force between two magnetised cubes --------------
// Pair force by Maxwell surface and by virtual work at a given resolution (cube 6*scale cells).
struct PairForces { double maxwell, upper, lower, balance; };
PairForces pairForces(int scale) {
    const int a = 6 * scale, gap = 18 * scale, n = 72 * scale;
    const double h = 1e-3 / scale, M = 1e6;
    auto m = uniform({n, n, n}, {h, h, h}, 1 / mu0);
    m.magnetization.assign(m.nu.size(), Vec{});
    std::vector<int> cls(m.nu.size(), 0);
    const int x0 = (n - a) / 2, z1 = 18 * scale, z2 = z1 + a + gap;
    for (int z : {z1, z2})
        CubicalComplex::each({a, a, a}, [&](Index p) {
            const size_t c = CubicalComplex::index({x0 + p[0], x0 + p[1], z + p[2]}, m.cells);
            m.magnetization[c] = {0, 0, M};
            cls[c] = z == z1 ? 2 : 3;
        });
    MagnetoOptions o;
    o.tolerance = 1e-10;
    auto r = solveMagnetostatic(m, o);
    require(r.converged, "pair did not converge");
    double sc = 0;
    const int margin = 3 * scale;
    const Vec fm = maxwellForce(m, r, {x0 - margin, x0 - margin, z2 - margin}, {x0 + a + margin, x0 + a + margin, z2 + a + margin}, 1 / mu0, &sc);
    VirtualWorkOptions vo;
    vo.wallAxis[0] = vo.wallAxis[1] = vo.wallAxis[2] = true;
    const auto vw = partitionVirtualWork(m, r, cls, 2, vo);
    vo.wallAxis[0] = vo.wallAxis[1] = vo.wallAxis[2] = false;
    const auto free = partitionVirtualWork(m, r, cls, 2, vo);
    return {fm[2], vw[1].force[2], vw[0].force[2], std::abs(free[0].force[2] + free[1].force[2]) / std::abs(free[1].force[2])};
}

void magnetPairForce() {
    const int n = 72, a = 6, gap = 18; // same cube/box ratios as a=8 in 96^3
    const double h = 1e-3, M = 1e6;
    auto m = uniform({n, n, n}, {h, h, h}, 1 / mu0);
    m.magnetization.assign(m.nu.size(), Vec{});
    const int x0 = (n - a) / 2, z1 = 18, z2 = z1 + a + gap;
    for (int z : {z1, z2})
        CubicalComplex::each({a, a, a}, [&](Index p) { m.magnetization[CubicalComplex::index({x0 + p[0], x0 + p[1], z + p[2]}, m.cells)] = {0, 0, M}; });
    MagnetoOptions o;
    o.tolerance = 1e-10;
    auto r = solveMagnetostatic(m, o);
    require(r.converged, "pair did not converge");
    double scale1 = 0, scale2 = 0, scaleSelf = 0;
    const int margin = 3;
    auto box = [&](int z, Index* lo, Index* hi) { *lo = {x0 - margin, x0 - margin, z - margin}; *hi = {x0 + a + margin, x0 + a + margin, z + a + margin}; };
    Index lo1, hi1, lo2, hi2;
    box(z1, &lo1, &hi1);
    box(z2, &lo2, &hi2);
    const Vec f1 = maxwellForce(m, r, lo1, hi1, 1 / mu0, &scale1), f2 = maxwellForce(m, r, lo2, hi2, 1 / mu0, &scale2);
    const double mom = M * std::pow(a * h, 3), dist = (a + gap) * h;
    const double dipole = 3 * mu0 * mom * mom / (2 * pi * std::pow(dist, 4));
    std::cout << "    F on upper cube (z) = " << f2[2] << " N, on lower = " << f1[2] << " N, dipole-dipole estimate = " << dipole << " N\n";
    std::cout << "    transverse |Fx|,|Fy| on upper = " << std::abs(f2[0]) << ", " << std::abs(f2[1]) << " N; stress scale " << scale2 << " N\n";
    // The walls (B_n = 0) act as mirror images, so the pair is not force free: the lower cube,
    // nearer to its wall, is pushed harder. Measured 7 % here; it shrinks with a larger box.
    check(std::abs(f1[2] + f2[2]) < 0.12 * std::abs(f2[2]), "action = reaction up to the wall images", std::abs(f1[2] + f2[2]) / std::abs(f2[2]), 0.12);
    check(f2[2] < 0 && f1[2] > 0, "same-direction magnets attract along the axis");
    check(std::abs(f2[2] - (-dipole)) < 0.15 * dipole, "agrees with the dipole-dipole estimate within 15 % (r = 4a)", std::abs(-f2[2] - dipole) / dipole, 0.15);
    check(std::abs(f2[0]) + std::abs(f2[1]) < 1e-3 * std::abs(f2[2]), "no transverse force by symmetry", (std::abs(f2[0]) + std::abs(f2[1])) / std::abs(f2[2]), 1e-3);
    // A single body feels no net force from its own field.
    auto single = m;
    for (int z = z2; z < z2 + a; ++z) CubicalComplex::each({a, a, 1}, [&](Index p) { single.magnetization[CubicalComplex::index({x0 + p[0], x0 + p[1], z}, m.cells)] = {0, 0, 0}; });
    auto rs = solveMagnetostatic(single, o);
    const Vec self = maxwellForce(single, rs, lo1, hi1, 1 / mu0, &scaleSelf);
    const double selfRatio = std::sqrt(self[0] * self[0] + self[1] * self[1] + self[2] * self[2]) / scaleSelf;
    check(selfRatio < 0.01, "self-force of an isolated magnet vanishes (net force / stress scale)", selfRatio, 0.01);
}
// ---- bridge from cell-centred current density (prepare-current output) -------
// A square ring of 2x2-cell section with uniform J carries I; compare with the filament formula
// on its centre line. Corner cells get no overlap rule: the source projection repairs the divergence.
void thickRing() {
    const int n = 48, side = 16, t = 2; // centre line side = side cells, ring section t x t cells
    const double h = 1e-3, I = 100, J = I / (t * t * h * h);
    auto m = uniform({n, n, n}, {h, h, h}, 1 / mu0);
    std::vector<Vec> density(m.nu.size(), Vec{});
    const int lo = n / 2 - side / 2 - t / 2, hi = lo + side + t, k0 = n / 2 - t / 2;
    for (int q = 0; q < t; ++q)
        for (int z = 0; z < t; ++z) {
            for (int i = lo; i < hi; ++i) { // bottom (+x) and top (-x) bars
                density[CubicalComplex::index({i, lo + q, k0 + z}, m.cells)][0] = J;
                density[CubicalComplex::index({i, hi - t + q, k0 + z}, m.cells)][0] = -J;
            }
            for (int j = lo + t; j < hi - t; ++j) { // side bars between the corners
                density[CubicalComplex::index({hi - t + q, j, k0 + z}, m.cells)][1] = J;
                density[CubicalComplex::index({lo + q, j, k0 + z}, m.cells)][1] = -J;
            }
        }
    m.current = edgeCurrentFromCellDensity(m.cells, m.spacing, density);
    MagnetoOptions o;
    o.tolerance = 1e-10;
    auto r = solveMagnetostatic(m, o);
    require(r.converged, "ring did not converge");
    const int c = n / 2;
    double bz = 0;
    for (int dj : {-1, 0})
        for (int di : {-1, 0}) bz += r.cellB[CubicalComplex::index({c + di, c + dj, k0}, m.cells)][2] / 4 / 2 + r.cellB[CubicalComplex::index({c + di, c + dj, k0 + 1}, m.cells)][2] / 4 / 2;
    const double exact = 2 * std::sqrt(2.0) * mu0 * I / (pi * side * h); // bar centre lines are `side` cells apart
    std::cout << "    B_center=" << bz << " filament on the centre line=" << exact << " rel=" << (bz - exact) / exact << "  raw source divergence=" << r.sourceDivergence << '\n';
    check(r.sourceDivergence > 1e-3, "cell-density source is not divergence free before projection", r.sourceDivergence);
    check(std::abs(bz - exact) < 0.06 * exact, "thick ring within 6 % of the filament formula", std::abs(bz - exact) / exact, 0.06);
    check(r.divergenceB < 1e-12, "div B = 0", r.divergenceB, 1e-12);
}
} // namespace

// ---- M1b: rectilinear (non-uniform) grids ----------------------------------
// Smoothly warped unit cube: node s -> s + w sin(2 pi s) / (2 pi), a different w per axis.
double warpedManufacturedError(int n, Preconditioner pc, int* iterations = nullptr) {
    Manufactured mf;
    const double warp[3] = {.30, -.25, .20};
    auto m = uniform({n, n, n}, {1. / n, 1. / n, 1. / n}, 1.0);
    for (int a = 0; a < 3; ++a)
        for (int i = 0; i <= n; ++i) {
            const double s = double(i) / n;
            m.nodes[a].push_back(s + warp[a] * std::sin(2 * pi * s) / (2 * pi));
        }
    const GridGeometry g = m.geometry();
    CubicalComplex cx;
    cx.cells = m.cells;
    for (int a = 0; a < 3; ++a) {
        const int u = (a + 1) % 3, w = (a + 2) % 3;
        m.current[a].resize(CubicalComplex::count(cx.edges(a)));
        CubicalComplex::each(cx.edges(a), [&](Index p) {
            double x[3] = {g.node[0][size_t(p[0])], g.node[1][size_t(p[1])], g.node[2][size_t(p[2])]};
            x[a] = g.centre(a, p[a]);
            m.current[a][CubicalComplex::index(p, cx.edges(a))] = mf.J(x[0], x[1], x[2])[a] * g.dual(u, p[u]) * g.dual(w, p[w]);
        });
    }
    MagnetoOptions o;
    o.preconditioner = pc;
    o.tolerance = 1e-11;
    auto r = solveMagnetostatic(m, o);
    if (iterations) *iterations = r.iterations;
    require(r.converged, "warped manufactured case did not converge");
    std::vector<Vec> ref(r.cellB.size());
    CubicalComplex::each(m.cells, [&](Index p) { ref[CubicalComplex::index(p, m.cells)] = mf.B(g.centre(0, p[0]), g.centre(1, p[1]), g.centre(2, p[2])); });
    return relativeDifference(r.cellB, ref);
}

// Iron-free block with a current loop, cells 1 x 1 x aspect: HX iterations against the aspect ratio.
int aspectIterations(double aspect, Preconditioner pc, bool* converged) {
    const int n = 24, nz = 8;
    auto m = uniform({n, n, nz}, {1e-3, 1e-3, 1e-3 * aspect}, 1 / mu0);
    CubicalComplex cx;
    cx.cells = m.cells;
    for (int a = 0; a < 3; ++a) m.current[a].assign(CubicalComplex::count(cx.edges(a)), 0.0);
    const int i1 = n / 4, i2 = n - n / 4, k0 = nz / 2;
    for (int i = i1; i < i2; ++i) {
        m.current[0][CubicalComplex::index({i, i1, k0}, cx.edges(0))] += 1;
        m.current[0][CubicalComplex::index({i, i2, k0}, cx.edges(0))] -= 1;
        m.current[1][CubicalComplex::index({i2, i, k0}, cx.edges(1))] += 1;
        m.current[1][CubicalComplex::index({i1, i, k0}, cx.edges(1))] -= 1;
    }
    // iron slab around the loop plane makes the contrast the stalled motor cases have
    CubicalComplex::each(m.cells, [&](Index p) {
        if (p[2] >= nz / 2 - 2 && p[2] < nz / 2 + 2 && p[0] >= 2 && p[0] < n - 2 && p[1] >= 2 && p[1] < n - 2) m.nu[CubicalComplex::index(p, m.cells)] = 1 / (1000 * mu0);
    });
    MagnetoOptions o;
    o.preconditioner = pc;
    o.tolerance = 1e-8;
    o.maxIterations = 1500;
    auto r = solveMagnetostatic(m, o);
    *converged = r.converged;
    return r.iterations;
}

// V4 on a grid stretched geometrically outside the inner box: same cube, fewer cells than a uniform box.
double magnetCubeStretched(int inner, int outer, double ratio, size_t* cellCount) {
    const double h = 1e-3, M = 1e6;
    const int cubeCells = 12;
    const int n = inner + 2 * outer;
    auto m = uniform({n, n, n}, {h, h, h}, 1 / mu0);
    for (int a = 0; a < 3; ++a) m.nodes[a] = stretchedNodes(0, h, inner, outer, ratio);
    m.magnetization.assign(m.nu.size(), Vec{});
    const int lo = outer + (inner - cubeCells) / 2, hi = lo + cubeCells;
    CubicalComplex::each(m.cells, [&](Index p) {
        if (p[0] >= lo && p[0] < hi && p[1] >= lo && p[1] < hi && p[2] >= lo && p[2] < hi) m.magnetization[CubicalComplex::index(p, m.cells)] = {0, 0, M};
    });
    MagnetoOptions o;
    o.tolerance = 1e-10;
    auto r = solveMagnetostatic(m, o);
    require(r.converged, "stretched magnet case did not converge");
    *cellCount = m.nu.size();
    const GridGeometry g = m.geometry();
    const double a = cubeCells * h;
    double worst = 0;
    for (int above : {6, 12}) {
        const int k = hi + above - 1;
        double bz = 0;
        for (int dj : {-1, 0})
            for (int di : {-1, 0}) bz += r.cellB[CubicalComplex::index({n / 2 + di, n / 2 + dj, k}, m.cells)][2] / 4;
        const double zc = g.centre(2, k) - g.node[2][size_t(hi)];
        const double exact = cubeAxisField(M, a, zc);
        worst = std::max(worst, std::abs(bz - exact) / exact);
    }
    return worst;
}

// ---- V3: permeable sphere in a uniform field (M4, partial volumes) ---------
// Inside a sphere of relative permeability mu_r in a uniform B0 the field is uniform,
// B_in = 3 mu_r / (mu_r + 2) B0. Mixed cells: 0 = staircase (centre sample), 1 = volume mean of mu,
// 2 = volume mean of nu, 3 = laminate with the interface normal from the sub-sample moments.
double sphereError(int radiusCells, double muR, int mixing) {
    // inner box 8R, then cells growing by 1.25 out to about 12R from the centre (wall images ~ 2 (R/12R)^3 = 0.1 %)
    const int inner = 8 * radiusCells, outer = int(std::ceil(std::log(1 + 1.6 * radiusCells) / std::log(1.25))), sub = 8;
    const double h = 1e-3, B0 = 1, R = radiusCells * h;
    const int n = inner + 2 * outer;
    auto m = uniform({n, n, n}, {h, h, h}, 1 / mu0);
    for (int a = 0; a < 3; ++a) {
        m.nodes[a] = stretchedNodes(0, h, inner, outer, 1.25);
        const double c = m.nodes[a][size_t(outer + inner / 2)];
        for (double& v : m.nodes[a]) v -= c; // sphere centre at the origin (a grid node)
    }
    const GridGeometry g = m.geometry();
    const double nuIron = 1 / (mu0 * muR), nuAir = 1 / mu0;
    if (mixing == 3 || mixing == 5) m.nuAxis.assign(m.nu.size(), Vec{nuAir, nuAir, nuAir});
    if (mixing == 5) m.nuOffDiagonal.assign(m.nu.size(), Vec{0, 0, 0});
    CubicalComplex::each(m.cells, [&](Index p) {
        const size_t c = CubicalComplex::index(p, m.cells);
        const double cx = g.centre(0, p[0]), cy = g.centre(1, p[1]), cz = g.centre(2, p[2]);
        if (std::sqrt(cx * cx + cy * cy + cz * cz) > R + 2 * h) return;
        int in = 0;
        Vec mIn{}, mOut{};
        for (int k = 0; k < sub; ++k)
            for (int j = 0; j < sub; ++j)
                for (int i = 0; i < sub; ++i) {
                    const double x = g.node[0][size_t(p[0])] + (i + .5) / sub * g.cell(0, p[0]);
                    const double y = g.node[1][size_t(p[1])] + (j + .5) / sub * g.cell(1, p[1]);
                    const double z = g.node[2][size_t(p[2])] + (k + .5) / sub * g.cell(2, p[2]);
                    const bool inside = x * x + y * y + z * z < R * R;
                    Vec& acc = inside ? mIn : mOut;
                    acc[0] += x; acc[1] += y; acc[2] += z;
                    in += inside;
                }
        const double f = double(in) / (sub * sub * sub);
        const bool centreIn = cx * cx + cy * cy + cz * cz < R * R;
        switch (mixing) {
        case 0: m.nu[c] = centreIn ? nuIron : nuAir; break;
        case 1: m.nu[c] = 1 / (f / nuIron + (1 - f) / nuAir); break;
        case 2: m.nu[c] = f * nuIron + (1 - f) * nuAir; break;
        case 5: {
            Vec normal{};
            if (in > 0 && in < sub * sub * sub)
                for (int a = 0; a < 3; ++a) normal[a] = mOut[a] / (sub * sub * sub - in) - mIn[a] / in;
            if (f == 0 || f == 1) { const double v = f == 1 ? nuIron : nuAir; m.nuAxis[c] = {v, v, v}; m.nu[c] = v; break; }
            laminateTensor(nuIron, nuAir, 1 - f, normal, m.nuAxis[c], m.nuOffDiagonal[c]);
            m.nu[c] = (m.nuAxis[c][0] + m.nuAxis[c][1] + m.nuAxis[c][2]) / 3;
            break;
        }
        case 3: {
            Vec normal{};
            if (in > 0 && in < sub * sub * sub)
                for (int a = 0; a < 3; ++a) normal[a] = mOut[a] / (sub * sub * sub - in) - mIn[a] / in;
            m.nuAxis[c] = f == 0 ? Vec{nuAir, nuAir, nuAir} : f == 1 ? Vec{nuIron, nuIron, nuIron} : laminateReluctivity(nuIron, nuAir, 1 - f, normal);
            m.nu[c] = (m.nuAxis[c][0] + m.nuAxis[c][1] + m.nuAxis[c][2]) / 3;
            break;
        }
        }
    });
    if (mixing == 4) { // per-face series/parallel of the dual edge (PBA-type)
        CubicalComplex::each(m.cells, [&](Index p) {
            const double cx = g.centre(0, p[0]), cy = g.centre(1, p[1]), cz = g.centre(2, p[2]);
            m.nu[CubicalComplex::index(p, m.cells)] = cx * cx + cy * cy + cz * cz < R * R ? nuIron : nuAir;
        });
        faceReluctanceFromSampler(m, [&](double x, double y, double z) { return x * x + y * y + z * z < R * R ? mu0 * muR : mu0; });
    }
    // Uniform B0 z from the boundary values A = B0/2 (-y, x, 0).
    m.boundaryValue = [&](int axis, const Index& p) {
        if (axis == 0) return -.5 * B0 * g.node[1][size_t(p[1])] * g.cell(0, p[0]);
        if (axis == 1) return .5 * B0 * g.node[0][size_t(p[0])] * g.cell(1, p[1]);
        return 0.0;
    };
    MagnetoOptions o;
    o.tolerance = 1e-10;
    o.maxIterations = 4000;
    auto r = solveMagnetostatic(m, o);
    require(r.converged, "sphere case did not converge");
    const double exact = 3 * muR / (muR + 2) * B0;
    double sum = 0, vol = 0;
    CubicalComplex::each(m.cells, [&](Index p) {
        const double cx = g.centre(0, p[0]), cy = g.centre(1, p[1]), cz = g.centre(2, p[2]);
        if (std::sqrt(cx * cx + cy * cy + cz * cz) > .6 * R) return;
        sum += r.cellB[CubicalComplex::index(p, m.cells)][2] * g.volume(p);
        vol += g.volume(p);
    });
    return (sum / vol - exact) / exact;
}

int main(int argc, char** argv) {
    try {
        if (argc == 4 && std::string(argv[1]) == "magnet") { double w = 0; magnetCube(std::atoi(argv[2]), std::atoi(argv[3]), &w); return 0; }
        if (argc == 4 && std::string(argv[1]) == "loop") { loopCenterError(std::atoi(argv[2]), std::atoi(argv[3])); return 0; }
        std::cout << "V1 manufactured solution (nu=1), relative L2 error of cell B\n";
        double e8 = manufacturedError(8, Preconditioner::HiptmairXu), e16 = manufacturedError(16, Preconditioner::HiptmairXu),
               e32 = manufacturedError(32, Preconditioner::HiptmairXu);
        std::cout << "    n=8: " << e8 << "  n=16: " << e16 << "  n=32: " << e32 << '\n';
        check(std::log2(e8 / e16) > 1.8 && std::log2(e16 / e32) > 1.9, "second-order convergence", std::log2(e16 / e32), 1.9);

        std::cout << "Refused inputs of the voxel path\n";
        {
            const auto refused = [](const char* expect, auto&& f) {
                try {
                    f();
                } catch (const std::exception& e) {
                    return std::string(e.what()).find(expect) != std::string::npos;
                }
                return false;
            };
            auto m = uniform({4, 4, 4}, {1e-3, 1e-3, 1e-3}, 1 / mu0);
            m.magnetization.assign(m.nu.size(), Vec{0, 0, 1e5});
            NonlinearOptions o;
            o.nu = [](size_t, double) { return NAN; };
            check(refused("material law", [&] { solveNonlinear(m, o); }), "a material law that gives no number");
            o.nu = [](size_t, double) { return 1 / mu0; };
            o.damping = 0;
            check(refused("damping", [&] { solveNonlinear(m, o); }), "damping 0, which would never change the material");
            const auto r = solveMagnetostatic(m, {});
            check(refused("inside the grid", [&] { maxwellForce(m, r, {0, 1, 1}, {3, 3, 3}, 1 / mu0); }) &&
                      refused("inside the grid", [&] { maxwellForce(m, r, {1, 1, 1}, {3, 3, 4}, 1 / mu0); }),
                  "a Maxwell box on the sides of the grid");
            const auto air = [](double, double, double) { return mu0; };
            check(refused("one sample", [&] { faceReluctanceFromSampler(m, air, 0, 8); }) && refused("one sample", [&] { faceReluctanceFromSampler(m, air, 8, 0); }) &&
                      refused("above 0", [&] { faceReluctanceFromSampler(m, [](double, double, double) { return 0.0; }); }),
                  "a sampler without samples, or of permeability 0");
        }

        std::cout << "Non-finite right-hand sides\n";
        {
            krylov::Sparse I(3, 3);
            I.setIdentity();
            krylov::Vector b = krylov::Vector::Ones(3);
            b[1] = NAN;
            const auto refused = [](auto&& f) {
                try {
                    f();
                } catch (const std::exception&) {
                    return true;
                }
                return false;
            };
            check(refused([&] { krylov::solveLaplacian(I, b); }), "the Laplacian solve refuses a NaN");
            const krylov::EdgeSystem edges(I, Preconditioner::Jacobi);
            check(refused([&] {
                      krylov::Vector x;
                      edges.solve(b, x, 1e-10, 10);
                  }),
                  "the edge solve does not call a NaN converged");
        }

        std::cout << "Interface (exactness of the series reluctance)\n";
        ironLayers();

        std::cout << "Solver independence and div B = 0\n";
        {
            Manufactured mf;
            const int n = 16;
            auto build = [&](Preconditioner pc) {
                auto m = uniform({n, n, n}, {1. / n, 1. / n, 1. / n}, 1.0);
                CubicalComplex cx;
                cx.cells = m.cells;
                for (int a = 0; a < 3; ++a) {
                    const int u = (a + 1) % 3, w = (a + 2) % 3;
                    m.current[a].resize(CubicalComplex::count(cx.edges(a)));
                    CubicalComplex::each(cx.edges(a), [&](Index p) {
                        double x[3] = {p[0] / double(n), p[1] / double(n), p[2] / double(n)};
                        x[a] += .5 / n;
                        m.current[a][CubicalComplex::index(p, cx.edges(a))] = mf.J(x[0], x[1], x[2])[a] * m.spacing[u] * m.spacing[w];
                    });
                }
                MagnetoOptions o;
                o.preconditioner = pc;
                o.tolerance = 1e-12;
                return solveMagnetostatic(m, o);
            };
            auto j = build(Preconditioner::Jacobi), g = build(Preconditioner::SymmetricGaussSeidel), x = build(Preconditioner::HiptmairXu);
            check(j.converged && g.converged && x.converged, "all preconditioners converge");
            check(relativeDifference(j.cellB, x.cellB) < 1e-8 && relativeDifference(g.cellB, x.cellB) < 1e-8, "same B for every preconditioner",
                  std::max(relativeDifference(j.cellB, x.cellB), relativeDifference(g.cellB, x.cellB)), 1e-8);
            check(x.divergenceB < 1e-12, "discrete div B = 0", x.divergenceB, 1e-12);
            check(x.sourceDivergence > 0, "raw source was not exactly divergence free (projection active)", x.sourceDivergence);
            std::cout << "    iterations Jacobi " << j.iterations << ", SGS " << g.iterations << ", HX " << x.iterations << '\n';
        }

        std::cout << "V4-type: uniformly magnetised cube on axis (closed form)\n";
        {
            double w48 = 0, w72 = 0, w96 = 0;
            magnetCube(48, 12, &w48, true);
            magnetCube(72, 12, &w72);
            const double div = magnetCube(96, 12, &w96);
            check(w48 > w72 && w72 > w96, "error falls as the closed box (B_n = 0 walls) grows: 4, 6, 8 cube sizes", w96, w72);
            check(w96 < 0.03, "on-axis B within 3 % in an 8-cube-size box", w96, 0.03);
            check(div < 1e-12, "div B = 0 for the magnet", div, 1e-12);
        }
        std::cout << "V3: permeable sphere in a uniform field (partial volumes, M4)\n";
        {
            // 0 staircase, 1 mean mu, 2 mean nu, 3 diagonal laminate, 4 per-face series/parallel, 5 full laminate tensor
            const char* label[6] = {"staircase", "mean mu", "mean nu", "diagonal laminate", "face series/parallel", "full laminate tensor"};
            double err[2][6];
            const int radii[2] = {4, 8};
            for (int ri = 0; ri < 2; ++ri)
                for (int k = 0; k < 6; ++k) err[ri][k] = sphereError(radii[ri], 100, k);
            for (int k = 0; k < 6; ++k) std::cout << "    mu_r=100 " << label[k] << ": R = 4 cells " << err[0][k] << ", R = 8 cells " << err[1][k] << '\n';
            // R = 4 cells is too coarse for the sub-sample normals; the gate is at R = 8. Measured (mu_r = 100):
            // staircase 13.5 / 7.2 / 3.4 % at R = 4 / 8 / 16, full tensor -11.3 / 1.7 / 2.3 % (not yet second order
            // at this contrast; at mu_r = 2 and 10 it is 0.07 / 0.04 % and -0.75 / 0.81 %).
            check(std::abs(err[1][5]) < .3 * std::abs(err[1][0]), "full laminate tensor cuts the staircase error of the interior field by more than 3x (R = 8)",
                  std::abs(err[1][5]), .3 * std::abs(err[1][0]));
            check(std::abs(err[1][5]) < .02, "full laminate tensor: interior field within 2 % at R = 8 cells", std::abs(err[1][5]), .02);
        }
        std::cout << "M1b: non-uniform (warped) grid, manufactured solution\n";
        {
            int it8 = 0, it16 = 0, it32 = 0;
            const double e8 = warpedManufacturedError(8, Preconditioner::HiptmairXu, &it8);
            const double e16 = warpedManufacturedError(16, Preconditioner::HiptmairXu, &it16);
            const double e32 = warpedManufacturedError(32, Preconditioner::HiptmairXu, &it32);
            std::cout << "    errors " << e8 << " " << e16 << " " << e32 << ", HX iterations " << it8 << " " << it16 << " " << it32 << '\n';
            check(e8 / e16 > 3.2 && e16 / e32 > 3.5, "second-order convergence on the warped grid", e16 / e32, 3.5);
            check(e32 < 0.01, "warped 32^3 error below 1 %", e32, 0.01);
        }
        std::cout << "M1b: HX iterations against cell aspect ratio (iron slab, contrast 1e3)\n";
        for (double aspect : {1.0, 4.0, 15.0, 100.0}) {
            bool cx = false, cj = false;
            const int hx = aspectIterations(aspect, Preconditioner::HiptmairXu, &cx);
            const int jac = aspectIterations(aspect, Preconditioner::Jacobi, &cj);
            std::cout << "    aspect " << aspect << ": HX " << hx << (cx ? "" : " (not converged)") << ", Jacobi " << jac << (cj ? "" : " (not converged)") << '\n';
            check(cx, "HX converges at this aspect ratio"); // Jacobi is shown for comparison only
        }
        std::cout << "M1b: V4 cube in a geometrically stretched box\n";
        {
            size_t nStretched = 0, nUniform = 0;
            const double stretched = magnetCubeStretched(48, 12, 1.15, &nStretched);
            const double uniformBox = magnetCubeStretched(48, 0, 1.0, &nUniform);
            std::cout << "    stretched " << nStretched << " cells: " << stretched << ", uniform 48 box " << nUniform << " cells: " << uniformBox << '\n';
            check(stretched < uniformBox * .5, "stretching the outside halves the error of the closed uniform box", stretched, uniformBox * .5);
            check(stretched < 0.03, "stretched box: on-axis B within 3 %", stretched, 0.03);
        }
        std::cout << "Current bridge: cell-centred density to edge currents\n";
        thickRing();
        std::cout << "P2-type: saturating iron core (Picard prototype)\n";
        saturation();
        std::cout << "P3-type: Maxwell stress force between magnets\n";
        magnetPairForce();
        std::cout << "P3-type: partition-of-unity virtual work (2D FEM engine's method) on the same pair\n";
        {
            const PairForces c1 = pairForces(1), c2 = pairForces(2);
            const double e1 = std::abs(c1.upper / c2.maxwell - 1), e2 = std::abs(c2.upper / c2.maxwell - 1);
            std::cout << "    cube 6 cells: VW " << c1.upper << " / " << c1.lower << " N, Maxwell " << c1.maxwell << "; cube 12 cells: VW " << c2.upper << " / " << c2.lower
                      << " N, Maxwell " << c2.maxwell << '\n';
            check(c1.balance < 1e-9 && c2.balance < 1e-9, "forces of all bodies balance exactly without walls (partition of unity)", std::max(c1.balance, c2.balance), 1e-9);
            check(e2 < e1 / 2 && e2 < 0.10, "virtual work approaches the converged Maxwell force (error at least halves, under 10 % at 12 cells)", e2, 0.10);
            check(c2.upper < 0 && c2.lower > 0, "virtual work: same-direction magnets attract");
        }
        std::cout << "V1-type: square loop centre field (Biot-Savart closed form)\n";
        {
            const double e = loopCenterError(48, 16);
            check(e < 0.06, "centre B within 6 % at 48^3", e, 0.06);
        }
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
    std::cout << (failures ? "FAILED\n" : "all magneto checks passed\n");
    return failures ? 1 : 0;
}
