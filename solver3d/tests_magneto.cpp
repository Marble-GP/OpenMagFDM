// Gates for the prototype edge-element magnetostatic solver (design V1/V2/V4/V5).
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
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 4 && std::string(argv[1]) == "magnet") { double w = 0; magnetCube(std::atoi(argv[2]), std::atoi(argv[3]), &w); return 0; }
        if (argc == 4 && std::string(argv[1]) == "loop") { loopCenterError(std::atoi(argv[2]), std::atoi(argv[3])); return 0; }
        std::cout << "V1 manufactured solution (nu=1), relative L2 error of cell B\n";
        double e8 = manufacturedError(8, Preconditioner::HiptmairXu), e16 = manufacturedError(16, Preconditioner::HiptmairXu),
               e32 = manufacturedError(32, Preconditioner::HiptmairXu);
        std::cout << "    n=8: " << e8 << "  n=16: " << e16 << "  n=32: " << e32 << '\n';
        check(std::log2(e8 / e16) > 1.8 && std::log2(e16 / e32) > 1.9, "second-order convergence", std::log2(e16 / e32), 1.9);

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
