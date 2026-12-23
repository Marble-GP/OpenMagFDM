// Gates for the prism edge-element solver: patch tests, a manufactured 3D solution, and the exact
// match of a z-invariant model with the 2D P1 solution of the same triangulation.
#include "prism.h"
#include "bh.h"
#include <Eigen/Sparse>
#include <algorithm>
#include <cmath>
#include <iostream>

using namespace omfdm::d3;
namespace {
const double pi = 3.14159265358979323846;
int failures = 0;
void check(bool ok, const std::string& what, double value = NAN, double limit = NAN) {
    std::cout << (ok ? "  ok   " : "  FAIL ") << what;
    if (!std::isnan(value)) std::cout << "  value=" << value;
    if (!std::isnan(limit)) std::cout << "  limit=" << limit;
    std::cout << '\n';
    if (!ok) ++failures;
}

// n x n cells on [x0, x1] x [y0, y1], each split along an alternating diagonal; interior nodes moved
// by up to `jitter` cell widths (deterministic), so the triangulation is not a product grid.
TriMesh2D square(int n, double x0, double x1, double y0, double y1, double jitter) {
    TriMesh2D m;
    const double hx = (x1 - x0) / n, hy = (y1 - y0) / n;
    for (int j = 0; j <= n; ++j)
        for (int i = 0; i <= n; ++i) {
            double x = x0 + i * hx, y = y0 + j * hy;
            if (i > 0 && i < n && j > 0 && j < n) {
                x += jitter * hx * std::sin(12.9898 * i + 78.233 * j);
                y += jitter * hy * std::sin(39.3468 * i + 11.135 * j);
            }
            m.nodes.push_back({x, y});
        }
    auto id = [&](int i, int j) { return j * (n + 1) + i; };
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i) {
            const int a = id(i, j), b = id(i + 1, j), c = id(i + 1, j + 1), d = id(i, j + 1);
            if ((i + j) % 2 == 0) {
                m.triangles.push_back({a, b, c});
                m.triangles.push_back({a, c, d});
            } else {
                m.triangles.push_back({a, b, d});
                m.triangles.push_back({b, c, d});
            }
        }
    m.region.assign(m.triangles.size(), 0);
    return m;
}
std::vector<double> levels(int n, double z0, double z1, double grade) {
    std::vector<double> z;
    for (int k = 0; k <= n; ++k) {
        const double s = double(k) / n;
        z.push_back(z0 + (z1 - z0) * (s + grade * std::sin(pi * s) / pi));
    }
    return z;
}
Vec cross(const Vec& a, const Vec& b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }

// ---- Patch tests: a uniform field is exact ---------------------------------
void patch() {
    std::cout << "patch tests (uniform B in a unit block, perturbed triangulation, graded layers)\n";
    for (int variant = 0; variant < 3; ++variant) {
        const bool natural = variant == 2;
        const Vec B0 = natural ? Vec{0, 0, 1.1} : Vec{.3, -.5, 1.1};
        PrismMesh mesh(square(6, 0, 1, 0, 1, .2), levels(5, 0, 1, .4));
        PrismModel model;
        model.mesh = &mesh;
        model.nu.assign(mesh.prisms(), 1.0);
        model.dirichletEnds = !natural;
        model.boundaryPotential = [&](const Vec& x) { const Vec c = cross(B0, x); return Vec{.5 * c[0], .5 * c[1], .5 * c[2]}; };
        MagnetoOptions opt;
        opt.preconditioner = variant == 1 ? Preconditioner::Jacobi : Preconditioner::HiptmairXu;
        opt.tolerance = 1e-12;
        const auto r = solvePrism(model, opt);
        double worst = 0;
        for (const Vec& B : r.B)
            for (int a = 0; a < 3; ++a) worst = std::max(worst, std::abs(B[size_t(a)] - B0[size_t(a)]));
        check(r.converged && worst < 1e-9, std::string("uniform field ") + (natural ? "(natural ends)" : name(opt.preconditioner)), worst, 1e-9);
    }
    // the edge interpolation reproduces A = A0 + B0 x x / 2 (prismA) and its curl B0 (prismB) from the edge integrals
    {
        const PrismMesh mesh(square(6, 0, 1, 0, 1, .2), levels(5, 0, 1, .4));
        const Vec B0{.3, -.5, 1.1}, A0{.2, .7, -.4};
        const auto field = [&](const Vec& x) {
            const Vec c = cross(B0, x);
            return Vec{A0[0] + .5 * c[0], A0[1] + .5 * c[1], A0[2] + .5 * c[2]};
        };
        std::vector<double> a(mesh.edges());
        for (size_t e = 0; e < a.size(); ++e) {
            const auto ends = mesh.edgeNodes(e);
            const Vec p = mesh.node(ends[0]), q = mesh.node(ends[1]), mid{.5 * (p[0] + q[0]), .5 * (p[1] + q[1]), .5 * (p[2] + q[2])};
            const Vec v = field(mid); // exact for a linear A
            a[e] = v[0] * (q[0] - p[0]) + v[1] * (q[1] - p[1]) + v[2] * (q[2] - p[2]);
        }
        double worstA = 0, worstB = 0;
        for (size_t p = 0; p < mesh.prisms(); ++p) {
            const Vec A = prismA(mesh, a, p, 1. / 3, 1. / 3, .5), B = prismB(mesh, a, p, 1. / 3, 1. / 3, .5), want = field(mesh.centroid(p));
            for (size_t k = 0; k < 3; ++k) {
                worstA = std::max(worstA, std::abs(A[k] - want[k]));
                worstB = std::max(worstB, std::abs(B[k] - B0[k]));
            }
        }
        check(worstA < 1e-13 && worstB < 1e-12, "edge interpolation of A = A0 + B0 x x / 2 at the centroids", std::max(worstA, worstB), 1e-12);
    }
}

// ---- Laminated material: tangential H continuous at an interface --------------------------------------------------
// x < 0.5 laminated (in-plane law on |B_xy|, z law on B_z), x > 0.5 isotropic nu = 1, with B_y and B_z parallel to
// the interface. Both components of H are continuous, so B is uniform on each side; A = (0, A_y(x), A_z(x)) is
// piecewise linear with the kink on a mesh line and the discrete solution is exact.
double invert(const BHCurve& c, double h) {
    double lo = 0, hi = 10;
    for (int k = 0; k < 200; ++k) {
        const double mid = .5 * (lo + hi);
        (c.h(mid) < h ? lo : hi) = mid;
    }
    return .5 * (lo + hi);
}
void laminatedInterface() {
    std::cout << "laminated material (in-plane and axial laws) at an interface\n";
    const BHCurve inPlane({50, 120, 400, 2000, 20000}, {.6, 1.1, 1.4, 1.6, 1.9}), axial({500, 3000, 20000}, {.3, .8, 1.2});
    for (int variant = 0; variant < 2; ++variant) {
        const bool nonlinear = variant == 1;
        PrismMesh mesh(square(8, 0, 1, 0, 1, 0), levels(4, 0, 1, .3));
        const size_t T = mesh.sectionTriangles();
        PrismModel model;
        model.mesh = &mesh;
        model.nu.assign(mesh.prisms(), 1.0);
        model.nuZ.assign(mesh.prisms(), 0.0);
        if (nonlinear) {
            model.curve.assign(mesh.prisms(), nullptr);
            model.curveZ.assign(mesh.prisms(), nullptr);
        }
        const double nuXy = .2, nuZ = 7; // linear laminated side
        for (size_t p = 0; p < mesh.prisms(); ++p) {
            const auto& tr = mesh.section.triangles[p % T];
            double cx = 0;
            for (int k = 0; k < 3; ++k) cx += mesh.section.nodes[size_t(tr[size_t(k)])][0] / 3;
            if (cx > .5) continue;
            model.nu[p] = nuXy;
            model.nuZ[p] = nuZ;
            if (nonlinear) {
                model.curve[p] = &inPlane;
                model.curveZ[p] = &axial;
            }
        }
        // isotropic side (nu = 1): By = 300, Bz = 900 -> H = (0, 300, 900) on both sides
        const double Hy = 300, Hz = 900;
        const double ByL = nonlinear ? invert(inPlane, Hy) : Hy / nuXy, BzL = nonlinear ? invert(axial, Hz) : Hz / nuZ;
        const double ByR = Hy, BzR = Hz;
        auto Ay = [&](double x) { return x < .5 ? BzL * x : BzL * .5 + BzR * (x - .5); };  // dA_y/dx = B_z
        auto Az = [&](double x) { return x < .5 ? -ByL * x : -ByL * .5 - ByR * (x - .5); }; // dA_z/dx = -B_y
        model.boundaryPotential = [&](const Vec& x) { return Vec{0, Ay(x[0]), Az(x[0])}; };
        MagnetoOptions opt;
        opt.tolerance = 1e-12;
        NewtonOptions nw;
        nw.tolerance = 1e-11;
        const auto r = solvePrism(model, opt, nw);
        double worst = 0;
        for (size_t p = 0; p < mesh.prisms(); ++p) {
            const auto& tr = mesh.section.triangles[p % T];
            double cx = 0;
            for (int k = 0; k < 3; ++k) cx += mesh.section.nodes[size_t(tr[size_t(k)])][0] / 3;
            const Vec Bx = cx < .5 ? Vec{0, ByL, BzL} : Vec{0, ByR, BzR};
            for (int a = 0; a < 3; ++a) worst = std::max(worst, std::abs(r.B[p][size_t(a)] - Bx[size_t(a)]) / BzR);
        }
        // energy: laminated side w_xy(By) + w_z(Bz), isotropic side 1/2 |B|^2, both on half the unit cube
        const double wL = nonlinear ? inPlane.energy(ByL) + axial.energy(BzL) : .5 * (nuXy * ByL * ByL + nuZ * BzL * BzL);
        const double energy = .5 * wL + .5 * .5 * (ByR * ByR + BzR * BzR);
        std::cout << "    " << (nonlinear ? "nonlinear" : "linear") << ": B left (" << ByL << ", " << BzL << "), Newton " << r.newtonIterations << '\n';
        check(r.converged && worst < 1e-8, std::string("B on both sides (") + (nonlinear ? "nonlinear" : "linear") + ")", worst, 1e-8);
        check(std::abs(r.energy / energy - 1) < 1e-8, std::string("energy (") + (nonlinear ? "nonlinear" : "linear") + ")", std::abs(r.energy / energy - 1), 1e-8);
    }
}

// ---- Manufactured solution: first-order convergence of B ------------------
struct Manufactured {
    Vec c{1, 2, 3};
    static double S(const Vec& x) { return std::sin(pi * x[0]) * std::sin(pi * x[1]) * std::sin(pi * x[2]); }
    static Vec gradient(const Vec& x) {
        const double sx = std::sin(pi * x[0]), sy = std::sin(pi * x[1]), sz = std::sin(pi * x[2]);
        const double cx = std::cos(pi * x[0]), cy = std::cos(pi * x[1]), cz = std::cos(pi * x[2]);
        return {pi * cx * sy * sz, pi * sx * cy * sz, pi * sx * sy * cz};
    }
    Vec B(const Vec& x) const { return cross(gradient(x), c); }
    Vec J(const Vec& x) const { // curl curl A = 3 pi^2 c S + grad(c . grad S)
        const double s = S(x), sx = std::sin(pi * x[0]), sy = std::sin(pi * x[1]), sz = std::sin(pi * x[2]);
        const double cx = std::cos(pi * x[0]), cy = std::cos(pi * x[1]), cz = std::cos(pi * x[2]);
        const double hxx = -pi * pi * s, hxy = pi * pi * cx * cy * sz, hxz = pi * pi * cx * sy * cz, hyz = pi * pi * sx * cy * cz;
        return {3 * pi * pi * c[0] * s + c[0] * hxx + c[1] * hxy + c[2] * hxz, 3 * pi * pi * c[1] * s + c[0] * hxy + c[1] * hxx + c[2] * hyz,
                3 * pi * pi * c[2] * s + c[0] * hxz + c[1] * hyz + c[2] * hxx};
    }
};
// nuZ > 0: a laminated (anisotropic) material, H = diag(1, 1, nuZ) B, with J = curl H by central differences
double manufacturedError(int n, int layers, double zScale, Preconditioner pc, int* iterations = nullptr, bool layerBlocks = true,
                         double nuZ = 0) {
    Manufactured mf;
    PrismMesh mesh(square(n, 0, 1, 0, 1, .2), levels(layers, 0, 1, .3));
    PrismModel model;
    model.mesh = &mesh;
    model.nu.assign(mesh.prisms(), 1.0);
    if (nuZ > 0) model.nuZ.assign(mesh.prisms(), nuZ);
    // zScale stretches the problem along z (thin layers in-plane, long along z) with the same solution
    // in the scaled coordinate: A(x, y, z) evaluated at z / zScale on a box of height zScale.
    std::vector<double> z = mesh.z;
    for (double& v : z) v *= zScale;
    PrismMesh stretched(mesh.section, z);
    model.mesh = zScale == 1 ? &mesh : &stretched;
    const auto H = [&](const Vec& x) { Vec h = mf.B(x); h[2] *= nuZ; return h; };
    if (nuZ > 0)
        model.currentField = [&](const Vec& x) {
            const double d = 1e-5;
            Vec dH[3]; // dH[a] = dH / dx_a
            for (int a = 0; a < 3; ++a) {
                Vec p = x, m = x;
                p[size_t(a)] += d;
                m[size_t(a)] -= d;
                const Vec hp = H(p), hm = H(m);
                for (int b = 0; b < 3; ++b) dH[a][size_t(b)] = (hp[size_t(b)] - hm[size_t(b)]) / (2 * d);
            }
            return Vec{dH[1][2] - dH[2][1], dH[2][0] - dH[0][2], dH[0][1] - dH[1][0]};
        };
    else if (zScale == 1) model.currentField = [&](const Vec& x) { return mf.J(x); };
    else model.currentField = [&](const Vec& x) { return mf.J({x[0], x[1], x[2] / zScale}); }; // not the exact source; iterations only
    MagnetoOptions opt;
    opt.preconditioner = pc;
    opt.layerBlocks = layerBlocks;
    opt.tolerance = 1e-10;
    opt.maxIterations = 5000;
    const auto r = solvePrism(model, opt);
    if (iterations) *iterations = r.converged ? r.iterations : -1;
    double err = 0, ref = 0;
    forEachQuadraturePoint(*model.mesh, r.a, nullptr, [&](size_t, const Vec& x, double w, const Vec& B) {
        const Vec Bx = mf.B(x);
        for (int a = 0; a < 3; ++a) {
            err += w * std::pow(B[size_t(a)] - Bx[size_t(a)], 2);
            ref += w * Bx[size_t(a)] * Bx[size_t(a)];
        }
    });
    return std::sqrt(err / ref);
}
void manufactured() {
    std::cout << "manufactured solution (unit cube, perturbed triangles, graded layers)\n";
    double e[3];
    const int n[3] = {4, 8, 16};
    for (int k = 0; k < 3; ++k) {
        int it = 0;
        e[k] = manufacturedError(n[k], n[k], 1, Preconditioner::HiptmairXu, &it);
        std::cout << "    n=" << n[k] << "  |B-B*|/|B*| = " << e[k] << "  HX iterations " << it << '\n';
    }
    check(e[0] / e[1] > 1.8 && e[1] / e[2] > 1.8, "first-order convergence of B (ratio per halving)", e[1] / e[2], 1.8);
    check(e[2] < 0.12, "error at n=16", e[2], 0.12);
    double el[3];
    for (int k = 0; k < 3; ++k) {
        int it = 0;
        el[k] = manufacturedError(n[k], n[k], 1, Preconditioner::HiptmairXu, &it, true, 5);
        std::cout << "    laminated (nu_z = 5 nu): n=" << n[k] << "  |B-B*|/|B*| = " << el[k] << "  HX iterations " << it << '\n';
    }
    check(el[0] / el[1] > 1.8 && el[1] / el[2] > 1.8, "laminated: first-order convergence of B", el[1] / el[2], 1.8);
    // Thin layers along z: the z-level and layer blocks of the smoother keep the iterations flat (the point smoother
    // with the vertical-edge subspace grows with the aspect ratio); an exact level solve without its gauge stalls at
    // aspect 80 (residual 2e-2 after 5000 iterations).
    std::cout << "  HX iterations, n=16 in-plane, 8 layers stretched along z (z-level and layer blocks / point smoother):\n";
    for (double s : {1.0, 8.0, 40.0}) {
        int it = 0, point = 0;
        manufacturedError(16, 8, s, Preconditioner::HiptmairXu, &it);
        manufacturedError(16, 8, s, Preconditioner::HiptmairXu, &point, false);
        std::cout << "    layer aspect " << s * 16 / 8 << "  iterations " << it << " / " << point << '\n';
        check(it > 0 && it <= 15, "HX with layer blocks at layer aspect " + std::to_string(int(s * 2)), it, 15);
        check(point > 0, "HX with the point smoother converges at layer aspect " + std::to_string(int(s * 2)));
    }
}

// ---- z-invariant model == 2D P1 FEM ----------------------------------------
// Iron ring, a magnet and a coil in a box; Dirichlet on all walls and both ends.
void twoDimensional() {
    std::cout << "z-invariant model against the 2D P1 solution of the same triangulation\n";
    const double mu0 = 4e-7 * pi;
    TriMesh2D s = square(24, -1, 1, -1, 1, .15);
    std::vector<double> nu2(s.triangles.size());
    std::vector<Vec> M2(s.triangles.size()), J2(s.triangles.size());
    for (size_t t = 0; t < s.triangles.size(); ++t) {
        double cx = 0, cy = 0;
        for (int i = 0; i < 3; ++i) { cx += s.nodes[size_t(s.triangles[t][size_t(i)])][0] / 3; cy += s.nodes[size_t(s.triangles[t][size_t(i)])][1] / 3; }
        const double r = std::hypot(cx, cy);
        nu2[t] = 1 / mu0;
        if (r > .5 && r < .8) nu2[t] = 1 / (1000 * mu0);
        if (std::abs(cx - .1) < .15 && std::abs(cy) < .3) { nu2[t] = 1 / (1.05 * mu0); M2[t] = {1.2 / (1.05 * mu0) * .8, 1.2 / (1.05 * mu0) * .6, 0}; }
        if (std::abs(cx + .3) < .1 && std::abs(cy - .2) < .1) J2[t] = {0, 0, 5e6};
    }
    // 2D: K phi = f, phi = A_z, Dirichlet on the boundary nodes.
    const TriEdges top = triangleEdges(s);
    const size_t N = s.nodes.size();
    std::vector<int> red(N, -1);
    int n = 0;
    for (size_t i = 0; i < N; ++i)
        if (!top.boundaryNode[i]) red[i] = n++;
    std::vector<Eigen::Triplet<double>> kt;
    Eigen::VectorXd f = Eigen::VectorXd::Zero(n);
    std::vector<std::array<std::array<double, 2>, 3>> grads(s.triangles.size());
    std::vector<double> area(s.triangles.size());
    for (size_t t = 0; t < s.triangles.size(); ++t) {
        const auto& v = s.triangles[t];
        const auto &p0 = s.nodes[size_t(v[0])], &p1 = s.nodes[size_t(v[1])], &p2 = s.nodes[size_t(v[2])];
        const double tw = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p2[0] - p0[0]) * (p1[1] - p0[1]);
        const std::array<double, 2> P[3] = {p0, p1, p2};
        for (int i = 0; i < 3; ++i) {
            const int j = (i + 1) % 3, k = (i + 2) % 3;
            grads[t][size_t(i)] = {(P[j][1] - P[k][1]) / tw, (P[k][0] - P[j][0]) / tw};
        }
        area[t] = tw / 2;
        for (int i = 0; i < 3; ++i) {
            const int ri = red[size_t(v[size_t(i)])];
            if (ri < 0) continue;
            const auto& gi = grads[t][size_t(i)];
            f[ri] += J2[t][2] * area[t] / 3 + area[t] * (M2[t][0] * gi[1] - M2[t][1] * gi[0]);
            for (int j = 0; j < 3; ++j) {
                const int rj = red[size_t(v[size_t(j)])];
                if (rj < 0) continue;
                const auto& gj = grads[t][size_t(j)];
                kt.emplace_back(ri, rj, nu2[t] * area[t] * (gi[0] * gj[0] + gi[1] * gj[1]));
            }
        }
    }
    Eigen::SparseMatrix<double> K2(n, n);
    K2.setFromTriplets(kt.begin(), kt.end());
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(K2);
    const Eigen::VectorXd phi = ldlt.solve(f);
    std::vector<Vec> B2(s.triangles.size());
    double energy2 = 0;
    for (size_t t = 0; t < s.triangles.size(); ++t) {
        double bx = 0, by = 0;
        for (int i = 0; i < 3; ++i) {
            const int ri = red[size_t(s.triangles[t][size_t(i)])];
            const double a = ri >= 0 ? phi[ri] : 0;
            bx += a * grads[t][size_t(i)][1];
            by -= a * grads[t][size_t(i)][0];
        }
        B2[t] = {bx, by, 0};
        energy2 += .5 * nu2[t] * (bx * bx + by * by) * area[t];
    }

    const double height = .37;
    PrismMesh mesh(s, levels(3, 0, height, .5));
    PrismModel model;
    model.mesh = &mesh;
    const size_t T = s.triangles.size();
    model.windings.resize(1);
    for (size_t p = 0; p < mesh.prisms(); ++p) {
        model.nu.push_back(nu2[p % T]);
        model.magnetization.push_back(M2[p % T]);
        model.current.push_back(J2[p % T]);
        if (J2[p % T][2] != 0) {
            model.windings[0].prisms.push_back(p);
            model.windings[0].current.push_back({0, 0, 1});
        }
    }
    // 2D linkage of the coil: int A_z dS over its triangles (P1), times the height.
    double linkage2 = 0;
    for (size_t t = 0; t < s.triangles.size(); ++t) {
        if (J2[t][2] == 0) continue;
        for (int i = 0; i < 3; ++i) {
            const int ri = red[size_t(s.triangles[t][size_t(i)])];
            if (ri >= 0) linkage2 += area[t] / 3 * phi[ri] * height;
        }
    }
    MagnetoOptions opt;
    opt.tolerance = 1e-10;
    const auto r = solvePrism(model, opt);
    double worst = 0, scale = 0;
    for (size_t p = 0; p < mesh.prisms(); ++p)
        for (int a = 0; a < 3; ++a) {
            worst = std::max(worst, std::abs(r.B[p][size_t(a)] - B2[p % T][size_t(a)]));
            scale = std::max(scale, std::abs(B2[p % T][size_t(a)]));
        }
    std::cout << "    3D: " << r.unknowns << " unknowns, " << r.iterations << " HX iterations; max |B| " << scale << " T\n";
    check(r.converged && worst / scale < 1e-7, "B of every prism equals the 2D triangle", worst / scale, 1e-7);
    check(r.iterations <= 1, "one sweep of the layer blocks solves a z-invariant model", r.iterations, 1);
    check(std::abs(r.energy / height / energy2 - 1) < 1e-8, "energy per length equals 2D", std::abs(r.energy / height / energy2 - 1), 1e-8);
    check(r.linkage.size() == 1 && std::abs(r.linkage[0] / linkage2 - 1) < 1e-8, "coil linkage int A.J dV equals 2D int A_z dS times the height",
          std::abs(r.linkage[0] / linkage2 - 1), 1e-8);
}
} // namespace

// Triangle colouring for the parallel assembly: every triangle once, no two of a colour share a node.
void colouring() {
    std::cout << "section triangle colouring\n";
    const PrismMesh mesh(square(24, 0, 1, 0, 1, .2), levels(2, 0, 1, 1));
    const size_t T = mesh.sectionTriangles(), colours = mesh.colourStart.size() - 1;
    std::vector<int> seen(T, 0);
    bool apart = true;
    for (size_t c = 0; c < colours; ++c) {
        std::vector<uint8_t> node(mesh.sectionNodes(), 0);
        for (size_t i = mesh.colourStart[c]; i < mesh.colourStart[c + 1]; ++i) {
            const uint32_t t = mesh.colourTriangles[i];
            ++seen[t];
            for (int v : mesh.section.triangles[t]) {
                apart = apart && !node[size_t(v)];
                node[size_t(v)] = 1;
            }
        }
    }
    std::cout << "    " << T << " triangles, " << colours << " colours\n";
    check(std::all_of(seen.begin(), seen.end(), [](int n) { return n == 1; }), "every triangle in one colour");
    check(apart, "no two triangles of a colour share a node");
}

int main() {
    colouring();
    patch();
    laminatedInterface();
    manufactured();
    twoDimensional();
    std::cout << (failures ? "FAILED " : "all passed ") << failures << '\n';
    return failures ? 1 : 0;
}
