// Gates for the nonlinear prism solver (R2): the B-H curve, the exact match of a z-invariant saturated
// model with the 2D P1 Newton solution of the same triangulation, the linear limit, a 3D model (the
// co-energy derivative against the current gives f.a), and the saturated test machine (Newton
// iterations, Arkkio against the co-energy virtual work, warm starts).
#include "test_machine_model.h"
#include <Eigen/Sparse>
#include <cmath>
#include <iostream>

using namespace omfdm::d3;
using namespace omfdm::d3::testmodel;
namespace {
const double mu0 = 4e-7 * pi;
int failures = 0;
void check(bool ok, const std::string& what, double value = NAN, double limit = NAN) {
    std::cout << (ok ? "  ok   " : "  FAIL ") << what;
    if (!std::isnan(value)) std::cout << "  value=" << value;
    if (!std::isnan(limit)) std::cout << "  limit=" << limit;
    std::cout << '\n';
    if (!ok) ++failures;
}

// ---- B-H curve ---------------------------------------------------------------------------------
void curve() {
    std::cout << "B-H curve (pure-iron model of the 2D IEEJ-D benchmark)\n";
    const BHCurve c = BHCurve::fromFunction(pureIronB);
    double nuErr = 0, energyErr = 0, hErr = 0;
    for (double b : {0.05, 0.3, 0.9, 1.4, 1.75, 1.9, 2.2, 3.5}) {
        const double d = 1e-7 * b;
        // derivatives by central differences (a table breakpoint inside +-d would show as a jump)
        const double dnu = (c.nu(b + d) - c.nu(b - d)) / (2 * d), dw = (c.energy(b + d) - c.energy(b - d)) / (2 * d);
        nuErr = std::max(nuErr, std::abs(dnu - c.dnu(b)) / (c.nu(b) / b));
        energyErr = std::max(energyErr, std::abs(dw / c.h(b) - 1));
        hErr = std::max(hErr, std::abs(c.nu(b) * b / c.h(b) - 1));
    }
    std::cout << "    " << c.tableB().size() << " points up to " << c.tableB().back() << " T; nu(0) = 1/(" << 1 / (c.nu(0) * mu0)
              << " mu0), nu(1.9 T) = 1/(" << 1 / (c.nu(1.9) * mu0) << " mu0)\n";
    check(nuErr < 1e-5, "dnu/db against a central difference (/ (nu/b))", nuErr, 1e-5);
    check(energyErr < 1e-6, "d energy/db equals h", energyErr, 1e-6);
    check(hErr < 1e-12, "nu b = h", hErr, 1e-12);
    check(std::abs(c.slope(10) * mu0 - 1) < 1e-12, "slope 1/mu0 above the table");
    {
        // monotone, and (cubic) a continuous slope across the table points; the linear table has kinks
        const BHCurve pl = BHCurve::fromFunction(pureIronB, 600, 1e-3, 1e6, BHCurve::Interpolation::Linear);
        double minSlope = 1e300, jump = 0, jumpLinear = 0, hPrev = -1;
        bool increasing = true;
        for (int i = 0; i <= 20000; ++i) {
            const double b = 3.5 * i / 20000;
            minSlope = std::min(minSlope, c.slope(b));
            increasing = increasing && c.h(b) > hPrev;
            hPrev = c.h(b);
        }
        const auto& tb = c.tableB();
        for (size_t k = 1; k + 1 < tb.size(); ++k) {
            const double e = 1e-9 * tb[k], s = c.slope(tb[k]);
            jump = std::max(jump, std::abs(c.slope(tb[k] - e) - c.slope(tb[k] + e)) / s);
            jumpLinear = std::max(jumpLinear, std::abs(pl.slope(tb[k] - e) - pl.slope(tb[k] + e)) / s);
        }
        check(minSlope > 0 && increasing, "monotone: h increases, slope positive", minSlope);
        check(jump < 1e-5, "monotone cubic: continuous slope at the table points (largest relative jump)", jump, 1e-5);
        std::cout << "    linear table: largest relative slope jump " << jumpLinear << "; energies at 1.9 T: cubic " << c.energy(1.9)
                  << ", linear " << pl.energy(1.9) << " J/m^3\n";
        check(std::abs(pl.energy(1.9) / c.energy(1.9) - 1) < 1e-3, "linear and cubic tables agree (energy at 1.9 T)",
              std::abs(pl.energy(1.9) / c.energy(1.9) - 1), 1e-3);
    }
    check(std::abs(c.h(pureIronB(1000)) / 1000 - 1) < 1e-3, "h(B(1000 A/m)) = 1000 A/m", std::abs(c.h(pureIronB(1000)) / 1000 - 1), 1e-3);
    const BHCurve lin = BHCurve::linear(500);
    check(std::abs(lin.nu(1e-6) * mu0 * 500 - 1) < 1e-12 && std::abs(lin.nu(50) * mu0 * 500 - 1) < 1e-12 && lin.dnu(3) == 0,
          "linear curve: constant reluctivity");
    bool rejected = false;
    try {
        BHCurve({0, 100}, {0.5, 1.0});
    } catch (const std::exception&) {
        rejected = true;
    }
    check(rejected, "a curve with remanence is rejected");
}

// ---- 2D reference: P1 Newton on the same triangulation ----------------------------------------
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

struct Model2D {
    std::vector<double> nu;
    std::vector<const BHCurve*> curve;
    std::vector<Vec> M, J;
};
struct Solution2D {
    std::vector<Vec> B;
    double energy = 0;
    int iterations = 0;
    bool converged = false;
};
// A_z on the nodes, Dirichlet zero on the boundary; Newton with the exact tangent, LDLT, residual backtracking.
Solution2D newton2D(const TriMesh2D& s, const Model2D& md) {
    const TriEdges top = triangleEdges(s);
    const size_t N = s.nodes.size(), T = s.triangles.size();
    std::vector<int> red(N, -1);
    int n = 0;
    for (size_t i = 0; i < N; ++i)
        if (!top.boundaryNode[i]) red[i] = n++;
    std::vector<std::array<std::array<double, 2>, 3>> grads(T);
    std::vector<double> area(T);
    Eigen::VectorXd f = Eigen::VectorXd::Zero(n);
    for (size_t t = 0; t < T; ++t) {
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
            f[ri] += md.J[t][2] * area[t] / 3 + area[t] * (md.M[t][0] * gi[1] - md.M[t][1] * gi[0]);
        }
    }
    Eigen::VectorXd phi = Eigen::VectorXd::Zero(n);
    auto field = [&](const Eigen::VectorXd& x, size_t t) {
        double bx = 0, by = 0;
        for (int i = 0; i < 3; ++i) {
            const int ri = red[size_t(s.triangles[t][size_t(i)])];
            const double a = ri >= 0 ? x[ri] : 0;
            bx += a * grads[t][size_t(i)][1];
            by -= a * grads[t][size_t(i)][0];
        }
        return std::array<double, 2>{bx, by};
    };
    auto law = [&](size_t t, double b, double& nu, double& gamma) {
        gamma = 0;
        if (md.curve[t]) {
            nu = md.curve[t]->nu(b);
            if (b > 0) gamma = md.curve[t]->dnu(b) / b;
        } else {
            nu = md.nu[t];
        }
    };
    auto residual = [&](const Eigen::VectorXd& x) {
        Eigen::VectorXd r = -f;
        for (size_t t = 0; t < T; ++t) {
            const auto B = field(x, t);
            double nu, gamma;
            law(t, std::hypot(B[0], B[1]), nu, gamma);
            for (int i = 0; i < 3; ++i) {
                const int ri = red[size_t(s.triangles[t][size_t(i)])];
                if (ri >= 0) r[ri] += area[t] * nu * (B[0] * grads[t][size_t(i)][1] - B[1] * grads[t][size_t(i)][0]);
            }
        }
        return r;
    };
    Solution2D out;
    Eigen::VectorXd r = residual(phi);
    const double scale = f.norm();
    for (; out.iterations < 50 && r.norm() > 1e-13 * scale; ++out.iterations) {
        std::vector<Eigen::Triplet<double>> kt;
        for (size_t t = 0; t < T; ++t) {
            const auto B = field(phi, t);
            double nu, gamma;
            law(t, std::hypot(B[0], B[1]), nu, gamma);
            for (int i = 0; i < 3; ++i) {
                const int ri = red[size_t(s.triangles[t][size_t(i)])];
                if (ri < 0) continue;
                const auto& gi = grads[t][size_t(i)];
                const double ci[2] = {gi[1], -gi[0]};
                for (int j = 0; j < 3; ++j) {
                    const int rj = red[size_t(s.triangles[t][size_t(j)])];
                    if (rj < 0) continue;
                    const auto& gj = grads[t][size_t(j)];
                    const double cj[2] = {gj[1], -gj[0]};
                    kt.emplace_back(ri, rj, area[t] * (nu * (ci[0] * cj[0] + ci[1] * cj[1]) +
                                                       gamma * (B[0] * ci[0] + B[1] * ci[1]) * (B[0] * cj[0] + B[1] * cj[1])));
                }
            }
        }
        Eigen::SparseMatrix<double> K(n, n);
        K.setFromTriplets(kt.begin(), kt.end());
        Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> ldlt(K);
        const Eigen::VectorXd d = ldlt.solve(-r);
        double alpha = 1;
        for (int ls = 0; ls < 30; ++ls, alpha *= .5) {
            const Eigen::VectorXd rt = residual(phi + alpha * d);
            if (rt.norm() < (1 - 1e-4 * alpha) * r.norm()) break;
        }
        phi += alpha * d;
        r = residual(phi);
    }
    out.converged = r.norm() <= 1e-9 * scale; // the loop aims at 1e-13; rounding may stop it a little above
    out.B.resize(T);
    for (size_t t = 0; t < T; ++t) {
        const auto B = field(phi, t);
        out.B[t] = {B[0], B[1], 0};
        const double b = std::hypot(B[0], B[1]);
        out.energy += area[t] * (md.curve[t] ? md.curve[t]->energy(b) : .5 * md.nu[t] * b * b);
    }
    return out;
}

// Iron ring (nonlinear), a magnet and a coil in a box, as the linear prism gate; the coil current
// saturates the ring.
Model2D ringModel(const TriMesh2D& s, const BHCurve* iron, double je) {
    Model2D md;
    const size_t T = s.triangles.size();
    md.nu.assign(T, 1 / mu0);
    md.curve.assign(T, nullptr);
    md.M.assign(T, Vec{0, 0, 0});
    md.J.assign(T, Vec{0, 0, 0});
    for (size_t t = 0; t < T; ++t) {
        double cx = 0, cy = 0;
        for (int i = 0; i < 3; ++i) {
            cx += s.nodes[size_t(s.triangles[t][size_t(i)])][0] / 3;
            cy += s.nodes[size_t(s.triangles[t][size_t(i)])][1] / 3;
        }
        const double r = std::hypot(cx, cy);
        if (r > .5 && r < .8) {
            md.curve[t] = iron;
            md.nu[t] = 1 / (1000 * mu0);
        }
        if (std::abs(cx - .1) < .15 && std::abs(cy) < .3) {
            md.nu[t] = 1 / (1.05 * mu0);
            md.M[t] = {1.2 / (1.05 * mu0) * .8, 1.2 / (1.05 * mu0) * .6, 0};
        }
        if (std::abs(cx + .3) < .1 && std::abs(cy - .2) < .1) md.J[t] = {0, 0, je};
    }
    return md;
}

PrismModel extrude(const PrismMesh& mesh, const Model2D& md) {
    PrismModel model;
    model.mesh = &mesh;
    const size_t T = mesh.sectionTriangles();
    for (size_t p = 0; p < mesh.prisms(); ++p) {
        model.nu.push_back(md.nu[p % T]);
        model.curve.push_back(md.curve[p % T]);
        model.magnetization.push_back(md.M[p % T]);
        model.current.push_back(md.J[p % T]);
    }
    return model;
}

void twoDimensional(const BHCurve& iron) {
    std::cout << "z-invariant saturated model against the 2D P1 Newton solution of the same triangulation\n";
    const TriMesh2D s = square(24, -1, 1, -1, 1, .15);
    const Model2D md = ringModel(s, &iron, 2e6);
    const Solution2D ref = newton2D(s, md);
    check(ref.converged, "the 2D reference Newton converged");
    double bmax = 0;
    for (size_t t = 0; t < s.triangles.size(); ++t)
        if (md.curve[t]) bmax = std::max(bmax, std::hypot(ref.B[t][0], ref.B[t][1]));
    std::cout << "    2D: " << ref.iterations << " Newton iterations, max |B| in the ring " << bmax << " T\n";
    check(bmax > 1.9, "the ring is saturated [T]", bmax, 1.9);

    const double height = .37;
    const PrismMesh mesh(s, {0, .1, .25, height});
    const PrismModel model = extrude(mesh, md);
    MagnetoOptions opt;
    opt.tolerance = 1e-12;
    NewtonOptions nw;
    nw.tolerance = 1e-11;
    const PrismResult r = solvePrism(model, opt, nw);
    double worst = 0, scale = 0;
    const size_t T = s.triangles.size();
    for (size_t p = 0; p < mesh.prisms(); ++p)
        for (int a = 0; a < 3; ++a) {
            worst = std::max(worst, std::abs(r.B[p][size_t(a)] - ref.B[p % T][size_t(a)]));
            scale = std::max(scale, std::abs(ref.B[p % T][size_t(a)]));
        }
    std::cout << "    3D: " << r.newtonIterations << " Newton iterations, " << r.iterations << " CG iterations, " << r.lineSearchEvaluations
              << " line-search evaluations; |R|/|f|:";
    for (double v : r.residualHistory) std::cout << ' ' << v;
    std::cout << '\n';
    check(r.converged, "Newton converged");
    check(worst / scale < 1e-7, "B of every prism equals the 2D triangle", worst / scale, 1e-7);
    check(std::abs(r.energy / height / ref.energy - 1) < 1e-8, "energy per length equals 2D", std::abs(r.energy / height / ref.energy - 1), 1e-8);
    check(r.newtonIterations <= 15, "at most 15 Newton iterations", r.newtonIterations, 15);
    // fast local convergence: the best residual ratio of the last three steps (the very last one may sit
    // on the rounding floor of the CG)
    double tail = 1;
    for (size_t i = std::max<size_t>(1, r.residualHistory.size() - 3); i < r.residualHistory.size(); ++i)
        tail = std::min(tail, r.residualHistory[i] / r.residualHistory[i - 1]);
    check(tail < 1e-2, "superlinear tail (best residual ratio of the last three steps)", tail, 1e-2);

    // Linear limit: a straight B-H line equals the linear solve; an exact Newton step needs one iteration.
    // (CG tolerance 1e-10: the singular systems stall near 1e-12.)
    Model2D lin = ringModel(s, nullptr, 2e6);
    const BHCurve line = BHCurve::linear(1000);
    PrismModel linear = extrude(mesh, lin), curved = linear;
    for (size_t p = 0; p < mesh.prisms(); ++p)
        if (md.curve[p % T]) curved.curve[p] = &line;
    NewtonOptions exact;
    exact.inexact = false;
    MagnetoOptions lopt;
    lopt.tolerance = 1e-10;
    const PrismResult a = solvePrism(linear, lopt), b = solvePrism(curved, lopt, exact);
    double diff = 0, bs = 0;
    for (size_t p = 0; p < mesh.prisms(); ++p)
        for (int x = 0; x < 3; ++x) {
            diff = std::max(diff, std::abs(a.B[p][size_t(x)] - b.B[p][size_t(x)]));
            bs = std::max(bs, std::abs(a.B[p][size_t(x)]));
        }
    std::cout << "    straight line: linear " << a.iterations << " CG (res " << a.relativeResidual << "), Newton " << b.newtonIterations << " steps, " << b.iterations << " CG (res " << b.relativeResidual << "), evaluations " << b.lineSearchEvaluations << "; |R|/|f|:";
    for (double v : b.residualHistory) std::cout << " " << v;
    std::cout << "\n";
    check(diff / bs < 1e-9 && b.newtonIterations == 1, "straight B-H line: one Newton step, the linear solution", diff / bs, 1e-9);
    check(std::abs(a.coenergy / b.coenergy - 1) < 1e-9, "straight B-H line: co-energy f.a - W = 1/2 f.a", std::abs(a.coenergy / b.coenergy - 1), 1e-9);
}

// ---- 3D: a C-core with a short coil ------------------------------------------------------------
// Iron (nonlinear) only in the middle of the z range and a coil of finite length: no z invariance.
// At fixed geometry the co-energy derivative against the current scale lambda (J = lambda J1) is
// dW'/dlambda = f1.a, which checks the nonlinear co-energy and the converged solution together.
void threeDimensional(const BHCurve& iron) {
    std::cout << "3D saturated model: iron and coil of finite length\n";
    const TriMesh2D s = square(16, -1, 1, -1, 1, .15);
    const PrismMesh mesh(s, {-1, -.6, -.35, -.2, -.1, 0, .1, .2, .35, .6, 1});
    auto build = [&](double je) {
        PrismModel model;
        model.mesh = &mesh;
        model.nu.assign(mesh.prisms(), 1 / mu0);
        model.curve.assign(mesh.prisms(), nullptr);
        model.current.assign(mesh.prisms(), Vec{0, 0, 0});
        for (size_t p = 0; p < mesh.prisms(); ++p) {
            const Vec c = mesh.centroid(p);
            const double r = std::hypot(c[0], c[1]);
            if (r > .45 && r < .75 && std::abs(c[2]) < .35 && c[0] > -.3) model.curve[p] = &iron; // C-core, opening at x < -0.3
            if (std::abs(c[0] - .1) < .15 && std::abs(c[1]) < .15 && std::abs(c[2]) < .2) model.current[p] = {0, 0, je};
        }
        return model;
    };
    MagnetoOptions opt;
    opt.tolerance = 1e-12;
    NewtonOptions nw;
    nw.tolerance = 1e-11;
    const double je = 4e7, dl = 1e-3;
    const PrismModel m0 = build(je), mp = build(je * (1 + dl)), mm = build(je * (1 - dl));
    const PrismResult r0 = solvePrism(m0, opt, nw), rp = solvePrism(mp, opt, nw), rm = solvePrism(mm, opt, nw);
    double bmax = 0;
    for (size_t p = 0; p < mesh.prisms(); ++p)
        if (m0.curve[p]) bmax = std::max(bmax, std::sqrt(r0.B[p][0] * r0.B[p][0] + r0.B[p][1] * r0.B[p][1] + r0.B[p][2] * r0.B[p][2]));
    // f1.a at lambda = 1: (W' + W) / 1 since W' = f.a - W
    const double fa = r0.coenergy + r0.energy, dW = (rp.coenergy - rm.coenergy) / (2 * dl);
    std::cout << "    " << r0.unknowns << " unknowns, max |B| in the iron " << bmax << " T; Newton " << r0.newtonIterations << " ("
              << r0.iterations << " CG), " << rp.newtonIterations << ", " << rm.newtonIterations << "; |R|/|f|:";
    for (double v : r0.residualHistory) std::cout << ' ' << v;
    std::cout << "\n    steps:";
    for (size_t i = 0; i < r0.stepHistory.size(); ++i) std::cout << " " << r0.stepHistory[i] << "/" << r0.linearHistory[i];
    std::cout << "\n    dW'/dlambda " << dW << " J, f.a " << fa << " J\n";
    check(r0.converged && rp.converged && rm.converged, "Newton converged (3 currents)");
    check(bmax > 1.9, "the core is saturated [T]", bmax, 1.9);
    // A cold start this deep in saturation (B beyond the end of the table) needs more than the 15 Newton
    // iterations of the machines (16-30 for 2.0-3.2 T in this core, the same with a smooth Frohlich curve).
    check(r0.newtonIterations <= 25, "at most 25 Newton iterations (cold start, deep saturation)", r0.newtonIterations, 25);
    check(std::abs(dW / fa - 1) < 1e-5, "co-energy derivative against the current equals f.a", std::abs(dW / fa - 1), 1e-5);
    // Saturation: the co-energy grows more slowly than lambda^2 (a linear model would give W' = f.a / 2).
    check(r0.coenergy > .5 * fa, "saturated: W' > f.a / 2", r0.coenergy / fa, .5);

    // The preconditioner kept over Newton iterations (refreshed when CG slows) against one built per iteration.
    NewtonOptions each = nw;
    each.reusePreconditioner = false;
    const PrismResult rb = solvePrism(m0, opt, each);
    double worst = 0, largest = 0;
    for (size_t p = 0; p < rb.B.size(); ++p)
        for (int x = 0; x < 3; ++x) {
            worst = std::max(worst, std::abs(r0.B[p][size_t(x)] - rb.B[p][size_t(x)]));
            largest = std::max(largest, std::abs(rb.B[p][size_t(x)]));
        }
    std::cout << "    preconditioners: kept " << r0.preconditionerBuilds << " builds (" << r0.iterations << " CG), built each time "
              << rb.preconditionerBuilds << " (" << rb.iterations << " CG); max |dB| / max |B| " << worst / largest << "\n";
    check(rb.converged && r0.preconditionerBuilds < rb.preconditionerBuilds, "kept preconditioner: fewer builds",
          r0.preconditionerBuilds, rb.preconditionerBuilds);
    check(worst < 1e-5 * largest, "kept preconditioner: the same field (/ largest)", worst / largest, 1e-5);
}

// ---- The test machine with saturating iron -----------------------------------------------------
void machine(const std::shared_ptr<const BHCurve>& iron) {
    std::cout << "test machine with pure-iron rotor and stator, overload current\n";
    BandSpec band;
    band.rInner = 10e-3;
    band.rOuter = 10.5e-3;
    band.layers = 4;
    band.sectors = 360;
    SectionMeshOptions so;
    so.maxSize = 2e-3;
    const SectionMesh sm = buildSectionMesh(machineSection(), band, so);
    const int S = band.sectors;
    MagnetoOptions opt;
    opt.tolerance = 1e-11;
    NewtonOptions nw;
    nw.tolerance = 1e-9;
    MachineModel linear{&sm, materials(1), {0, .005, .01}}, saturated = linear;
    saturated.materials[0].bh = iron;
    saturated.materials[2].bh = iron;
    QuasiStaticMachine lin(linear, opt), nl(saturated, opt, nw);
    const double je = 6e7;
    const MachineState s = state(30, S, je, pi / 2, 1);
    const MachineSolution cold = nl.solve(s, false);
    const MachineSolution l = lin.solve(s);
    double bmax = 0;
    const PrismResult& f = nl.field();
    for (size_t p = 0; p < nl.mesh().prisms(); ++p) {
        const int face = nl.mesh().section.region[p % nl.mesh().sectionTriangles()];
        if (face == 0 || face == 2) bmax = std::max(bmax, std::sqrt(f.B[p][0] * f.B[p][0] + f.B[p][1] * f.B[p][1] + f.B[p][2] * f.B[p][2]));
    }
    const MachineSolution again = nl.solve(s);
    const MachineSolution next = nl.solve(state(31, S, je, pi / 2, 1));
    const MachineSolution nextCold = nl.solve(state(31, S, je, pi / 2, 1), false);
    const double vw = virtualWork(nl, s, S);
    // (Whether saturation lowers the torque against mu_r 1000 depends on the machine: the pure-iron
    // curve is more permeable than 1000 below about 1.8 T. Only the consistency is checked here.)
    std::cout << "    torque " << cold.torque.total << " N*m (linear mu_r 1000: " << l.torque.total << "), virtual work " << vw
              << "; max |B| in the iron " << bmax << " T\n    Newton iterations: cold " << cold.newtonIterations << " (" << cold.iterations
              << " CG), next step warm " << next.newtonIterations << " (" << next.iterations << " CG), cold " << nextCold.newtonIterations << " ("
              << nextCold.iterations << " CG), same position " << again.newtonIterations << "\n";
    check(cold.converged && next.converged, "Newton converged");
    check(bmax > 1.9, "the iron saturates [T]", bmax, 1.9);
    check(cold.newtonIterations <= 15, "at most 15 Newton iterations from a cold start", cold.newtonIterations, 15);
    check(std::abs(vw / cold.torque.total - 1) < 2e-2, "Arkkio against the co-energy virtual work", std::abs(vw / cold.torque.total - 1), 2e-2);
    check(next.newtonIterations < nextCold.newtonIterations, "warm start saves Newton iterations", next.newtonIterations, nextCold.newtonIterations);
    check(again.newtonIterations == 0, "warm start from the solution of the same position", again.newtonIterations, 0);

    // Warm starts with air ends (the field is not z-invariant, the band edges carry in-plane A): a synchronous sweep
    // of 1 deg steps, the band edges new after each turn started from paths of old edges or from zero.
    std::cout << "  stack with air ends, synchronous sweep of 6 steps of 1 deg: new band edges from paths or from zero\n";
    int newton[2] = {0, 0};
    double worst = 0, scale = 0;
    std::vector<double> torque;
    for (int e = 0; e < 2; ++e) {
        MachineModel mm{&sm, materials(1), {-.01, -.004, -.001, 0, .001, .005, .009, .01, .011, .014, .02}};
        for (auto& m : mm.materials) { m.z0 = 0; m.z1 = .01; }
        mm.materials[0].bh = iron;
        mm.materials[2].bh = iron;
        mm.bandPathStart = e == 0;
        QuasiStaticMachine q(mm, opt, nw);
        for (int st = 40; st < 46; ++st) {
            const MachineSolution r = q.solve(state(st, S, je, pi / 2, 1));
            if (st > 40) newton[e] += r.newtonIterations;
            if (e == 0) torque.push_back(r.torque.total);
            else worst = std::max(worst, std::abs(r.torque.total - torque[size_t(st - 40)]));
            scale = std::max(scale, std::abs(r.torque.total));
        }
    }
    std::cout << "    Newton iterations over the 5 warm steps: from paths " << newton[0] << ", from zero " << newton[1] << "\n";
    check(newton[0] <= .85 * newton[1], "band edges from paths save Newton iterations", double(newton[0]) / newton[1], .85);
    check(worst < 1e-6 * scale, "the same torques (/ largest)", worst / scale, 1e-6);

    // A step that does not converge, with Newton limited to the iterations of the cold no-load start (9): the current
    // switched on at once at a fixed position takes 11 from the no-load solution, 7 + 7 in halves. The next step
    // starts from the last converged solution, not from the failed one; with stepSplits the step is solved again in
    // halves from it.
    std::cout << "  a step that does not converge: the next starts from the last converged solution; halves\n";
    {
        const MachineState s0 = state(30, S, 0, pi / 2, 1), s1 = state(30, S, je, pi / 2, 1), s2 = state(31, S, 0, pi / 2, 1);
        QuasiStaticMachine reference(saturated, opt, nw);
        const int coldIterations = reference.solve(s0, false).newtonIterations;
        const MachineSolution full = reference.solve(s1);
        NewtonOptions few = nw;
        few.maxIterations = coldIterations;
        MachineModel once = saturated;
        once.stepSplits = 0;
        QuasiStaticMachine a(once, opt, few), b(once, opt, few), halves(saturated, opt, few);
        const MachineSolution a0 = a.solve(s0, false), a1 = a.solve(s1), a2 = a.solve(s2);
        b.solve(s0, false);
        const MachineSolution b2 = b.solve(s2);
        halves.solve(s0, false);
        const MachineSolution h1 = halves.solve(s1);
        double dB = 0, largest = 0;
        const PrismResult &fh = halves.field(), &fr = reference.field();
        for (size_t p = 0; p < fr.B.size(); ++p)
            for (size_t x = 0; x < 3; ++x) {
                dB = std::max(dB, std::abs(fh.B[p][x] - fr.B[p][x]));
                largest = std::max(largest, std::abs(fr.B[p][x]));
            }
        std::cout << "    Newton iterations: cold no-load " << coldIterations << ", current on at once " << full.newtonIterations << "; limited to "
                  << few.maxIterations << ": the next step " << a2.newtonIterations << " (from the no-load solution alone " << b2.newtonIterations
                  << "); in halves " << h1.newtonIterations << " in all, torque " << h1.torque.total << " N*m (" << full.torque.total
                  << "), max |dB| / max |B| " << dB / largest << "\n";
        check(a0.converged && full.converged && !a1.converged && a1.splits == 0, "the step does not converge within the limit", full.newtonIterations,
              coldIterations);
        check(a2.converged && a2.torque.total == b2.torque.total && a2.newtonIterations == b2.newtonIterations,
              "the next step starts from the last converged solution", a2.torque.total - b2.torque.total, 0);
        check(h1.converged && h1.splits == 1 && h1.steps == s1.steps, "in halves it converges", h1.splits, 1);
        check(std::abs(h1.torque.total / full.torque.total - 1) < 1e-6, "in halves: the torque without the limit", std::abs(h1.torque.total / full.torque.total - 1),
              1e-6);
        check(dB < 1e-6 * largest, "in halves: the field of the requested state (/ largest)", dB / largest, 1e-6);
    }
}
} // namespace

int main() {
    try {
        curve();
        const auto iron = std::make_shared<const BHCurve>(BHCurve::fromFunction(pureIronB));
        twoDimensional(*iron);
        threeDimensional(*iron);
        machine(iron);
    } catch (const std::exception& e) {
        std::cout << "  FAIL exception: " << e.what() << '\n';
        ++failures;
    }
    std::cout << (failures ? "FAILED " : "all passed ") << failures << '\n';
    return failures ? 1 : 0;
}
