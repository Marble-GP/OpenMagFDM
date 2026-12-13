#include "magneto.h"
#include <Eigen/Sparse>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/solver/cg.hpp>
#include <chrono>
#include <cmath>
#include <memory>

namespace omfdm::d3 {
const char* name(Preconditioner p) {
    switch (p) {
    case Preconditioner::None: return "none";
    case Preconditioner::Jacobi: return "jacobi";
    case Preconditioner::SymmetricGaussSeidel: return "symmetric-gauss-seidel";
    case Preconditioner::HiptmairXu: return "hiptmair-xu";
    }
    return "?";
}

namespace {
using Sparse = Eigen::SparseMatrix<double, Eigen::RowMajor>;
using Vector = Eigen::VectorXd;
using Triplet = Eigen::Triplet<double>;
using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

// Global numbering: edges and faces of axis 0, then 1, then 2 (x fastest), nodes x fastest.
struct Layout {
    CubicalComplex cx;
    std::array<size_t, 4> edgeOffset{}, faceOffset{};
    size_t nodes = 0;
    explicit Layout(const Index& cells) {
        cx.cells = cells;
        for (int a = 0; a < 3; ++a) {
            edgeOffset[a + 1] = edgeOffset[a] + CubicalComplex::count(cx.edges(a));
            faceOffset[a + 1] = faceOffset[a] + CubicalComplex::count(cx.faces(a));
        }
        nodes = CubicalComplex::count(cx.nodes());
    }
    size_t edges() const { return edgeOffset[3]; }
    size_t faces() const { return faceOffset[3]; }
    size_t edge(int a, const Index& p) const { return edgeOffset[a] + CubicalComplex::index(p, cx.edges(a)); }
    size_t face(int a, const Index& p) const { return faceOffset[a] + CubicalComplex::index(p, cx.faces(a)); }
    size_t node(const Index& p) const { return CubicalComplex::index(p, cx.nodes()); }
    size_t cell(const Index& p) const { return CubicalComplex::index(p, cx.cells); }
    bool boundaryEdge(int a, const Index& p) const {
        for (int b = 0; b < 3; ++b)
            if (b != a && (p[b] == 0 || p[b] == cx.cells[b])) return true;
        return false;
    }
    bool interiorNode(const Index& p) const {
        for (int b = 0; b < 3; ++b)
            if (p[b] <= 0 || p[b] >= cx.cells[b]) return false;
        return true;
    }
};
Index shifted(Index p, int axis, int d) { p[axis] += d; return p; }

// Weighted nodal Laplacian on interior nodes (Dirichlet on the outer nodes).
// Weight of the link in direction a: coefficient * dual area / length, with the
// coefficient the area-weighted mean of the four cells around the link.
Sparse nodalLaplacian(const Layout& L, const MagnetoModel& m, const GridGeometry& g, const std::vector<int>& nodeRed, int count, bool unitWeights) {
    std::vector<Triplet> t;
    t.reserve(size_t(count) * 7);
    for (int a = 0; a < 3; ++a) {
        const int u = (a + 1) % 3, w = (a + 2) % 3;
        const auto n = L.cx.edges(a);
        CubicalComplex::each(n, [&](Index p) {
            const Index q = shifted(p, a, 1);
            const int i = nodeRed[L.node(p)], j = nodeRed[L.node(q)];
            if (i < 0 && j < 0) return;
            double sum = 0, area = 0;
            for (int du = -1; du <= 0; ++du)
                for (int dw = -1; dw <= 0; ++dw) {
                    Index cp = p;
                    cp[u] += du;
                    cp[w] += dw;
                    if (cp[u] < 0 || cp[w] < 0 || cp[u] >= L.cx.cells[u] || cp[w] >= L.cx.cells[w]) continue;
                    const double part = .25 * g.cell(u, cp[u]) * g.cell(w, cp[w]); // quarter of the cell inside the dual face
                    sum += m.nu[L.cell(cp)] * part;
                    area += part;
                }
            const double weight = unitWeights ? 1.0 : sum / area * g.dual(u, p[u]) * g.dual(w, p[w]) / g.cell(a, p[a]);
            if (i >= 0) t.emplace_back(i, i, weight);
            if (j >= 0) t.emplace_back(j, j, weight);
            if (i >= 0 && j >= 0) {
                t.emplace_back(i, j, -weight);
                t.emplace_back(j, i, -weight);
            }
        });
    }
    Sparse A(count, count);
    A.setFromTriplets(t.begin(), t.end());
    A.makeCompressed();
    return A;
}

using AmgPrecond = amgcl::amg<amgcl::backend::builtin<double>, amgcl::coarsening::smoothed_aggregation, amgcl::relaxation::spai0>;
struct Amg {
    Sparse A; // keeps the CRS arrays alive for the hierarchy build
    std::vector<int> ptr, col;
    std::vector<double> val;
    std::unique_ptr<AmgPrecond> precond;
    explicit Amg(Sparse matrix) : A(std::move(matrix)) {
        const int n = int(A.rows());
        ptr.assign(A.outerIndexPtr(), A.outerIndexPtr() + n + 1);
        col.assign(A.innerIndexPtr(), A.innerIndexPtr() + A.nonZeros());
        val.assign(A.valuePtr(), A.valuePtr() + A.nonZeros());
        precond = std::make_unique<AmgPrecond>(std::tie(n, ptr, col, val));
    }
    // One V-cycle from a zero guess: a fixed symmetric operator, safe inside CG.
    void apply(const Vector& rhs, Vector& x) const {
        std::vector<double> r(rhs.data(), rhs.data() + rhs.size()), y(rhs.size(), 0.0);
        precond->apply(r, y);
        x = Eigen::Map<Vector>(y.data(), long(y.size()));
    }
};

// Solves L x = b to a tight tolerance (used to clean the source).
Vector solveLaplacian(const Sparse& A, const Vector& b) {
    using Solver = amgcl::make_solver<AmgPrecond, amgcl::solver::cg<amgcl::backend::builtin<double>>>;
    const int n = int(A.rows());
    std::vector<int> ptr(A.outerIndexPtr(), A.outerIndexPtr() + n + 1), col(A.innerIndexPtr(), A.innerIndexPtr() + A.nonZeros());
    std::vector<double> val(A.valuePtr(), A.valuePtr() + A.nonZeros());
    Solver::params prm;
    prm.solver.tol = 1e-13;
    prm.solver.maxiter = 2000;
    Solver solver(std::tie(n, ptr, col, val), prm);
    std::vector<double> rhs(b.data(), b.data() + n), x(n, 0.0);
    solver(rhs, x);
    return Eigen::Map<Vector>(x.data(), n);
}

// In-place Gauss-Seidel sweep on a CSR matrix with sorted columns.
void gaussSeidel(const Sparse& K, const Vector& diag, const Vector& rhs, Vector& x, bool forward) {
    const int n = int(K.rows());
    const int* outer = K.outerIndexPtr();
    const int* inner = K.innerIndexPtr();
    const double* value = K.valuePtr();
    auto row = [&](int i) {
        double s = rhs[i];
        for (int k = outer[i]; k < outer[i + 1]; ++k)
            if (inner[k] != i) s -= value[k] * x[inner[k]];
        x[i] = s / diag[i];
    };
    if (forward)
        for (int i = 0; i < n; ++i) row(i);
    else
        for (int i = n - 1; i >= 0; --i) row(i);
}
} // namespace

GridGeometry::GridGeometry(const Index& cellCount, const Vec& spacing) : cells(cellCount) {
    for (int a = 0; a < 3; ++a) {
        require(cells[a] >= 1 && spacing[a] > 0 && std::isfinite(spacing[a]), "Invalid grid");
        node[a].resize(size_t(cells[a]) + 1);
        for (int i = 0; i <= cells[a]; ++i) node[a][size_t(i)] = i * spacing[a];
        width[a].assign(size_t(cells[a]), spacing[a]);
    }
}

GridGeometry::GridGeometry(const Index& cellCount, const std::array<std::vector<double>, 3>& nodes) : cells(cellCount), node(nodes) {
    for (int a = 0; a < 3; ++a) {
        require(cells[a] >= 1 && node[a].size() == size_t(cells[a]) + 1, "Node coordinate count mismatch");
        width[a].resize(size_t(cells[a]));
        for (int i = 0; i < cells[a]; ++i) {
            const double w = node[a][size_t(i) + 1] - node[a][size_t(i)];
            require(w > 0 && std::isfinite(w), "Node coordinates must increase");
            width[a][size_t(i)] = w;
        }
    }
}

double GridGeometry::maxAspect() const {
    double worst = 1;
    CubicalComplex::each(cells, [&](Index p) {
        double lo = 1e300, hi = 0;
        for (int a = 0; a < 3; ++a) {
            lo = std::min(lo, width[a][size_t(p[a])]);
            hi = std::max(hi, width[a][size_t(p[a])]);
        }
        worst = std::max(worst, hi / lo);
    });
    return worst;
}

std::vector<double> stretchedNodes(double start, double h, int inner, int outer, double ratio) {
    require(inner >= 1 && outer >= 0 && h > 0 && ratio >= 1, "Invalid stretched axis");
    std::vector<double> widths;
    for (int i = outer; i >= 1; --i) widths.push_back(h * std::pow(ratio, i));
    for (int i = 0; i < inner; ++i) widths.push_back(h);
    for (int i = 1; i <= outer; ++i) widths.push_back(h * std::pow(ratio, i));
    double lo = start;
    for (int i = 1; i <= outer; ++i) lo -= h * std::pow(ratio, i);
    std::vector<double> nodes{lo};
    for (double w : widths) nodes.push_back(nodes.back() + w);
    return nodes;
}

MagnetoResult solveMagnetostatic(const MagnetoModel& model, const MagnetoOptions& options) {
    const auto setupStart = Clock::now();
    const Index cells = model.cells;
    for (int a = 0; a < 3; ++a) require(cells[a] >= 2, "Invalid grid");
    const GridGeometry geo = model.geometry();
    require(model.nu.size() == CubicalComplex::count(cells), "Reluctivity size mismatch");
    for (double v : model.nu) require(v > 0 && std::isfinite(v), "Reluctivity must be positive and finite");
    require(model.magnetization.empty() || model.magnetization.size() == model.nu.size(), "Magnetisation size mismatch");
    require(model.nuAxis.empty() || model.nuAxis.size() == model.nu.size(), "Reluctivity tensor size mismatch");
    for (int a = 0; a < 3; ++a)
        require(model.faceReluctance[a].empty() || model.faceReluctance[a].size() == CubicalComplex::count(Layout(cells).cx.faces(a)), "Face reluctance size mismatch");
    for (const Vec& v : model.nuAxis)
        for (double x : v) require(x > 0 && std::isfinite(x), "Reluctivity must be positive and finite");
    auto nuAt = [&](size_t c, int a) { return model.nuAxis.empty() ? model.nu[c] : model.nuAxis[c][a]; };
    Layout L(cells);
    if (!model.current.empty() && !model.current[0].empty())
        for (int a = 0; a < 3; ++a) require(model.current[a].size() == CubicalComplex::count(L.cx.edges(a)), "Current size mismatch");

    // Curl matrix C (faces x edges) and the face reluctance M.
    std::vector<Triplet> ct;
    ct.reserve(L.faces() * 4);
    Vector M(long(L.faces())), mag = Vector::Zero(long(L.faces()));
    for (int a = 0; a < 3; ++a) {
        const int u = (a + 1) % 3, w = (a + 2) % 3;
        const auto n = L.cx.faces(a);
        CubicalComplex::each(n, [&](Index p) {
            const size_t f = L.face(a, p);
            const Index pu = shifted(p, u, 1), pw = shifted(p, w, 1);
            ct.emplace_back(long(f), long(L.edge(w, pu)), 1.0);
            ct.emplace_back(long(f), long(L.edge(w, p)), -1.0);
            ct.emplace_back(long(f), long(L.edge(u, pw)), -1.0);
            ct.emplace_back(long(f), long(L.edge(u, p)), 1.0);
            double reluctance = 0, magnet = 0;
            for (int side = -1; side <= 0; ++side) {
                Index cp = p;
                cp[a] += side;
                if (cp[a] < 0 || cp[a] >= cells[a]) continue;
                const size_t c = L.cell(cp);
                reluctance += nuAt(c, a) * geo.cell(a, cp[a]) * .5;
                if (!model.magnetization.empty()) magnet += model.magnetization[c][a] * geo.cell(a, cp[a]) * .5;
            }
            M[long(f)] = reluctance / geo.area(a, p);
            if (!model.faceReluctance[a].empty()) {
                const double over = model.faceReluctance[a][CubicalComplex::index(p, n)];
                if (over > 0) M[long(f)] = over;
            }
            mag[long(f)] = magnet;
        });
    }
    Sparse C(long(L.faces()), long(L.edges()));
    C.setFromTriplets(ct.begin(), ct.end());
    C.makeCompressed();
    Sparse Ct = C.transpose();
    Sparse K = Ct * (M.asDiagonal() * C);
    if (!model.nuOffDiagonal.empty()) {
        require(model.nuOffDiagonal.size() == model.nu.size() && !model.nuAxis.empty(), "Off-diagonal reluctivity needs nuAxis of the same size");
        std::vector<Triplet> mt;
        CubicalComplex::each(cells, [&](Index p) {
            const size_t c = L.cell(p);
            const Vec& o = model.nuOffDiagonal[c];
            const double V = geo.volume(p);
            const int pa[3][2] = {{0, 1}, {1, 2}, {2, 0}};
            for (int k = 0; k < 3; ++k) {
                if (o[k] == 0) continue;
                const int a = pa[k][0], b = pa[k][1];
                const double v = V * o[k] / (4 * geo.area(a, p) * geo.area(b, p));
                for (int sa = 0; sa < 2; ++sa)
                    for (int sb = 0; sb < 2; ++sb) {
                        const long fa = long(L.face(a, shifted(p, a, sa))), fb = long(L.face(b, shifted(p, b, sb)));
                        mt.emplace_back(fa, fb, v);
                        mt.emplace_back(fb, fa, v);
                    }
            }
        });
        Sparse Moff(long(L.faces()), long(L.faces()));
        Moff.setFromTriplets(mt.begin(), mt.end());
        K += Ct * (Moff * C);
    }
    K.makeCompressed();

    // Reduced numbering (interior edges / nodes only).
    std::vector<int> edgeRed(L.edges(), -1), nodeRed(L.nodes, -1);
    Vector aBoundary = Vector::Zero(long(L.edges()));
    int ne = 0, nn = 0;
    for (int a = 0; a < 3; ++a)
        CubicalComplex::each(L.cx.edges(a), [&](Index p) {
            const size_t e = L.edge(a, p);
            if (!L.boundaryEdge(a, p)) edgeRed[e] = ne++;
            else if (model.boundaryValue) aBoundary[long(e)] = model.boundaryValue(a, p);
        });
    CubicalComplex::each(L.cx.nodes(), [&](Index p) {
        if (L.interiorNode(p)) nodeRed[L.node(p)] = nn++;
    });

    // Source: current through dual faces plus magnet term, minus the known boundary part.
    Vector f = Vector::Zero(long(L.edges()));
    if (!model.current.empty() && !model.current[0].empty())
        for (int a = 0; a < 3; ++a)
            for (size_t i = 0; i < model.current[a].size(); ++i) f[long(L.edgeOffset[a] + i)] += model.current[a][i];
    if (!model.magnetization.empty()) f += Ct * mag;
    f -= K * aBoundary;
    Vector rhs(ne);
    for (size_t e = 0; e < L.edges(); ++e)
        if (edgeRed[e] >= 0) rhs[edgeRed[e]] = f[long(e)];

    std::vector<Triplet> kt;
    kt.reserve(size_t(K.nonZeros()));
    for (int i = 0; i < K.outerSize(); ++i) {
        if (edgeRed[i] < 0) continue;
        for (Sparse::InnerIterator it(K, i); it; ++it)
            if (edgeRed[it.col()] >= 0) kt.emplace_back(edgeRed[i], edgeRed[it.col()], it.value());
    }
    Sparse Kr(ne, ne);
    Kr.setFromTriplets(kt.begin(), kt.end());
    Kr.makeCompressed();
    Vector diag = Kr.diagonal();
    for (int i = 0; i < ne; ++i) require(diag[i] > 0, "Singular edge row");

    // Gradient G (edges x nodes) and vector interpolation Pi (edges x 3 nodes), interior only.
    std::vector<Triplet> gt, pt;
    for (int a = 0; a < 3; ++a)
        CubicalComplex::each(L.cx.edges(a), [&](Index p) {
            const int e = edgeRed[L.edge(a, p)];
            if (e < 0) return;
            const int i0 = nodeRed[L.node(p)], i1 = nodeRed[L.node(shifted(p, a, 1))];
            if (i0 >= 0) { gt.emplace_back(e, i0, -1.0); pt.emplace_back(e, a * nn + i0, geo.cell(a, p[a]) * .5); }
            if (i1 >= 0) { gt.emplace_back(e, i1, 1.0); pt.emplace_back(e, a * nn + i1, geo.cell(a, p[a]) * .5); }
        });
    Sparse G(ne, nn), Pi(ne, 3 * nn);
    G.setFromTriplets(gt.begin(), gt.end());
    Pi.setFromTriplets(pt.begin(), pt.end());
    Sparse Gt = G.transpose(), Pit = Pi.transpose();

    MagnetoResult result;
    result.unknowns = size_t(ne);
    result.nonzeros = size_t(Kr.nonZeros());
    const double sourceScale = std::max(rhs.cwiseAbs().maxCoeff(), 1e-300);
    {
        Vector divergence = Gt * rhs;
        result.sourceDivergence = divergence.size() ? divergence.cwiseAbs().maxCoeff() / sourceScale : 0;
        if (options.projectSource && result.sourceDivergence > 1e-14) {
            const Sparse unit = nodalLaplacian(L, model, geo, nodeRed, nn, true);
            rhs -= G * solveLaplacian(unit, divergence);
        }
    }

    // Preconditioner.
    std::unique_ptr<Amg> amg;
    if (options.preconditioner == Preconditioner::HiptmairXu)
        amg = std::make_unique<Amg>(nodalLaplacian(L, model, geo, nodeRed, nn, false));
    Vector scratchR(ne), scratchX(ne), nodal(nn), nodal3(3 * nn);
    auto apply = [&](const Vector& r, Vector& z) {
        switch (options.preconditioner) {
        case Preconditioner::None: z = r; break;
        case Preconditioner::Jacobi: z = r.cwiseQuotient(diag); break;
        case Preconditioner::SymmetricGaussSeidel:
            z.setZero(ne);
            gaussSeidel(Kr, diag, r, z, true);
            gaussSeidel(Kr, diag, r, z, false);
            break;
        case Preconditioner::HiptmairXu: {
            // Forward GS, auxiliary-space corrections on the new residual, backward GS.
            z.setZero(ne);
            gaussSeidel(Kr, diag, r, z, true);
            scratchR = r - Kr * z;
            Vector gr = Gt * scratchR;
            amg->apply(gr, nodal);
            z += G * nodal;
            Vector pr = Pit * scratchR;
            for (int a = 0; a < 3; ++a) {
                Vector part = pr.segment(a * nn, nn), sol;
                amg->apply(part, sol);
                nodal3.segment(a * nn, nn) = sol;
            }
            z += Pi * nodal3;
            gaussSeidel(Kr, diag, r, z, false);
            break;
        }
        }
    };
    result.setupSeconds = seconds(setupStart);

    // Preconditioned CG on the singular (consistent) reduced system.
    const auto solveStart = Clock::now();
    Vector x = Vector::Zero(ne), r = rhs, z(ne), p(ne), Kp(ne);
    const double bnorm = rhs.norm();
    if (bnorm > 0) {
        apply(r, z);
        p = z;
        double rz = r.dot(z);
        result.relativeResidual = 1;
        for (int it = 0; it < options.maxIterations; ++it) {
            Kp = Kr * p;
            const double alpha = rz / p.dot(Kp);
            x += alpha * p;
            r -= alpha * Kp;
            result.iterations = it + 1;
            result.relativeResidual = r.norm() / bnorm;
            if (result.relativeResidual <= options.tolerance) { result.converged = true; break; }
            apply(r, z);
            const double rzNew = r.dot(z);
            p = z + (rzNew / rz) * p;
            rz = rzNew;
        }
    } else {
        result.converged = true;
    }
    result.solveSeconds = seconds(solveStart);

    // Fields: scatter, b = C a, cell-centred B, energy, div b.
    Vector aFull = aBoundary;
    for (size_t e = 0; e < L.edges(); ++e)
        if (edgeRed[e] >= 0) aFull[long(e)] = x[edgeRed[e]];
    Vector bFull = C * aFull;
    for (int a = 0; a < 3; ++a) {
        result.a[a].assign(aFull.data() + L.edgeOffset[a], aFull.data() + L.edgeOffset[a + 1]);
        result.b[a].assign(bFull.data() + L.faceOffset[a], bFull.data() + L.faceOffset[a + 1]);
    }
    result.cellB.assign(CubicalComplex::count(cells), Vec{});
    CubicalComplex::each(cells, [&](Index p) {
        const double volume = geo.volume(p);
        Vec B{};
        double e = 0;
        for (int a = 0; a < 3; ++a) {
            B[a] = (bFull[long(L.face(a, p))] + bFull[long(L.face(a, shifted(p, a, 1)))]) * .5 / geo.area(a, p);
            e += nuAt(L.cell(p), a) * B[a] * B[a];
        }
        const size_t c = L.cell(p);
        if (!model.nuOffDiagonal.empty()) {
            const Vec& o = model.nuOffDiagonal[c];
            e += 2 * (o[0] * B[0] * B[1] + o[1] * B[1] * B[2] + o[2] * B[2] * B[0]);
        }
        result.cellB[c] = B;
        result.energy += .5 * e * volume;
    });
    const auto div = L.cx.divergence(result.b);
    double maxDiv = 0, maxB = 0;
    for (double v : div) maxDiv = std::max(maxDiv, std::abs(v));
    for (int a = 0; a < 3; ++a)
        for (double v : result.b[a]) maxB = std::max(maxB, std::abs(v));
    result.divergenceB = maxB > 0 ? maxDiv / maxB : 0;
    return result;
}

Vec laminateReluctivity(double nuA, double nuB, double f, const Vec& normal) {
    require(f >= 0 && f <= 1 && nuA > 0 && nuB > 0, "Invalid laminate");
    const double series = (1 - f) * nuA + f * nuB;
    const double parallel = 1 / ((1 - f) / nuA + f / nuB);
    const double n2 = normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
    if (!(n2 > 0)) { const double iso = 1 / ((1 - f) / nuA + f / nuB); return {iso, iso, iso}; }
    Vec out{};
    for (int a = 0; a < 3; ++a) {
        const double c2 = normal[a] * normal[a] / n2;
        out[a] = c2 * series + (1 - c2) * parallel;
    }
    return out;
}

void faceReluctanceFromSampler(MagnetoModel& model, const std::function<double(double, double, double)>& mu, int slices, int samples) {
    const GridGeometry g = model.geometry();
    CubicalComplex cx;
    cx.cells = model.cells;
    for (int a = 0; a < 3; ++a) {
        const int u = (a + 1) % 3, w = (a + 2) % 3;
        const auto n = cx.faces(a);
        model.faceReluctance[a].assign(CubicalComplex::count(n), 0.0);
        CubicalComplex::each(n, [&](Index p) {
            // dual edge along a: from the centre of cell p[a]-1 to the centre of cell p[a] (half cells at the box)
            const double lo = p[a] > 0 ? g.centre(a, p[a] - 1) : g.node[a][0];
            const double hi = p[a] < model.cells[a] ? g.centre(a, p[a]) : g.node[a].back();
            const double u0 = g.node[u][size_t(p[u])], du = g.cell(u, p[u]);
            const double w0 = g.node[w][size_t(p[w])], dw = g.cell(w, p[w]);
            double sum = 0, first = -1;
            bool mixed = false;
            for (int k = 0; k < slices; ++k) {
                double meanMu = 0;
                for (int j = 0; j < samples; ++j)
                    for (int i = 0; i < samples; ++i) {
                        double x[3];
                        x[a] = lo + (k + .5) / slices * (hi - lo);
                        x[u] = u0 + (i + .5) / samples * du;
                        x[w] = w0 + (j + .5) / samples * dw;
                        const double m = mu(x[0], x[1], x[2]);
                        if (first < 0) first = m;
                        else if (m != first) mixed = true;
                        meanMu += m;
                    }
                meanMu /= samples * samples;
                sum += (hi - lo) / slices / meanMu;
            }
            if (mixed) model.faceReluctance[a][CubicalComplex::index(p, n)] = sum / (du * dw);
        });
    }
}

void laminateTensor(double nuA, double nuB, double f, const Vec& normal, Vec& diagonal, Vec& offDiagonal) {
    require(f >= 0 && f <= 1 && nuA > 0 && nuB > 0, "Invalid laminate");
    const double series = (1 - f) * nuA + f * nuB, parallel = 1 / ((1 - f) / nuA + f / nuB);
    const double n2 = normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
    if (!(n2 > 0)) { diagonal = {parallel, parallel, parallel}; offDiagonal = {0, 0, 0}; return; }
    Vec n{};
    for (int a = 0; a < 3; ++a) n[a] = normal[a] / std::sqrt(n2);
    // nu = P series + (I - P) parallel, P = n n^T
    for (int a = 0; a < 3; ++a) diagonal[a] = parallel + (series - parallel) * n[a] * n[a];
    offDiagonal = {(series - parallel) * n[0] * n[1], (series - parallel) * n[1] * n[2], (series - parallel) * n[2] * n[0]};
}

Vec laminateMagnetization(double nuA, const Vec& mA, double nuB, const Vec& mB, double f, const Vec& normal) {
    require(f >= 0 && f <= 1 && nuA > 0 && nuB > 0, "Invalid laminate");
    const double parallel = 1 / ((1 - f) / nuA + f / nuB);
    Vec series{}, tangential{};
    for (int a = 0; a < 3; ++a) {
        series[a] = (1 - f) * mA[a] + f * mB[a];
        tangential[a] = parallel * ((1 - f) * mA[a] / nuA + f * mB[a] / nuB);
    }
    const double n2 = normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2];
    if (!(n2 > 0)) return tangential;
    double sn = 0, tn = 0;
    for (int a = 0; a < 3; ++a) { sn += series[a] * normal[a]; tn += tangential[a] * normal[a]; }
    Vec out{};
    for (int a = 0; a < 3; ++a) out[a] = tangential[a] + (sn - tn) * normal[a] / n2; // P series + (I - P) tangential
    return out;
}

EdgeField edgeCurrentFromCellDensity(const Index& cells, const Vec& spacing, const std::vector<Vec>& density) {
    return edgeCurrentFromCellDensity(GridGeometry(cells, spacing), density);
}

EdgeField edgeCurrentFromCellDensity(const GridGeometry& g, const std::vector<Vec>& density) {
    const Index cells = g.cells;
    require(density.size() == CubicalComplex::count(cells), "Current density size mismatch");
    CubicalComplex cx;
    cx.cells = cells;
    EdgeField out;
    for (int a = 0; a < 3; ++a) {
        const int u = (a + 1) % 3, w = (a + 2) % 3;
        out[a].assign(CubicalComplex::count(cx.edges(a)), 0.0);
        CubicalComplex::each(cx.edges(a), [&](Index p) {
            double sum = 0;
            for (int du = -1; du <= 0; ++du)
                for (int dw = -1; dw <= 0; ++dw) {
                    Index c = p;
                    c[u] += du;
                    c[w] += dw;
                    if (c[u] < 0 || c[w] < 0 || c[u] >= cells[u] || c[w] >= cells[w]) continue;
                    sum += density[CubicalComplex::index(c, cells)][a] * .25 * g.cell(u, c[u]) * g.cell(w, c[w]);
                }
            out[a][CubicalComplex::index(p, cx.edges(a))] = sum;
        });
    }
    return out;
}

NonlinearResult solveNonlinear(MagnetoModel model, const NonlinearOptions& options) {
    require(bool(options.nu), "Nonlinear reluctivity law missing");
    require(model.nuAxis.empty() && model.nuOffDiagonal.empty(), "Nonlinear solve with a reluctivity tensor is not supported yet");
    for (int a = 0; a < 3; ++a) require(model.faceReluctance[a].empty(), "Nonlinear solve with face reluctance overrides is not supported yet");
    NonlinearResult out;
    const size_t cells = model.nu.size();
    for (int it = 0; it < options.maxIterations; ++it) {
        out.field = solveMagnetostatic(model, options.linear);
        require(out.field.converged, "Linear solve inside the nonlinear iteration did not converge");
        out.linearIterations += out.field.iterations;
        double change = 0;
        for (size_t c = 0; c < cells; ++c) {
            const Vec& B = out.field.cellB[c];
            const double target = options.nu(c, B[0] * B[0] + B[1] * B[1] + B[2] * B[2]);
            const double next = (1 - options.damping) * model.nu[c] + options.damping * target;
            change = std::max(change, std::abs(next - model.nu[c]) / model.nu[c]);
            model.nu[c] = next;
        }
        out.iterations = it + 1;
        out.change = change;
        if (change <= options.tolerance) { out.converged = true; break; }
    }
    out.reluctivity = model.nu;
    return out;
}

Vec maxwellForce(const MagnetoModel& model, const MagnetoResult& r, const Index& lo, const Index& hi, double nuAir, double* absoluteScale) {
    Layout L(model.cells);
    const GridGeometry geo = model.geometry();
    Vec force{};
    double scale = 0;
    for (int a = 0; a < 3; ++a) {
        const int u = (a + 1) % 3, w = (a + 2) % 3;
        for (int side = 0; side < 2; ++side) {
            // Face plane between cell layers (plane-1 | plane); outward normal sign.
            const int plane = side == 0 ? lo[a] : hi[a];
            const double sign = side == 0 ? -1 : 1;
            for (int j = lo[u]; j < hi[u]; ++j)
                for (int k = lo[w]; k < hi[w]; ++k) {
                    Index inside{}, outside{};
                    inside[a] = plane + (side == 0 ? 0 : -1);
                    outside[a] = plane + (side == 0 ? -1 : 0);
                    inside[u] = outside[u] = j;
                    inside[w] = outside[w] = k;
                    Index face = inside;
                    face[a] = plane;
                    const double area = geo.cell(u, j) * geo.cell(w, k);
                    const double wi = geo.cell(a, inside[a]), wo = geo.cell(a, outside[a]); // linear interpolation to the face
                    const Vec& bi = r.cellB[L.cell(inside)];
                    const Vec& bo = r.cellB[L.cell(outside)];
                    Vec B{};
                    B[a] = r.b[a][CubicalComplex::index(face, L.cx.faces(a))] / area; // exact normal component
                    B[u] = (wo * bi[u] + wi * bo[u]) / (wi + wo);
                    B[w] = (wo * bi[w] + wi * bo[w]) / (wi + wo);
                    const double b2 = B[0] * B[0] + B[1] * B[1] + B[2] * B[2];
                    // F_i = nu (B_i B_n - 1/2 B^2 n_i) dA, n = sign e_a
                    for (int i = 0; i < 3; ++i) force[i] += nuAir * (B[i] * B[a] * sign - .5 * b2 * (i == a ? sign : 0)) * area;
                    scale += nuAir * (std::abs(B[a]) * std::sqrt(b2) + .5 * b2) * area;
                }
        }
    }
    if (absoluteScale) *absoluteScale = scale;
    return force;
}
} // namespace omfdm::d3
