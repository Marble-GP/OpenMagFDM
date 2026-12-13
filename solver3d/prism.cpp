#include "prism.h"
#include "krylov.h"
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>

namespace omfdm::d3 {
namespace {
using krylov::Sparse;
using krylov::Vector;
using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }
using P2 = std::array<double, 2>;

// Barycentric gradients and area of a section triangle.
struct Triangle {
    std::array<P2, 3> p{}, grad{};
    double area = 0;
};
Triangle triangle(const TriMesh2D& m, size_t t) {
    Triangle g;
    for (int i = 0; i < 3; ++i) g.p[size_t(i)] = m.nodes[size_t(m.triangles[t][size_t(i)])];
    const auto& p = g.p;
    const double twice = (p[1][0] - p[0][0]) * (p[2][1] - p[0][1]) - (p[2][0] - p[0][0]) * (p[1][1] - p[0][1]);
    require(twice > 0 && std::isfinite(twice), "Section triangle is degenerate or not counter-clockwise");
    g.area = .5 * twice;
    for (int i = 0; i < 3; ++i) {
        const int j = (i + 1) % 3, k = (i + 2) % 3;
        g.grad[size_t(i)] = {(p[size_t(j)][1] - p[size_t(k)][1]) / twice, (p[size_t(k)][0] - p[size_t(j)][0]) / twice};
    }
    return g;
}

// Edge basis (without the global orientation signs) and its curl at (l, zeta).
struct Basis {
    std::array<Vec, 9> value, curl;
};
void basis(const Triangle& g, double h, const double l[3], double zeta, Basis& out) {
    for (int k = 0; k < 3; ++k) {
        const int i = k, j = (k + 1) % 3;
        const P2 &gi = g.grad[size_t(i)], &gj = g.grad[size_t(j)];
        const double wx = l[i] * gj[0] - l[j] * gi[0], wy = l[i] * gj[1] - l[j] * gi[1];
        const double c2 = 2 * (gi[0] * gj[1] - gi[1] * gj[0]);
        out.value[size_t(k)] = {wx * (1 - zeta), wy * (1 - zeta), 0};
        out.curl[size_t(k)] = {wy / h, -wx / h, c2 * (1 - zeta)};
        out.value[size_t(k) + 3] = {wx * zeta, wy * zeta, 0};
        out.curl[size_t(k) + 3] = {-wy / h, wx / h, c2 * zeta};
    }
    for (int i = 0; i < 3; ++i) {
        out.value[size_t(i) + 6] = {0, 0, l[i] / h};
        out.curl[size_t(i) + 6] = {g.grad[size_t(i)][1] / h, -g.grad[size_t(i)][0] / h, 0};
    }
}
double dot(const Vec& a, const Vec& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

const double kBary[3][3] = {{.5, .5, 0}, {0, .5, .5}, {.5, 0, .5}};
const double kZeta[2] = {.5 - 0.28867513459481288225, .5 + 0.28867513459481288225};

struct PrismDofs {
    std::array<size_t, 9> edge{};
    std::array<double, 9> sign{};
};
PrismDofs prismDofs(const PrismMesh& m, size_t prism) {
    const size_t T = m.sectionTriangles(), E = m.topology.edges.size(), N = m.sectionNodes();
    const size_t t = prism % T, l = prism / T, H = m.horizontalEdges();
    const auto& v = m.section.triangles[t];
    const auto& te = m.topology.triangleEdges[t];
    PrismDofs d;
    for (size_t k = 0; k < 3; ++k) {
        const double s = v[k] < v[(k + 1) % 3] ? 1.0 : -1.0;
        d.edge[k] = l * E + size_t(te[k]);
        d.edge[k + 3] = (l + 1) * E + size_t(te[k]);
        d.sign[k] = d.sign[k + 3] = s;
        d.edge[k + 6] = H + l * N + size_t(v[k]);
        d.sign[k + 6] = 1.0;
    }
    return d;
}

// Reduced CSR pattern (values zero) from element dof lists; -1 entries are dropped.
template <size_t K, class DofFn>
Sparse pattern(size_t elements, int n, DofFn dofs) {
    std::vector<int64_t> start(size_t(n) + 1, 0);
    std::array<int, K> d{};
    for (size_t e = 0; e < elements; ++e) {
        dofs(e, d);
        for (int x : d)
            if (x >= 0) ++start[size_t(x) + 1];
    }
    for (size_t i = 0; i < size_t(n); ++i) start[i + 1] += start[i];
    std::vector<uint32_t> incident(static_cast<size_t>(start[size_t(n)]));
    {
        std::vector<int64_t> cursor(start.begin(), start.end() - 1);
        for (size_t e = 0; e < elements; ++e) {
            dofs(e, d);
            for (int x : d)
                if (x >= 0) incident[size_t(cursor[size_t(x)]++)] = uint32_t(e);
        }
    }
    auto rowColumns = [&](int r, std::vector<int>& buf) {
        buf.clear();
        std::array<int, K> dd{};
        for (int64_t k = start[size_t(r)]; k < start[size_t(r) + 1]; ++k) {
            dofs(incident[size_t(k)], dd);
            for (int x : dd)
                if (x >= 0) buf.push_back(x);
        }
        std::sort(buf.begin(), buf.end());
        buf.erase(std::unique(buf.begin(), buf.end()), buf.end());
    };
    std::vector<int64_t> outer(size_t(n) + 1, 0);
#pragma omp parallel
    {
        std::vector<int> buf;
#pragma omp for schedule(dynamic, 4096)
        for (int r = 0; r < n; ++r) {
            rowColumns(r, buf);
            outer[size_t(r) + 1] = int64_t(buf.size());
        }
    }
    for (size_t i = 0; i < size_t(n); ++i) outer[i + 1] += outer[i];
    require(outer[size_t(n)] < INT_MAX, "Matrix too large for 32-bit indices");
    Sparse A(n, n);
    A.resizeNonZeros(long(outer[size_t(n)]));
    for (size_t i = 0; i <= size_t(n); ++i) A.outerIndexPtr()[i] = int(outer[i]);
    std::fill(A.valuePtr(), A.valuePtr() + outer[size_t(n)], 0.0);
#pragma omp parallel
    {
        std::vector<int> buf;
#pragma omp for schedule(dynamic, 4096)
        for (int r = 0; r < n; ++r) {
            rowColumns(r, buf);
            std::copy(buf.begin(), buf.end(), A.innerIndexPtr() + outer[size_t(r)]);
        }
    }
    return A;
}
inline void addTo(Sparse& A, int r, int c, double v) {
    const int* inner = A.innerIndexPtr();
    const int b = A.outerIndexPtr()[r], e = A.outerIndexPtr()[r + 1];
    const int* p = std::lower_bound(inner + b, inner + e, c);
    A.valuePtr()[p - inner] += v;
}
// Layers of equal parity share no edge or node: each pass runs them in parallel, one thread per
// layer, so the summation order (and the result) does not depend on the thread count.
template <class F>
void byLayers(size_t layers, F f) {
    for (int parity = 0; parity < 2; ++parity) {
#pragma omp parallel for schedule(dynamic, 1)
        for (int l = parity; l < int(layers); l += 2) f(size_t(l));
    }
}
} // namespace

TriEdges triangleEdges(const TriMesh2D& mesh) {
    const size_t T = mesh.triangles.size(), N = mesh.nodes.size();
    require(T > 0 && mesh.region.size() == T, "Section mesh needs triangles and a region per triangle");
    std::vector<std::pair<uint64_t, uint32_t>> half(3 * T); // (key, 3t + k)
    for (size_t t = 0; t < T; ++t)
        for (size_t k = 0; k < 3; ++k) {
            const int a = mesh.triangles[t][k], b = mesh.triangles[t][(k + 1) % 3];
            require(a >= 0 && b >= 0 && size_t(a) < N && size_t(b) < N && a != b, "Invalid section triangle");
            half[3 * t + k] = {uint64_t(std::min(a, b)) * N + uint64_t(std::max(a, b)), uint32_t(3 * t + k)};
        }
    std::sort(half.begin(), half.end());
    TriEdges out;
    out.triangleEdges.resize(T);
    out.boundaryNode.assign(N, 0);
    for (size_t i = 0; i < half.size();) {
        size_t j = i;
        while (j < half.size() && half[j].first == half[i].first) ++j;
        require(j - i <= 2, "Section mesh is not manifold (an edge has more than two triangles)");
        const int e = int(out.edges.size());
        out.edges.push_back({int(half[i].first / N), int(half[i].first % N)});
        out.boundaryEdge.push_back(j - i == 1);
        for (size_t k = i; k < j; ++k) out.triangleEdges[half[k].second / 3][half[k].second % 3] = e;
        if (j - i == 1) out.boundaryNode[size_t(out.edges.back()[0])] = out.boundaryNode[size_t(out.edges.back()[1])] = 1;
        i = j;
    }
    return out;
}

PrismMesh::PrismMesh(TriMesh2D s, std::vector<double> levels) : section(std::move(s)), z(std::move(levels)) {
    require(z.size() >= 2, "A prism mesh needs at least two z levels");
    for (size_t l = 0; l + 1 < z.size(); ++l) require(z[l + 1] > z[l] && std::isfinite(z[l + 1]), "z levels must increase");
    topology = triangleEdges(section);
    for (size_t t = 0; t < section.triangles.size(); ++t) triangle(section, t); // orientation check
}

Vec PrismMesh::node(size_t i) const {
    const size_t N = sectionNodes();
    const auto& p = section.nodes[i % N];
    return {p[0], p[1], z[i / N]};
}

std::array<size_t, 2> PrismMesh::edgeNodes(size_t edge) const {
    const size_t N = sectionNodes(), E = topology.edges.size(), H = horizontalEdges();
    if (edge < H) {
        const size_t l = edge / E;
        const auto& e = topology.edges[edge % E];
        return {l * N + size_t(e[0]), l * N + size_t(e[1])};
    }
    const size_t r = edge - H, l = r / N, n = r % N;
    return {l * N + n, (l + 1) * N + n};
}

Vec PrismMesh::centroid(size_t prism) const {
    const size_t T = sectionTriangles(), t = prism % T, l = prism / T;
    const auto& v = section.triangles[t];
    Vec c{0, 0, .5 * (z[l] + z[l + 1])};
    for (int i = 0; i < 3; ++i) {
        c[0] += section.nodes[size_t(v[size_t(i)])][0] / 3;
        c[1] += section.nodes[size_t(v[size_t(i)])][1] / 3;
    }
    return c;
}

Vec prismB(const PrismMesh& m, const std::vector<double>& a, size_t prism, double l0, double l1, double zeta) {
    const size_t T = m.sectionTriangles(), l = prism / T;
    const Triangle g = triangle(m.section, prism % T);
    const PrismDofs d = prismDofs(m, prism);
    const double lam[3] = {l0, l1, 1 - l0 - l1};
    Basis b;
    basis(g, m.z[l + 1] - m.z[l], lam, zeta, b);
    Vec B{};
    for (size_t k = 0; k < 9; ++k) {
        const double c = d.sign[k] * a[d.edge[k]];
        for (int x = 0; x < 3; ++x) B[size_t(x)] += c * b.curl[k][size_t(x)];
    }
    return B;
}

void forEachQuadraturePoint(const PrismMesh& m, const std::vector<double>& a, const std::function<bool(size_t)>& select,
                            const std::function<void(size_t, const Vec&, double, const Vec&)>& f) {
    const size_t T = m.sectionTriangles();
    Basis b;
    for (size_t p = 0; p < m.prisms(); ++p) {
        if (select && !select(p)) continue;
        const size_t l = p / T;
        const Triangle g = triangle(m.section, p % T);
        const PrismDofs d = prismDofs(m, p);
        const double h = m.z[l + 1] - m.z[l];
        std::array<double, 9> c{};
        for (size_t k = 0; k < 9; ++k) c[k] = d.sign[k] * a[d.edge[k]];
        for (const auto& lam : kBary)
            for (double zeta : kZeta) {
                basis(g, h, lam, zeta, b);
                Vec B{};
                for (size_t k = 0; k < 9; ++k)
                    for (int x = 0; x < 3; ++x) B[size_t(x)] += c[k] * b.curl[k][size_t(x)];
                const Vec X{lam[0] * g.p[0][0] + lam[1] * g.p[1][0] + lam[2] * g.p[2][0],
                            lam[0] * g.p[0][1] + lam[1] * g.p[1][1] + lam[2] * g.p[2][1], m.z[l] + zeta * h};
                f(p, X, g.area / 3 * h / 2, B);
            }
    }
}

PrismResult solvePrism(const PrismModel& model, const MagnetoOptions& options) {
    const auto setupStart = Clock::now();
    require(model.mesh, "Prism model without a mesh");
    const PrismMesh& m = *model.mesh;
    const size_t P = m.prisms(), T = m.sectionTriangles(), N = m.sectionNodes(), E = m.topology.edges.size();
    const size_t L = m.layers(), H = m.horizontalEdges(), NE = m.edges(), NN = m.nodes();
    require(model.nu.size() == P, "Reluctivity size mismatch");
    for (double v : model.nu) require(v > 0 && std::isfinite(v), "Reluctivity must be positive and finite");
    require(model.magnetization.empty() || model.magnetization.size() == P, "Magnetisation size mismatch");
    require(model.current.empty() || model.current.size() == P, "Current size mismatch");
    require(NE < size_t(INT_MAX) && NN < size_t(INT_MAX), "Mesh too large for 32-bit indices");

    // Dirichlet edges and nodes; reduced numbering in global order.
    const auto& bE = m.topology.boundaryEdge;
    const auto& bN = m.topology.boundaryNode;
    std::vector<int> edgeRed(NE, -1), nodeRed(NN, -1);
    int ne = 0, nn = 0;
    for (size_t e = 0; e < NE; ++e) {
        bool fixed;
        if (e < H) {
            const size_t l = e / E;
            fixed = bE[e % E] || (model.dirichletEnds && (l == 0 || l == L));
        } else {
            fixed = bN[(e - H) % N] != 0;
        }
        if (!fixed) edgeRed[e] = ne++;
    }
    for (size_t i = 0; i < NN; ++i) {
        const size_t l = i / N;
        if (!(bN[i % N] || (model.dirichletEnds && (l == 0 || l == L)))) nodeRed[i] = nn++;
    }
    require(ne > 0, "No interior edges");
    std::vector<double> aFull(NE, 0.0);
    if (model.boundaryPotential)
        for (size_t e = 0; e < NE; ++e) {
            if (edgeRed[e] >= 0) continue;
            const auto en = m.edgeNodes(e);
            const Vec x0 = m.node(en[0]), x1 = m.node(en[1]);
            const Vec xm{.5 * (x0[0] + x1[0]), .5 * (x0[1] + x1[1]), .5 * (x0[2] + x1[2])};
            const Vec A0 = model.boundaryPotential(x0), Am = model.boundaryPotential(xm), A1 = model.boundaryPotential(x1);
            const Vec t{x1[0] - x0[0], x1[1] - x0[1], x1[2] - x0[2]};
            aFull[e] = (dot(A0, t) + 4 * dot(Am, t) + dot(A1, t)) / 6;
        }

    // Edge matrix and right-hand side.
    Sparse K = pattern<9>(P, ne, [&](size_t p, std::array<int, 9>& d) {
        const PrismDofs pd = prismDofs(m, p);
        for (size_t k = 0; k < 9; ++k) d[k] = edgeRed[pd.edge[k]];
    });
    Vector rhs = Vector::Zero(ne);
    byLayers(L, [&](size_t l) {
        Basis b;
        const double h = m.z[l + 1] - m.z[l];
        for (size_t t = 0; t < T; ++t) {
            const size_t p = l * T + t;
            const Triangle g = triangle(m.section, t);
            const PrismDofs d = prismDofs(m, p);
            double Kl[9][9] = {};
            double fl[9] = {};
            const double nu = model.nu[p];
            const Vec* M = model.magnetization.empty() ? nullptr : &model.magnetization[p];
            const Vec* J = model.current.empty() ? nullptr : &model.current[p];
            for (const auto& lam : kBary)
                for (double zeta : kZeta) {
                    basis(g, h, lam, zeta, b);
                    const double w = g.area / 3 * h / 2;
                    for (size_t i = 0; i < 9; ++i) {
                        for (size_t j = i; j < 9; ++j) Kl[i][j] += w * nu * dot(b.curl[i], b.curl[j]);
                        if (M) fl[i] += w * dot(*M, b.curl[i]);
                        if (J) fl[i] += w * dot(*J, b.value[i]);
                    }
                    if (model.currentField) {
                        const Vec X{lam[0] * g.p[0][0] + lam[1] * g.p[1][0] + lam[2] * g.p[2][0],
                                    lam[0] * g.p[0][1] + lam[1] * g.p[1][1] + lam[2] * g.p[2][1], m.z[l] + zeta * h};
                        const Vec Jx = model.currentField(X);
                        for (size_t i = 0; i < 9; ++i) fl[i] += w * dot(Jx, b.value[i]);
                    }
                }
            for (size_t i = 0; i < 9; ++i) {
                const int ri = edgeRed[d.edge[i]];
                if (ri < 0) continue;
                rhs[ri] += d.sign[i] * fl[i];
                for (size_t j = 0; j < 9; ++j) {
                    const double v = d.sign[i] * d.sign[j] * (i <= j ? Kl[i][j] : Kl[j][i]);
                    const int rj = edgeRed[d.edge[j]];
                    if (rj >= 0) addTo(K, ri, rj, v);
                    else if (aFull[d.edge[j]] != 0) rhs[ri] -= v * aFull[d.edge[j]];
                }
            }
        }
    });

    // Discrete gradient G and nodal vector interpolation Pi on the interior edges and nodes.
    Sparse G(ne, nn), Pi(ne, 3 * nn);
    G.reserve(Eigen::VectorXi::Constant(ne, 2));
    Pi.reserve(Eigen::VectorXi::Constant(ne, 6));
    for (size_t e = 0; e < NE; ++e) {
        const int r = edgeRed[e];
        if (r < 0) continue;
        const auto en = m.edgeNodes(e);
        const int i0 = nodeRed[en[0]], i1 = nodeRed[en[1]];
        const Vec x0 = m.node(en[0]), x1 = m.node(en[1]);
        if (i0 >= 0) G.insert(r, i0) = -1.0;
        if (i1 >= 0) G.insert(r, i1) = 1.0;
        for (int a = 0; a < 3; ++a) {
            const double half = .5 * (x1[size_t(a)] - x0[size_t(a)]);
            if (i0 >= 0) Pi.insert(r, a * nn + i0) = half;
            if (i1 >= 0) Pi.insert(r, a * nn + i1) = half;
        }
    }
    G.makeCompressed();
    Pi.makeCompressed();
    const Sparse Gt = G.transpose();

    PrismResult result;
    result.unknowns = size_t(ne);
    result.nonzeros = size_t(K.nonZeros());
    {
        const double scale = std::max(rhs.cwiseAbs().maxCoeff(), 1e-300);
        const Vector divergence = Gt * rhs;
        result.sourceDivergence = divergence.size() ? divergence.cwiseAbs().maxCoeff() / scale : 0;
        if (options.projectSource && nn > 0 && result.sourceDivergence > 1e-14) {
            const Sparse unit = Gt * G;
            rhs -= G * krylov::solveLaplacian(unit, divergence);
        }
    }

    Sparse laplacian;
    if (options.preconditioner == Preconditioner::HiptmairXu) {
        // nu-weighted P1 prism Laplacian: nodes 0-2 bottom, 3-5 top.
        auto nodeDofs = [&](size_t p, std::array<int, 6>& d) {
            const size_t t = p % T, l = p / T;
            for (size_t i = 0; i < 3; ++i) {
                d[i] = nodeRed[l * N + size_t(m.section.triangles[t][i])];
                d[i + 3] = nodeRed[(l + 1) * N + size_t(m.section.triangles[t][i])];
            }
        };
        laplacian = pattern<6>(P, nn, nodeDofs);
        byLayers(L, [&](size_t l) {
            const double h = m.z[l + 1] - m.z[l];
            std::array<int, 6> d{};
            for (size_t t = 0; t < T; ++t) {
                const size_t p = l * T + t;
                const Triangle g = triangle(m.section, t);
                nodeDofs(p, d);
                const double nu = model.nu[p];
                for (size_t a = 0; a < 6; ++a) {
                    if (d[a] < 0) continue;
                    for (size_t b = 0; b < 6; ++b) {
                        if (d[b] < 0) continue;
                        const size_t i = a % 3, j = b % 3;
                        const bool sameLevel = (a < 3) == (b < 3);
                        const double gg = g.grad[i][0] * g.grad[j][0] + g.grad[i][1] * g.grad[j][1];
                        const double ll = (i == j ? g.area / 6 : g.area / 12); // int l_i l_j dA
                        const double v = gg * g.area * h * (sameLevel ? 1. / 3 : 1. / 6) + (sameLevel ? 1 : -1) * ll / h;
                        addTo(laplacian, d[a], d[b], nu * v);
                    }
                }
            }
        });
    }
    krylov::EdgeSystem system(K, options.preconditioner, &G, &Pi, std::move(laplacian), options.gradientCorrection);
    if (options.layerSubspace && options.preconditioner == Preconditioner::HiptmairXu) {
        // Vertical edges of every layer: block-diagonal nu-weighted 2D Laplacians (A_z per node and layer).
        // In iron (nu small) a flux loop of one layer (A_z offset inside an iron ring) costs almost no
        // energy and is not smooth along z, so neither the smoother nor Pi reaches it.
        int nv = 0;
        for (size_t ed = H; ed < NE; ++ed) nv += edgeRed[ed] >= 0;
        Sparse Pv(ne, nv);
        Pv.reserve(Eigen::VectorXi::Constant(ne, 1));
        int c = 0;
        for (size_t ed = H; ed < NE; ++ed)
            if (edgeRed[ed] >= 0) Pv.insert(edgeRed[ed], c++) = 1.0;
        Pv.makeCompressed();
        system.addSubspace(std::move(Pv));
    }
    result.setupSeconds = seconds(setupStart);
    const auto solveStart = Clock::now();
    Vector x;
    if (model.initial) {
        require(model.initial->size() == NE, "Initial guess size mismatch");
        x.resize(ne);
        for (size_t e = 0; e < NE; ++e)
            if (edgeRed[e] >= 0) x[edgeRed[e]] = (*model.initial)[e];
    }
    const krylov::Stats stats = system.solve(rhs, x, options.tolerance, options.maxIterations);
    result.converged = stats.converged;
    result.iterations = stats.iterations;
    result.relativeResidual = stats.relativeResidual;
    result.coenergy = .5 * rhs.dot(x);
    if (options.gaugeSolution && nn > 0) x -= G * krylov::solveLaplacian(Gt * G, Gt * x);
    result.solveSeconds = seconds(solveStart);

    for (size_t e = 0; e < NE; ++e)
        if (edgeRed[e] >= 0) aFull[e] = x[edgeRed[e]];
    result.a = std::move(aFull);
    result.B.resize(P);
    std::vector<double> layerEnergy(L, 0.0);
    byLayers(L, [&](size_t l) {
        const double h = m.z[l + 1] - m.z[l];
        Basis b;
        double sum = 0;
        for (size_t t = 0; t < T; ++t) {
            const size_t p = l * T + t;
            const Triangle g = triangle(m.section, t);
            const PrismDofs d = prismDofs(m, p);
            std::array<double, 9> c{};
            for (size_t k = 0; k < 9; ++k) c[k] = d.sign[k] * result.a[d.edge[k]];
            for (const auto& lam : kBary)
                for (double zeta : kZeta) {
                    basis(g, h, lam, zeta, b);
                    Vec B{};
                    for (size_t k = 0; k < 9; ++k)
                        for (int a = 0; a < 3; ++a) B[size_t(a)] += c[k] * b.curl[k][size_t(a)];
                    sum += .5 * model.nu[p] * dot(B, B) * g.area / 3 * h / 2;
                }
            const double centre[3] = {1. / 3, 1. / 3, 1. / 3};
            basis(g, h, centre, .5, b);
            Vec B{};
            for (size_t k = 0; k < 9; ++k)
                for (int a = 0; a < 3; ++a) B[size_t(a)] += c[k] * b.curl[k][size_t(a)];
            result.B[p] = B;
        }
        layerEnergy[l] = sum;
    });
    for (double e : layerEnergy) result.energy += e;
    return result;
}
} // namespace omfdm::d3
