#include "tet.h"
#include "krylov.h"
#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace omfdm::d3 {
namespace {
using krylov::Sparse;
using krylov::Vector;
using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

double dot(const Vec& a, const Vec& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
Vec cross(const Vec& a, const Vec& b) { return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]}; }
Vec sub(const Vec& a, const Vec& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }

// Barycentric gradients, volume, edge curls and the global orientation of the local edges of one tetrahedron.
struct Geometry {
    std::array<Vec, 4> x{}, g{};
    double volume = 0;
    std::array<Vec, 6> curl{};
    std::array<double, 6> sign{};
};
Geometry geometry(const TetMesh& m, size_t t) {
    Geometry G;
    const auto& v = m.tets[t];
    for (size_t k = 0; k < 4; ++k) G.x[k] = m.nodes[size_t(v[k])];
    const Vec e1 = sub(G.x[1], G.x[0]), e2 = sub(G.x[2], G.x[0]), e3 = sub(G.x[3], G.x[0]);
    const Vec c23 = cross(e2, e3), c31 = cross(e3, e1), c12 = cross(e1, e2);
    const double det = dot(e1, c23);
    require(det > 0, "Tetrahedron with non-positive volume (TetMesh::finish orients them)");
    G.volume = det / 6;
    for (int a = 0; a < 3; ++a) {
        G.g[1][size_t(a)] = c23[size_t(a)] / det;
        G.g[2][size_t(a)] = c31[size_t(a)] / det;
        G.g[3][size_t(a)] = c12[size_t(a)] / det;
        G.g[0][size_t(a)] = -(G.g[1][size_t(a)] + G.g[2][size_t(a)] + G.g[3][size_t(a)]);
    }
    for (size_t k = 0; k < 6; ++k) {
        const size_t i = size_t(kTetEdge[k][0]), j = size_t(kTetEdge[k][1]);
        const Vec c = cross(G.g[i], G.g[j]);
        G.curl[k] = {2 * c[0], 2 * c[1], 2 * c[2]};
        G.sign[k] = v[i] < v[j] ? 1.0 : -1.0;
    }
    return G;
}
// Local edge basis w_k = l_i grad l_j - l_j grad l_i at barycentric l (without the global sign).
Vec basis(const Geometry& G, size_t k, const std::array<double, 4>& l) {
    const size_t i = size_t(kTetEdge[k][0]), j = size_t(kTetEdge[k][1]);
    return {l[i] * G.g[j][0] - l[j] * G.g[i][0], l[i] * G.g[j][1] - l[j] * G.g[i][1], l[i] * G.g[j][2] - l[j] * G.g[i][2]};
}
// int w_a . w_b over the tetrahedron (int l_p l_q = V (1 + delta_pq) / 20).
double massEntry(const Geometry& G, size_t a, size_t b) {
    const size_t i = size_t(kTetEdge[a][0]), j = size_t(kTetEdge[a][1]), k = size_t(kTetEdge[b][0]), l = size_t(kTetEdge[b][1]);
    auto I = [](size_t p, size_t q) { return p == q ? 2.0 : 1.0; };
    return G.volume / 20 *
           (I(i, k) * dot(G.g[j], G.g[l]) - I(i, l) * dot(G.g[j], G.g[k]) - I(j, k) * dot(G.g[i], G.g[l]) + I(j, l) * dot(G.g[i], G.g[k]));
}

// Degree-2 rule (4 points, weight V/4).
const double kQa = 0.5854101966249685, kQb = 0.1381966011250105;
const std::array<std::array<double, 4>, 4> kQuad = {{{kQa, kQb, kQb, kQb}, {kQb, kQa, kQb, kQb}, {kQb, kQb, kQa, kQb}, {kQb, kQb, kQb, kQa}}};

// Rows of an incidence: per edge (node) the (tetrahedron, local index) pairs that touch it, in tetrahedron order.
struct Incidence {
    std::vector<int64_t> start;
    std::vector<uint64_t> item; // tetrahedron * width + local index
};
Incidence incidence(const TetMesh& m, bool edges) {
    const size_t rows = edges ? m.edges.size() : m.nodes.size(), width = edges ? 6 : 4, T = m.tets.size();
    Incidence inc;
    inc.start.assign(rows + 1, 0);
    for (size_t t = 0; t < T; ++t)
        for (size_t k = 0; k < width; ++k) ++inc.start[size_t(edges ? m.tetEdges[t][k] : m.tets[t][k]) + 1];
    for (size_t r = 0; r < rows; ++r) inc.start[r + 1] += inc.start[r];
    inc.item.resize(size_t(inc.start[rows]));
    std::vector<int64_t> cursor(inc.start.begin(), inc.start.end() - 1);
    for (size_t t = 0; t < T; ++t)
        for (size_t k = 0; k < width; ++k) {
            const size_t r = size_t(edges ? m.tetEdges[t][k] : m.tets[t][k]);
            inc.item[size_t(cursor[r]++)] = uint64_t(t) * width + k;
        }
    return inc;
}

// Free edges and nodes, numbered in global order; -1: Dirichlet.
struct Numbering {
    std::vector<int> edge, node, rowEdge, rowNode; // rowEdge / rowNode: the inverse maps of the unknowns
    int ne = 0, nn = 0;
    size_t dirichletEdges = 0;
};
Numbering numbering(const TetModel& model) {
    const TetMesh& m = *model.mesh;
    std::vector<uint8_t> fixedEdge(m.edges.size(), 0), fixedNode(m.nodes.size(), 0);
    size_t dirichletFaces = 0;
    for (size_t f = 0; f < m.boundaryFaces.size(); ++f) {
        const int file = m.boundaryFaceFile[f];
        bool natural = false;
        if (file >= 0)
            for (int g : m.groupsOfFace(size_t(file)))
                if (model.naturalSurfaces.count(g)) natural = true;
        if (natural) continue;
        ++dirichletFaces;
        const auto& face = m.boundaryFaces[f];
        for (int v : face) fixedNode[size_t(v)] = 1;
        const size_t t = size_t(m.boundaryFaceTet[f]);
        for (size_t k = 0; k < 6; ++k) {
            const int a = m.tets[t][size_t(kTetEdge[k][0])], b = m.tets[t][size_t(kTetEdge[k][1])];
            const bool inA = std::find(face.begin(), face.end(), a) != face.end(), inB = std::find(face.begin(), face.end(), b) != face.end();
            if (inA && inB) fixedEdge[size_t(m.tetEdges[t][k])] = 1;
        }
    }
    require(dirichletFaces > 0, "The tetrahedral model needs a Dirichlet boundary (every exterior face is natural)");
    Numbering n;
    n.edge.assign(m.edges.size(), -1);
    n.node.assign(m.nodes.size(), -1);
    for (size_t e = 0; e < m.edges.size(); ++e) {
        if (fixedEdge[e]) { ++n.dirichletEdges; continue; }
        n.edge[e] = n.ne++;
        n.rowEdge.push_back(int(e));
    }
    for (size_t i = 0; i < m.nodes.size(); ++i)
        if (!fixedNode[i]) {
            n.node[i] = n.nn++;
            n.rowNode.push_back(int(i));
        }
    require(n.ne > 0, "No interior edges");
    return n;
}

inline void addTo(Sparse& A, int r, int c, double v) {
    const int* inner = A.innerIndexPtr();
    const int b = A.outerIndexPtr()[r], e = A.outerIndexPtr()[r + 1];
    const int* p = std::lower_bound(inner + b, inner + e, c);
    A.valuePtr()[p - inner] += v;
}

// CSR pattern of rows `rows` (unknown r: mesh entity rowEntity[r]) whose columns are the free entities of the
// tetrahedra touching them: entity (edge or node) id -> unknown via `unknown`.
template <class Columns>
Sparse pattern(int rows, const Incidence& inc, const std::vector<int>& rowEntity, Columns columns) {
    std::vector<int64_t> outer(size_t(rows) + 1, 0);
    std::vector<std::vector<int>> cols(static_cast<size_t>(rows));
#pragma omp parallel for schedule(dynamic, 1024)
    for (int r = 0; r < rows; ++r) {
        auto& c = cols[size_t(r)];
        const size_t e = size_t(rowEntity[size_t(r)]);
        for (int64_t k = inc.start[e]; k < inc.start[e + 1]; ++k) columns(inc.item[size_t(k)], c);
        std::sort(c.begin(), c.end());
        c.erase(std::unique(c.begin(), c.end()), c.end());
        outer[size_t(r) + 1] = int64_t(c.size());
    }
    for (size_t r = 0; r < size_t(rows); ++r) outer[r + 1] += outer[r];
    require(outer[size_t(rows)] < INT_MAX, "Matrix too large for 32-bit indices");
    Sparse A(rows, rows);
    A.resizeNonZeros(long(outer[size_t(rows)]));
    for (size_t r = 0; r <= size_t(rows); ++r) A.outerIndexPtr()[r] = int(outer[r]);
    for (size_t r = 0; r < size_t(rows); ++r) {
        std::copy(cols[r].begin(), cols[r].end(), A.innerIndexPtr() + outer[r]);
        std::vector<int>().swap(cols[r]);
    }
    std::fill(A.valuePtr(), A.valuePtr() + outer[size_t(rows)], 0.0);
    return A;
}

struct Context {
    const TetModel& model;
    const TetMesh& m;
    const Numbering& num;
    Incidence edgeInc, nodeInc;
    Context(const TetModel& md, const Numbering& n) : model(md), m(*md.mesh), num(n), edgeInc(incidence(*md.mesh, true)), nodeInc(incidence(*md.mesh, false)) {}

    Sparse edgePattern() const {
        return pattern(num.ne, edgeInc, num.rowEdge, [&](uint64_t item, std::vector<int>& c) {
            const size_t t = size_t(item / 6);
            for (size_t b = 0; b < 6; ++b) {
                const int col = num.edge[size_t(m.tetEdges[t][b])];
                if (col >= 0) c.push_back(col);
            }
        });
    }
    Sparse nodePattern() const {
        return pattern(num.nn, nodeInc, num.rowNode, [&](uint64_t item, std::vector<int>& c) {
            const size_t t = size_t(item / 4);
            for (size_t b = 0; b < 4; ++b) {
                const int col = num.node[size_t(m.tets[t][b])];
                if (col >= 0) c.push_back(col);
            }
        });
    }
    // Edge matrix rows by gathering: entry(G, t, a, b) of the local matrix; a fixed column's value times
    // aFixed goes to lift[r] with a minus sign. Each row sums its tetrahedra in order: no race, no dependence on
    // the thread count.
    template <class Entry>
    void assembleEdges(Sparse& A, Entry entry, const std::vector<double>* aFixed = nullptr, Vector* lift = nullptr) const {
        std::fill(A.valuePtr(), A.valuePtr() + A.nonZeros(), 0.0);
#pragma omp parallel for schedule(dynamic, 1024)
        for (int r = 0; r < num.ne; ++r) {
            const size_t e = size_t(num.rowEdge[size_t(r)]);
            for (int64_t k = edgeInc.start[e]; k < edgeInc.start[e + 1]; ++k) {
                const size_t t = size_t(edgeInc.item[size_t(k)] / 6), a = size_t(edgeInc.item[size_t(k)] % 6);
                const Geometry G = geometry(m, t);
                for (size_t b = 0; b < 6; ++b) {
                    const size_t eb = size_t(m.tetEdges[t][b]);
                    const double v = G.sign[a] * G.sign[b] * entry(G, t, a, b);
                    const int col = num.edge[eb];
                    if (col >= 0) addTo(A, r, col, v);
                    else if (lift && aFixed && (*aFixed)[eb] != 0) (*lift)[r] -= v * (*aFixed)[eb];
                }
            }
        }
    }
    // weighted P1 Laplacian sum_t w_t V grad l_a . grad l_b on the free nodes
    Sparse nodalLaplacian(const std::vector<double>* weight) const {
        Sparse L = nodePattern();
#pragma omp parallel for schedule(dynamic, 1024)
        for (int r = 0; r < num.nn; ++r) {
            const size_t i = size_t(num.rowNode[size_t(r)]);
            for (int64_t k = nodeInc.start[i]; k < nodeInc.start[i + 1]; ++k) {
                const size_t t = size_t(nodeInc.item[size_t(k)] / 4), a = size_t(nodeInc.item[size_t(k)] % 4);
                const Geometry G = geometry(m, t);
                const double w = weight ? (*weight)[t] : 1.0;
                for (size_t b = 0; b < 4; ++b) {
                    const int col = num.node[size_t(m.tets[t][b])];
                    if (col >= 0) addTo(L, r, col, w * G.volume * dot(G.g[a], G.g[b]));
                }
            }
        }
        return L;
    }
    // Source row r: sum over its tetrahedra of sign * (int J . w + int M0 . curl w).
    Vector source() const {
        Vector f = Vector::Zero(num.ne);
        const bool hasM = !model.magnetization.empty(), hasJ = !model.current.empty(), hasField = bool(model.currentField);
        if (!hasM && !hasJ && !hasField) return f;
#pragma omp parallel for schedule(dynamic, 1024)
        for (int r = 0; r < num.ne; ++r) {
            const size_t e = size_t(num.rowEdge[size_t(r)]);
            double s = 0;
            for (int64_t k = edgeInc.start[e]; k < edgeInc.start[e + 1]; ++k) {
                const size_t t = size_t(edgeInc.item[size_t(k)] / 6), a = size_t(edgeInc.item[size_t(k)] % 6);
                const Geometry G = geometry(m, t);
                double v = 0;
                if (hasM) v += G.volume * dot(model.magnetization[t], G.curl[a]);
                if (hasJ) {
                    const size_t i = size_t(kTetEdge[a][0]), j = size_t(kTetEdge[a][1]);
                    v += G.volume / 4 * dot(model.current[t], sub(G.g[j], G.g[i]));
                }
                if (hasField)
                    for (const auto& l : kQuad) {
                        Vec x{0, 0, 0};
                        for (size_t p = 0; p < 4; ++p)
                            for (int c = 0; c < 3; ++c) x[size_t(c)] += l[p] * G.x[p][size_t(c)];
                        v += G.volume / 4 * dot(model.currentField(x), basis(G, a, l));
                    }
                s += G.sign[a] * v;
            }
            f[r] = s;
        }
        return f;
    }
    // G (edges x nodes) and Pi (edges x 3 nodes): the nodal vector interpolation, half the edge vector at each end.
    void auxiliary(Sparse& Gm, Sparse& Pi) const {
        std::vector<Eigen::Triplet<double>> g, pi;
        g.reserve(2 * size_t(num.ne));
        pi.reserve(6 * size_t(num.ne));
        for (int r = 0; r < num.ne; ++r) {
            const auto& ed = m.edges[size_t(num.rowEdge[size_t(r)])];
            const Vec half{.5 * (m.nodes[size_t(ed[1])][0] - m.nodes[size_t(ed[0])][0]), .5 * (m.nodes[size_t(ed[1])][1] - m.nodes[size_t(ed[0])][1]),
                           .5 * (m.nodes[size_t(ed[1])][2] - m.nodes[size_t(ed[0])][2])};
            for (size_t k = 0; k < 2; ++k) {
                const int i = num.node[size_t(ed[k])];
                if (i < 0) continue;
                g.emplace_back(r, i, k ? 1.0 : -1.0);
                for (int a = 0; a < 3; ++a) pi.emplace_back(r, a * num.nn + i, half[size_t(a)]);
            }
        }
        Gm = Sparse(num.ne, num.nn);
        Pi = Sparse(num.ne, 3 * num.nn);
        Gm.setFromTriplets(g.begin(), g.end());
        Pi.setFromTriplets(pi.begin(), pi.end());
        Gm.makeCompressed();
        Pi.makeCompressed();
    }
};

// All edges: the line integral of the prescribed A on the Dirichlet edges (Simpson), zero elsewhere.
std::vector<double> boundaryValues(const TetModel& model, const Numbering& num) {
    const TetMesh& m = *model.mesh;
    std::vector<double> a(m.edges.size(), 0.0);
    if (!model.boundaryPotential) return a;
    for (size_t e = 0; e < a.size(); ++e) {
        if (num.edge[e] >= 0) continue;
        const Vec x0 = m.nodes[size_t(m.edges[e][0])], x1 = m.nodes[size_t(m.edges[e][1])];
        const Vec xm{.5 * (x0[0] + x1[0]), .5 * (x0[1] + x1[1]), .5 * (x0[2] + x1[2])};
        const Vec t = sub(x1, x0);
        a[e] = (dot(model.boundaryPotential(x0), t) + 4 * dot(model.boundaryPotential(xm), t) + dot(model.boundaryPotential(x1), t)) / 6;
    }
    return a;
}

void checkModel(const TetModel& model) {
    require(model.mesh, "TetModel needs a mesh");
    const size_t T = model.mesh->tets.size();
    require(model.mesh->tetEdges.size() == T && !model.mesh->edges.empty(), "TetModel: the mesh is not finished (TetMesh::finish)");
    require(model.nu.size() == T, "TetModel: one reluctivity per tetrahedron");
    for (double v : model.nu) require(v > 0 && std::isfinite(v), "TetModel: reluctivity must be positive and finite");
    require(model.magnetization.empty() || model.magnetization.size() == T, "TetModel: magnetization size mismatch");
    require(model.current.empty() || model.current.size() == T, "TetModel: current size mismatch");
    require(!model.initial || model.initial->size() == model.mesh->edges.size(), "TetModel: initial guess size mismatch");
}
} // namespace

Vec tetB(const TetMesh& m, const std::vector<double>& a, size_t t) {
    const Geometry G = geometry(m, t);
    Vec B{0, 0, 0};
    for (size_t k = 0; k < 6; ++k) {
        const double c = G.sign[k] * a[size_t(m.tetEdges[t][k])];
        for (int d = 0; d < 3; ++d) B[size_t(d)] += c * G.curl[k][size_t(d)];
    }
    return B;
}

Vec tetA(const TetMesh& m, const std::vector<double>& a, size_t t, const std::array<double, 4>& l) {
    const Geometry G = geometry(m, t);
    Vec A{0, 0, 0};
    for (size_t k = 0; k < 6; ++k) {
        const double c = G.sign[k] * a[size_t(m.tetEdges[t][k])];
        const Vec w = basis(G, k, l);
        for (int d = 0; d < 3; ++d) A[size_t(d)] += c * w[size_t(d)];
    }
    return A;
}

TetResult solveTet(const TetModel& model, const MagnetoOptions& options) {
    checkModel(model);
    const auto setupStart = Clock::now();
    const TetMesh& m = *model.mesh;
    const size_t T = m.tets.size();
    const Numbering num = numbering(model);
    const Context ctx(model, num);
    std::vector<double> aFull = boundaryValues(model, num);

    Sparse K = ctx.edgePattern();
    Vector rhs = ctx.source();
    ctx.assembleEdges(K, [&](const Geometry& G, size_t t, size_t a, size_t b) { return model.nu[t] * G.volume * dot(G.curl[a], G.curl[b]); },
                      &aFull, &rhs);
    Sparse Gm, Pi;
    ctx.auxiliary(Gm, Pi);
    const Sparse Gt = Gm.transpose();

    TetResult result;
    result.unknowns = size_t(num.ne);
    result.nonzeros = size_t(K.nonZeros());
    result.dirichletEdges = num.dirichletEdges;

    // Source projection: remove the discrete divergence G^T f (with the edge mass matrix: the physical Helmholtz
    // projection, f - M G L^-1 G^T f with L = G^T M G, the unit P1 Laplacian; else f - G (G^T G)^-1 G^T f).
    const double scale = std::max(rhs.cwiseAbs().maxCoeff(), 1e-300);
    const double before = num.nn > 0 ? (Gt * rhs).cwiseAbs().maxCoeff() : 0.0;
    result.sourceDivergence = before / scale;
    const bool project = options.projectSource && num.nn > 0 && result.sourceDivergence > 1e-14;
    const bool mass = project && options.massProjection;
    Sparse M, L;
    if (mass) {
        M = ctx.edgePattern();
        ctx.assembleEdges(M, [&](const Geometry& G, size_t, size_t a, size_t b) { return massEntry(G, a, b); });
    }
    if (project || (options.gaugeSolution && num.nn > 0)) L = mass ? ctx.nodalLaplacian(nullptr) : Sparse(Gt * Gm);
    if (project) {
        const Vector phi = krylov::solveLaplacian(L, Vector(Gt * rhs));
        rhs -= mass ? Vector(M * (Gm * phi)) : Vector(Gm * phi);
        const double left = (Gt * rhs).cwiseAbs().maxCoeff();
        if (left > 1e-8 * before + 1e-12 * scale) {
            std::ostringstream msg;
            msg << "Source projection did not converge (divergence " << before / scale << " of max |f| before, " << left / scale << " after)";
            throw std::runtime_error(msg.str());
        }
    }
    result.setupSeconds = seconds(setupStart);

    Vector x;
    if (model.initial) {
        x = Vector::Zero(num.ne);
        for (int r = 0; r < num.ne; ++r) x[r] = (*model.initial)[size_t(num.rowEdge[size_t(r)])];
    }
    const auto pcStart = Clock::now();
    const bool hx = options.preconditioner == Preconditioner::HiptmairXu;
    krylov::EdgeSystem system(K, options.preconditioner, &Gm, &Pi, hx ? ctx.nodalLaplacian(&model.nu) : Sparse(), options.gradientCorrection);
    result.setupSeconds += seconds(pcStart);
    const auto solveStart = Clock::now();
    const krylov::Stats stats = system.solve(rhs, x, options.tolerance, options.maxIterations);
    result.converged = stats.converged;
    result.iterations = stats.iterations;
    result.relativeResidual = stats.relativeResidual;
    result.coenergy = .5 * rhs.dot(x);
    if (options.gaugeSolution && num.nn > 0) x -= Gm * krylov::solveLaplacian(L, mass ? Vector(Gt * (M * x)) : Vector(Gt * x));
    result.solveSeconds = seconds(solveStart);

    for (int r = 0; r < num.ne; ++r) aFull[size_t(num.rowEdge[size_t(r)])] = x[r];
    result.B.resize(T);
    std::vector<double> e(T);
#pragma omp parallel for schedule(static)
    for (int64_t t = 0; t < int64_t(T); ++t) {
        result.B[size_t(t)] = tetB(m, aFull, size_t(t));
        e[size_t(t)] = .5 * model.nu[size_t(t)] * dot(result.B[size_t(t)], result.B[size_t(t)]) * m.volume(size_t(t));
    }
    for (double v : e) result.energy += v;
    result.a = std::move(aFull);
    return result;
}
} // namespace omfdm::d3
