#include "prism.h"
#include "krylov.h"
#include "bh.h"
#include <algorithm>
#include <chrono>
#include <exception>
#include <memory>
#include <climits>
#include <limits>
#include <stdexcept>
#include <sstream>
#include <cmath>
#include <numeric>
#include <unordered_map>
#include <Eigen/Eigenvalues>
#include <Eigen/SparseCholesky>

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
// Every prism once, in groups of prisms that share no node (the layers of one parity times the section triangles of
// one colour): the groups run in order, each in parallel as items of up to kChunk triangles of one layer,
// f(l, first, last, item) over the triangles [first, last) of layer l. A shared edge or node gets its contributions
// in a fixed order, so the result does not depend on the thread count. Returns the sum of f's results (energies),
// added in item order. 128 triangles an item: a group of a 2-layer model is one layer of one colour (IEEJ-D: a few
// thousand triangles), so larger items left most threads idle (1024: Newton tangent and residual passes 2.5x slower).
constexpr size_t kChunk = 128;
template <class F>
double forPrisms(const PrismMesh& m, F f) {
    std::vector<uint32_t> ownTriangles;
    std::vector<size_t> ownStart;
    const bool coloured = !m.colourStart.empty() && m.colourTriangles.size() == m.sectionTriangles();
    if (!coloured) colourSection(m.section, ownTriangles, ownStart);
    const std::vector<uint32_t>& tri = coloured ? m.colourTriangles : ownTriangles;
    const std::vector<size_t>& start = coloured ? m.colourStart : ownStart;
    struct Item { size_t layer, first, last; };
    std::vector<Item> items;
    double total = 0;
    std::vector<double> results;
    for (size_t parity = 0; parity < 2; ++parity)
        for (size_t c = 0; c + 1 < start.size(); ++c) {
            items.clear();
            for (size_t l = parity; l < m.layers(); l += 2)
                for (size_t i = start[c]; i < start[c + 1]; i += kChunk) items.push_back({l, i, std::min(i + kChunk, start[c + 1])});
            results.assign(items.size(), 0.0);
            // an exception must not leave the parallel region (std::terminate): kept and thrown after it
            std::vector<std::exception_ptr> errors(items.size());
#pragma omp parallel for schedule(dynamic, 1)
            for (int i = 0; i < int(items.size()); ++i) {
                const Item& it = items[size_t(i)];
                try {
                    results[size_t(i)] = f(it.layer, tri.data() + it.first, tri.data() + it.last);
                } catch (...) {
                    errors[size_t(i)] = std::current_exception();
                }
            }
            for (const auto& e : errors)
                if (e) std::rethrow_exception(e);
            for (double r : results) total += r;
        }
    return total;
}
} // namespace

void colourSection(const TriMesh2D& section, std::vector<uint32_t>& triangles, std::vector<size_t>& start) {
    const size_t T = section.triangles.size(), N = section.nodes.size();
    // a periodic copy is its master: their rows are one
    std::vector<int> id(N);
    std::iota(id.begin(), id.end(), 0);
    for (const auto& pr : section.periodic.pairs)
        if (pr[0] >= 0 && pr[1] >= 0 && size_t(pr[0]) < N && size_t(pr[1]) < N) id[size_t(pr[1])] = pr[0];
    // per node: its triangles coloured so far (no limit on the colours: a fan around one node needs one per triangle)
    std::vector<std::vector<uint32_t>> around(N);
    std::vector<uint32_t> colour(T);
    std::vector<char> taken(1, 0); // colours + 1 entries, the last never set
    size_t colours = 0;
    for (size_t t = 0; t < T; ++t) {
        const std::array<int, 3> v{id[size_t(section.triangles[t][0])], id[size_t(section.triangles[t][1])], id[size_t(section.triangles[t][2])]};
        for (int n : v)
            for (uint32_t u : around[size_t(n)]) taken[colour[u]] = 1;
        size_t c = 0;
        while (taken[c]) ++c;
        for (int n : v)
            for (uint32_t u : around[size_t(n)]) taken[colour[u]] = 0;
        colour[t] = uint32_t(c);
        for (size_t k = 0; k < 3; ++k)
            if (std::find(v.begin(), v.begin() + std::ptrdiff_t(k), v[k]) == v.begin() + std::ptrdiff_t(k)) around[size_t(v[k])].push_back(uint32_t(t));
        if (c == colours) {
            ++colours;
            taken.push_back(0);
        }
    }
    start.assign(colours + 1, 0);
    for (size_t t = 0; t < T; ++t) ++start[size_t(colour[t]) + 1];
    for (size_t c = 0; c < colours; ++c) start[c + 1] += start[c];
    triangles.resize(T);
    std::vector<size_t> next(start.begin(), start.end() - 1);
    for (size_t t = 0; t < T; ++t) triangles[next[colour[t]]++] = uint32_t(t);
}

namespace {
// The copies of a periodic sector (TriMesh2D::periodic) and its sides: the boundary edges between copy nodes and their
// masters' edges are no boundary; the boundary nodes are those of the remaining boundary edges (and an anti-periodic
// node on the axis). Checks that the pairs are a turn by 2 pi / count and that the sides are meshed alike.
void periodicSides(const TriMesh2D& mesh, TriEdges& out) {
    const SectorPeriodicity& per = mesh.periodic;
    if (per.count == 0) {
        require(per.pairs.empty(), "Periodic node pairs without a sector count");
        return;
    }
    require(per.count >= 2, "A periodic sector needs a count of 2 or more sectors in the full turn");
    require(!per.anti || per.count % 2 == 0, "An anti-periodic sector needs an even count (the sign must return after the full turn)");
    require(!per.pairs.empty(), "A periodic sector needs the node pairs of its sides");
    const size_t N = mesh.nodes.size(), E = out.edges.size();
    const double angle = 2 * 3.14159265358979323846 / per.count, c = std::cos(angle), s = std::sin(angle);
    double radius = 0;
    for (const auto& x : mesh.nodes) radius = std::max(radius, std::hypot(x[0], x[1]));
    const int8_t sign = per.anti ? -1 : 1;
    out.nodeMaster.resize(N);
    std::iota(out.nodeMaster.begin(), out.nodeMaster.end(), 0);
    out.nodeSign.assign(N, 1);
    std::vector<uint8_t> copy(N, 0), master(N, 0);
    for (const auto& pr : per.pairs) {
        const int mi = pr[0], ci = pr[1];
        require(mi >= 0 && ci >= 0 && size_t(mi) < N && size_t(ci) < N, "Periodic node pair out of range");
        require(!copy[size_t(ci)], "A node is the copy in two periodic pairs");
        const auto &x = mesh.nodes[size_t(mi)], &y = mesh.nodes[size_t(ci)];
        require(std::hypot(c * x[0] - s * x[1] - y[0], s * x[0] + c * x[1] - y[1]) <= 1e-9 * radius,
                "Periodic node pair: the copy is not the master turned by 2 pi / count");
        copy[size_t(ci)] = master[size_t(mi)] = 1;
        out.nodeMaster[size_t(ci)] = mi;
        out.nodeSign[size_t(ci)] = sign;
    }
    for (const auto& pr : per.pairs) require(pr[0] == pr[1] || !copy[size_t(pr[0])], "Periodic pairs must not chain (a master is a copy)");
    // the copy edges on the boundary take their masters' edges; both become sides
    auto key = [N](int a, int b) { return uint64_t(std::min(a, b)) * N + uint64_t(std::max(a, b)); };
    std::unordered_map<uint64_t, int> boundary;
    for (size_t e = 0; e < E; ++e)
        if (out.boundaryEdge[e]) boundary[key(out.edges[e][0], out.edges[e][1])] = int(e);
    out.edgeMaster.resize(E);
    std::iota(out.edgeMaster.begin(), out.edgeMaster.end(), 0);
    out.edgeSign.assign(E, 1);
    std::vector<uint8_t> side(E, 0);
    for (size_t e = 0; e < E; ++e) {
        const int a = out.edges[e][0], b = out.edges[e][1];
        if (!out.boundaryEdge[e] || !copy[size_t(a)] || !copy[size_t(b)]) continue;
        const int ma = out.nodeMaster[size_t(a)], mb = out.nodeMaster[size_t(b)];
        const auto it = boundary.find(key(ma, mb));
        require(it != boundary.end() && size_t(it->second) != e, "The periodic sides are not meshed alike (a copy edge has no master edge)");
        out.edgeMaster[e] = it->second;
        out.edgeSign[e] = int8_t(sign * (ma < mb ? 1 : -1));
        side[e] = side[size_t(it->second)] = 1;
    }
    for (size_t e = 0; e < E; ++e) {
        const int a = out.edges[e][0], b = out.edges[e][1];
        require(!out.boundaryEdge[e] || side[e] || !master[size_t(a)] || !master[size_t(b)],
                "The periodic sides are not meshed alike (a master edge has no copy edge)");
    }
    out.boundaryNode.assign(N, 0);
    for (size_t e = 0; e < E; ++e) {
        out.boundaryEdge[e] = out.boundaryEdge[e] && !side[e];
        if (out.boundaryEdge[e]) out.boundaryNode[size_t(out.edges[e][0])] = out.boundaryNode[size_t(out.edges[e][1])] = 1;
    }
    for (const auto& pr : per.pairs) {
        if (pr[0] == pr[1]) {
            require(std::hypot(mesh.nodes[size_t(pr[0])][0], mesh.nodes[size_t(pr[0])][1]) <= 1e-9 * radius,
                    "A periodic node is its own copy away from the axis");
            if (per.anti) out.boundaryNode[size_t(pr[0])] = 1; // A(0) = -A(0)
        }
        require(out.boundaryNode[size_t(pr[0])] == out.boundaryNode[size_t(pr[1])],
                "The periodic sides are not meshed alike (a master and its copy differ on the boundary)");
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
    periodicSides(mesh, out);
    return out;
}

PrismMesh::PrismMesh(TriMesh2D s, std::vector<double> levels) : section(std::move(s)), z(std::move(levels)) {
    require(z.size() >= 2, "A prism mesh needs at least two z levels");
    for (size_t l = 0; l + 1 < z.size(); ++l) require(z[l + 1] > z[l] && std::isfinite(z[l + 1]), "z levels must increase");
    topology = triangleEdges(section);
    for (size_t t = 0; t < section.triangles.size(); ++t) triangle(section, t); // orientation check
    colourSection(section, colourTriangles, colourStart);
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

Vec prismA(const PrismMesh& m, const std::vector<double>& a, size_t prism, double l0, double l1, double zeta) {
    const size_t T = m.sectionTriangles(), l = prism / T;
    const Triangle g = triangle(m.section, prism % T);
    const PrismDofs d = prismDofs(m, prism);
    const double lam[3] = {l0, l1, 1 - l0 - l1};
    Basis b;
    basis(g, m.z[l + 1] - m.z[l], lam, zeta, b);
    Vec A{};
    for (size_t k = 0; k < 9; ++k) {
        const double c = d.sign[k] * a[d.edge[k]];
        for (int x = 0; x < 3; ++x) A[size_t(x)] += c * b.value[k][size_t(x)];
    }
    return A;
}

double windingLinkage(const PrismMesh& m, const std::vector<double>& a, const Winding& w) {
    require(a.size() == m.edges(), "Edge vector size mismatch");
    require(w.prisms.size() == w.current.size(), "Winding: one current density per prism");
    const size_t T = m.sectionTriangles();
    Basis b;
    double sum = 0;
    for (size_t k = 0; k < w.prisms.size(); ++k) {
        const size_t p = w.prisms[k];
        require(p < m.prisms(), "Winding prism out of range");
        const size_t l = p / T;
        const Triangle g = triangle(m.section, p % T);
        const PrismDofs d = prismDofs(m, p);
        const double h = m.z[l + 1] - m.z[l];
        for (const auto& lam : kBary)
            for (double zeta : kZeta) {
                basis(g, h, lam, zeta, b);
                Vec A{};
                for (size_t i = 0; i < 9; ++i) {
                    const double c = d.sign[i] * a[d.edge[i]];
                    for (int x = 0; x < 3; ++x) A[size_t(x)] += c * b.value[i][size_t(x)];
                }
                sum += g.area / 3 * h / 2 * dot(w.current[k], A);
            }
    }
    return sum;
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

namespace {
// Unknown (interior) edges and nodes, numbered in global order; the others carry Dirichlet values. In a periodic
// sector a copy carries its master's unknown times its factor (TriEdges::nodeSign, edgeSign); the masters are numbered
// first, in global order, so that the free nodes of every level are the same section nodes in the same order.
struct Numbering {
    std::vector<int> edge, node;             // unknown per edge / node of the mesh, -1: Dirichlet value
    std::vector<int8_t> edgeSign, nodeSign;  // periodic sector: the factor on that unknown (empty: 1)
    std::vector<uint8_t> edgeCopy, nodeCopy; // periodic sector: the unknown is a master's (empty: none)
    int ne = 0, nn = 0;
    double es(size_t e) const { return edgeSign.empty() ? 1.0 : double(edgeSign[e]); }
    double ns(size_t i) const { return nodeSign.empty() ? 1.0 : double(nodeSign[i]); }
    bool ownEdge(size_t e) const { return edge[e] >= 0 && (edgeCopy.empty() || !edgeCopy[e]); }
    bool ownNode(size_t i) const { return node[i] >= 0 && (nodeCopy.empty() || !nodeCopy[i]); }
};
Numbering numbering(const PrismMesh& m, bool dirichletEnds) {
    const size_t N = m.sectionNodes(), E = m.topology.edges.size(), L = m.layers(), H = m.horizontalEdges();
    const size_t NE = m.edges(), NN = m.nodes();
    const auto& top = m.topology;
    const auto& bE = top.boundaryEdge;
    const auto& bN = top.boundaryNode;
    const bool periodic = !top.nodeMaster.empty();
    // the edge / node whose unknown an edge / node carries, with the factor
    auto edgeOwner = [&](size_t e) -> std::pair<size_t, int8_t> {
        if (!periodic) return {e, int8_t(1)};
        if (e < H) return {e - e % E + size_t(top.edgeMaster[e % E]), top.edgeSign[e % E]};
        const size_t k = (e - H) % N;
        return {e - k + size_t(top.nodeMaster[k]), top.nodeSign[k]};
    };
    auto nodeOwner = [&](size_t i) -> std::pair<size_t, int8_t> {
        if (!periodic) return {i, int8_t(1)};
        const size_t k = i % N;
        return {i - k + size_t(top.nodeMaster[k]), top.nodeSign[k]};
    };
    auto fixedEdge = [&](size_t e) {
        if (e < H) {
            const size_t l = e / E;
            return bE[e % E] || (dirichletEnds && (l == 0 || l == L));
        }
        return bN[(e - H) % N] != 0;
    };
    auto fixedNode = [&](size_t i) {
        const size_t l = i / N;
        return bN[i % N] || (dirichletEnds && (l == 0 || l == L));
    };
    Numbering n;
    n.edge.assign(NE, -1);
    n.node.assign(NN, -1);
    for (size_t e = 0; e < NE; ++e)
        if (!fixedEdge(e) && edgeOwner(e).first == e) n.edge[e] = n.ne++;
    for (size_t i = 0; i < NN; ++i)
        if (!fixedNode(i) && nodeOwner(i).first == i) n.node[i] = n.nn++;
    if (periodic) {
        n.edgeSign.assign(NE, 1);
        n.edgeCopy.assign(NE, 0);
        n.nodeSign.assign(NN, 1);
        n.nodeCopy.assign(NN, 0);
        for (size_t e = 0; e < NE; ++e) {
            const auto [o, sign] = edgeOwner(e);
            if (o == e || fixedEdge(e)) continue;
            require(n.edge[o] >= 0, "Periodic copy of a Dirichlet edge");
            n.edge[e] = n.edge[o];
            n.edgeSign[e] = sign;
            n.edgeCopy[e] = 1;
        }
        for (size_t i = 0; i < NN; ++i) {
            const auto [o, sign] = nodeOwner(i);
            if (o == i || fixedNode(i)) continue;
            require(n.node[o] >= 0, "Periodic copy of a Dirichlet node");
            n.node[i] = n.node[o];
            n.nodeSign[i] = sign;
            n.nodeCopy[i] = 1;
        }
    }
    require(n.ne > 0, "No interior edges");
    return n;
}
// The free edge values of a (all edges) from the unknowns x, copies with their factor.
void toEdges(const Numbering& num, const Vector& x, std::vector<double>& a) {
    for (size_t e = 0; e < a.size(); ++e)
        if (num.edge[e] >= 0) a[e] = num.es(e) * x[num.edge[e]];
}
// The unknowns from the edge values of a (all edges).
void fromEdges(const Numbering& num, const std::vector<double>& a, Vector& x) {
    for (size_t e = 0; e < a.size(); ++e)
        if (num.ownEdge(e)) x[num.edge[e]] = a[e];
}

// All edges: the line integral of the prescribed A on the Dirichlet edges (Simpson), zero elsewhere.
std::vector<double> boundaryValues(const PrismModel& model, const Numbering& num) {
    const PrismMesh& m = *model.mesh;
    std::vector<double> a(m.edges(), 0.0);
    if (!model.boundaryPotential) return a;
    for (size_t e = 0; e < a.size(); ++e) {
        if (num.edge[e] >= 0) continue;
        const auto en = m.edgeNodes(e);
        const Vec x0 = m.node(en[0]), x1 = m.node(en[1]);
        const Vec xm{.5 * (x0[0] + x1[0]), .5 * (x0[1] + x1[1]), .5 * (x0[2] + x1[2])};
        const Vec A0 = model.boundaryPotential(x0), Am = model.boundaryPotential(xm), A1 = model.boundaryPotential(x1);
        const Vec t{x1[0] - x0[0], x1[1] - x0[1], x1[2] - x0[2]};
        a[e] = (dot(A0, t) + 4 * dot(Am, t) + dot(A1, t)) / 6;
    }
    return a;
}

// Source of one prism, fl_i += int J . N_i + M0 . curl N_i (six-point rule, currentField at its points).
void elementSource(const PrismModel& model, size_t p, const Triangle& g, double z0, double h, Basis& b, double fl[9]) {
    const Vec* M = model.magnetization.empty() ? nullptr : &model.magnetization[p];
    const Vec* J = model.current.empty() ? nullptr : &model.current[p];
    if (!M && !J && !model.currentField) return;
    for (const auto& lam : kBary)
        for (double zeta : kZeta) {
            basis(g, h, lam, zeta, b);
            const double w = g.area / 3 * h / 2;
            for (size_t i = 0; i < 9; ++i) {
                if (M) fl[i] += w * dot(*M, b.curl[i]);
                if (J) fl[i] += w * dot(*J, b.value[i]);
            }
            if (model.currentField) {
                const Vec X{lam[0] * g.p[0][0] + lam[1] * g.p[1][0] + lam[2] * g.p[2][0],
                            lam[0] * g.p[0][1] + lam[1] * g.p[1][1] + lam[2] * g.p[2][1], z0 + zeta * h};
                const Vec Jx = model.currentField(X);
                for (size_t i = 0; i < 9; ++i) fl[i] += w * dot(Jx, b.value[i]);
            }
        }
}

Sparse edgePattern(const PrismMesh& m, const Numbering& num) {
    return pattern<9>(m.prisms(), num.ne, [&](size_t p, std::array<int, 9>& d) {
        const PrismDofs pd = prismDofs(m, p);
        for (size_t k = 0; k < 9; ++k) d[k] = num.edge[pd.edge[k]];
    });
}

// Discrete gradient G and nodal vector interpolation Pi on the interior edges and nodes. In a periodic sector a copy
// node's value is its master's times the factor, and its vector the master's turned by 2 pi / count (the field's
// symmetry), so Pi takes the edge's tangent turned back onto the master.
void auxiliaryMatrices(const PrismMesh& m, const Numbering& num, Sparse& G, Sparse& Pi) {
    const int ne = num.ne, nn = num.nn;
    const int count = m.section.periodic.count;
    const double angle = count ? 2 * 3.14159265358979323846 / count : 0, c = std::cos(angle), s = std::sin(angle);
    std::vector<Eigen::Triplet<double>> g, pi;
    g.reserve(2 * size_t(ne));
    pi.reserve(6 * size_t(ne));
    for (size_t e = 0; e < m.edges(); ++e) {
        if (!num.ownEdge(e)) continue;
        const int r = num.edge[e];
        const auto en = m.edgeNodes(e);
        const Vec x0 = m.node(en[0]), x1 = m.node(en[1]);
        const Vec half{.5 * (x1[0] - x0[0]), .5 * (x1[1] - x0[1]), .5 * (x1[2] - x0[2])};
        for (size_t k = 0; k < 2; ++k) {
            const int i = num.node[en[k]];
            if (i < 0) continue;
            const double f = num.ns(en[k]);
            g.emplace_back(r, i, (k ? 1.0 : -1.0) * f);
            const bool turned = !num.nodeCopy.empty() && num.nodeCopy[en[k]];
            const Vec t = turned ? Vec{c * half[0] + s * half[1], -s * half[0] + c * half[1], half[2]} : half;
            for (int a = 0; a < 3; ++a) pi.emplace_back(r, a * nn + i, f * t[size_t(a)]);
        }
    }
    G = Sparse(ne, nn);
    Pi = Sparse(ne, 3 * nn);
    G.setFromTriplets(g.begin(), g.end());
    Pi.setFromTriplets(pi.begin(), pi.end());
    if (count) G.prune(0.0); // an edge from a master to its own periodic copy has no gradient
    G.makeCompressed();
    Pi.makeCompressed();
}

// Weighted P1 prism Laplacian (nodes 0-2 bottom, 3-5 top), one weight per prism.
Sparse nodalLaplacian(const PrismMesh& m, const Numbering& num, const std::vector<double>& weight, const Sparse* like = nullptr) {
    const size_t T = m.sectionTriangles(), N = m.sectionNodes();
    auto nodeDofs = [&](size_t p, std::array<int, 6>& d, double* f = nullptr) {
        const size_t t = p % T, l = p / T;
        for (size_t i = 0; i < 6; ++i) {
            const size_t node = (l + i / 3) * N + size_t(m.section.triangles[t][i % 3]);
            d[i] = num.node[node];
            if (f) f[i] = num.ns(node);
        }
    };
    // `like`: a Laplacian of the same mesh, for its pattern
    Sparse laplacian = like ? *like : pattern<6>(m.prisms(), num.nn, nodeDofs);
    if (like) std::fill(laplacian.valuePtr(), laplacian.valuePtr() + laplacian.nonZeros(), 0.0);
    forPrisms(m, [&](size_t l, const uint32_t* first, const uint32_t* last) {
        const double h = m.z[l + 1] - m.z[l];
        std::array<int, 6> d{};
        for (const uint32_t* tp = first; tp != last; ++tp) {
            const size_t t = *tp;
            const size_t p = l * T + t;
            const Triangle g = triangle(m.section, t);
            double f[6];
            nodeDofs(p, d, f);
            const double nu = weight[p];
            for (size_t a = 0; a < 6; ++a) {
                if (d[a] < 0) continue;
                for (size_t b = 0; b < 6; ++b) {
                    if (d[b] < 0) continue;
                    const size_t i = a % 3, j = b % 3;
                    const bool sameLevel = (a < 3) == (b < 3);
                    const double gg = g.grad[i][0] * g.grad[j][0] + g.grad[i][1] * g.grad[j][1];
                    const double ll = (i == j ? g.area / 6 : g.area / 12); // int l_i l_j dA
                    const double v = gg * g.area * h * (sameLevel ? 1. / 3 : 1. / 6) + (sameLevel ? 1 : -1) * ll / h;
                    addTo(laplacian, d[a], d[b], f[a] * f[b] * nu * v);
                }
            }
        }
        return 0.0;
    });
    return laplacian;
}

// CG on K x = rhs with the configured preconditioner; HX gets the weighted nodal Laplacian and the z-level and
// layer blocks (or, without them, the per-layer vertical-edge subspace).
// The system holds K by reference: K may change values afterwards (Newton tangents), the preconditioner stays.
// `laplacianCopy`: the nodal Laplacian it was built with (for the pattern of krylov::EdgeSystem::refresh).
std::unique_ptr<krylov::EdgeSystem> edgeSystem(const PrismMesh& m, const Numbering& num, const Sparse& K, const Sparse& G,
                                               const Sparse& Pi, const std::vector<double>& weight, const MagnetoOptions& options,
                                               Sparse* laplacianCopy = nullptr) {
    const bool hx = options.preconditioner == Preconditioner::HiptmairXu;
    Sparse laplacian;
    if (hx) laplacian = nodalLaplacian(m, num, weight);
    if (laplacianCopy) *laplacianCopy = laplacian;
    auto out = std::make_unique<krylov::EdgeSystem>(K, options.preconditioner, &G, &Pi, std::move(laplacian), options.gradientCorrection);
    krylov::EdgeSystem& system = *out;
    if (hx && options.layerBlocks) {
        // Block Gauss-Seidel around the auxiliary corrections: the horizontal edges of every z level, then the
        // vertical edges of every layer, each block solved exactly. Thin layers along z leave the horizontal
        // edges of one level coupled strongly in-plane and weakly to the next level (an error the point
        // smoother and Pi barely reduce); a layer's vertical edges carry the 2D A_z problem, so a z-invariant
        // model is solved by one sweep. Levels two apart and the layers' vertical edges do not couple, so each
        // group's blocks run in parallel.
        const size_t E = m.topology.edges.size(), H = m.horizontalEdges(), N = m.sectionNodes();
        // A level's 2D gradients cost only the weak coupling to the next levels, so the exact level solve
        // amplifies them by about the squared aspect ratio, mostly as 3D gradients (the null space): each level's
        // correction is gauged by its own nodes (krylov::EdgeSystem::addBlockSmoother).
        std::vector<std::vector<std::vector<int>>> groups(3), gauge(3);
        for (size_t l = 0; l <= m.layers(); ++l) {
            std::vector<int> b, nodes;
            for (size_t e = 0; e < E; ++e)
                if (num.ownEdge(l * E + e)) b.push_back(num.edge[l * E + e]);
            for (size_t i = 0; i < N; ++i)
                if (num.ownNode(l * N + i)) nodes.push_back(num.node[l * N + i]);
            if (b.empty()) continue;
            groups[l % 2].push_back(std::move(b));
            gauge[l % 2].push_back(std::move(nodes));
        }
        for (size_t l = 0; l < m.layers(); ++l) {
            std::vector<int> b;
            for (size_t i = 0; i < N; ++i)
                if (num.ownEdge(H + l * N + i)) b.push_back(num.edge[H + l * N + i]);
            if (b.empty()) continue;
            groups[2].push_back(std::move(b));
            gauge[2].emplace_back();
        }
        system.addBlockSmoother(std::move(groups), std::move(gauge));
    } else if (hx && options.layerSubspace) {
        // Vertical edges of every layer: block-diagonal nu-weighted 2D Laplacians (A_z per node and layer).
        // In iron (nu small) a flux loop of one layer (A_z offset inside an iron ring) costs almost no
        // energy and is not smooth along z, so neither the smoother nor Pi reaches it.
        const size_t H = m.horizontalEdges(), NE = m.edges();
        int nv = 0;
        for (size_t ed = H; ed < NE; ++ed) nv += num.ownEdge(ed);
        Sparse Pv(num.ne, nv);
        Pv.reserve(Eigen::VectorXi::Constant(num.ne, 1));
        int c = 0;
        for (size_t ed = H; ed < NE; ++ed)
            if (num.ownEdge(ed)) Pv.insert(num.edge[ed], c++) = 1.0;
        Pv.makeCompressed();
        system.addSubspace(std::move(Pv));
    }
    return out;
}

krylov::Stats solveEdges(const PrismMesh& m, const Numbering& num, const Sparse& K, const Sparse& G, const Sparse& Pi,
                         const std::vector<double>& weight, const MagnetoOptions& options, const Vector& rhs, Vector& x,
                         double tolerance, double* setupSeconds = nullptr, double* krylovSeconds = nullptr) {
    const auto start = Clock::now();
    const auto system = edgeSystem(m, num, K, G, Pi, weight, options);
    if (setupSeconds) *setupSeconds += seconds(start);
    const auto cg = Clock::now();
    const krylov::Stats stats = system->solve(rhs, x, tolerance, options.maxIterations);
    if (krylovSeconds) *krylovSeconds += seconds(cg);
    return stats;
}

// Laminated prism (PrismModel::nuZ / curveZ)?
bool laminated(const PrismModel& model, size_t p) {
    return (!model.nuZ.empty() && model.nuZ[p] > 0) || (!model.curveZ.empty() && model.curveZ[p]);
}

// B at every prism centroid and, with a linear model, its energy 1/2 int B . nu B (nuZ along z in laminated prisms).
double centroidField(const PrismMesh& m, const std::vector<double>& a, const PrismModel* linear, std::vector<Vec>& out) {
    const size_t T = m.sectionTriangles();
    out.resize(m.prisms());
    const double energy = forPrisms(m, [&](size_t l, const uint32_t* first, const uint32_t* last) {
        const double h = m.z[l + 1] - m.z[l];
        Basis b;
        double sum = 0;
        for (const uint32_t* tp = first; tp != last; ++tp) {
            const size_t t = *tp;
            const size_t p = l * T + t;
            const Triangle g = triangle(m.section, t);
            const PrismDofs d = prismDofs(m, p);
            std::array<double, 9> c{};
            for (size_t k = 0; k < 9; ++k) c[k] = d.sign[k] * a[d.edge[k]];
            if (linear) {
                const double nu = linear->nu[p], nuz = laminated(*linear, p) ? linear->nuZ[p] : nu;
                for (const auto& lam : kBary)
                    for (double zeta : kZeta) {
                        basis(g, h, lam, zeta, b);
                        Vec B{};
                        for (size_t k = 0; k < 9; ++k)
                            for (int x = 0; x < 3; ++x) B[size_t(x)] += c[k] * b.curl[k][size_t(x)];
                        sum += .5 * (nu * (B[0] * B[0] + B[1] * B[1]) + nuz * B[2] * B[2]) * g.area / 3 * h / 2;
                    }
            }
            const double centre[3] = {1. / 3, 1. / 3, 1. / 3};
            basis(g, h, centre, .5, b);
            Vec B{};
            for (size_t k = 0; k < 9; ++k)
                for (int x = 0; x < 3; ++x) B[size_t(x)] += c[k] * b.curl[k][size_t(x)];
            out[p] = B;
        }
        return sum;
    });
    return energy;
}

// One pass of the constitutive law H = nu(|B|) B over all quadrature points at the potential a (all
// edges). Returns the energy int w(|B|) (w = 1/2 nu |B|^2 for linear prisms); optionally accumulates the
// internal force F_i = int H . curl N_i (reduced rows), the tangent dF/da (reduced; Dirichlet columns are
// not needed since F uses the full a), and per prism the mean secant reluctivity and the preconditioner
// weight, the mean eigenvalue (2 nu + dh/db) / 3 of dH/dB.
struct LawOutputs {
    Sparse* K = nullptr;
    Vector* F = nullptr;
    std::vector<double>* nu = nullptr;
    std::vector<double>* weight = nullptr;
    bool secant = false; // K: the secant matrix (nu I) instead of the tangent
    bool peak = false;   // K: the secant matrix at the peak permeability of every curve (cold-start step)
};
double lawPass(const PrismModel& model, const Numbering& num, const std::vector<double>& a, const LawOutputs& out) {
    const PrismMesh& m = *model.mesh;
    const size_t T = m.sectionTriangles();
    if (out.K) std::fill(out.K->valuePtr(), out.K->valuePtr() + out.K->nonZeros(), 0.0);
    if (out.F) out.F->setZero();
    const double energy = forPrisms(m, [&](size_t l, const uint32_t* first, const uint32_t* last) {
        Basis b;
        const double h = m.z[l + 1] - m.z[l];
        double sum = 0;
        for (const uint32_t* tp = first; tp != last; ++tp) {
            const size_t t = *tp;
            const size_t p = l * T + t;
            const Triangle g = triangle(m.section, t);
            const PrismDofs d = prismDofs(m, p);
            const BHCurve* curve = model.curve.empty() ? nullptr : model.curve[p];
            std::array<double, 9> c{};
            for (size_t k = 0; k < 9; ++k) c[k] = d.sign[k] * a[d.edge[k]];
            double Kl[9][9] = {}, Fl[9] = {}, nuSum = 0, weightSum = 0;
            for (const auto& lam : kBary)
                for (double zeta : kZeta) {
                    basis(g, h, lam, zeta, b);
                    const double w = g.area / 3 * h / 2;
                    Vec B{};
                    for (size_t k = 0; k < 9; ++k)
                        for (int x = 0; x < 3; ++x) B[size_t(x)] += c[k] * b.curl[k][size_t(x)];
                    // isotropic: H = nu B, dH/dB = nu I + gamma B B^T over all of B; laminated: the same over
                    // B_xy (nu, gamma) and H_z = nuz B_z, dH_z/dB_z = slopeZ
                    const bool lam = laminated(model, p);
                    const Vec Bp = lam ? Vec{B[0], B[1], 0} : B;
                    const double bb = std::sqrt(dot(Bp, Bp));
                    double nu, gamma = 0;
                    if (curve) {
                        nu = out.peak ? curve->peakNu() : curve->nu(bb);
                        if (bb > 0 && !out.secant && !out.peak) gamma = curve->dnu(bb) / bb;
                        sum += w * curve->energy(bb);
                    } else {
                        nu = model.nu[p];
                        sum += w * .5 * nu * bb * bb;
                    }
                    double nuz = nu, slopeZ = 0;
                    if (lam) {
                        const BHCurve* cz = model.curveZ.empty() ? nullptr : model.curveZ[p];
                        const double bz = std::abs(B[2]);
                        if (cz) {
                            nuz = out.peak ? cz->peakNu() : cz->nu(bz);
                            slopeZ = out.secant || out.peak ? nuz : cz->slope(bz);
                            sum += w * cz->energy(bz);
                        } else {
                            nuz = slopeZ = model.nuZ[p];
                            sum += w * .5 * nuz * bz * bz;
                        }
                    }
                    nuSum += nu;
                    weightSum += lam ? (2 * nu + gamma * bb * bb + slopeZ) / 3 : nu + gamma * bb * bb / 3;
                    const Vec H = lam ? Vec{nu * B[0], nu * B[1], nuz * B[2]} : Vec{nu * B[0], nu * B[1], nu * B[2]};
                    double Bc[9];
                    for (size_t i = 0; i < 9; ++i) Bc[i] = dot(Bp, b.curl[i]);
                    if (out.F)
                        for (size_t i = 0; i < 9; ++i) Fl[i] += w * dot(H, b.curl[i]);
                    if (out.K)
                        for (size_t i = 0; i < 9; ++i)
                            for (size_t j = i; j < 9; ++j) {
                                const double xy = b.curl[i][0] * b.curl[j][0] + b.curl[i][1] * b.curl[j][1], zz = b.curl[i][2] * b.curl[j][2];
                                Kl[i][j] += w * (lam ? nu * xy + slopeZ * zz : nu * (xy + zz)) + w * gamma * Bc[i] * Bc[j];
                            }
                }
            if (out.nu) (*out.nu)[p] = nuSum / 6;
            if (out.weight) (*out.weight)[p] = weightSum / 6;
            if (!out.F && !out.K) continue;
            double sg[9];
            for (size_t i = 0; i < 9; ++i) sg[i] = d.sign[i] * num.es(d.edge[i]);
            for (size_t i = 0; i < 9; ++i) {
                const int ri = num.edge[d.edge[i]];
                if (ri < 0) continue;
                if (out.F) (*out.F)[ri] += sg[i] * Fl[i];
                if (out.K)
                    for (size_t j = 0; j < 9; ++j) {
                        const int rj = num.edge[d.edge[j]];
                        if (rj >= 0) addTo(*out.K, ri, rj, sg[i] * sg[j] * (i <= j ? Kl[i][j] : Kl[j][i]));
                    }
            }
        }
        return sum;
    });
    return energy;
}

void checkModel(const PrismModel& model) {
    require(model.mesh, "Prism model without a mesh");
    const PrismMesh& m = *model.mesh;
    const size_t P = m.prisms();
    require(model.nu.size() == P, "Reluctivity size mismatch");
    for (double v : model.nu) require(v > 0 && std::isfinite(v), "Reluctivity must be positive and finite");
    require(model.magnetization.empty() || model.magnetization.size() == P, "Magnetisation size mismatch");
    require(model.current.empty() || model.current.size() == P, "Current size mismatch");
    require(model.curve.empty() || model.curve.size() == P, "B-H curve list size mismatch");
    require(model.nuZ.empty() || model.nuZ.size() == P, "Axial reluctivity size mismatch");
    for (double v : model.nuZ) require(v >= 0 && std::isfinite(v), "Axial reluctivity must be finite and not negative");
    require(model.curveZ.empty() || model.curveZ.size() == P, "Axial B-H curve list size mismatch");
    require(model.conductor.empty() || model.conductor.size() == P, "Conductor mask size mismatch");
    require(model.initial == nullptr || model.initial->size() == m.edges(), "Initial guess size mismatch");
    for (const Winding& w : model.windings) {
        require(w.prisms.size() == w.current.size(), "Winding: one current density per prism");
        for (size_t p : w.prisms) require(p < P, "Winding prism out of range");
    }
    require(m.edges() < size_t(INT_MAX) && m.nodes() < size_t(INT_MAX), "Mesh too large for 32-bit indices");
}

// M v with the edge mass matrix M = int w_i . w_j dV (unit weight) on the free edges, element by element (no matrix);
// `only`: over these prisms alone.
Vector massApply(const PrismMesh& m, const Numbering& num, const Vector& v, const std::vector<uint8_t>* only = nullptr) {
    const size_t T = m.sectionTriangles();
    Vector y = Vector::Zero(v.size());
    forPrisms(m, [&](size_t l, const uint32_t* first, const uint32_t* last) {
        Basis b;
        const double h = m.z[l + 1] - m.z[l];
        for (const uint32_t* tp = first; tp != last; ++tp) {
            const size_t t = *tp;
            const size_t p = l * T + t;
            if (only && !(*only)[p]) continue;
            const Triangle g = triangle(m.section, t);
            const PrismDofs d = prismDofs(m, p);
            double Ml[9][9] = {};
            for (const auto& lam : kBary)
                for (double zeta : kZeta) {
                    basis(g, h, lam, zeta, b);
                    const double w = g.area / 3 * h / 2;
                    for (size_t i = 0; i < 9; ++i)
                        for (size_t j = i; j < 9; ++j) Ml[i][j] += w * dot(b.value[i], b.value[j]);
                }
            double vl[9], sg[9];
            for (size_t j = 0; j < 9; ++j) {
                const int rj = num.edge[d.edge[j]];
                sg[j] = d.sign[j] * num.es(d.edge[j]);
                vl[j] = rj >= 0 ? sg[j] * v[rj] : 0.0;
            }
            for (size_t i = 0; i < 9; ++i) {
                const int ri = num.edge[d.edge[i]];
                if (ri < 0) continue;
                double s = 0;
                for (size_t j = 0; j < 9; ++j) s += (i <= j ? Ml[i][j] : Ml[j][i]) * vl[j];
                y[ri] += sg[i] * s;
            }
        }
        return 0.0;
    });
    return y;
}

// The unit-weight nodal Laplacian (G^T M G, see GradientPart) of a prism mesh is a tensor product:
// L = K2 (x) Mz + M2 (x) Kz, section P1 times z P1, on free nodes that are the free section nodes times the free levels,
// numbered level by level. With Kz V = Mz V Lambda, V^T Mz V = I, it splits into one section problem per z mode,
// (K2 + lambda_j M2) w_j = (b V)_j, u = w V^T, each factored directly: an exact solve for a few 2D factorizations
// (IEEJ-D 27-layer end model: AMG-CG took 4-6 s per solve at the tolerance the gauge needs).
class SeparableLaplacian {
public:
    // false when the free nodes are not such a product
    bool setup(const PrismMesh& m, const Numbering& num) {
        const size_t N = m.sectionNodes(), levels = m.z.size();
        const auto& top = m.topology;
        const auto& bN = top.boundaryNode;
        const bool periodic = !top.nodeMaster.empty();
        // free section nodes: the masters in order, a periodic copy with its master's index and factor
        std::vector<int> sec(N, -1), lev(levels, -1);
        std::vector<double> factor(N, 1.0);
        int ns = 0, nl = 0;
        for (size_t s = 0; s < N; ++s)
            if (!bN[s] && (!periodic || top.nodeMaster[s] == int(s))) sec[s] = ns++;
        if (ns == 0) return false;
        if (periodic)
            for (size_t s = 0; s < N; ++s)
                if (!bN[s] && top.nodeMaster[s] != int(s)) {
                    sec[s] = sec[size_t(top.nodeMaster[s])];
                    factor[s] = top.nodeSign[s];
                }
        const size_t s0 = size_t(std::find_if(sec.begin(), sec.end(), [](int i) { return i >= 0; }) - sec.begin());
        for (size_t l = 0; l < levels; ++l)
            if (num.node[l * N + s0] >= 0) lev[l] = nl++;
        if (nl == 0) return false;
        for (size_t l = 0; l < levels; ++l)
            for (size_t s = 0; s < N; ++s) {
                const bool free = lev[l] >= 0 && sec[s] >= 0;
                if (num.node[l * N + s] != (free ? lev[l] * ns + sec[s] : -1)) return false;
                if (free && num.ns(l * N + s) != factor[s]) return false;
            }
        n2 = ns;
        nz = nl;
        Eigen::MatrixXd Kz = Eigen::MatrixXd::Zero(nz, nz), Mz = Eigen::MatrixXd::Zero(nz, nz);
        for (size_t l = 0; l + 1 < levels; ++l) {
            const double h = m.z[l + 1] - m.z[l];
            for (size_t a = 0; a < 2; ++a)
                for (size_t b = 0; b < 2; ++b) {
                    const int i = lev[l + a], j = lev[l + b];
                    if (i < 0 || j < 0) continue;
                    Kz(i, j) += (a == b ? 1 : -1) / h;
                    Mz(i, j) += h * (a == b ? 1. / 3 : 1. / 6);
                }
        }
        const Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> modes(Kz, Mz);
        require(modes.info() == Eigen::Success, "z modes of the nodal Laplacian failed");
        V = modes.eigenvectors(); // V^T Mz V = I
        std::vector<Eigen::Triplet<double>> k2, m2;
        for (size_t t = 0; t < m.sectionTriangles(); ++t) {
            const Triangle g = triangle(m.section, t);
            for (size_t i = 0; i < 3; ++i)
                for (size_t j = 0; j < 3; ++j) {
                    const size_t u = size_t(m.section.triangles[t][i]), v = size_t(m.section.triangles[t][j]);
                    const int a = sec[u], b = sec[v];
                    if (a < 0 || b < 0) continue;
                    const double f = factor[u] * factor[v];
                    k2.emplace_back(a, b, f * g.area * (g.grad[i][0] * g.grad[j][0] + g.grad[i][1] * g.grad[j][1]));
                    m2.emplace_back(a, b, f * g.area / 12 * (i == j ? 2 : 1));
                }
        }
        K2 = Section(n2, n2);
        M2 = Section(n2, n2);
        K2.setFromTriplets(k2.begin(), k2.end());
        M2.setFromTriplets(m2.begin(), m2.end());
        lambda = modes.eigenvalues();
        return true;
    }
    // Each mode is factored here and dropped (one factor per thread in memory: a solve or two per nonlinear step).
    Vector solve(const Vector& b) const {
        Eigen::MatrixXd w = product(Eigen::Map<const Eigen::MatrixXd>(b.data(), n2, nz), V);
        int failed = 0;
#pragma omp parallel for schedule(dynamic, 1) reduction(+ : failed)
        for (int j = 0; j < nz; ++j) {
            try { // no exception may leave an OpenMP region
                const Eigen::SimplicialLDLT<Section> f(Section(K2 + lambda[j] * M2));
                if (f.info() != Eigen::Success) {
                    ++failed;
                    continue;
                }
                const Vector c = f.solve(Vector(w.col(j)));
                w.col(j) = c;
            } catch (...) {
                ++failed;
            }
        }
        require(failed == 0, "Section factorization of the nodal Laplacian failed");
        const Eigen::MatrixXd u = product(w, V.transpose());
        return Eigen::Map<const Vector>(u.data(), u.size());
    }

private:
    using Section = Eigen::SparseMatrix<double>;
    int n2 = 0, nz = 0;
    Eigen::MatrixXd V;
    Eigen::VectorXd lambda;
    Section K2, M2;
    // a (n2 x nz) times v (nz x nz), each entry summed in a fixed order (Eigen's threaded product blocks by the thread
    // count: results must not depend on it)
    static Eigen::MatrixXd product(const Eigen::MatrixXd& a, const Eigen::MatrixXd& v) {
        Eigen::MatrixXd r(a.rows(), v.cols());
#pragma omp parallel for schedule(static)
        for (std::ptrdiff_t i = 0; i < std::ptrdiff_t(a.rows()); ++i)
            for (Eigen::Index j = 0; j < v.cols(); ++j) {
                double sum = 0;
                for (Eigen::Index k = 0; k < a.cols(); ++k) sum += a(i, k) * v(k, j);
                r(i, j) = sum;
            }
        return r;
    }
};

// The gradient part of sources and solutions (MagnetoOptions::projectSource, gaugeSolution, massProjection). With
// unit weights: the source f - G L^-1 G^T f and the gauge x - G L^-1 G^T x, L = G^T G (the graph Laplacian); with
// the mass matrix M: f - M G L^-1 G^T f (the current density minus grad phi, div of the rest zero: the physical
// Helmholtz projection) and x - G L^-1 G^T M x (the discrete Coulomb gauge), L = G^T M G. Either way
// (projected f) . x = f . (gauged x). The mass matrix is used only when the source has a divergence to remove.
// With conductor prisms (PrismModel::conductor) the divergence is first removed inside them alone: phi lives on
// their nodes (one pinned per connected conductor away from the Dirichlet boundary), M_c is their mass, so the
// removed current stays in the copper; whatever divergence is left (outside them) goes to the global stage.
// The gauge then applies the global step first and the conductor step after it (the transpose of the projection).
struct GradientPart {
    const PrismMesh& m;
    const Numbering& num;
    const Sparse &G, &Gt;
    bool mass;
    const std::vector<uint8_t>* conductor;
    bool conductorGauge = false; // the conductor step is part of the gauge
    // global stage: G^T M G (mass) or G^T G. The edge space holds the gradients of the nodal (P1 x P1) space exactly
    // and the mass quadrature is exact, so G^T M G is the unit nodal stiffness matrix: solved by z modes
    // (SeparableLaplacian), else assembled directly; M is applied element by element (massApply).
    Sparse L;
    std::unique_ptr<SeparableLaplacian> separable;
    bool separableTried = false;
    Sparse Sc, Lc; // conductor stage: node selection (free nodes -> conductor unknowns), S^T G^T Mc G S
    GradientPart(const PrismMesh& mesh, const Numbering& n, const Sparse& g, const Sparse& gt, bool useMass,
                 const std::vector<uint8_t>* conductorPrisms)
        : m(mesh), num(n), G(g), Gt(gt), mass(useMass), conductor(conductorPrisms && !conductorPrisms->empty() ? conductorPrisms : nullptr) {}
    Vector applyMass(const Vector& v, const std::vector<uint8_t>* only = nullptr) const { return massApply(m, num, v, only); }
    // L^-1 b on the free nodes
    Vector solveGlobal(const Vector& b) {
        if (mass && !separableTried) {
            separableTried = true;
            auto s = std::make_unique<SeparableLaplacian>();
            if (s->setup(m, num)) separable = std::move(s);
        }
        if (separable) return separable->solve(b);
        if (L.rows() == 0) L = mass ? nodalLaplacian(m, num, std::vector<double>(m.prisms(), 1.0)) : Sparse(Gt * G);
        return krylov::solveLaplacian(L, b);
    }
    void setupConductor() {
        if (Lc.rows() > 0 || !conductor) return;
        const size_t T = m.sectionTriangles(), N = m.sectionNodes(), P = m.prisms(), nn = size_t(num.nn);
        // connected conductors over their free nodes; a conductor touching a fixed node needs no pin
        std::vector<int> parent(nn, -1);
        std::vector<uint8_t> in(nn, 0), anchored(nn, 0);
        const auto root = [&](int i) {
            while (parent[size_t(i)] != i) i = parent[size_t(i)] = parent[size_t(parent[size_t(i)])];
            return i;
        };
        for (size_t p = 0; p < P; ++p) {
            if (!(*conductor)[p]) continue;
            const size_t t = p % T, l = p / T;
            int first = -1;
            bool fixed = false;
            for (size_t k = 0; k < 6; ++k) {
                const size_t node = (l + k / 3) * N + size_t(m.section.triangles[t][k % 3]);
                const int i = num.node[node];
                if (i < 0) { fixed = true; continue; }
                if (num.ns(node) < 0) fixed = true; // an anti-periodic copy: no constant null vector, no pin
                if (!in[size_t(i)]) { in[size_t(i)] = 1; parent[size_t(i)] = i; }
                if (first < 0) first = i;
                else {
                    const int a = root(first), b = root(i);
                    if (a != b) parent[size_t(std::max(a, b))] = std::min(a, b);
                }
            }
            if (fixed && first >= 0) anchored[size_t(root(first))] = 1;
        }
        for (size_t i = 0; i < nn; ++i)
            if (in[i] && anchored[i]) anchored[size_t(root(int(i)))] = 1;
        std::vector<Eigen::Triplet<double>> sel;
        int nc = 0;
        for (size_t i = 0; i < nn; ++i) {
            if (!in[i]) continue;
            const int r = root(int(i));
            if (r == int(i) && !anchored[i]) continue; // the pinned node of a free-floating conductor
            sel.emplace_back(int(i), nc++, 1.0);
        }
        Sc = Sparse(Eigen::Index(nn), nc);
        Sc.setFromTriplets(sel.begin(), sel.end());
        std::vector<double> inside(m.prisms(), 0.0);
        for (size_t p = 0; p < P; ++p) inside[p] = (*conductor)[p] ? 1.0 : 0.0;
        Lc = Sparse(Sc.transpose()) * (nodalLaplacian(m, num, inside) * Sc);
    }
    void projectGlobal(Vector& f, double size, double before) {
        const Vector phi = solveGlobal(Gt * f);
        f -= mass ? applyMass(G * phi) : Vector(G * phi);
        // the Laplacian solve reports no failure: check what it left (IEEJ-D end model: 5e-16 of max |f|), allowing
        // for rounding in the source itself
        const double left = (Gt * f).cwiseAbs().maxCoeff();
        if (left > 1e-8 * before + 1e-12 * size) {
            std::ostringstream msg;
            msg << "Source projection did not converge (divergence " << before / size << " of max |f| before, " << left / size << " after)";
            throw std::runtime_error(msg.str());
        }
    }
    // returns whether the global stage ran
    bool project(Vector& f) {
        const double size = f.cwiseAbs().maxCoeff(), before = (Gt * f).cwiseAbs().maxCoeff();
        if (conductor) {
            setupConductor();
            conductorGauge = true;
            if (Lc.rows() > 0) {
                const Vector phi = krylov::solveLaplacian(Lc, Vector(Sc.transpose() * (Gt * f)));
                f -= applyMass(G * (Sc * phi), conductor);
            }
            if ((Gt * f).cwiseAbs().maxCoeff() <= 1e-8 * before + 1e-12 * size) return false;
        }
        projectGlobal(f, size, before);
        return true;
    }
    void gauge(Vector& x) {
        x -= G * solveGlobal(mass ? Vector(Gt * applyMass(x)) : Vector(Gt * x));
        if (conductorGauge && conductor) {
            setupConductor();
            if (Lc.rows() > 0) x -= G * (Sc * krylov::solveLaplacian(Lc, Vector(Sc.transpose() * (Gt * applyMass(x, conductor)))));
        }
    }
};

// Removes the discrete divergence G^T rhs (the part no edge field can balance); returns its size
// relative to max |rhs| before the projection. keep (PrismModel::divergentWindings): the gauge keeps the weights
// and the conductor step of a projection even when nothing is projected (a step without load), so that the windings'
// linkages are measured in one gauge.
double projectSource(Vector& rhs, GradientPart& gp, bool project, bool keep) {
    const double scale = std::max(rhs.cwiseAbs().maxCoeff(), 1e-300);
    const Vector divergence = gp.Gt * rhs;
    const double relative = divergence.size() ? divergence.cwiseAbs().maxCoeff() / scale : 0;
    if (project && gp.G.cols() > 0 && relative > 1e-14) {
        // only the conductor stage ran: the total source is divergence-free, but a single winding's projected current
        // need not be (a free-floating ring keeps its net divergence at the pinned node), so its linkage depends on the
        // global gauge too: keep the weights a step whose global stage runs would use (unbalanced or unequal sides),
        // so that every step is measured in one gauge; unit weights (cheaper) otherwise
        if (!gp.project(rhs)) gp.mass = gp.mass && keep;
    } else {
        gp.mass = gp.mass && keep; // unit weights for the gauge (cheaper, as before) unless kept
        gp.conductorGauge = keep && gp.conductor;
    }
    return relative;
}

// PrismResult::linkage from the final free unknowns x and all edge values a (the same field). With the
// projected winding source (GradientPart::project: unit weights or the mass matrix) the linkage is f_w . (gauged x,
// GradientPart::gauge with the same weights): the plain linkage of the gauged solution. `gauge` asks for that gauge step; it is not needed when x is already gauged
// (MagnetoOptions::gaugeSolution) or when the sources are not projected.
void windingLinkages(const PrismModel& model, const Numbering& num, GradientPart& gp, bool gauge, const Vector& x,
                     const std::vector<double>& a, PrismResult& result) {
    result.linkage.clear();
    if (model.windings.empty()) return;
    const PrismMesh& m = *model.mesh;
    const std::vector<double>* field = &a;
    std::vector<double> gauged;
    if (gauge && num.nn > 0) {
        Vector y = x;
        gp.gauge(y);
        gauged = a;
        toEdges(num, y, gauged);
        field = &gauged;
    }
    for (const Winding& w : model.windings) result.linkage.push_back(windingLinkage(m, *field, w));
}

PrismResult solveLinear(const PrismModel& model, const MagnetoOptions& options) {
    const auto setupStart = Clock::now();
    const PrismMesh& m = *model.mesh;
    const size_t T = m.sectionTriangles();
    const Numbering num = numbering(m, model.dirichletEnds);
    std::vector<double> aFull = boundaryValues(model, num);

    // Edge matrix and right-hand side (source, minus the coupling to the Dirichlet values).
    Sparse K = edgePattern(m, num);
    Vector rhs = Vector::Zero(num.ne);
    forPrisms(m, [&](size_t l, const uint32_t* first, const uint32_t* last) {
        Basis b;
        const double h = m.z[l + 1] - m.z[l];
        for (const uint32_t* tp = first; tp != last; ++tp) {
            const size_t t = *tp;
            const size_t p = l * T + t;
            const Triangle g = triangle(m.section, t);
            const PrismDofs d = prismDofs(m, p);
            double Kl[9][9] = {};
            double fl[9] = {};
            const double nu = model.nu[p], nuz = laminated(model, p) ? model.nuZ[p] : nu;
            for (const auto& lam : kBary)
                for (double zeta : kZeta) {
                    basis(g, h, lam, zeta, b);
                    const double w = g.area / 3 * h / 2;
                    for (size_t i = 0; i < 9; ++i)
                        for (size_t j = i; j < 9; ++j)
                            Kl[i][j] += w * (nu * (b.curl[i][0] * b.curl[j][0] + b.curl[i][1] * b.curl[j][1]) + nuz * b.curl[i][2] * b.curl[j][2]);
                }
            elementSource(model, p, g, m.z[l], h, b, fl);
            double sg[9];
            for (size_t i = 0; i < 9; ++i) sg[i] = d.sign[i] * num.es(d.edge[i]); // the Dirichlet edges' factor is 1
            for (size_t i = 0; i < 9; ++i) {
                const int ri = num.edge[d.edge[i]];
                if (ri < 0) continue;
                rhs[ri] += sg[i] * fl[i];
                for (size_t j = 0; j < 9; ++j) {
                    const double v = sg[i] * sg[j] * (i <= j ? Kl[i][j] : Kl[j][i]);
                    const int rj = num.edge[d.edge[j]];
                    if (rj >= 0) addTo(K, ri, rj, v);
                    else if (aFull[d.edge[j]] != 0) rhs[ri] -= v * aFull[d.edge[j]];
                }
            }
        }
        return 0.0;
    });

    Sparse G, Pi;
    auxiliaryMatrices(m, num, G, Pi);
    const Sparse Gt = G.transpose();
    PrismResult result;
    result.unknowns = size_t(num.ne);
    result.nonzeros = size_t(K.nonZeros());
    result.times.assemble = seconds(setupStart);
    auto mark = Clock::now();
    GradientPart gp(m, num, G, Gt, options.massProjection, &model.conductor);
    result.sourceDivergence = projectSource(rhs, gp, options.projectSource && num.nn > 0, model.divergentWindings);
    result.times.projection = seconds(mark);
    result.setupSeconds = seconds(setupStart);

    Vector x;
    if (model.initial) {
        x.resize(num.ne);
        fromEdges(num, *model.initial, x);
    }
    double pcSetup = 0;
    const auto solveStart = Clock::now();
    std::vector<double> weight = model.nu; // the mean eigenvalue of the reluctivity tensor
    for (size_t p = 0; p < weight.size(); ++p)
        if (laminated(model, p)) weight[p] = (2 * model.nu[p] + model.nuZ[p]) / 3;
    const krylov::Stats stats = solveEdges(m, num, K, G, Pi, weight, options, rhs, x, options.tolerance, &pcSetup, &result.times.krylov);
    result.times.preconditioner = pcSetup;
    result.converged = stats.converged;
    result.iterations = stats.iterations;
    result.relativeResidual = stats.relativeResidual;
    result.coenergy = .5 * rhs.dot(x);
    mark = Clock::now();
    if (options.gaugeSolution && num.nn > 0) gp.gauge(x);
    result.times.projection += seconds(mark);
    result.setupSeconds += pcSetup;
    result.solveSeconds = seconds(solveStart) - pcSetup;
    mark = Clock::now();

    toEdges(num, x, aFull);
    windingLinkages(model, num, gp, options.projectSource && !options.gaugeSolution, x, aFull, result);
    result.a = std::move(aFull);
    result.energy = centroidField(m, result.a, &model, result.B);
    result.nu = model.nu;
    result.times.post = seconds(mark);
    return result;
}

PrismResult solveNewton(const PrismModel& model, const MagnetoOptions& options, const NewtonOptions& newton) {
    require(newton.maxIterations >= 1 && newton.tolerance > 0 && newton.lineSearchC > 0 && newton.lineSearchC < 1 &&
                newton.lineSearchSigma > 0 && newton.lineSearchSigma < 1 && newton.maxStep >= 1 && newton.lineSearchTrials >= 1 &&
                newton.etaMax > 0 && newton.etaMax < 1 && newton.gamma > 0 && newton.alpha > 0 && newton.rebuildIterations >= 0,
            "Invalid Newton options");
    const auto setupStart = Clock::now();
    const PrismMesh& m = *model.mesh;
    const size_t T = m.sectionTriangles(), P = m.prisms();
    const Numbering num = numbering(m, model.dirichletEnds);
    std::vector<double> a = boundaryValues(model, num);

    // Source vector (independent of the material), consistent after the projection.
    Vector f = Vector::Zero(num.ne);
    forPrisms(m, [&](size_t l, const uint32_t* first, const uint32_t* last) {
        Basis b;
        const double h = m.z[l + 1] - m.z[l];
        for (const uint32_t* tp = first; tp != last; ++tp) {
            const size_t t = *tp;
            const size_t p = l * T + t;
            const Triangle g = triangle(m.section, t);
            const PrismDofs d = prismDofs(m, p);
            double fl[9] = {};
            elementSource(model, p, g, m.z[l], h, b, fl);
            for (size_t i = 0; i < 9; ++i) {
                const int ri = num.edge[d.edge[i]];
                if (ri >= 0) f[ri] += d.sign[i] * num.es(d.edge[i]) * fl[i];
            }
        }
        return 0.0;
    });
    Sparse G, Pi;
    auxiliaryMatrices(m, num, G, Pi);
    const Sparse Gt = G.transpose();
    Sparse K = edgePattern(m, num);
    PrismResult result;
    result.unknowns = size_t(num.ne);
    result.nonzeros = size_t(K.nonZeros());
    result.times.assemble = seconds(setupStart);
    auto mark = Clock::now();
    GradientPart gp(m, num, G, Gt, options.massProjection, &model.conductor);
    result.sourceDivergence = projectSource(f, gp, options.projectSource && num.nn > 0, model.divergentWindings);
    result.times.projection = seconds(mark);
    result.setupSeconds = seconds(setupStart);
    const auto solveStart = Clock::now();
    double pcSetup = 0;

    Vector x = Vector::Zero(num.ne);
    if (model.initial) fromEdges(num, *model.initial, x);
    auto setFree = [&](const Vector& v) { toEdges(num, v, a); };
    // Convergence scale: the source; a problem driven only by Dirichlet values uses their load instead.
    Vector F(num.ne);
    double scale = f.norm();
    if (!(scale > 0)) {
        mark = Clock::now();
        lawPass(model, num, a, {nullptr, &F});
        result.times.residual += seconds(mark);
        scale = F.norm();
        if (!(scale > 0)) x.setZero(); // no source and no boundary data: the solution is zero
    }
    setFree(x);
    mark = Clock::now();
    double W = lawPass(model, num, a, {nullptr, &F});
    result.times.residual += seconds(mark);
    Vector r = F - f;
    double rn = r.norm(), rPrev = 0, eta = newton.etaMax;
    std::vector<double> weight(P);
    bool converged = !(scale > 0);
    // preconditioner kept over the iterations (NewtonOptions::reusePreconditioner) and its CG rate (decades of
    // residual per iteration) right after it was built
    std::unique_ptr<krylov::EdgeSystem> system;
    Sparse laplacianPattern; // the nodal Laplacian of the first build, for the pattern of the refreshes
    double builtRate = 0;
    bool rebuild = true;
    int k = 0;
    for (; !converged; ++k) {
        result.residualHistory.push_back(rn / scale);
        if (newton.progress) newton.progress(k, rn / scale);
        if (rn <= newton.tolerance * scale) {
            converged = true;
            break;
        }
        if (k >= newton.maxIterations) break;
        // Inexact Newton (Eisenstat-Walker choice 2 with its safeguard), never tighter than needed to
        // reach the nonlinear tolerance and never looser than etaMax.
        if (newton.inexact) {
            if (k > 0) {
                double e = newton.gamma * std::pow(rn / rPrev, newton.alpha);
                const double guard = newton.gamma * std::pow(eta, newton.alpha);
                if (guard > .1) e = std::max(e, guard);
                eta = e;
            }
            eta = std::min(newton.etaMax, std::max({eta, options.tolerance, .5 * newton.tolerance * scale / rn}));
        } else {
            eta = options.tolerance;
        }
        const bool secant = k < newton.secantSteps;
        const bool peak = k == 0 && !model.initial && newton.peakStart;
        mark = Clock::now();
        lawPass(model, num, a, {&K, nullptr, nullptr, &weight, secant, peak});
        result.times.tangent += seconds(mark);
        Vector d;
        krylov::Stats stats;
        for (int attempt = 0; attempt < 2; ++attempt) {
            const bool build = rebuild || !system || !newton.reusePreconditioner;
            if (build) {
                // rebuilt for this tangent: a refresh of the kept one (same patterns) when reusing, else a new one
                const auto t = Clock::now();
                if (system && newton.reusePreconditioner) {
                    system->refresh(options.preconditioner == Preconditioner::HiptmairXu
                                        ? nodalLaplacian(m, num, weight, &laplacianPattern) : Sparse());
                } else {
                    system.reset();
                    system = edgeSystem(m, num, K, G, Pi, weight, options, newton.reusePreconditioner ? &laplacianPattern : nullptr);
                }
                pcSetup += seconds(t);
                ++result.preconditionerBuilds;
            }
            // with a kept preconditioner, CG stops where a build and CG with a fresh one would have been as cheap
            // (counted in CG iterations, so that the result does not depend on timings)
            int maxIterations = options.maxIterations;
            if (!build && builtRate > 0)
                maxIterations = int(std::min<double>(maxIterations, std::ceil(-std::log10(std::max(eta, 1e-16)) / builtRate) +
                                                                        newton.rebuildIterations + 1));
            const auto t = Clock::now();
            d.resize(0);
            stats = system->solve(-r, d, eta, maxIterations, !build);
            result.times.krylov += seconds(t);
            result.iterations += stats.iterations;
            const double decades = -std::log10(std::max(stats.relativeResidual, 1e-16));
            if (build) {
                if (stats.iterations > 0) builtRate = decades / stats.iterations;
                rebuild = false;
                break;
            }
            if (stats.converged && !stats.breakdown) {
                const double fresh = builtRate > 0 ? std::ceil(decades / builtRate) : 0;
                rebuild = stats.iterations > fresh + newton.rebuildIterations;
                break;
            }
            rebuild = true; // the kept preconditioner failed or was too slow: build one for this tangent and solve again
        }
        result.linearHistory.push_back(stats.iterations);
        result.relativeResidual = stats.relativeResidual;

        // Line search on phi(alpha) = Pi(x + alpha d) with the energy functional Pi(x) = W(x) - f.x, convex
        // along d for monotone B-H curves, phi'(alpha) = R(x + alpha d).d. A safeguarded secant on phi'
        // (bracketing, extrapolation up to maxStep) runs until phi(alpha) <= phi(0) + c alpha phi'(0) and
        // |phi'(alpha)| <= sigma |phi'(0)|. In strong saturation the full step from a cold start overshoots
        // far, and plain halving costs Newton iterations. Near convergence the energies differ at rounding
        // level, hence the allowance `noise` in the decrease test. CG from zero gives R.d < 0 unless d = 0.
        const double pi0 = W - f.dot(x), g0 = r.dot(d);
        const double noise = 1e-12 * (std::abs(W) + std::abs(f.dot(x)));
        double alpha = 1, lo = 0, glo = g0, hi = -1, ghi = 0;
        bool accepted = false;
        Vector xt, Ft(num.ne), bestX, bestF;
        double Wt = 0, bestW = 0, bestAlpha = 0, bestPhi = std::numeric_limits<double>::infinity();
        for (int trial = 0; trial < newton.lineSearchTrials && g0 < 0; ++trial) {
            xt = x + alpha * d;
            setFree(xt);
            mark = Clock::now();
            Wt = lawPass(model, num, a, {nullptr, &Ft});
            result.times.residual += seconds(mark);
            ++result.lineSearchEvaluations;
            const double phi = Wt - f.dot(xt), g = (Ft - f).dot(d);
            const bool decrease = phi <= pi0 + newton.lineSearchC * alpha * g0 + noise;
            if (decrease && std::abs(g) <= newton.lineSearchSigma * std::abs(g0)) {
                accepted = true;
                break;
            }
            if (decrease && phi < bestPhi) {
                bestPhi = phi;
                bestX = xt;
                bestF = Ft;
                bestW = Wt;
                bestAlpha = alpha;
            }
            if (decrease && g < 0) {
                lo = alpha; // still descending: the minimiser lies beyond
                glo = g;
            } else {
                hi = alpha;
                ghi = g;
            }
            if (hi < 0) {
                if (alpha >= newton.maxStep) break;
                alpha = std::min(2 * alpha, newton.maxStep);
            } else {
                // secant root of phi' in (lo, hi); bisection if the energy rose although phi' < 0 (rounding)
                double next = (decrease || g >= 0) && ghi > glo ? lo - glo * (hi - lo) / (ghi - glo) : .5 * (lo + hi);
                const double margin = .1 * (hi - lo);
                alpha = std::clamp(next, lo + margin, hi - margin);
            }
        }
        if (!accepted && bestPhi < std::numeric_limits<double>::infinity()) {
            xt = std::move(bestX);
            Ft = std::move(bestF);
            Wt = bestW;
            alpha = bestAlpha;
            accepted = true;
        }
        if (!accepted) {
            setFree(x);
            break;
        }
        result.stepHistory.push_back(alpha);
        x = std::move(xt);
        setFree(x); // after the best-point fallback `a` still holds the last trial, not x
        W = Wt;
        rPrev = rn;
        r = Ft - f;
        rn = r.norm();
    }
    result.newtonIterations = k;
    result.converged = converged;
    result.nonlinearResidual = scale > 0 ? rn / scale : 0;
    // before the gauge, as in solveLinear: f.x changes under x -= G phi unless G^T f = 0 (projectSource)
    result.coenergy = f.dot(x) - W; // W' = f.a - int w(B): stationary value of the energy functional, negated
    mark = Clock::now();
    if (options.gaugeSolution && num.nn > 0) gp.gauge(x);
    result.times.projection += seconds(mark);
    result.times.preconditioner = pcSetup;
    mark = Clock::now();
    setFree(x);
    windingLinkages(model, num, gp, options.projectSource && !options.gaugeSolution, x, a, result);
    result.energy = W;
    result.nu.assign(P, 0.0);
    lawPass(model, num, a, {nullptr, nullptr, &result.nu});
    result.setupSeconds += pcSetup;
    result.solveSeconds = seconds(solveStart) - pcSetup;
    result.a = std::move(a);
    centroidField(m, result.a, nullptr, result.B);
    result.times.post = seconds(mark);
    return result;
}
} // namespace

PrismResult solvePrism(const PrismModel& model, const MagnetoOptions& options, const NewtonOptions& newton) {
    checkModel(model);
    const auto some = [](const std::vector<const BHCurve*>& v) { return std::any_of(v.begin(), v.end(), [](const BHCurve* c) { return c != nullptr; }); };
    const bool nonlinear = some(model.curve) || some(model.curveZ);
    return nonlinear ? solveNewton(model, options, newton) : solveLinear(model, options);
}

namespace {
// H and the energy density of prism p's law at B, as lawPass evaluates it: isotropic over all of B, or laminated
// (in-plane law over B_xy, axial over B_z); without the magnetisation. nu: the secant reluctivities in the plane and
// along z.
Vec lawH(const PrismModel& model, size_t p, const Vec& B, double& energy, double nuOut[2] = nullptr) {
    const BHCurve* curve = model.curve.empty() ? nullptr : model.curve[p];
    const bool lam = laminated(model, p);
    const Vec Bp = lam ? Vec{B[0], B[1], 0} : B;
    const double bb = std::sqrt(dot(Bp, Bp));
    double nu, e;
    if (curve) {
        nu = curve->nu(bb);
        e = curve->energy(bb);
    } else {
        nu = model.nu[p];
        e = .5 * nu * bb * bb;
    }
    double nuz = nu;
    if (lam) {
        const BHCurve* cz = model.curveZ.empty() ? nullptr : model.curveZ[p];
        const double bz = std::abs(B[2]);
        if (cz) {
            nuz = cz->nu(bz);
            e += cz->energy(bz);
        } else {
            nuz = model.nuZ[p];
            e += .5 * nuz * bz * bz;
        }
    }
    energy = e;
    if (nuOut) {
        nuOut[0] = nu;
        nuOut[1] = nuz;
    }
    return lam ? Vec{nu * B[0], nu * B[1], nuz * B[2]} : Vec{nu * B[0], nu * B[1], nu * B[2]};
}
} // namespace

void prismStress(const PrismModel& model, size_t p, const Vec& B, double T[3][3]) {
    double e = 0;
    const Vec H = lawH(model, p, B, e);
    const double coenergy = dot(H, B) - e;
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) T[i][j] = H[size_t(i)] * B[size_t(j)] - (i == j ? coenergy : 0);
    if (model.magnetization.empty()) return;
    const Vec& M = model.magnetization[p];
    if (M[0] == 0 && M[1] == 0 && M[2] == 0) return;
    const double mb = dot(M, B);
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) T[i][j] += -M[size_t(i)] * B[size_t(j)] - B[size_t(i)] * M[size_t(j)] + (i == j ? mb : 0);
}

Vec prismH(const PrismModel& model, size_t p, const Vec& B, double* nu) {
    double e = 0;
    Vec H = lawH(model, p, B, e, nu);
    if (!model.magnetization.empty())
        for (size_t i = 0; i < 3; ++i) H[i] -= model.magnetization[p][i];
    return H;
}

double prismEnergyDensity(const PrismModel& model, size_t p, const Vec& B) {
    double e = 0;
    lawH(model, p, B, e);
    return e;
}
} // namespace omfdm::d3
