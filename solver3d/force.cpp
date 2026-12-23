#include "force.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <queue>

namespace omfdm::d3 {
namespace {
struct Nodes {
    Index n;  // node counts
    size_t index(int x, int y, int z) const { return size_t(x) + size_t(n[0]) * (size_t(y) + size_t(n[1]) * size_t(z)); }
};
} // namespace

std::vector<BodyForce> partitionVirtualWork(const MagnetoModel& model, const MagnetoResult& result, const std::vector<int>& cellClass,
                                            int bodies, const VirtualWorkOptions& options, size_t* contacts) {
    const GridGeometry geo = model.geometry();
    const Index cells = model.cells;
    require(cellClass.size() == CubicalComplex::count(cells), "Cell class size mismatch");
    require(result.cellB.size() == cellClass.size(), "Field size mismatch");
    std::vector<BodyForce> out;
    out.resize(size_t(bodies));
    if (bodies == 0) return out;
    const Nodes nd{{cells[0] + 1, cells[1] + 1, cells[2] + 1}};
    const size_t nNodes = size_t(nd.n[0]) * nd.n[1] * nd.n[2];
    const int rest = bodies;                 // seed id of the rest
    const int seeds = bodies + 1;
    std::vector<int> seedOf(nNodes, -1);
    size_t contact = 0;
    // Node seeds: bodies win over the rest; outer walls are rest unless a body touches there.
    for (int z = 0; z < cells[2]; ++z)
        for (int y = 0; y < cells[1]; ++y)
            for (int x = 0; x < cells[0]; ++x) {
                const int c = cellClass[CubicalComplex::index({x, y, z}, cells)];
                if (c < 1) continue;
                require(c < bodies + 2, "Cell class out of range");
                const int s = c == 1 ? rest : c - 2;
                for (int k = 0; k < 8; ++k) {
                    int& slot = seedOf[nd.index(x + (k & 1), y + ((k >> 1) & 1), z + ((k >> 2) & 1))];
                    if (slot == -1) slot = s;
                    else if (slot != s) {
                        ++contact;
                        if (slot == rest) slot = s;
                    }
                }
            }
    for (int z = 0; z < nd.n[2]; ++z)
        for (int y = 0; y < nd.n[1]; ++y)
            for (int x = 0; x < nd.n[0]; ++x) {
                const bool wall = (options.wallAxis[0] && (x == 0 || x == cells[0])) || (options.wallAxis[1] && (y == 0 || y == cells[1])) ||
                                  (options.wallAxis[2] && (z == 0 || z == cells[2]));
                int& slot = seedOf[nd.index(x, y, z)];
                if (wall && slot == -1) slot = rest;
            }
    if (contacts) *contacts = contact;

    // Grid distance from every seed (Dijkstra over the 26-neighbourhood, Euclidean link lengths).
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<std::vector<float>> dist(size_t(seeds), std::vector<float>(nNodes, float(inf)));
    auto coordinate = [&](int a, int i) { return geo.node[a][size_t(i)]; };
    #pragma omp parallel for schedule(dynamic, 1)
    for (int s = 0; s < seeds; ++s) {
        auto& d = dist[size_t(s)];
        using Item = std::pair<float, size_t>;
        std::priority_queue<Item, std::vector<Item>, std::greater<>> pq;
        for (size_t i = 0; i < nNodes; ++i)
            if (seedOf[i] == s) { d[i] = 0; pq.push({0.f, i}); }
        while (!pq.empty()) {
            const auto [du, u] = pq.top();
            pq.pop();
            if (du > d[u]) continue;
            const int x = int(u % size_t(nd.n[0])), y = int((u / size_t(nd.n[0])) % size_t(nd.n[1])), z = int(u / (size_t(nd.n[0]) * size_t(nd.n[1])));
            for (int dz = -1; dz <= 1; ++dz)
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx) {
                        if (!dx && !dy && !dz) continue;
                        const int X = x + dx, Y = y + dy, Z = z + dz;
                        if (X < 0 || Y < 0 || Z < 0 || X >= nd.n[0] || Y >= nd.n[1] || Z >= nd.n[2]) continue;
                        const double lx = coordinate(0, X) - coordinate(0, x), ly = coordinate(1, Y) - coordinate(1, y), lz = coordinate(2, Z) - coordinate(2, z);
                        const float nd2 = du + float(std::sqrt(lx * lx + ly * ly + lz * lz));
                        const size_t v = nd.index(X, Y, Z);
                        if (nd2 < d[v]) { d[v] = nd2; pq.push({nd2, v}); }
                    }
        }
    }
    auto weight = [&](int body, size_t node) -> double {
        const int s = seedOf[node];
        if (s >= 0) return s == body ? 1.0 : 0.0;
        double sum = 0;
        for (int q = 0; q < seeds; ++q) sum += 1.0 / double(dist[size_t(q)][node]);
        return sum > 0 ? (1.0 / double(dist[size_t(body)][node])) / sum : 0.0;
    };

    for (int body = 0; body < bodies; ++body) {
        std::vector<double> g(nNodes);
        for (size_t i = 0; i < nNodes; ++i) g[i] = weight(body, i);
        BodyForce& acc = out[size_t(body)];
        CubicalComplex::each(cells, [&](Index p) {
            const size_t c = CubicalComplex::index(p, cells);
            if (cellClass[c] != 0) return;
            double gv[8];
            bool flat = true;
            for (int k = 0; k < 8; ++k) {
                gv[k] = g[nd.index(p[0] + (k & 1), p[1] + ((k >> 1) & 1), p[2] + ((k >> 2) & 1))];
                if (gv[k] != gv[0]) flat = false;
            }
            if (flat) return;
            Vec grad{};
            for (int a = 0; a < 3; ++a) {
                double diff = 0;
                for (int k = 0; k < 8; ++k)
                    if (!((k >> a) & 1)) diff += gv[k | (1 << a)] - gv[k];
                grad[a] = diff / 4 / geo.cell(a, p[a]);
            }
            const Vec& B = result.cellB[c];
            const double b2 = .5 * (B[0] * B[0] + B[1] * B[1] + B[2] * B[2]);
            const double nu = model.nu[c];
            const double V = geo.volume(p);
            double T[3][3];
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) T[i][j] = nu * (B[i] * B[j] - (i == j ? b2 : 0));
            Vec f{};
            for (int i = 0; i < 3; ++i) f[i] = -(T[i][0] * grad[0] + T[i][1] * grad[1] + T[i][2] * grad[2]) * V;
            const Vec r{options.origin[0] + geo.centre(0, p[0]) - options.torqueCentre[0], options.origin[1] + geo.centre(1, p[1]) - options.torqueCentre[1],
                        options.origin[2] + geo.centre(2, p[2]) - options.torqueCentre[2]};
            if (options.visitor) options.visitor(body, p, f, Vec{options.origin[0] + geo.centre(0, p[0]), options.origin[1] + geo.centre(1, p[1]), options.origin[2] + geo.centre(2, p[2])});
            for (int i = 0; i < 3; ++i) acc.force[i] += f[i];
            acc.torque[0] += r[1] * f[2] - r[2] * f[1];
            acc.torque[1] += r[2] * f[0] - r[0] * f[2];
            acc.torque[2] += r[0] * f[1] - r[1] * f[0];
            acc.scale += std::sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
        });
    }
    return out;
}

namespace {
// Owners of the prism nodes: a node with entries [start[i], start[i + 1]) is fixed, each listed seed taking its share
// (the shares add up to 1); a node without entries is free.
struct NodeOwners {
    std::vector<size_t> start;
    std::vector<std::pair<int, double>> entries;
};
using StressFn = std::function<void(size_t prism, const Vec& B, double T[3][3])>;

// The prism node that stands for node i: in a periodic sector a copy's master (one node of the full model), else i.
size_t representative(const PrismMesh& m, size_t i) {
    const auto& master = m.topology.nodeMaster;
    if (master.empty()) return i;
    const size_t N = m.sectionNodes();
    return i - i % N + size_t(master[i % N]);
}

// The partition-of-unity virtual work of every seed: fixed nodes carry their shares, a free node
//   g_s = d_s^-power / sum_k d_k^-power,
// d_k the distance along mesh edges from the nodes where seed k has a share. The prisms that `integrated` admits add
// -int T grad(g_s) dV with the stress T of `stress` (six-point rule); the torque is taken about `o`.
// In a periodic sector the weights continue across the sides: a copy node is its master (`own` is read at the
// master), the distances run through both sides, and a seed stands for its copies in every sector (the result is the
// sector's share of the force on all of them).
std::vector<BodyForce> prismVirtualWork(const PrismMesh& m, const std::vector<double>& a, const NodeOwners& own, int seeds,
                                        const std::function<bool(size_t)>& integrated, const StressFn& stress, const Vec& o, double power) {
    require(power > 0, "The weight power must be positive");
    const size_t N = m.sectionNodes(), T = m.sectionTriangles(), L = m.layers(), NN = m.nodes(), P = m.prisms();
    std::vector<BodyForce> out(static_cast<size_t>(seeds));
    const auto& master = m.topology.nodeMaster;
    const bool periodic = !master.empty();

    // Distance from every seed along the mesh edges (Dijkstra).
    std::vector<std::vector<std::pair<size_t, double>>> adjacent(N);
    for (const auto& e : m.topology.edges) {
        const auto &p0 = m.section.nodes[size_t(e[0])], &p1 = m.section.nodes[size_t(e[1])];
        const double len = std::hypot(p1[0] - p0[0], p1[1] - p0[1]);
        const size_t a0 = periodic ? size_t(master[size_t(e[0])]) : size_t(e[0]), a1 = periodic ? size_t(master[size_t(e[1])]) : size_t(e[1]);
        adjacent[a0].push_back({a1, len});
        adjacent[a1].push_back({a0, len});
    }
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<std::vector<double>> dist(size_t(seeds), std::vector<double>(NN, inf));
    #pragma omp parallel for schedule(dynamic, 1)
    for (int s = 0; s < seeds; ++s) {
        auto& d = dist[size_t(s)];
        using Item = std::pair<double, size_t>;
        std::priority_queue<Item, std::vector<Item>, std::greater<>> pq;
        for (size_t i = 0; i < NN; ++i) {
            if (representative(m, i) != i) continue;
            for (size_t k = own.start[i]; k < own.start[i + 1]; ++k)
                if (own.entries[k].first == s && own.entries[k].second > 0) { d[i] = 0; pq.push({0.0, i}); }
        }
        auto relax = [&](double du, size_t v, double len) {
            if (du + len < d[v]) { d[v] = du + len; pq.push({du + len, v}); }
        };
        while (!pq.empty()) {
            const auto [du, u] = pq.top();
            pq.pop();
            if (du > d[u]) continue;
            const size_t n = u % N, l = u / N;
            for (const auto& [v, len] : adjacent[n]) relax(du, l * N + v, len);
            if (l > 0) relax(du, u - N, m.z[l] - m.z[l - 1]);
            if (l < L) relax(du, u + N, m.z[l + 1] - m.z[l]);
        }
    }
    // the free nodes' d^-power (a seed's own nodes are fixed; d is floored for coincident nodes)
    auto inverse = [power](double d) {
        d = std::max(d, 1e-12); // [m]
        if (power == 4) { const double q = 1 / (d * d); return q * q; } // the default: no pow in the prism loop
        return power == 1 ? 1 / d : std::pow(d, -power);
    };
    std::vector<double> sum(NN, 0.0);
    #pragma omp parallel for schedule(static)
    for (std::ptrdiff_t i = 0; i < std::ptrdiff_t(NN); ++i)
        if (own.start[size_t(i)] == own.start[size_t(i) + 1])
            for (int k = 0; k < seeds; ++k) sum[size_t(i)] += inverse(dist[size_t(k)][size_t(i)]);
    auto weight = [&](int s, size_t node) -> double {
        node = representative(m, node);
        if (own.start[node] != own.start[node + 1]) {
            for (size_t k = own.start[node]; k < own.start[node + 1]; ++k)
                if (own.entries[k].first == s) return own.entries[k].second;
            return 0.0;
        }
        return sum[node] > 0 ? inverse(dist[size_t(s)][node]) / sum[node] : 0.0;
    };

    // Stress against the weight gradients, in fixed chunks summed in order (the result does not depend on the thread
    // count).
    const double kBary[3][3] = {{.5, .5, 0}, {0, .5, .5}, {.5, 0, .5}};
    const double kZeta[2] = {.5 - 0.28867513459481288225, .5 + 0.28867513459481288225};
    const size_t chunk = 1024;
    const int chunks = int((P + chunk - 1) / chunk);
    std::vector<std::vector<BodyForce>> partial(static_cast<size_t>(chunks), std::vector<BodyForce>(static_cast<size_t>(seeds)));
    #pragma omp parallel for schedule(dynamic, 4)
    for (int c = 0; c < chunks; ++c) {
        auto& acc = partial[size_t(c)];
        std::vector<double> gv(static_cast<size_t>(seeds) * 6);
        std::vector<uint8_t> active(static_cast<size_t>(seeds));
        for (size_t p = size_t(c) * chunk; p < std::min(P, size_t(c + 1) * chunk); ++p) {
            if (!integrated(p)) continue;
            const size_t t = p % T, l = p / T;
            const auto& v = m.section.triangles[t];
            bool any = false;
            for (int s = 0; s < seeds; ++s) {
                double* g = &gv[size_t(s) * 6];
                for (size_t k = 0; k < 6; ++k) g[k] = weight(s, (l + k / 3) * N + size_t(v[k % 3]));
                active[size_t(s)] = 0;
                for (size_t k = 1; k < 6; ++k)
                    if (g[k] != g[0]) active[size_t(s)] = 1;
                any = any || active[size_t(s)];
            }
            if (!any) continue;
            const std::array<double, 2> q[3] = {m.section.nodes[size_t(v[0])], m.section.nodes[size_t(v[1])], m.section.nodes[size_t(v[2])]};
            const double twice = (q[1][0] - q[0][0]) * (q[2][1] - q[0][1]) - (q[2][0] - q[0][0]) * (q[1][1] - q[0][1]);
            double grad[3][2];
            for (int i = 0; i < 3; ++i) {
                const int j = (i + 1) % 3, k = (i + 2) % 3;
                grad[i][0] = (q[j][1] - q[k][1]) / twice;
                grad[i][1] = (q[k][0] - q[j][0]) / twice;
            }
            const double h = m.z[l + 1] - m.z[l], w = twice / 2 / 3 * h / 2;
            for (const auto& lam : kBary)
                for (double zeta : kZeta) {
                    const Vec B = prismB(m, a, p, lam[0], lam[1], zeta);
                    const Vec x{lam[0] * q[0][0] + lam[1] * q[1][0] + lam[2] * q[2][0], lam[0] * q[0][1] + lam[1] * q[1][1] + lam[2] * q[2][1],
                                m.z[l] + zeta * h};
                    double S[3][3];
                    stress(p, B, S);
                    const Vec r{x[0] - o[0], x[1] - o[1], x[2] - o[2]};
                    for (int s = 0; s < seeds; ++s) {
                        if (!active[size_t(s)]) continue;
                        const double* g = &gv[size_t(s) * 6];
                        Vec dg{};
                        for (int i = 0; i < 3; ++i) {
                            const double gi = (1 - zeta) * g[i] + zeta * g[i + 3];
                            dg[0] += grad[i][0] * gi;
                            dg[1] += grad[i][1] * gi;
                            dg[2] += lam[i] * (g[i + 3] - g[i]) / h;
                        }
                        Vec f{};
                        for (int i = 0; i < 3; ++i) f[size_t(i)] = -w * (S[i][0] * dg[0] + S[i][1] * dg[1] + S[i][2] * dg[2]);
                        BodyForce& b = acc[size_t(s)];
                        for (int i = 0; i < 3; ++i) b.force[size_t(i)] += f[size_t(i)];
                        b.torque[0] += r[1] * f[2] - r[2] * f[1];
                        b.torque[1] += r[2] * f[0] - r[0] * f[2];
                        b.torque[2] += r[0] * f[1] - r[1] * f[0];
                        b.scale += std::sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
                    }
                }
        }
    }
    for (const auto& acc : partial)
        for (int s = 0; s < seeds; ++s) {
            BodyForce& b = out[size_t(s)];
            for (int i = 0; i < 3; ++i) {
                b.force[size_t(i)] += acc[size_t(s)].force[size_t(i)];
                b.torque[size_t(i)] += acc[size_t(s)].torque[size_t(i)];
            }
            b.scale += acc[size_t(s)].scale;
        }
    return out;
}

bool wallNode(const PrismMesh& m, size_t i, bool wallEnds) {
    const size_t N = m.sectionNodes(), l = i / N;
    return m.topology.boundaryNode[i % N] || (wallEnds && (l == 0 || l == m.layers()));
}

// The faces between two bodies (force.h, contactVirtualWork): their areas per pair of bodies (both orders) and, with
// gapTerm, the vanishing-gap term of each, added to one body and taken from the other, face by face in a fixed order.
void contactFaces(const PrismMesh& m, const std::vector<double>& a, const std::vector<int>& prismBody, const NodeOwners& own,
                  const ContactVirtualWorkOptions& options, bool gapTerm, std::vector<BodyForce>& out,
                  std::map<std::pair<int, int>, double>& area) {
    const size_t N = m.sectionNodes(), T = m.sectionTriangles(), L = m.layers();
    const auto& tri = m.section.triangles;
    const auto& nodes = m.section.nodes;
    const TriEdges& top = m.topology;
    const bool periodic = !top.nodeMaster.empty();
    constexpr double mu0 = 4e-7 * 3.14159265358979323846, nu0 = 1 / mu0;
    const Vec& o = options.torqueCentre;
    auto rep = [&](int v) { return periodic ? top.nodeMaster[size_t(v)] : v; };
    auto share = [&](int s, size_t node) {
        node = representative(m, node);
        for (size_t k = own.start[node]; k < own.start[node + 1]; ++k)
            if (own.entries[k].first == s) return own.entries[k].second;
        return 0.0;
    };
    // One point of a face between body X (prism p1, the trace B1) and body Y (prism p2, the trace B2 in p2's own
    // place, turned into p1's frame by (c, sn) and the sign sg across a sector side), with X's shares wX, wY there,
    // X's outward normal n, the point x and its part dA of the face.
    auto point = [&](int X, int Y, size_t p1, const Vec& B1, size_t p2, const Vec& B2own, double c, double sn, double sg, double wX,
                     double wY, const Vec& n, const Vec& x, double dA) {
        if (!(wX + wY > 0)) return;
        double T1[3][3], T2own[3][3], T2[3][3];
        options.stress(p1, B1, T1);
        options.stress(p2, B2own, T2own);
        double nu1[2], nu2[2];
        const Vec H1 = options.intensity(p1, B1, nu1), H2own = options.intensity(p2, B2own, nu2);
        auto turn = [&](const Vec& v) { return Vec{sg * (c * v[0] - sn * v[1]), sg * (sn * v[0] + c * v[1]), sg * v[2]}; };
        const Vec B2 = turn(B2own), H2 = turn(H2own); // a turn about z keeps the in-plane and axial reluctivities
        const double R[3][3] = {{c, -sn, 0}, {sn, c, 0}, {0, 0, 1}}; // T2 = R T2own R^T (quadratic: no sign)
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                double v = 0;
                for (int k = 0; k < 3; ++k)
                    for (int q = 0; q < 3; ++q) v += R[i][k] * T2own[k][q] * R[j][q];
                T2[i][j] = v;
            }
        // B_n: the mean of two equal traces; H: weighted by the permeabilities per axis (the soft side's is accurate)
        double bn = 0, hn = 0;
        Vec hm{};
        for (size_t i = 0; i < 3; ++i) {
            const double m1 = 1 / nu1[i < 2 ? 0 : 1], m2 = 1 / nu2[i < 2 ? 0 : 1];
            bn += .5 * (B1[i] + B2[i]) * n[i];
            hm[i] = (m1 * H1[i] + m2 * H2[i]) / (m1 + m2);
            hn += hm[i] * n[i];
        }
        Vec g{};
        for (size_t i = 0; i < 3; ++i) g[i] = bn * n[i] + mu0 * (hm[i] - hn * n[i]);
        const double g2 = .5 * (g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
        const double sX = wX / (wX + wY), sY = wY / (wX + wY);
        Vec f{};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j) {
                const double tg = nu0 * (g[size_t(i)] * g[size_t(j)] - (i == j ? g2 : 0));
                f[size_t(i)] += dA * (tg - sY * T1[i][j] - sX * T2[i][j]) * n[size_t(j)];
            }
        const Vec r{x[0] - o[0], x[1] - o[1], x[2] - o[2]};
        const Vec t{r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]};
        const double size = std::sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
        for (size_t i = 0; i < 3; ++i) {
            out[size_t(X)].force[i] += f[i];
            out[size_t(X)].torque[i] += t[i];
            out[size_t(Y)].force[i] -= f[i];
            out[size_t(Y)].torque[i] -= t[i];
        }
        out[size_t(X)].scale += size;
        out[size_t(Y)].scale += size;
    };
    const double gauss[2] = {.5 - 0.28867513459481288225, .5 + 0.28867513459481288225};

    // Sides: per section edge (a copy edge with its master) the triangles on it, 3 t + k for edge k (v_k -> v_k+1).
    std::vector<std::array<int, 2>> on(top.edges.size(), {-1, -1});
    for (size_t t = 0; t < T; ++t)
        for (size_t k = 0; k < 3; ++k) {
            const int e = top.triangleEdges[t][k];
            auto& s = on[size_t(periodic ? top.edgeMaster[size_t(e)] : e)];
            require(s[1] < 0, "A section edge with more than two triangles");
            (s[0] < 0 ? s[0] : s[1]) = int(3 * t + k);
        }
    for (const auto& s : on) {
        if (s[1] < 0) continue;
        const size_t t1 = size_t(s[0]) / 3, t2 = size_t(s[1]) / 3;
        bool any = false;
        for (size_t l = 0; l < L && !any; ++l) {
            const int X = prismBody[l * T + t1], Y = prismBody[l * T + t2];
            any = X >= 0 && Y >= 0 && X != Y;
        }
        if (!any) continue;
        // t1's edge runs a1 -> b1 counter-clockwise: t1 on its left, X's outward normal on its right
        const size_t i1a = size_t(s[0]) % 3, i1b = (i1a + 1) % 3;
        size_t i2a = size_t(s[1]) % 3, i2b = (i2a + 1) % 3;
        const int a1 = tri[t1][i1a], b1 = tri[t1][i1b];
        if (rep(tri[t2][i2a]) != rep(a1)) std::swap(i2a, i2b);
        const int a2 = tri[t2][i2a], b2 = tri[t2][i2b];
        require(rep(a2) == rep(a1) && rep(b2) == rep(b1), "Contact face: the triangles do not share the edge");
        const double ex = nodes[size_t(b1)][0] - nodes[size_t(a1)][0], ey = nodes[size_t(b1)][1] - nodes[size_t(a1)][1];
        const double len = std::hypot(ex, ey);
        const Vec n{ey / len, -ex / len, 0};
        double c = 1, sn = 0, sg = 1;
        if (a2 != a1 || b2 != b1) { // across a sector side: t2 lies a turn away (and the field changes sign when
                                    // anti-periodic); one end may be the axis node, shared by both sides
            const double phi = std::atan2(ey, ex) - std::atan2(nodes[size_t(b2)][1] - nodes[size_t(a2)][1], nodes[size_t(b2)][0] - nodes[size_t(a2)][0]);
            c = std::cos(phi);
            sn = std::sin(phi);
            const bool viaA = a2 != a1; // the sign from the copy pair that is not the axis node
            sg = double(top.nodeSign[size_t(viaA ? a1 : b1)]) * double(top.nodeSign[size_t(viaA ? a2 : b2)]);
        }
        for (size_t l = 0; l < L; ++l) {
            const size_t p1 = l * T + t1, p2 = l * T + t2;
            const int X = prismBody[p1], Y = prismBody[p2];
            if (X < 0 || Y < 0 || X == Y) continue;
            const double h = m.z[l + 1] - m.z[l], dA = len * h / 4;
            area[{X, Y}] += len * h;
            area[{Y, X}] += len * h;
            if (!gapTerm) continue;
            const size_t lo = l * N, hi = (l + 1) * N;
            for (double u : gauss)
                for (double zeta : gauss) {
                    double l1[3] = {0, 0, 0}, l2[3] = {0, 0, 0};
                    l1[i1a] = l2[i2a] = 1 - u;
                    l1[i1b] = l2[i2b] = u;
                    const Vec B1 = prismB(m, a, p1, l1[0], l1[1], zeta), B2 = prismB(m, a, p2, l2[0], l2[1], zeta);
                    auto w = [&](int body) {
                        return (1 - zeta) * ((1 - u) * share(body, lo + size_t(a1)) + u * share(body, lo + size_t(b1))) +
                               zeta * ((1 - u) * share(body, hi + size_t(a1)) + u * share(body, hi + size_t(b1)));
                    };
                    const Vec x{(1 - u) * nodes[size_t(a1)][0] + u * nodes[size_t(b1)][0], (1 - u) * nodes[size_t(a1)][1] + u * nodes[size_t(b1)][1],
                                m.z[l] + zeta * h};
                    point(X, Y, p1, B1, p2, B2, c, sn, sg, w(X), w(Y), n, x, dA);
                }
        }
    }
    // Triangles between layers: X below, its outward normal +z.
    const double mid[3][3] = {{.5, .5, 0}, {0, .5, .5}, {.5, 0, .5}};
    for (size_t l = 1; l < L; ++l)
        for (size_t t = 0; t < T; ++t) {
            const size_t p1 = (l - 1) * T + t, p2 = l * T + t;
            const int X = prismBody[p1], Y = prismBody[p2];
            if (X < 0 || Y < 0 || X == Y) continue;
            const auto& v = tri[t];
            const std::array<double, 2> q[3] = {nodes[size_t(v[0])], nodes[size_t(v[1])], nodes[size_t(v[2])]};
            const double A = .5 * ((q[1][0] - q[0][0]) * (q[2][1] - q[0][1]) - (q[2][0] - q[0][0]) * (q[1][1] - q[0][1]));
            area[{X, Y}] += A;
            area[{Y, X}] += A;
            if (!gapTerm) continue;
            for (const auto& lam : mid) {
                const Vec B1 = prismB(m, a, p1, lam[0], lam[1], 1), B2 = prismB(m, a, p2, lam[0], lam[1], 0);
                auto w = [&](int body) {
                    double s = 0;
                    for (size_t i = 0; i < 3; ++i) s += lam[i] * share(body, l * N + size_t(v[i]));
                    return s;
                };
                const Vec x{lam[0] * q[0][0] + lam[1] * q[1][0] + lam[2] * q[2][0], lam[0] * q[0][1] + lam[1] * q[1][1] + lam[2] * q[2][1], m.z[l]};
                point(X, Y, p1, B1, p2, B2, 1, 0, 1, w(X), w(Y), Vec{0, 0, 1}, x, A / 3);
            }
        }
}
} // namespace

std::vector<BodyForce> partitionVirtualWork(const PrismMesh& m, const std::vector<double>& a, const std::vector<int>& prismClass,
                                            int bodies, const PrismVirtualWorkOptions& options, size_t* contacts) {
    require(bodies >= 0, "Negative body count");
    require(prismClass.size() == m.prisms(), "Prism class size mismatch");
    require(a.size() == m.edges(), "Edge vector size mismatch");
    const size_t N = m.sectionNodes(), T = m.sectionTriangles(), NN = m.nodes(), P = m.prisms();
    const int rest = bodies, seeds = bodies + 1;

    // Node seeds: bodies win over the rest; the walls are rest unless a body touches there.
    std::vector<int> seedOf(NN, -1);
    size_t contact = 0;
    for (size_t p = 0; p < P; ++p) {
        const int c = prismClass[p];
        require(c >= 0 && c < bodies + 2, "Prism class out of range");
        if (c == 0) continue;
        const int s = c == 1 ? rest : c - 2;
        const size_t t = p % T, l = p / T;
        for (size_t k = 0; k < 6; ++k) {
            int& slot = seedOf[representative(m, (l + k / 3) * N + size_t(m.section.triangles[t][k % 3]))];
            if (slot == -1) slot = s;
            else if (slot != s) {
                ++contact;
                if (slot == rest) slot = s;
            }
        }
    }
    for (size_t i = 0; i < NN; ++i)
        if (seedOf[i] == -1 && wallNode(m, i, options.wallEnds)) seedOf[i] = rest;
    if (contacts) *contacts = contact;
    NodeOwners own;
    own.start.resize(NN + 1, 0);
    for (size_t i = 0; i < NN; ++i) {
        if (seedOf[i] >= 0) own.entries.push_back({seedOf[i], 1.0});
        own.start[i + 1] = own.entries.size();
    }
    // the air prisms alone, with the Maxwell stress of air
    const double nu = options.airReluctivity;
    return prismVirtualWork(
        m, a, own, seeds, [&](size_t p) { return prismClass[p] == 0; },
        [nu](size_t, const Vec& B, double S[3][3]) {
            const double b2 = .5 * (B[0] * B[0] + B[1] * B[1] + B[2] * B[2]);
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) S[i][j] = nu * (B[size_t(i)] * B[size_t(j)] - (i == j ? b2 : 0));
        },
        options.torqueCentre, options.weightPower);
}

std::vector<BodyForce> contactVirtualWork(const PrismMesh& m, const std::vector<double>& a, const std::vector<int>& prismBody,
                                          const std::vector<uint8_t>& kind, int bodies, const ContactVirtualWorkOptions& options) {
    require(bodies >= 0, "Negative body count");
    require(prismBody.size() == m.prisms() && kind.size() == m.prisms(), "Prism body size mismatch");
    require(a.size() == m.edges(), "Edge vector size mismatch");
    require(bool(options.stress), "contactVirtualWork needs the material stress");
    const size_t N = m.sectionNodes(), T = m.sectionTriangles(), NN = m.nodes(), P = m.prisms();
    const int boundary = bodies, seeds = bodies + 1;

    // The bodies touching every node (with their priority as owners there, the largest over their prisms), in prism
    // order; most nodes touch one.
    const bool low = options.owners == ContactOwners::LowPermeability;
    auto priority = [&](size_t p) -> uint8_t {
        require(kind[p] <= kMagnet, "Contact kind out of range");
        if (low) return kind[p] == kMagnet ? 3 : kind[p] == kNonMagnetic ? 2 : 1;
        return kind[p] == kNonMagnetic ? 1 : 2; // Magnetised: iron and magnets alike
    };
    const bool shareOpen = low && options.shareOpenContacts;
    std::vector<int> first(NN, -1);
    std::vector<uint8_t> firstPriority(NN, 0), open(shareOpen ? NN : 0, 0);
    std::map<size_t, std::vector<std::pair<int, uint8_t>>> more;
    for (size_t p = 0; p < P; ++p) {
        const int b = prismBody[p];
        if (b < 0) { // an air prism: its nodes are open (a contact there opens into air)
            const size_t t = p % T, l = p / T;
            if (shareOpen)
                for (size_t k = 0; k < 6; ++k) open[representative(m, (l + k / 3) * N + size_t(m.section.triangles[t][k % 3]))] = 1;
            continue;
        }
        require(b < bodies, "Prism body out of range");
        const size_t t = p % T, l = p / T;
        for (size_t k = 0; k < 6; ++k) {
            const size_t i = representative(m, (l + k / 3) * N + size_t(m.section.triangles[t][k % 3]));
            const uint8_t q = priority(p);
            if (first[i] == -1 || first[i] == b) {
                first[i] = b;
                firstPriority[i] = std::max(firstPriority[i], q);
                continue;
            }
            auto& list = more[i];
            auto it = std::find_if(list.begin(), list.end(), [b](const auto& e) { return e.first == b; });
            if (it == list.end()) list.push_back({b, q});
            else it->second = std::max(it->second, q);
        }
    }
    // Owners: a node where bodies meet is shared equally by those of the highest priority among them (by all of them
    // where it opens into air, shareOpenContacts); a node of the boundary that no body touches is the boundary's.
    NodeOwners own;
    own.start.resize(NN + 1, 0);
    for (size_t i = 0; i < NN; ++i) {
        if (first[i] >= 0) {
            std::vector<std::pair<int, uint8_t>> touching{{first[i], firstPriority[i]}};
            if (const auto it = more.find(i); it != more.end()) touching.insert(touching.end(), it->second.begin(), it->second.end());
            std::sort(touching.begin(), touching.end());
            uint8_t top = 0;
            for (const auto& e : touching) top = std::max(top, e.second);
            if (shareOpen && open[i] && touching.size() > 1)
                for (auto& e : touching) e.second = top;
            size_t owners = 0;
            for (const auto& e : touching) owners += e.second == top ? 1 : 0;
            for (const auto& e : touching)
                if (e.second == top) own.entries.push_back({e.first, 1.0 / double(owners)});
        } else if (wallNode(m, i, options.wallEnds)) {
            own.entries.push_back({boundary, 1.0});
        }
        own.start[i + 1] = own.entries.size();
    }
    // every prism where a weight varies, with its material's stress
    std::vector<BodyForce> out =
        prismVirtualWork(m, a, own, seeds, [](size_t) { return true; }, options.stress, options.torqueCentre, options.weightPower);
    // the contacts: the force across a vanishing air gap
    require(!options.vanishingGap || bool(options.intensity), "contactVirtualWork needs the material's H for the contacts");
    std::map<std::pair<int, int>, double> area;
    contactFaces(m, a, prismBody, own, options, options.vanishingGap, out, area);
    if (!options.current) return out;

    // Bodies of non-magnetic prisms only (coils): the Lorentz force int J x B dV, in fixed chunks summed in order
    std::vector<uint8_t> plain(static_cast<size_t>(bodies), 1), present(static_cast<size_t>(bodies), 0);
    for (size_t p = 0; p < P; ++p)
        if (prismBody[p] >= 0) {
            present[size_t(prismBody[p])] = 1;
            if (kind[p] != kNonMagnetic) plain[size_t(prismBody[p])] = 0;
        }
    for (int b = 0; b < bodies; ++b) plain[size_t(b)] = plain[size_t(b)] && present[size_t(b)];
    if (std::none_of(plain.begin(), plain.end(), [](uint8_t v) { return v != 0; })) return out;
    const double kBary[3][3] = {{.5, .5, 0}, {0, .5, .5}, {.5, 0, .5}};
    const double kZeta[2] = {.5 - 0.28867513459481288225, .5 + 0.28867513459481288225};
    const size_t chunk = 1024;
    const int chunks = int((P + chunk - 1) / chunk);
    std::vector<std::vector<BodyForce>> partial(static_cast<size_t>(chunks), std::vector<BodyForce>(static_cast<size_t>(bodies)));
    const Vec& o = options.torqueCentre;
#pragma omp parallel for schedule(dynamic, 4)
    for (int c = 0; c < chunks; ++c)
        for (size_t p = size_t(c) * chunk; p < std::min(P, size_t(c + 1) * chunk); ++p) {
            const int b = prismBody[p];
            if (b < 0 || !plain[size_t(b)]) continue;
            const size_t t = p % T, l = p / T;
            const auto& v = m.section.triangles[t];
            const std::array<double, 2> q[3] = {m.section.nodes[size_t(v[0])], m.section.nodes[size_t(v[1])], m.section.nodes[size_t(v[2])]};
            const double twice = (q[1][0] - q[0][0]) * (q[2][1] - q[0][1]) - (q[2][0] - q[0][0]) * (q[1][1] - q[0][1]);
            const double h = m.z[l + 1] - m.z[l], w = twice / 2 / 3 * h / 2;
            BodyForce& acc = partial[size_t(c)][size_t(b)];
            for (const auto& lam : kBary)
                for (double zeta : kZeta) {
                    const Vec x{lam[0] * q[0][0] + lam[1] * q[1][0] + lam[2] * q[2][0], lam[0] * q[0][1] + lam[1] * q[1][1] + lam[2] * q[2][1],
                                m.z[l] + zeta * h};
                    const Vec J = options.current(p, x);
                    if (J[0] == 0 && J[1] == 0 && J[2] == 0) continue;
                    const Vec B = prismB(m, a, p, lam[0], lam[1], zeta);
                    const Vec f{w * (J[1] * B[2] - J[2] * B[1]), w * (J[2] * B[0] - J[0] * B[2]), w * (J[0] * B[1] - J[1] * B[0])};
                    const Vec r{x[0] - o[0], x[1] - o[1], x[2] - o[2]};
                    for (size_t i = 0; i < 3; ++i) acc.force[i] += f[i];
                    acc.torque[0] += r[1] * f[2] - r[2] * f[1];
                    acc.torque[1] += r[2] * f[0] - r[0] * f[2];
                    acc.torque[2] += r[0] * f[1] - r[1] * f[0];
                }
        }
    std::vector<BodyForce> lorentz(static_cast<size_t>(bodies));
    for (const auto& part : partial)
        for (int b = 0; b < bodies; ++b)
            for (size_t i = 0; i < 3; ++i) {
                lorentz[size_t(b)].force[i] += part[size_t(b)].force[i];
                lorentz[size_t(b)].torque[i] += part[size_t(b)].torque[i];
            }
    // The row becomes the Lorentz force; the difference goes to the other bodies it touches by contact area (the
    // boundary when there are none), so the rows still add up to zero. The boundary under a coil that touches a body
    // gets none of it: the virtual work gets the group of touching bodies right (coil sides through the end planes,
    // uncurrented: the coils' virtual work took 4.5 % of the stator's axial reaction, which now balances the rotor's).
    for (int b = 0; b < bodies; ++b) {
        if (!plain[size_t(b)]) continue;
        Vec df{}, dt{};
        for (size_t i = 0; i < 3; ++i) {
            df[i] = out[size_t(b)].force[i] - lorentz[size_t(b)].force[i];
            dt[i] = out[size_t(b)].torque[i] - lorentz[size_t(b)].torque[i];
        }
        double total = 0;
        for (auto it = area.lower_bound({b, -1}); it != area.end() && it->first.first == b; ++it)
            if (!plain[size_t(it->first.second)]) total += it->second;
        const double size = std::sqrt(df[0] * df[0] + df[1] * df[1] + df[2] * df[2]);
        auto give = [&](int to, double share) {
            for (size_t i = 0; i < 3; ++i) {
                out[size_t(to)].force[i] += share * df[i];
                out[size_t(to)].torque[i] += share * dt[i];
            }
            out[size_t(to)].scale += share * size;
        };
        if (total > 0) {
            for (auto it = area.lower_bound({b, -1}); it != area.end() && it->first.first == b; ++it)
                if (!plain[size_t(it->first.second)]) give(it->first.second, it->second / total);
        } else {
            give(boundary, 1);
        }
        out[size_t(b)].force = lorentz[size_t(b)].force;
        out[size_t(b)].torque = lorentz[size_t(b)].torque;
    }
    return out;
}
} // namespace omfdm::d3
