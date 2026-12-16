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
                                          const std::vector<uint8_t>& magnetic, int bodies, const ContactVirtualWorkOptions& options) {
    require(bodies >= 0, "Negative body count");
    require(prismBody.size() == m.prisms() && magnetic.size() == m.prisms(), "Prism body size mismatch");
    require(a.size() == m.edges(), "Edge vector size mismatch");
    require(bool(options.stress), "contactVirtualWork needs the material stress");
    const size_t N = m.sectionNodes(), T = m.sectionTriangles(), NN = m.nodes(), P = m.prisms();
    const int boundary = bodies, seeds = bodies + 1;

    // The bodies touching every node (with whether they are magnetised there), in prism order; most nodes touch one.
    std::vector<int> first(NN, -1);
    std::vector<uint8_t> firstMagnetic(NN, 0);
    std::map<size_t, std::vector<std::pair<int, uint8_t>>> more;
    for (size_t p = 0; p < P; ++p) {
        const int b = prismBody[p];
        if (b < 0) continue;
        require(b < bodies, "Prism body out of range");
        const size_t t = p % T, l = p / T;
        for (size_t k = 0; k < 6; ++k) {
            const size_t i = representative(m, (l + k / 3) * N + size_t(m.section.triangles[t][k % 3]));
            if (first[i] == -1 || first[i] == b) {
                first[i] = b;
                firstMagnetic[i] = firstMagnetic[i] || magnetic[p];
                continue;
            }
            auto& list = more[i];
            auto it = std::find_if(list.begin(), list.end(), [b](const auto& e) { return e.first == b; });
            if (it == list.end()) list.push_back({b, magnetic[p]});
            else it->second = it->second || magnetic[p];
        }
    }
    // Owners: a node where bodies meet is shared equally by the magnetised ones among them, else by all of them; a
    // node of the boundary that no body touches is the boundary's.
    NodeOwners own;
    own.start.resize(NN + 1, 0);
    for (size_t i = 0; i < NN; ++i) {
        if (first[i] >= 0) {
            std::vector<std::pair<int, uint8_t>> touching{{first[i], firstMagnetic[i]}};
            if (const auto it = more.find(i); it != more.end()) touching.insert(touching.end(), it->second.begin(), it->second.end());
            std::sort(touching.begin(), touching.end());
            const bool anyMagnetic = std::any_of(touching.begin(), touching.end(), [](const auto& e) { return e.second != 0; });
            size_t owners = 0;
            for (const auto& e : touching) owners += !anyMagnetic || e.second ? 1 : 0;
            for (const auto& e : touching)
                if (!anyMagnetic || e.second) own.entries.push_back({e.first, 1.0 / double(owners)});
        } else if (wallNode(m, i, options.wallEnds)) {
            own.entries.push_back({boundary, 1.0});
        }
        own.start[i + 1] = own.entries.size();
    }
    // every prism where a weight varies, with its material's stress
    return prismVirtualWork(m, a, own, seeds, [](size_t) { return true; }, options.stress, options.torqueCentre, options.weightPower);
}
} // namespace omfdm::d3
