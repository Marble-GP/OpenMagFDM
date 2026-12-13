#include "force.h"
#include <cmath>
#include <functional>
#include <limits>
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
} // namespace omfdm::d3
