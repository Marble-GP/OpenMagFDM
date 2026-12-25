#pragma once
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <queue>
#include <utility>
#include <vector>
#include "force.h"

// What contactVirtualWork (force.h, see there for the method) does alike on prisms and on tetrahedra (tet_force.h): the
// owners of the nodes where bodies meet, the weights of the free nodes, the vanishing-gap term at a point of a contact,
// and the coils' Lorentz rows.
namespace omfdm::d3::detail {
// Owners of the mesh nodes: a node with entries [start[i], start[i + 1]) is fixed, each listed seed taking its share
// (the shares add up to 1); a node without entries is free.
struct NodeOwners {
    std::vector<size_t> start;
    std::vector<std::pair<int, double>> entries;
    bool fixed(size_t node) const { return start[node] != start[node + 1]; }
    double share(int seed, size_t node) const {
        for (size_t k = start[node]; k < start[node + 1]; ++k)
            if (entries[k].first == seed) return entries[k].second;
        return 0.0;
    }
};

// A node where bodies meet is shared equally by those of the highest priority among them (`owners`; by all of them where
// it opens into air, with shareOpen); a node that no body touches is the seed `bodies` (the boundary) when
// `boundary(node)`, else free. nodeOf(cell, k): the k-th of a cell's `perCell` nodes; body -1: air.
template <class NodeOf, class Boundary>
NodeOwners contactOwners(size_t nodes, size_t perCell, const NodeOf& nodeOf, const std::vector<int>& body, const std::vector<uint8_t>& kind,
                         int bodies, ContactOwners owners, bool shareOpenContacts, const Boundary& boundary) {
    const size_t P = body.size();
    // The bodies touching every node (with their priority as owners there, the largest over their cells), in cell order;
    // most nodes touch one.
    const bool low = owners == ContactOwners::LowPermeability;
    auto priority = [&](size_t p) -> uint8_t {
        require(kind[p] <= kMagnet, "Contact kind out of range");
        if (low) return kind[p] == kMagnet ? 3 : kind[p] == kNonMagnetic ? 2 : 1;
        return kind[p] == kNonMagnetic ? 1 : 2; // Magnetised: iron and magnets alike
    };
    const bool shareOpen = low && shareOpenContacts;
    std::vector<int> first(nodes, -1);
    std::vector<uint8_t> firstPriority(nodes, 0), open(shareOpen ? nodes : 0, 0);
    std::map<size_t, std::vector<std::pair<int, uint8_t>>> more;
    for (size_t p = 0; p < P; ++p) {
        const int b = body[p];
        if (b < 0) { // air: its nodes are open (a contact there opens into air)
            if (shareOpen)
                for (size_t k = 0; k < perCell; ++k) open[nodeOf(p, k)] = 1;
            continue;
        }
        require(b < bodies, "Cell body out of range");
        for (size_t k = 0; k < perCell; ++k) {
            const size_t i = nodeOf(p, k);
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
    NodeOwners own;
    own.start.resize(nodes + 1, 0);
    for (size_t i = 0; i < nodes; ++i) {
        if (first[i] >= 0) {
            std::vector<std::pair<int, uint8_t>> touching{{first[i], firstPriority[i]}};
            if (const auto it = more.find(i); it != more.end()) touching.insert(touching.end(), it->second.begin(), it->second.end());
            std::sort(touching.begin(), touching.end());
            uint8_t top = 0;
            for (const auto& e : touching) top = std::max(top, e.second);
            if (shareOpen && open[i] && touching.size() > 1)
                for (auto& e : touching) e.second = top;
            size_t count = 0;
            for (const auto& e : touching) count += e.second == top ? 1 : 0;
            for (const auto& e : touching)
                if (e.second == top) own.entries.push_back({e.first, 1.0 / double(count)});
        } else if (boundary(i)) {
            own.entries.push_back({bodies, 1.0});
        }
        own.start[i + 1] = own.entries.size();
    }
    return own;
}

// The partition of unity: fixed nodes carry their owners' shares, a free node
//   g_s = d_s^-power / sum_k d_k^-power,
// d_k the distance along mesh edges from the nodes where seed k has a share.
class SeedWeights {
public:
    // neighbours(u, relax) calls relax(v, length) for every mesh edge u - v; used(i): node i takes part (not a copy that
    // stands for another node)
    template <class Neighbours, class Used>
    SeedWeights(size_t nodes, const NodeOwners& own, int seeds, double power, const Neighbours& neighbours, const Used& used)
        : own_(own), power_(power), dist_(size_t(seeds)), sum_(nodes, 0.0) {
        require(power > 0, "The weight power must be positive");
        const double inf = std::numeric_limits<double>::infinity();
        // Distance from every seed (Dijkstra).
#pragma omp parallel for schedule(dynamic, 1)
        for (int s = 0; s < seeds; ++s) {
            auto& d = dist_[size_t(s)];
            d.assign(nodes, inf);
            using Item = std::pair<double, size_t>;
            std::priority_queue<Item, std::vector<Item>, std::greater<>> pq;
            for (size_t i = 0; i < nodes; ++i)
                if (used(i) && own.share(s, i) > 0) { d[i] = 0; pq.push({0.0, i}); }
            while (!pq.empty()) {
                const auto [du, u] = pq.top();
                pq.pop();
                if (du > d[u]) continue;
                const double from = du;
                neighbours(u, [&](size_t v, double len) {
                    if (from + len < d[v]) { d[v] = from + len; pq.push({from + len, v}); }
                });
            }
        }
#pragma omp parallel for schedule(static)
        for (std::ptrdiff_t i = 0; i < std::ptrdiff_t(nodes); ++i)
            if (!own.fixed(size_t(i)))
                for (int k = 0; k < seeds; ++k) sum_[size_t(i)] += inverse(dist_[size_t(k)][size_t(i)]);
    }
    double operator()(int s, size_t node) const {
        if (own_.fixed(node)) return own_.share(s, node);
        return sum_[node] > 0 ? inverse(dist_[size_t(s)][node]) / sum_[node] : 0.0;
    }

private:
    // the free nodes' d^-power (a seed's own nodes are fixed; d is floored for coincident nodes)
    double inverse(double d) const {
        d = std::max(d, 1e-12); // [m]
        if (power_ == 4) { const double q = 1 / (d * d); return q * q; } // the default: no pow in the cells' loop
        return power_ == 1 ? 1 / d : std::pow(d, -power_);
    }
    const NodeOwners& own_;
    double power_;
    std::vector<std::vector<double>> dist_;
    std::vector<double> sum_;
};

// One side of a contact at a point: the field's traces there in the common frame, the material stress, the secant
// permeability per axis (it only weights the mean of the two H) and the body's share of the node weights there.
struct ContactSide {
    Vec B{}, H{}, mu{};
    double T[3][3] = {};
    double share = 0;
};
// The vanishing-gap term of a part dA of the face between the bodies X (side a, outward normal n) and Y (side b) at x,
// added to X and taken from Y.
void addGapTerm(std::vector<BodyForce>& rows, int X, int Y, const ContactSide& a, const ContactSide& b, const Vec& n, const Vec& x, double dA,
                const Vec& torqueCentre);

// The rows of the bodies marked in `plain` (non-magnetic) become their Lorentz force; the difference goes to the other
// bodies they touch by contact area (area[{X, Y}], both orders), or to the boundary (the last row) when they touch none.
void takeLorentzRows(std::vector<BodyForce>& rows, const std::vector<BodyForce>& lorentz, const std::vector<uint8_t>& plain,
                     const std::map<std::pair<int, int>, double>& area);
} // namespace omfdm::d3::detail
