#include "stl.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>

namespace omfdm::voxel {
namespace {
constexpr double kPi = 3.14159265358979323846;
constexpr double kWedgeOverlap = .1; // radians
using Tri = std::array<Vec3, 3>;

Vec3 sub(const Vec3& a, const Vec3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
double dot(const Vec3& a, const Vec3& b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
Vec3 cross(const Vec3& a, const Vec3& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}
std::string where(const Vec3& p) {
    std::ostringstream s;
    s << "(" << p[0] << ", " << p[1] << ", " << p[2] << ")";
    return s.str();
}

double coordinate(const std::string& text) {
    char* end = nullptr;
    const double v = std::strtod(text.c_str(), &end);
    if (text.empty() || end != text.c_str() + text.size() || !std::isfinite(v))
        throw std::runtime_error("Invalid ASCII STL coordinate: " + text);
    return v;
}

std::vector<Tri> parseStl(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open the STL input");
    const std::string data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::vector<Tri> tris;
    if (data.size() >= 84) {
        std::uint32_t n = 0;
        std::memcpy(&n, data.data() + 80, 4);
        if (84 + 50 * std::uint64_t(n) == data.size()) { // binary: little-endian float32
            const std::uint16_t probe = 1;
            if (*reinterpret_cast<const unsigned char*>(&probe) != 1)
                throw std::runtime_error("Binary STL needs a little-endian host");
            tris.resize(n);
            for (std::uint32_t i = 0; i < n; ++i) {
                float f[12];
                std::memcpy(f, data.data() + 84 + 50 * std::size_t(i), sizeof f);
                for (int k = 0; k < 3; ++k)
                    for (int a = 0; a < 3; ++a) {
                        tris[i][k][a] = f[3 + 3 * k + a];
                        if (!std::isfinite(tris[i][k][a])) throw std::runtime_error("Binary STL has a non-finite coordinate");
                    }
            }
            return tris;
        }
    }
    // ASCII: solid NAME, facets of "vertex x y z" (three each) closed by endfacet, endsolid NAME
    std::istringstream s(data);
    std::string word;
    if (!(s >> word) || word != "solid") throw std::runtime_error("The input is neither binary nor ASCII STL");
    std::getline(s, word);
    Tri t{};
    int k = 0;
    while (s >> word) {
        if (word == "vertex") {
            if (k == 3) throw std::runtime_error("An ASCII STL facet has more than three vertices");
            for (int a = 0; a < 3; ++a) {
                std::string v;
                if (!(s >> v)) throw std::runtime_error("Truncated ASCII STL vertex");
                t[size_t(k)][a] = coordinate(v);
            }
            ++k;
        } else if (word == "endfacet") {
            if (k != 3) throw std::runtime_error("An ASCII STL facet does not have three vertices");
            tris.push_back(t);
            k = 0;
        } else if (word == "solid" || word == "endsolid") {
            std::getline(s, word); // the name
        }
    }
    if (k != 0) throw std::runtime_error("Truncated ASCII STL facet");
    // a binary STL whose header starts with "solid" but whose triangle count does not match the file size
    if (tris.empty() && data.find('\0') != std::string::npos)
        throw std::runtime_error("Binary STL triangle count does not match the file size");
    return tris;
}

struct UnionFind {
    std::vector<std::uint32_t> parent;
    explicit UnionFind(std::size_t n) : parent(n) { std::iota(parent.begin(), parent.end(), 0u); }
    std::uint32_t find(std::uint32_t x) {
        while (parent[x] != x) x = parent[x] = parent[parent[x]];
        return x;
    }
    void unite(std::uint32_t a, std::uint32_t b) {
        a = find(a);
        b = find(b);
        if (a != b) parent[std::max(a, b)] = std::min(a, b);
    }
};

struct Use {
    std::uint64_t key; // vertex pair, smaller id in the high half
    std::uint32_t face;
    bool forward;      // the face runs from the smaller to the larger vertex
};

// Number of ray crossings of the faces (odd: inside). The direction avoids the axes and the diagonals.
bool inside(const std::vector<Vec3>& v, const std::vector<std::array<std::uint32_t, 3>>& faces,
            const std::vector<std::uint32_t>& shell, const Vec3& p) {
    const Vec3 d{0.5773502691896258, 0.4318813157127481, 0.6928203230275509};
    int crossings = 0;
    for (std::uint32_t f : shell) {
        const Vec3 &a = v[faces[f][0]], e1 = sub(v[faces[f][1]], a), e2 = sub(v[faces[f][2]], a);
        const Vec3 h = cross(d, e2);
        const double det = dot(e1, h);
        if (std::abs(det) < 1e-300) continue;
        const Vec3 s = sub(p, a);
        const double u = dot(s, h) / det;
        if (u < 0 || u > 1) continue;
        const Vec3 q = cross(s, e1);
        const double w = dot(d, q) / det;
        if (w < 0 || u + w > 1) continue;
        if (dot(e2, q) / det > 0) ++crossings;
    }
    return crossings % 2 == 1;
}
} // namespace

bool isStlPath(const std::filesystem::path& path) {
    std::string ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return ext == ".stl";
}

Model readStl(const std::filesystem::path& path, double unitMm) {
    if (!(unitMm > 0) || !std::isfinite(unitMm)) throw std::runtime_error("The STL unit must be a positive length in mm");
    if (!std::filesystem::is_regular_file(path)) throw std::runtime_error("STL input is not a regular file");
    const std::vector<Tri> tris = parseStl(path);
    // vertices with equal coordinates are one; triangles with a repeated vertex have no area
    std::map<Vec3, std::uint32_t> ids;
    std::vector<Vec3> v;
    std::vector<std::array<std::uint32_t, 3>> faces;
    for (const Tri& t : tris) {
        std::array<std::uint32_t, 3> f{};
        for (int k = 0; k < 3; ++k) {
            const auto [it, added] = ids.emplace(t[size_t(k)], std::uint32_t(v.size()));
            if (added) v.push_back(t[size_t(k)]);
            f[size_t(k)] = it->second;
        }
        if (f[0] != f[1] && f[1] != f[2] && f[2] != f[0]) faces.push_back(f);
    }
    if (faces.empty()) throw std::runtime_error("The STL input has no triangles");
    for (Vec3& p : v)
        for (double& c : p) c *= unitMm;
    // bounds of the vertices of the kept triangles (a dropped degenerate triangle may hold the only use of a vertex)
    Vec3 lo = v[faces[0][0]], hi = lo;
    for (const auto& f : faces)
        for (std::uint32_t id : f)
            for (int a = 0; a < 3; ++a) {
                lo[a] = std::min(lo[a], v[id][a]);
                hi[a] = std::max(hi[a], v[id][a]);
            }
    const Vec3 origin{.5 * (lo[0] + hi[0]), .5 * (lo[1] + hi[1]), .5 * (lo[2] + hi[2])};
    auto volume6 = [&](const std::array<std::uint32_t, 3>& f) {
        return dot(sub(v[f[0]], origin), cross(sub(v[f[1]], origin), sub(v[f[2]], origin)));
    };
    double total = 0;
    for (const auto& f : faces) total += volume6(f);
    if (!(std::abs(total) > 0)) throw std::runtime_error("The STL mesh encloses no volume");
    if (total < 0)
        for (auto& f : faces) std::swap(f[1], f[2]);

    // edge uses, grouped by edge
    std::vector<Use> uses;
    uses.reserve(3 * faces.size());
    for (std::uint32_t i = 0; i < faces.size(); ++i)
        for (int k = 0; k < 3; ++k) {
            const std::uint32_t a = faces[i][size_t(k)], b = faces[i][size_t((k + 1) % 3)];
            uses.push_back({(std::uint64_t(std::min(a, b)) << 32) | std::max(a, b), i, a < b});
        }
    std::sort(uses.begin(), uses.end(), [](const Use& x, const Use& y) { return x.key != y.key ? x.key < y.key : x.face < y.face; });
    std::vector<std::pair<std::size_t, std::size_t>> groups; // [begin, end) in uses
    for (std::size_t i = 0; i < uses.size();) {
        std::size_t j = i;
        while (j < uses.size() && uses[j].key == uses[i].key) ++j;
        groups.emplace_back(i, j);
        i = j;
    }
    auto edgeAt = [&](std::uint64_t key) { return where(v[std::uint32_t(key >> 32)]) + "-" + where(v[std::uint32_t(key)]); };
    UnionFind uf(faces.size());
    for (const auto& [b, e] : groups) {
        const std::size_t n = e - b;
        if (n % 2) throw std::runtime_error("The STL mesh is not closed: " + std::to_string(n) + " triangle(s) at edge " + edgeAt(uses[b].key));
        if (n != 2) continue;
        if (uses[b].forward == uses[b + 1].forward)
            throw std::runtime_error("Inconsistent triangle orientation at edge " + edgeAt(uses[b].key));
        uf.unite(uses[b].face, uses[b + 1].face);
    }
    // Where more triangles meet, join the patches that do not close yet: pair each face with the material on its
    // counter-clockwise side (about the edge) with one that has it on the clockwise side, choosing the pairing whose
    // narrowest solid wedge is widest (coincident or slightly crossing faces of touching solids give none).
    for (const auto& [b, e] : groups) {
        if (e - b == 2) continue;
        std::map<std::uint32_t, int> balance;
        for (std::size_t i = b; i < e; ++i) balance[uf.find(uses[i].face)] += uses[i].forward ? 1 : -1;
        if (std::all_of(balance.begin(), balance.end(), [](const auto& x) { return x.second == 0; })) continue;
        const std::uint32_t ia = std::uint32_t(uses[b].key >> 32), ib = std::uint32_t(uses[b].key);
        Vec3 axis = sub(v[ib], v[ia]);
        const double len = std::sqrt(dot(axis, axis));
        for (double& c : axis) c /= len;
        Vec3 u = std::abs(axis[0]) < .9 ? Vec3{1, 0, 0} : Vec3{0, 1, 0};
        const double along = dot(u, axis);
        for (int a = 0; a < 3; ++a) u[a] -= along * axis[a];
        const double ul = std::sqrt(dot(u, u));
        for (double& c : u) c /= ul;
        const Vec3 w2 = cross(axis, u);
        std::vector<std::pair<double, std::uint32_t>> ccw, cw; // (angle of the face about the edge, face)
        for (std::size_t i = b; i < e; ++i) {
            if (balance[uf.find(uses[i].face)] == 0) continue;
            const auto& f = faces[uses[i].face];
            const std::uint32_t c = f[0] != ia && f[0] != ib ? f[0] : f[1] != ia && f[1] != ib ? f[1] : f[2];
            const Vec3 d = sub(v[c], v[ia]);
            (uses[i].forward ? cw : ccw).emplace_back(std::atan2(dot(d, w2), dot(d, u)), uses[i].face);
        }
        if (ccw.size() != cw.size() || ccw.size() > 4)
            throw std::runtime_error("Cannot pair the " + std::to_string(e - b) + " triangles at edge " + edgeAt(uses[b].key));
        // The material of a pair runs counter-clockwise from its ccw face to its cw face. The solids of a valid pairing
        // do not overlap: their wedges add up to at most a full turn, give or take kWedgeOverlap, by which the chords of
        // touching curved faces can cross (pairings differ by whole turns, so solids taking less than that in all at the
        // edge would be read as such an overlap). Among the valid pairings, the narrowest wedge is widest.
        std::vector<std::size_t> perm(cw.size()), best;
        std::iota(perm.begin(), perm.end(), std::size_t(0));
        bool bestValid = false;
        double bestScore = -1, bestTotal = 1e300;
        do {
            double score = 1e300, sweep = 0;
            for (std::size_t i = 0; i < ccw.size(); ++i) {
                double wedge = std::fmod(cw[perm[i]].first - ccw[i].first, 2 * kPi);
                if (wedge < 0) wedge += 2 * kPi;
                score = std::min(score, wedge);
                sweep += wedge;
            }
            const bool valid = sweep <= 2 * kPi + kWedgeOverlap;
            if (best.empty() || (valid && (!bestValid || score > bestScore)) || (!valid && !bestValid && sweep < bestTotal)) {
                bestValid = valid;
                bestScore = score;
                bestTotal = sweep;
                best = perm;
            }
        } while (std::next_permutation(perm.begin(), perm.end()));
        for (std::size_t i = 0; i < ccw.size(); ++i) uf.unite(ccw[i].second, cw[best[i]].second);
    }
    for (const auto& [b, e] : groups) {
        std::map<std::uint32_t, int> balance;
        for (std::size_t i = b; i < e; ++i) balance[uf.find(uses[i].face)] += uses[i].forward ? 1 : -1;
        for (const auto& x : balance)
            if (x.second) throw std::runtime_error("The STL mesh does not split into closed shells at edge " + edgeAt(uses[b].key));
    }

    // shells in the order of their first triangle; cavities join the smallest solid around them
    std::map<std::uint32_t, std::size_t> shellOf;
    std::vector<std::vector<std::uint32_t>> shells;
    for (std::uint32_t i = 0; i < faces.size(); ++i) {
        const auto [it, added] = shellOf.emplace(uf.find(i), shells.size());
        if (added) shells.emplace_back();
        shells[it->second].push_back(i);
    }
    std::vector<double> vol(shells.size(), 0);
    for (std::size_t s = 0; s < shells.size(); ++s)
        for (std::uint32_t f : shells[s]) vol[s] += volume6(faces[f]) / 6;
    std::vector<std::size_t> owner(shells.size());
    for (std::size_t s = 0; s < shells.size(); ++s) {
        owner[s] = s;
        if (vol[s] > 0) continue;
        const auto& f = faces[shells[s][0]];
        if (!(vol[s] < 0))
            throw std::runtime_error("A closed shell of the STL mesh encloses no volume (at " + where(v[f[0]]) + ")");
        const Vec3 p{(v[f[0]][0] + v[f[1]][0] + v[f[2]][0]) / 3, (v[f[0]][1] + v[f[1]][1] + v[f[2]][1]) / 3,
                     (v[f[0]][2] + v[f[1]][2] + v[f[2]][2]) / 3};
        std::size_t around = shells.size();
        for (std::size_t t = 0; t < shells.size(); ++t)
            if (vol[t] > 0 && (around == shells.size() || vol[t] < vol[around]) && inside(v, faces, shells[t], p)) around = t;
        if (around == shells.size())
            throw std::runtime_error("A closed shell of the STL mesh faces inwards and lies in no solid (at " + where(p) + ")");
        owner[s] = around;
    }
    Model model;
    model.sourceFormat = "stl";
    model.bounds = {lo, hi};
    for (std::size_t s = 0; s < shells.size(); ++s) {
        if (owner[s] != s) continue;
        auto mesh = std::make_shared<Mesh>();
        std::map<std::uint32_t, std::uint32_t> local;
        Solid solid;
        double v6 = 0;
        Vec3 moment{};
        for (std::size_t t = 0; t < shells.size(); ++t) {
            if (owner[t] != s) continue;
            for (std::uint32_t f : shells[t]) {
                std::array<std::uint32_t, 3> g{};
                for (int k = 0; k < 3; ++k) {
                    const auto [it, added] = local.emplace(faces[f][size_t(k)], std::uint32_t(mesh->vertices.size()));
                    if (added) mesh->vertices.push_back(v[faces[f][size_t(k)]]);
                    g[size_t(k)] = it->second;
                }
                mesh->faces.push_back(g);
                const double t6 = volume6(faces[f]);
                v6 += t6;
                for (int a = 0; a < 3; ++a)
                    moment[a] += t6 * (v[faces[f][0]][a] + v[faces[f][1]][a] + v[faces[f][2]][a] - 3 * origin[a]) / 4;
            }
        }
        solid.volumeMm3 = v6 / 6;
        for (int a = 0; a < 3; ++a) solid.centroidMm[a] = origin[a] + moment[a] / v6;
        solid.bounds = {mesh->vertices[0], mesh->vertices[0]};
        for (const Vec3& p : mesh->vertices)
            for (int a = 0; a < 3; ++a) {
                solid.bounds.min[a] = std::min(solid.bounds.min[a], p[a]);
                solid.bounds.max[a] = std::max(solid.bounds.max[a], p[a]);
            }
        solid.materialId = std::uint32_t(model.solids.size() + 1);
        solid.mesh = std::move(mesh);
        model.solids.push_back(std::move(solid));
    }
    return model;
}
} // namespace omfdm::voxel
