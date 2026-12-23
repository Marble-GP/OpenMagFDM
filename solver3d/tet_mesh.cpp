#include "tet_mesh.h"
#include "vtu.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>
#include <unordered_map>

namespace omfdm::d3 {
namespace {
const std::vector<int> kNoGroups;

Vec sub(const Vec& a, const Vec& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }
double det3(const Vec& a, const Vec& b, const Vec& c) {
    return a[0] * (b[1] * c[2] - b[2] * c[1]) - a[1] * (b[0] * c[2] - b[2] * c[0]) + a[2] * (b[0] * c[1] - b[1] * c[0]);
}
double length(const Vec& a) { return std::sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]); }

std::array<int, 3> sorted3(std::array<int, 3> f) {
    std::sort(f.begin(), f.end());
    return f;
}

// ---- Gmsh reader ---------------------------------------------------------------------------------------------------
// Nodes per element type (Gmsh's numbering), for skipping in binary files.
int nodesOfType(int type) {
    switch (type) {
    case 1: return 2;   case 2: return 3;   case 3: return 4;   case 4: return 4;   case 5: return 8;
    case 6: return 6;   case 7: return 5;   case 8: return 3;   case 9: return 6;   case 10: return 9;
    case 11: return 10; case 12: return 27; case 13: return 18; case 14: return 14; case 15: return 1;
    case 16: return 8;  case 17: return 20; case 18: return 15; case 19: return 13; case 20: return 9;
    case 21: return 10; case 22: return 12; case 23: return 15; case 24: return 15; case 25: return 21;
    case 26: return 4;  case 27: return 5;  case 28: return 6;  case 29: return 20; case 30: return 35;
    case 31: return 56; case 92: return 64; case 93: return 125;
    default: return -1;
    }
}
// What the reader does with an element type: keep (tetrahedron, triangle), skip (points, lines), or refuse.
enum class Use { Tet, Face, Skip };
Use useOfType(int type, const std::string& file) {
    if (type == 4) return Use::Tet;
    if (type == 2) return Use::Face;
    if (type == 15 || type == 1) return Use::Skip;
    if (type == 5 || type == 6 || type == 7)
        throw std::runtime_error(file + ": only tetrahedra are supported (the mesh has hexahedra, prisms or pyramids; mesh the volumes with tetrahedra)");
    if (type == 3) throw std::runtime_error(file + ": surface quadrangles are not supported (turn off recombination)");
    if (nodesOfType(type) > 0)
        throw std::runtime_error(file + ": second-order elements are not supported (mesh with order 1: gmsh -order 1)");
    throw std::runtime_error(file + ": unknown element type " + std::to_string(type));
}

struct Reader {
    std::string data, file;
    size_t at = 0;
    bool binary = false;

    [[noreturn]] void fail(const std::string& what) const { throw std::runtime_error(file + ": " + what); }
    void skipSpace() {
        while (at < data.size() && (data[at] == ' ' || data[at] == '\t' || data[at] == '\r' || data[at] == '\n')) ++at;
    }
    std::string line() { // the rest of the current line, without the line end
        const size_t end = data.find('\n', at);
        const size_t stop = end == std::string::npos ? data.size() : end;
        std::string s = data.substr(at, stop - at);
        at = end == std::string::npos ? data.size() : end + 1;
        while (!s.empty() && (s.back() == '\r' || s.back() == ' ' || s.back() == '\t')) s.pop_back();
        return s;
    }
    long long integer() {
        skipSpace();
        if (at >= data.size()) fail("unexpected end of file");
        char* end = nullptr;
        const long long v = std::strtoll(data.c_str() + at, &end, 10);
        if (end == data.c_str() + at) fail("integer expected near byte " + std::to_string(at));
        at = size_t(end - data.c_str());
        return v;
    }
    double real() {
        skipSpace();
        if (at >= data.size()) fail("unexpected end of file");
        char* end = nullptr;
        const double v = std::strtod(data.c_str() + at, &end);
        if (end == data.c_str() + at) fail("number expected near byte " + std::to_string(at));
        at = size_t(end - data.c_str());
        return v;
    }
    template <class T>
    T raw() {
        if (at + sizeof(T) > data.size()) fail("unexpected end of binary data");
        T v;
        std::memcpy(&v, data.data() + at, sizeof(T));
        at += sizeof(T);
        return v;
    }
    // A count the file states, before memory is taken for it: `binaryBytes` / `asciiBytes` is the least that each one needs
    void expect(long long n, size_t binaryBytes, size_t asciiBytes, const char* what) const {
        if (n < 0 || size_t(n) > (data.size() - at) / (binary ? binaryBytes : asciiBytes))
            fail("the file states " + std::to_string(n) + " " + what + ", but is too short for them");
    }
    // binary: int / size_t / double, else the next ASCII number
    long long readInt() { return binary ? raw<int32_t>() : integer(); }
    long long readSize() { return binary ? (long long)raw<uint64_t>() : integer(); }
    double readReal() { return binary ? raw<double>() : real(); }
    // the next line that starts a section ($Name), or "" at the end
    std::string section() {
        while (at < data.size()) {
            skipSpace();
            if (at >= data.size()) break;
            if (data[at] == '$') return line();
            line();
        }
        return "";
    }
    void endSection(const std::string& name) {
        const std::string tag = "$End" + name;
        const size_t p = data.find(tag, at);
        if (p == std::string::npos) fail("missing " + tag);
        at = p + tag.size();
    }
};

struct NodeIndex {
    // node tag -> index: a dense table when the tags are compact, else a hash map
    std::vector<int> dense;
    std::unordered_map<long long, int> sparse;
    bool useDense = false;
    void reserve(long long maxTag, long long count) {
        useDense = maxTag >= 0 && maxTag <= 4 * count + 1000000;
        if (useDense) dense.assign(size_t(maxTag) + 1, -1);
        else sparse.reserve(size_t(count));
    }
    void add(long long tag, int index) {
        if (useDense) {
            if (tag < 0 || size_t(tag) >= dense.size()) throw std::runtime_error("node tag out of the declared range");
            dense[size_t(tag)] = index;
        } else sparse[tag] = index;
    }
    int find(long long tag) const {
        if (useDense) return tag >= 0 && size_t(tag) < dense.size() ? dense[size_t(tag)] : -1;
        const auto it = sparse.find(tag);
        return it == sparse.end() ? -1 : it->second;
    }
};

struct Raw {
    std::vector<Vec> nodes;
    NodeIndex index;
    std::vector<std::array<int, 4>> tets;
    std::vector<int> tetEntity;
    std::vector<std::array<int, 3>> faces;
    std::vector<int> faceEntity;
    std::map<int, std::vector<int>> volumeGroups, surfaceGroups;
    std::map<int, std::string> volumeNames, surfaceNames;
};

void addGroup(std::map<int, std::vector<int>>& groups, int entity, int group) {
    auto& g = groups[entity];
    if (std::find(g.begin(), g.end(), group) == g.end()) g.push_back(group);
}

void physicalNames(Reader& r, Raw& out) {
    const long long n = r.integer();
    r.line();
    for (long long i = 0; i < n; ++i) {
        const std::string text = r.line();
        std::istringstream s(text);
        int dim = 0, tag = 0;
        s >> dim >> tag;
        const size_t q0 = text.find('"'), q1 = text.rfind('"');
        if (!s || q0 == std::string::npos || q1 <= q0) r.fail("bad $PhysicalNames line: " + text);
        const std::string name = text.substr(q0 + 1, q1 - q0 - 1);
        if (dim == 3) out.volumeNames[tag] = name;
        else if (dim == 2) out.surfaceNames[tag] = name;
    }
    r.endSection("PhysicalNames");
}

// format 4.1
void entities41(Reader& r, Raw& out) {
    const long long count[4] = {r.readSize(), r.readSize(), r.readSize(), r.readSize()};
    for (int dim = 0; dim < 4; ++dim)
        for (long long i = 0; i < count[dim]; ++i) {
            const int tag = int(r.readInt());
            for (int k = 0; k < (dim == 0 ? 3 : 6); ++k) r.readReal();
            const long long np = r.readSize();
            for (long long k = 0; k < np; ++k) {
                const int g = int(r.readInt());
                if (dim == 3) addGroup(out.volumeGroups, tag, std::abs(g));
                else if (dim == 2) addGroup(out.surfaceGroups, tag, std::abs(g));
            }
            if (dim > 0) {
                const long long nb = r.readSize();
                for (long long k = 0; k < nb; ++k) r.readInt();
            }
        }
    r.endSection("Entities");
}

void nodes41(Reader& r, Raw& out) {
    const long long blocks = r.readSize(), total = r.readSize(), minTag = r.readSize(), maxTag = r.readSize();
    (void)minTag;
    r.expect(total, 32, 8, "nodes");
    if (total > std::numeric_limits<int>::max()) r.fail("too many nodes");
    out.nodes.reserve(size_t(total));
    out.index.reserve(maxTag, total);
    std::vector<long long> tags;
    for (long long b = 0; b < blocks; ++b) {
        const int dim = int(r.readInt());
        r.readInt(); // entity
        const int parametric = int(r.readInt());
        const long long n = r.readSize();
        r.expect(n, 32, 8, "nodes");
        tags.resize(size_t(n));
        for (auto& t : tags) t = r.readSize();
        const int extra = parametric ? dim : 0;
        for (long long k = 0; k < n; ++k) {
            const Vec x{r.readReal(), r.readReal(), r.readReal()};
            for (int e = 0; e < extra; ++e) r.readReal();
            out.index.add(tags[size_t(k)], int(out.nodes.size()));
            out.nodes.push_back(x);
        }
    }
    r.endSection("Nodes");
}

int nodeOf(const Reader& r, const Raw& out, long long tag) {
    const int i = out.index.find(tag);
    if (i < 0) r.fail("element refers to unknown node " + std::to_string(tag));
    return i;
}

void elements41(Reader& r, Raw& out) {
    const long long blocks = r.readSize(), total = r.readSize();
    r.readSize();
    r.readSize();
    (void)total;
    for (long long b = 0; b < blocks; ++b) {
        r.readInt(); // dimension
        const int entity = int(r.readInt()), type = int(r.readInt());
        const long long n = r.readSize();
        const int nodes = nodesOfType(type);
        if (nodes < 0) r.fail("unknown element type " + std::to_string(type));
        const Use use = useOfType(type, r.file);
        for (long long k = 0; k < n; ++k) {
            r.readSize(); // element tag
            long long v[4] = {};
            for (int i = 0; i < nodes; ++i) {
                const long long t = r.readSize();
                if (i < 4) v[i] = t;
            }
            if (use == Use::Tet) {
                out.tets.push_back({nodeOf(r, out, v[0]), nodeOf(r, out, v[1]), nodeOf(r, out, v[2]), nodeOf(r, out, v[3])});
                out.tetEntity.push_back(entity);
            } else if (use == Use::Face) {
                out.faces.push_back({nodeOf(r, out, v[0]), nodeOf(r, out, v[1]), nodeOf(r, out, v[2])});
                out.faceEntity.push_back(entity);
            }
        }
    }
    r.endSection("Elements");
}

// format 2.2 (ASCII): physical and elementary tags on every element; one copy per physical group
void nodes22(Reader& r, Raw& out) {
    const long long n = r.integer();
    r.expect(n, 8, 8, "nodes");
    if (n > std::numeric_limits<int>::max()) r.fail("too many nodes");
    out.nodes.reserve(size_t(n));
    std::vector<std::pair<long long, Vec>> list;
    list.reserve(size_t(n));
    long long maxTag = 0;
    for (long long k = 0; k < n; ++k) {
        const long long tag = r.integer();
        const Vec x{r.real(), r.real(), r.real()};
        list.push_back({tag, x});
        maxTag = std::max(maxTag, tag);
    }
    out.index.reserve(maxTag, n);
    for (const auto& [tag, x] : list) {
        out.index.add(tag, int(out.nodes.size()));
        out.nodes.push_back(x);
    }
    r.endSection("Nodes");
}

void elements22(Reader& r, Raw& out) {
    const long long n = r.integer();
    std::set<std::array<int, 4>> seenTets;
    std::set<std::array<int, 3>> seenFaces;
    for (long long k = 0; k < n; ++k) {
        r.integer(); // element tag
        const int type = int(r.integer());
        const int ntags = int(r.integer());
        int physical = 0, entity = 0;
        for (int i = 0; i < ntags; ++i) {
            const int t = int(r.integer());
            if (i == 0) physical = t;
            if (i == 1) entity = t;
        }
        // groups hang on entities: without the elementary tag every group would land on entity 0 (all volumes)
        if (ntags == 1 && physical != 0) r.fail("format 2.2 elements need the elementary entity tag (two tags: physical, elementary)");
        const int nodes = nodesOfType(type);
        if (nodes < 0) r.fail("unknown element type " + std::to_string(type));
        const Use use = useOfType(type, r.file);
        long long v[4] = {};
        for (int i = 0; i < nodes; ++i) {
            const long long t = r.integer();
            if (i < 4) v[i] = t;
        }
        if (use == Use::Tet) {
            const std::array<int, 4> tet{nodeOf(r, out, v[0]), nodeOf(r, out, v[1]), nodeOf(r, out, v[2]), nodeOf(r, out, v[3])};
            if (physical) addGroup(out.volumeGroups, entity, physical);
            std::array<int, 4> key = tet;
            std::sort(key.begin(), key.end());
            if (!seenTets.insert(key).second) continue;
            out.tets.push_back(tet);
            out.tetEntity.push_back(entity);
        } else if (use == Use::Face) {
            const std::array<int, 3> face{nodeOf(r, out, v[0]), nodeOf(r, out, v[1]), nodeOf(r, out, v[2])};
            if (physical) addGroup(out.surfaceGroups, entity, physical);
            if (!seenFaces.insert(sorted3(face)).second) continue;
            out.faces.push_back(face);
            out.faceEntity.push_back(entity);
        }
    }
    r.endSection("Elements");
}
} // namespace

double TetMesh::volume(size_t t) const {
    const auto& v = tets[t];
    const Vec& x0 = nodes[size_t(v[0])];
    return det3(sub(nodes[size_t(v[1])], x0), sub(nodes[size_t(v[2])], x0), sub(nodes[size_t(v[3])], x0)) / 6;
}

double TetMesh::shape(size_t t) const {
    const auto& v = tets[t];
    double l2 = 0;
    for (const auto& e : kTetEdge) {
        const Vec d = sub(nodes[size_t(v[size_t(e[1])])], nodes[size_t(v[size_t(e[0])])]);
        l2 += d[0] * d[0] + d[1] * d[1] + d[2] * d[2];
    }
    return l2 > 0 ? 12 * std::cbrt(9 * volume(t) * volume(t)) / l2 : 0;
}

Vec TetMesh::centroid(size_t t) const {
    Vec c{0, 0, 0};
    for (int k : tets[t])
        for (int a = 0; a < 3; ++a) c[size_t(a)] += .25 * nodes[size_t(k)][size_t(a)];
    return c;
}

const std::vector<int>& TetMesh::groupsOfTet(size_t t) const {
    const auto it = volumeGroups.find(tetEntity[t]);
    return it == volumeGroups.end() ? kNoGroups : it->second;
}
const std::vector<int>& TetMesh::groupsOfFace(size_t f) const {
    const auto it = surfaceGroups.find(faceEntity[f]);
    return it == surfaceGroups.end() ? kNoGroups : it->second;
}
int TetMesh::volumeGroup(const std::string& name) const {
    for (const auto& [tag, n] : volumeNames)
        if (n == name) return tag;
    return -1;
}
int TetMesh::surfaceGroup(const std::string& name) const {
    for (const auto& [tag, n] : surfaceNames)
        if (n == name) return tag;
    return -1;
}

void TetMesh::finish() {
    require(!tets.empty(), "The mesh has no tetrahedra");
    if (tetEntity.size() != tets.size()) tetEntity.resize(tets.size(), 0);
    if (faceEntity.size() != faces.size()) faceEntity.resize(faces.size(), 0);
    const size_t N = nodes.size();
    // drop the nodes no tetrahedron uses (they would be free nodes without edges)
    std::vector<int> map(N, -1);
    for (const auto& t : tets)
        for (int v : t) {
            require(v >= 0 && size_t(v) < N, "Tetrahedron node out of range");
            map[size_t(v)] = 0;
        }
    int used = 0;
    for (size_t i = 0; i < N; ++i)
        if (map[i] == 0) map[i] = used++;
    if (size_t(used) != N) {
        std::vector<Vec> kept(static_cast<size_t>(used));
        for (size_t i = 0; i < N; ++i)
            if (map[i] >= 0) kept[size_t(map[i])] = nodes[i];
        nodes = std::move(kept);
        for (auto& t : tets)
            for (int& v : t) v = map[size_t(v)];
    }
    for (auto& f : faces)
        for (int& v : f) {
            require(v >= 0 && size_t(v) < N && map[size_t(v)] >= 0, "A surface triangle of the mesh has a node outside the tetrahedra");
            v = map[size_t(v)];
        }
    // positive orientation
    for (size_t t = 0; t < tets.size(); ++t) {
        auto& v = tets[t];
        const Vec& x0 = nodes[size_t(v[0])];
        const Vec e1 = sub(nodes[size_t(v[1])], x0), e2 = sub(nodes[size_t(v[2])], x0), e3 = sub(nodes[size_t(v[3])], x0);
        const double d = det3(e1, e2, e3);
        double h = std::max({length(e1), length(e2), length(e3), length(sub(e2, e1)), length(sub(e3, e1)), length(sub(e3, e2))});
        if (!(std::abs(d) > 1e-12 * h * h * h) || !std::isfinite(d))
            throw std::runtime_error("Tetrahedron " + std::to_string(t) + " is degenerate (zero volume)");
        if (d < 0) std::swap(v[2], v[3]);
    }
    // edges, numbered in (a, b) order
    const size_t T = tets.size();
    {
        std::vector<std::pair<std::array<int, 2>, uint64_t>> all;
        all.reserve(6 * T);
        for (size_t t = 0; t < T; ++t)
            for (int k = 0; k < 6; ++k) {
                int a = tets[t][size_t(kTetEdge[k][0])], b = tets[t][size_t(kTetEdge[k][1])];
                if (a > b) std::swap(a, b);
                all.push_back({{a, b}, uint64_t(t) * 6 + uint64_t(k)});
            }
        std::sort(all.begin(), all.end());
        edges.clear();
        tetEdges.assign(T, {});
        for (size_t i = 0; i < all.size(); ++i) {
            if (i == 0 || all[i].first != all[i - 1].first) edges.push_back(all[i].first);
            tetEdges[size_t(all[i].second / 6)][size_t(all[i].second % 6)] = int(edges.size() - 1);
        }
        require(edges.size() < size_t(std::numeric_limits<int>::max()), "Too many edges");
    }
    // exterior faces (outward: for a positive tetrahedron the face opposite vertex k is listed with its normal out)
    {
        static const int kFace[4][3] = {{1, 2, 3}, {0, 3, 2}, {0, 1, 3}, {0, 2, 1}};
        std::vector<std::pair<std::array<int, 3>, uint64_t>> all;
        all.reserve(4 * T);
        for (size_t t = 0; t < T; ++t)
            for (int k = 0; k < 4; ++k)
                all.push_back({sorted3({tets[t][size_t(kFace[k][0])], tets[t][size_t(kFace[k][1])], tets[t][size_t(kFace[k][2])]}),
                               uint64_t(t) * 4 + uint64_t(k)});
        std::sort(all.begin(), all.end());
        std::vector<std::pair<std::array<int, 3>, int>> file;
        file.reserve(faces.size());
        for (size_t f = 0; f < faces.size(); ++f) file.push_back({sorted3(faces[f]), int(f)});
        std::sort(file.begin(), file.end());
        boundaryFaces.clear();
        boundaryFaceTet.clear();
        boundaryFaceFile.clear();
        for (size_t i = 0; i < all.size();) {
            size_t j = i + 1;
            while (j < all.size() && all[j].first == all[i].first) ++j;
            require(j - i <= 2, "A triangle is shared by more than two tetrahedra (overlapping or duplicated volumes)");
            if (j - i == 1) {
                const size_t t = size_t(all[i].second / 4), k = size_t(all[i].second % 4);
                boundaryFaces.push_back({tets[t][size_t(kFace[k][0])], tets[t][size_t(kFace[k][1])], tets[t][size_t(kFace[k][2])]});
                boundaryFaceTet.push_back(int(t));
                const auto it = std::lower_bound(file.begin(), file.end(), std::make_pair(all[i].first, -1));
                boundaryFaceFile.push_back(it != file.end() && it->first == all[i].first ? it->second : -1);
            }
            i = j;
        }
    }
    // Volumes meshed separately (not fragmented) touch through duplicated nodes: their common faces would look exterior
    // and silently become Dirichlet walls. Two distinct exterior nodes at the same place are refused.
    {
        Vec lo = nodes[0], hi = nodes[0];
        for (const auto& x : nodes)
            for (size_t a = 0; a < 3; ++a) { lo[a] = std::min(lo[a], x[a]); hi[a] = std::max(hi[a], x[a]); }
        const double tol = 1e-9 * std::max(length(sub(hi, lo)), std::numeric_limits<double>::min());
        std::vector<uint8_t> onBoundary(nodes.size(), 0);
        for (const auto& f : boundaryFaces)
            for (int v : f) onBoundary[size_t(v)] = 1;
        auto cellOf = [&](const Vec& x) {
            return std::array<long long, 3>{(long long)std::floor((x[0] - lo[0]) / tol), (long long)std::floor((x[1] - lo[1]) / tol),
                                            (long long)std::floor((x[2] - lo[2]) / tol)};
        };
        auto key = [](const std::array<long long, 3>& c) {
            return uint64_t(c[0]) * 0x9E3779B97F4A7C15ull ^ uint64_t(c[1]) * 0xC2B2AE3D27D4EB4Full ^ uint64_t(c[2]) * 0x165667B19E3779F9ull;
        };
        std::unordered_multimap<uint64_t, int> grid;
        for (size_t i = 0; i < nodes.size(); ++i)
            if (onBoundary[i]) grid.emplace(key(cellOf(nodes[i])), int(i));
        for (size_t i = 0; i < nodes.size(); ++i) {
            if (!onBoundary[i]) continue;
            const auto c = cellOf(nodes[i]);
            for (long long dx = -1; dx <= 1; ++dx)
                for (long long dy = -1; dy <= 1; ++dy)
                    for (long long dz = -1; dz <= 1; ++dz) {
                        const auto range = grid.equal_range(key({c[0] + dx, c[1] + dy, c[2] + dz}));
                        for (auto it = range.first; it != range.second; ++it)
                            if (size_t(it->second) > i && length(sub(nodes[size_t(it->second)], nodes[i])) <= tol)
                                throw std::runtime_error("Exterior nodes " + std::to_string(i) + " and " + std::to_string(it->second) +
                                                         " coincide: the volumes are meshed without a common interface (fragment the "
                                                         "geometry, e.g. BooleanFragments / Coherence in Gmsh)");
                    }
        }
    }
}

TetMesh readGmsh(const fs::path& path, double scale) {
    require(scale > 0 && std::isfinite(scale), "Mesh scale must be positive");
    Reader r;
    r.file = path.u8string();
    {
        std::ifstream in(path, std::ios::binary);
        require(bool(in), "Cannot read " + r.file);
        std::ostringstream s;
        s << in.rdbuf();
        r.data = s.str();
    }
    if (r.section() != "$MeshFormat") r.fail("not a Gmsh mesh ($MeshFormat expected first)");
    std::istringstream header(r.line());
    std::string version;
    int fileType = 0, dataSize = 0;
    header >> version >> fileType >> dataSize;
    if (!header) r.fail("bad $MeshFormat line");
    const bool v4 = version.rfind("4.1", 0) == 0, v2 = version.rfind("2.2", 0) == 0;
    if (!v4 && !v2) r.fail("Gmsh format " + version + " is not supported (save as version 4.1 or 2.2)");
    r.binary = fileType == 1;
    if (r.binary) {
        if (!v4) r.fail("binary files are read in format 4.1 only (save as ASCII 2.2 or as 4.1)");
        if (dataSize != 8) r.fail("binary data size " + std::to_string(dataSize) + " (8 expected)");
        if (r.raw<int32_t>() != 1) r.fail("binary file of the other byte order");
    }
    r.endSection("MeshFormat");
    Raw raw;
    bool haveNodes = false, haveElements = false;
    for (std::string s = r.section(); !s.empty(); s = r.section()) {
        const std::string name = s.substr(1);
        if (name == "PhysicalNames") physicalNames(r, raw);
        else if (name == "Entities" && v4) entities41(r, raw);
        else if (name == "PartitionedEntities") r.fail("partitioned meshes are not supported (save without partitions)");
        else if (name == "Nodes") {
            if (v4) nodes41(r, raw);
            else nodes22(r, raw);
            haveNodes = true;
        } else if (name == "Elements") {
            require(haveNodes, r.file + ": $Elements before $Nodes");
            if (v4) elements41(r, raw);
            else elements22(r, raw);
            haveElements = true;
        } else if (name.rfind("End", 0) != 0) r.endSection(name);
    }
    if (!haveNodes || !haveElements) r.fail("$Nodes and $Elements are required");
    TetMesh m;
    m.nodes = std::move(raw.nodes);
    for (auto& x : m.nodes)
        for (double& c : x) c *= scale;
    m.tets = std::move(raw.tets);
    m.tetEntity = std::move(raw.tetEntity);
    m.faces = std::move(raw.faces);
    m.faceEntity = std::move(raw.faceEntity);
    m.volumeGroups = std::move(raw.volumeGroups);
    m.surfaceGroups = std::move(raw.surfaceGroups);
    m.volumeNames = std::move(raw.volumeNames);
    m.surfaceNames = std::move(raw.surfaceNames);
    if (m.tets.empty()) r.fail("the mesh has no tetrahedra (a 3D mesh with tetrahedra is needed)");
    m.finish();
    return m;
}

void writeTetVtu(const fs::path& path, const TetMesh& m, const std::vector<std::pair<std::string, const std::vector<Vec>*>>& vectors,
                 const std::vector<std::pair<std::string, const std::vector<double>*>>& scalars) {
    std::vector<double> pts;
    pts.reserve(3 * m.nodes.size());
    for (const auto& x : m.nodes) pts.insert(pts.end(), x.begin(), x.end());
    const size_t T = m.tets.size();
    std::vector<int64_t> conn, off;
    std::vector<uint8_t> types(T, 10); // VTK_TETRA
    std::vector<int32_t> entity(T), group(T);
    conn.reserve(4 * T);
    off.reserve(T);
    for (size_t t = 0; t < T; ++t) {
        for (int v : m.tets[t]) conn.push_back(v);
        off.push_back(int64_t(conn.size()));
        entity[t] = m.tetEntity[t];
        const auto& g = m.groupsOfTet(t);
        group[t] = g.empty() ? 0 : g.front();
    }
    std::vector<VtuArray> data{vtuArray("entity", "Int32", 1, entity), vtuArray("group", "Int32", 1, group)};
    for (const auto& [name, values] : vectors) {
        require(values && values->size() == T, "Tetrahedron vector size mismatch: " + name);
        data.push_back(vtuArray(name, "Float64", 3, *values));
    }
    for (const auto& [name, values] : scalars) {
        require(values && values->size() == T, "Tetrahedron scalar size mismatch: " + name);
        data.push_back(vtuArray(name, "Float64", 1, *values));
    }
    writeVtu(path, pts, T, conn, off, types, data);
}

void writeGmsh(const fs::path& path, const TetMesh& m) {
    require(m.tetEntity.size() == m.tets.size() && m.faceEntity.size() == m.faces.size(), "writeGmsh: one entity per tetrahedron and per face");
    std::ofstream o(path, std::ios::binary);
    require(bool(o), "Cannot write " + path.u8string());
    o.precision(17);
    o << "$MeshFormat\n4.1 0 8\n$EndMeshFormat\n";
    const size_t names = m.volumeNames.size() + m.surfaceNames.size();
    if (names > 0) {
        o << "$PhysicalNames\n" << names << "\n";
        for (const auto& [g, name] : m.surfaceNames) o << "2 " << g << " \"" << name << "\"\n";
        for (const auto& [g, name] : m.volumeNames) o << "3 " << g << " \"" << name << "\"\n";
        o << "$EndPhysicalNames\n";
    }
    // the entities in use (with their physical groups; the bounding boxes are not read back)
    std::set<int> surfaces(m.faceEntity.begin(), m.faceEntity.end()), volumes(m.tetEntity.begin(), m.tetEntity.end());
    const auto groups = [](const std::map<int, std::vector<int>>& of, int e) {
        const auto it = of.find(e);
        return it == of.end() ? std::vector<int>{} : it->second;
    };
    o << "$Entities\n0 0 " << surfaces.size() << ' ' << volumes.size() << "\n";
    for (int dim : {2, 3})
        for (int e : dim == 2 ? surfaces : volumes) {
            const std::vector<int> g = groups(dim == 2 ? m.surfaceGroups : m.volumeGroups, e);
            o << e << " 0 0 0 0 0 0 " << g.size();
            for (int x : g) o << ' ' << x;
            o << " 0\n";
        }
    o << "$EndEntities\n$Nodes\n";
    const size_t N = m.nodes.size();
    o << "1 " << N << " 1 " << N << "\n3 " << (volumes.empty() ? 0 : *volumes.begin()) << " 0 " << N << "\n";
    for (size_t i = 0; i < N; ++i) o << i + 1 << "\n";
    for (const Vec& x : m.nodes) o << x[0] << ' ' << x[1] << ' ' << x[2] << "\n";
    o << "$EndNodes\n$Elements\n";
    const size_t total = m.faces.size() + m.tets.size();
    o << surfaces.size() + volumes.size() << ' ' << total << " 1 " << total << "\n";
    size_t next = 1;
    for (int e : surfaces) {
        size_t n = 0;
        for (int f : m.faceEntity) n += f == e ? 1 : 0;
        o << "2 " << e << " 2 " << n << "\n";
        for (size_t f = 0; f < m.faces.size(); ++f)
            if (m.faceEntity[f] == e) o << next++ << ' ' << m.faces[f][0] + 1 << ' ' << m.faces[f][1] + 1 << ' ' << m.faces[f][2] + 1 << "\n";
    }
    for (int e : volumes) {
        size_t n = 0;
        for (int t : m.tetEntity) n += t == e ? 1 : 0;
        o << "3 " << e << " 4 " << n << "\n";
        for (size_t t = 0; t < m.tets.size(); ++t)
            if (m.tetEntity[t] == e)
                o << next++ << ' ' << m.tets[t][0] + 1 << ' ' << m.tets[t][1] + 1 << ' ' << m.tets[t][2] + 1 << ' ' << m.tets[t][3] + 1 << "\n";
    }
    o << "$EndElements\n";
    require(bool(o), "Cannot write " + path.u8string());
}
} // namespace omfdm::d3
