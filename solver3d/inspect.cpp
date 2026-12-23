#include "inspect.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <random>
#include <sstream>
#include "gmsh_machine.h"
#include "section_geometry.h"
#include "section_mesh.h"
#include "tet_mesh.h"
#include "vtu.h"

namespace omfdm::d3 {
namespace {
constexpr double kPi = 3.14159265358979323846;

// The extent of a set of points and its radii about the z axis.
struct Extent {
    Vec lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY};
    double rMin = INFINITY, rMax = 0;
    void add(const Vec& x) {
        for (size_t k = 0; k < 3; ++k) {
            lo[k] = std::min(lo[k], x[k]);
            hi[k] = std::max(hi[k], x[k]);
        }
        const double r = std::hypot(x[0], x[1]);
        rMin = std::min(rMin, r);
        rMax = std::max(rMax, r);
    }
    // The point of the segment a b that is nearest to the z axis (seen along z), if it lies between the ends.
    void addEdge(const Vec& a, const Vec& b) {
        const double dx = b[0] - a[0], dy = b[1] - a[1], l2 = dx * dx + dy * dy;
        const double s = l2 > 0 ? -(a[0] * dx + a[1] * dy) / l2 : 0;
        if (s > 0 && s < 1) rMin = std::min(rMin, std::hypot(a[0] + s * dx, a[1] + s * dy));
    }
    void write(Json& j) const {
        j["min"] = lo;
        j["max"] = hi;
        j["r_min"] = rMin;
        j["r_max"] = rMax;
    }
};

// The curve's points that can be extreme in x, y or r: its ends, an arc's axis-parallel points and those on the line
// through the origin and its centre, a segment's foot of the perpendicular from the origin.
void addCurve(Extent& e, const Curve& c) {
    auto add = [&](const std::array<double, 2>& p) { e.add({p[0], p[1], 0}); };
    add(c.p);
    add(c.q);
    if (!c.arc) {
        const double dx = c.q[0] - c.p[0], dy = c.q[1] - c.p[1], l2 = dx * dx + dy * dy;
        const double s = l2 > 0 ? -(c.p[0] * dx + c.p[1] * dy) / l2 : 0;
        if (s > 0 && s < 1) add({c.p[0] + s * dx, c.p[1] + s * dy});
        return;
    }
    const double toCentre = std::atan2(c.c[1], c.c[0]);
    for (const double t : {0., .5 * kPi, kPi, 1.5 * kPi, toCentre, toCentre + kPi}) {
        double turn = std::fmod(c.sweep >= 0 ? t - c.t0 : c.t0 - t, 2 * kPi);
        if (turn < 0) turn += 2 * kPi;
        if (turn <= std::abs(c.sweep)) add({c.c[0] + c.r * std::cos(t), c.c[1] + c.r * std::sin(t)});
    }
}

// The middle of a curve.
std::array<double, 2> middle(const Curve& c) {
    if (!c.arc) return {.5 * (c.p[0] + c.q[0]), .5 * (c.p[1] + c.q[1])};
    const double t = c.t0 + .5 * c.sweep;
    return {c.c[0] + c.r * std::cos(t), c.c[1] + c.r * std::sin(t)};
}

// The radial ranges a part covers. It may be several bodies (separate outer loops, even-odd), with free radii
// between them: one range per body.
void addRanges(std::vector<std::array<double, 2>>& covered, const std::vector<std::vector<Curve>>& loops) {
    SectionOutline probe;
    const std::array<double, 2> corner[4] = {{-1e6, -1e6}, {1e6, -1e6}, {1e6, 1e6}, {-1e6, 1e6}};
    for (size_t i = 0; i < 4; ++i) {
        Curve side;
        side.p = corner[i];
        side.q = corner[(i + 1) % 4];
        probe.domain.push_back(side);
    }
    probe.parts.resize(1);
    const auto contains = [&](const std::vector<std::vector<Curve>>& region, const std::array<double, 2>& x) {
        probe.parts[0].loops = region;
        return partAt(probe, x) == 0;
    };
    // Loops do not cross but may touch: a loop lies in another when most of three of its curves do.
    const auto liesIn = [&](const std::vector<Curve>& loop, const std::vector<Curve>& other) {
        int votes = 0;
        for (size_t k = 0; k < 3; ++k) votes += contains({other}, middle(loop[k * loop.size() / 3]));
        return votes >= 2;
    };
    std::vector<std::vector<size_t>> around(loops.size()); // the loops each loop lies in
    for (size_t i = 0; i < loops.size(); ++i)
        for (size_t j = 0; j < loops.size(); ++j)
            if (i != j && !loops[i].empty() && !loops[j].empty() && liesIn(loops[i], loops[j])) around[i].push_back(j);
    for (size_t i = 0; i < loops.size(); ++i) {
        if (loops[i].empty() || around[i].size() % 2) continue; // a hole
        std::vector<std::vector<Curve>> body = {loops[i]};
        for (size_t j = 0; j < loops.size(); ++j)
            if (around[j].size() == around[i].size() + 1 && std::find(around[j].begin(), around[j].end(), i) != around[j].end())
                body.push_back(loops[j]);
        Extent e;
        for (const auto& loop : body)
            for (const auto& c : loop) addCurve(e, c);
        covered.push_back({contains(body, {0, 0}) ? 0 : e.rMin, e.rMax});
    }
}

Json inspectPolygons(const fs::path& file) {
    const Json json = readJson(file);
    require(isPolygonSection(json), "Not a polygon section (units, domain, parts): " + file.filename().u8string());
    const SectionOutline outline = polygonSection(json);
    const Arrangement arr = buildArrangement(outline, nullptr);
    std::vector<double> area(outline.parts.size(), 0);
    for (const auto& f : arr.faces)
        if (f.part >= 0) area[size_t(f.part)] += f.area;
    Extent domain;
    for (const auto& c : outline.domain) addCurve(domain, c);
    Json parts = Json::array();
    std::vector<std::array<double, 2>> covered; // the parts' radial ranges
    for (size_t k = 0; k < outline.parts.size(); ++k) {
        const SectionPart& p = outline.parts[k];
        Extent e;
        for (const auto& loop : p.loops)
            for (const auto& c : loop) addCurve(e, c);
        // around the origin: from the axis, unless a hole of its own is there
        SectionOutline alone;
        alone.domain = outline.domain;
        alone.parts = {p};
        if (partAt(alone, {0, 0}) == 0) e.rMin = 0;
        addRanges(covered, p.loops);
        Json j = p.data.is_object() ? p.data : Json::object();
        j["part"] = k;
        j["area_m2"] = area[k];
        j["min"] = {e.lo[0], e.lo[1]};
        j["max"] = {e.hi[0], e.hi[1]};
        j["r_min"] = e.rMin;
        j["r_max"] = e.rMax;
        parts.push_back(j);
    }
    std::sort(covered.begin(), covered.end());
    Json annuli = Json::array();
    double reached = 0;
    for (const auto& [lo, hi] : covered) {
        if (lo > reached * (1 + 1e-9)) annuli.push_back({reached, lo});
        reached = std::max(reached, hi);
    }
    return {{"kind", "polygons"},
            {"domain", {{"min", {domain.lo[0], domain.lo[1]}}, {"max", {domain.hi[0], domain.hi[1]}}}},
            {"parts", parts},
            {"free_annuli_m", annuli}};
}

// The origin lies in the triangle seen along z. A triangle seen edge-on (e.g. on a radial plane, where the signs below
// are rounding noise) is left to Extent::addEdge.
bool aroundAxis(const Vec& a, const Vec& b, const Vec& c) {
    const double ab = a[0] * b[1] - a[1] * b[0], bc = b[0] * c[1] - b[1] * c[0], ca = c[0] * a[1] - c[1] * a[0];
    const auto length2 = [](const Vec& p, const Vec& q) { return (q[0] - p[0]) * (q[0] - p[0]) + (q[1] - p[1]) * (q[1] - p[1]); };
    if (!(std::abs(ab + bc + ca) > 1e-9 * std::max({length2(a, b), length2(b, c), length2(c, a)}))) return false;
    return (ab >= 0 && bc >= 0 && ca >= 0) || (ab <= 0 && bc <= 0 && ca <= 0);
}

// The z axis meets the tetrahedron: it passes through one of its faces.
bool onAxis(const std::array<Vec, 4>& x) {
    for (size_t skip = 0; skip < 4; ++skip)
        if (aroundAxis(x[(skip + 1) % 4], x[(skip + 2) % 4], x[(skip + 3) % 4])) return true;
    return false;
}

Json inspectMesh(const fs::path& file) {
    const TetMesh m = readGmsh(file);
    std::map<int, Extent> volumes, surfaces;
    std::map<int, size_t> tets, triangles;
    std::map<int, double> volume;
    for (size_t t = 0; t < m.tetrahedra(); ++t)
        for (int g : m.groupsOfTet(t)) {
            ++tets[g];
            volume[g] += m.volume(t);
            std::array<Vec, 4> x;
            for (size_t k = 0; k < 4; ++k) volumes[g].add(x[k] = m.nodes[size_t(m.tets[t][k])]);
            for (size_t a = 0; a < 4; ++a)
                for (size_t b = a + 1; b < 4; ++b) volumes[g].addEdge(x[a], x[b]);
            if (onAxis(x)) volumes[g].rMin = 0;
        }
    for (size_t f = 0; f < m.faces.size(); ++f)
        for (int g : m.groupsOfFace(f)) {
            ++triangles[g];
            for (int v : m.faces[f]) surfaces[g].add(m.nodes[size_t(v)]);
            std::array<Vec, 3> x;
            for (size_t k = 0; k < 3; ++k) x[k] = m.nodes[size_t(m.faces[f][k])];
            for (size_t k = 0; k < 3; ++k) surfaces[g].addEdge(x[k], x[(k + 1) % 3]);
            if (aroundAxis(x[0], x[1], x[2])) surfaces[g].rMin = 0; // the axis through the triangle itself
        }
    Json vol = Json::array(), sur = Json::array();
    for (const auto& [g, name] : m.volumeNames) {
        Json j = {{"name", name}, {"tetrahedra", tets[g]}, {"volume_m3", volume[g]}};
        if (tets[g] > 0) volumes[g].write(j);
        vol.push_back(j);
    }
    for (const auto& [g, name] : m.surfaceNames) {
        Json j = {{"name", name}, {"triangles", triangles[g]}};
        if (triangles[g] > 0) surfaces[g].write(j);
        sur.push_back(j);
    }
    return {{"kind", "msh"}, {"nodes", m.nodes.size()}, {"tetrahedra", m.tetrahedra()}, {"volumes", vol}, {"surfaces", sur}};
}

// A temporary folder of its own, removed with everything in it.
struct TemporaryFolder {
    fs::path path;
    TemporaryFolder() {
        std::random_device random;
        const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::temp_directory_path() / ("omfdm-inspect-" + std::to_string(now) + "-" + std::to_string(random()));
        require(fs::create_directory(path), "Cannot create a temporary folder");
    }
    ~TemporaryFolder() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
    TemporaryFolder(const TemporaryFolder&) = delete;
    TemporaryFolder& operator=(const TemporaryFolder&) = delete;
};

fs::path needGmsh(const std::string& hint) {
    const fs::path gmsh = findGmsh(hint);
    require(!gmsh.empty(), "gmsh was not found: set OMFDM_GMSH, or put gmsh on the PATH");
    return gmsh;
}

Json inspectCad(const fs::path& file, const std::string& hint) {
    const fs::path gmsh = needGmsh(hint);
    GmshGeometry geometry;
    geometry.step = file;
    TemporaryFolder work;
    Json solids = Json::array();
    for (const GmshSolid& s : probeGmsh(gmsh, geometry, work.path, true))
        solids.push_back({{"solid", s.tag}, {"min", s.lo}, {"max", s.hi}, {"volume_m3", s.volume}, {"centroid", s.centroid},
                          {"vertex_r_min", s.vertexR0}, {"vertex_r_max", s.vertexR1}});
    return {{"kind", "cad"}, {"solids", solids}};
}

// ---- pictures ----
struct Triangles {
    std::vector<double> points;
    std::vector<int64_t> corners;
    std::vector<int32_t> part;
    void write(const fs::path& vtu) const {
        const size_t n = part.size();
        require(n > 0, "The model has no faces to show");
        std::vector<int64_t> offsets(n);
        for (size_t t = 0; t < n; ++t) offsets[t] = int64_t(3 * (t + 1));
        writeVtu(vtu, points, n, corners, offsets, std::vector<uint8_t>(n, 5), {vtuArray("part", "Int32", 1, part)});
    }
};

Json previewPolygons(const fs::path& file, const fs::path& vtu) {
    const SectionOutline outline = polygonSection(readJson(file));
    Extent domain;
    for (const auto& c : outline.domain) addCurve(domain, c);
    ArrangementOptions options;
    options.deflection = 2e-5 * std::hypot(domain.hi[0] - domain.lo[0], domain.hi[1] - domain.lo[1]);
    const Arrangement arr = buildArrangement(outline, nullptr, options);
    const TriMesh2D m = plainSection(arr);
    Triangles out;
    for (const auto& p : m.nodes) out.points.insert(out.points.end(), {p[0], p[1], 0.0});
    for (size_t t = 0; t < m.triangles.size(); ++t) {
        for (int v : m.triangles[t]) out.corners.push_back(v);
        out.part.push_back(arr.faces[size_t(m.region[t])].part);
    }
    out.write(vtu);
    Json parts = Json::array();
    for (size_t k = 0; k < outline.parts.size(); ++k) {
        const Json& data = outline.parts[k].data;
        std::string name = std::to_string(k);
        for (const char* own : {"name", "role", "winding", "phase", "pole"})
            if (data.is_object() && data.contains(own)) name += " " + (data[own].is_string() ? data[own].get<std::string>() : data[own].dump());
        parts.push_back({{"part", k}, {"name", name}});
    }
    return {{"kind", "polygons"}, {"cells", "triangles"}, {"parts", parts}};
}

Json previewMesh(const fs::path& file, const fs::path& vtu) {
    const TetMesh m = readGmsh(file);
    Json parts = Json::array();
    std::map<int, int> number; // group -> part
    for (const auto& [g, name] : m.volumeNames) {
        number[g] = int(parts.size());
        parts.push_back({{"part", number[g]}, {"name", name}});
    }
    std::vector<double> part(m.tetrahedra(), -1);
    for (size_t t = 0; t < part.size(); ++t)
        for (int g : m.groupsOfTet(t))
            if (number.count(g)) {
                part[t] = number[g];
                break;
            }
    writeTetVtu(vtu, m, {}, {{"part", &part}});
    return {{"kind", "msh"}, {"cells", "tetrahedra"}, {"parts", parts}};
}

// Every solid's faces as Gmsh triangulates them: a physical surface per solid, read back from the ASCII format 2.2, which
// lists a triangle once for each of its physical groups.
Json previewCad(const fs::path& file, const fs::path& vtu, const std::string& hint) {
    const fs::path gmsh = needGmsh(hint);
    TemporaryFolder work;
    GmshGeometry geometry;
    geometry.step = file;
    const std::vector<GmshSolid> solids = probeGmsh(gmsh, geometry, work.path);
    writeSurfaceMesh(gmsh, geometry, solids, work.path);
    std::ifstream in(work.path / "surface.msh");
    const auto seek = [&](const std::string& section) {
        std::string line;
        while (std::getline(in, line))
            if (line.rfind(section, 0) == 0) return;
        throw std::runtime_error("Gmsh gave no surface mesh of the model");
    };
    Triangles out;
    std::map<long long, int64_t> node;
    size_t n = 0;
    seek("$Nodes");
    in >> n;
    for (size_t k = 0; k < n; ++k) {
        long long tag;
        double x[3];
        in >> tag >> x[0] >> x[1] >> x[2];
        node[tag] = int64_t(k);
        out.points.insert(out.points.end(), x, x + 3);
    }
    seek("$Elements");
    in >> n;
    for (size_t k = 0; k < n; ++k) {
        long long tag, v[3];
        int type = 0, tags = 0, group = 0, other = 0;
        in >> tag >> type >> tags >> group;
        require(bool(in) && tags >= 1, "Cannot read Gmsh's surface mesh");
        for (int i = 1; i < tags; ++i) in >> other;
        std::string rest;
        if (type != 2) {
            std::getline(in, rest);
            continue;
        }
        in >> v[0] >> v[1] >> v[2];
        require(bool(in) && node.count(v[0]) && node.count(v[1]) && node.count(v[2]), "Cannot read Gmsh's surface mesh");
        for (long long i : v) out.corners.push_back(node[i]);
        out.part.push_back(group - 1);
    }
    out.write(vtu);
    Json parts = Json::array();
    for (size_t k = 0; k < solids.size(); ++k) parts.push_back({{"part", k}, {"name", "solid " + std::to_string(solids[k].tag)}, {"solid", solids[k].tag}});
    return {{"kind", "cad"}, {"cells", "triangles"}, {"parts", parts}};
}

enum class ModelKind { Polygons, Mesh, Cad };
ModelKind modelKind(const fs::path& file, const std::string& verb) {
    require(fs::is_regular_file(file), "No such file: " + file.u8string());
    std::string ext = file.extension().u8string();
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    if (ext == ".json") return ModelKind::Polygons;
    if (ext == ".msh") return ModelKind::Mesh;
    for (const char* cad : {".step", ".stp", ".iges", ".igs", ".brep"})
        if (ext == cad) return ModelKind::Cad;
    throw std::runtime_error("Cannot " + verb + " " + file.filename().u8string() + ": expected a polygon section (.json), a CAD file (.step, .stp, .iges, .igs, .brep) or a Gmsh mesh (.msh)");
}
} // namespace

Json inspectModel(const fs::path& file, const std::string& gmsh) {
    switch (modelKind(file, "inspect")) {
    case ModelKind::Polygons: return inspectPolygons(file);
    case ModelKind::Mesh: return inspectMesh(file);
    default: return inspectCad(file, gmsh);
    }
}

Json previewModel(const fs::path& file, const fs::path& vtu, const std::string& gmsh) {
    switch (modelKind(file, "show")) {
    case ModelKind::Polygons: return previewPolygons(file, vtu);
    case ModelKind::Mesh: return previewMesh(file, vtu);
    default: return previewCad(file, vtu, gmsh);
    }
}
} // namespace omfdm::d3
